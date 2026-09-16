#!/usr/bin/env python3
"""Read-only exact-observation guard replay on terminal DSL rescue events."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
GUARD_CONTROL_ID = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1'
RUNS = Path('/media/jcole75/8T/arc2026-runs')
ARCHIVE = RUNS / f'{RUN_ID}_trace_archive/scratch'
FROZEN_MODULE = RUNS / f'{GUARD_CONTROL_ID}_prepared/bundle/src/modules/opencode_arc_efficiency.py'
OUTPUT = ROOT / 'docs/experiments/opencode_generic_dsl_exact_loop_replay_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_guard():
    spec = importlib.util.spec_from_file_location('frozen_dsl_efficiency', FROZEN_MODULE)
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot load frozen guard')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RepeatedObservationGuard


def possible_bash_solver_mutation(event: dict) -> bool:
    part = event.get('part', event)
    if part.get('type') != 'tool' or part.get('tool') != 'bash':
        return False
    command = str(((part.get('state') or {}).get('input') or {}).get('command') or '')
    return 'solver.py' in command and any(token in command for token in (
        '>', 'write_text', 'open(', 'sed -i', 'tee ', 'cp ', 'mv ', 'apply_patch',
    ))


def replay(path: Path, Guard, window: int) -> dict:
    # No task source is read by the guard. Stop before the first possible solver
    # mutation because offline replay cannot reconstruct its live file hash.
    guard = Guard(Path('/tmp/arc-nonexistent-replay-solver'), repeats=6, window=window)
    first = None
    completed_tools = 0
    seen_call_ids = set()
    mutation_boundary = None
    parse_errors = 0
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            event = json.loads(line)
        except ValueError:
            parse_errors += 1
            continue
        part = event.get('part', event) if isinstance(event, dict) else {}
        state = part.get('state') or {}
        if part.get('type') == 'tool' and state.get('status') in ('completed', 'error'):
            call_id = part.get('callID') or part.get('id')
            if call_id and call_id in seen_call_ids:
                continue
            if call_id:
                seen_call_ids.add(call_id)
            completed_tools += 1
            if (part.get('tool') in ('write', 'edit', 'apply_patch', 'commit_solver')
                    or possible_bash_solver_mutation(event)):
                mutation_boundary = {'line': line_number, 'completed_tool': completed_tools}
                break
        if first is None:
            receipt = guard.observe(event)
            if receipt:
                first = {'line': line_number, 'completed_tool': completed_tools,
                         'repeats': receipt['repeats'], 'observation_sha256': receipt['observation_sha256']}
    return {'window': window, 'first_trigger_before_mutation': first,
            'first_possible_mutation': mutation_boundary,
            'completed_tools_inspected': completed_tools, 'json_parse_errors': parse_errors}


def main() -> None:
    run = ROOT / 'eval_out' / RUN_ID
    if not (run / 'TERMINAL').is_file():
        raise RuntimeError('source run is not terminal')
    score = json.loads((run / 'HOST_SCORE.json').read_text())
    complete = {row['task_id']: bool(row['complete']) for row in score['task_rows']}
    Guard = load_frozen_guard()
    rows = []
    for path in sorted(ARCHIVE.glob('scratch_*/.sandbox/no_write_rescue.events.jsonl')):
        task_id = path.parent.parent.name.removeprefix('scratch_')
        rows.append({'task_id': task_id, 'complete': complete[task_id],
                     'event_log_sha256': sha(path), 'event_log_bytes': path.stat().st_size,
                     'window12': replay(path, Guard, 12),
                     'window24': replay(path, Guard, 24)})
    if len(rows) != 23:
        raise ValueError(f'expected 23 archived rescue logs, found {len(rows)}')
    result = {
        'schema': 'opencode-generic-dsl-exact-loop-replay-v1',
        'run_id': RUN_ID, 'status': 'offline_replay_not_prospective_inference',
        'frozen_guard_source_sha256': sha(FROZEN_MODULE),
        'rescue_logs': len(rows),
        'window12_trigger_tasks': sum(x['window12']['first_trigger_before_mutation'] is not None for x in rows),
        'window24_trigger_tasks': sum(x['window24']['first_trigger_before_mutation'] is not None for x in rows),
        'rows': rows,
        'limit': ('Counts exact observations only until the first detected solver mutation. '
                  'A bash write pattern could be missed or overcalled. Changed commands with equivalent '
                  'results are not detected. Replay does not predict recovered score or shared-GPU time.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
