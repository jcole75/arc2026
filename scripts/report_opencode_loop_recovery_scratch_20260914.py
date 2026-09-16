#!/usr/bin/env python3
"""Inventory all saved recovery-stage scratch from the terminal c15 treatment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1'
SCRATCH = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN}_trace_archive/recovery_scratch'
TERMINAL = ROOT / 'docs/experiments/opencode_c15_loop_recovery_terminal_20260914.json'
OUTPUT = ROOT / 'docs/experiments/opencode_c15_loop_recovery_scratch_20260914.json'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    result = json.loads(TERMINAL.read_text())
    task_scores = {r['task_id']: r for r in result['curves']['treatment'][-1]['task_rows']}
    tasks = []
    for stage in sorted(SCRATCH.glob('scratch_*/.sandbox/no_write_rescue.literal-recovery-1.events.jsonl')):
        task_dir = stage.parent.parent
        task_id = task_dir.name.removeprefix('scratch_')
        files = [{'path': p.relative_to(task_dir).as_posix(), 'bytes': p.stat().st_size,
                  'sha256': digest(p)} for p in sorted(task_dir.rglob('*')) if p.is_file()]
        calls = set()
        tool_rows = []
        finishes = []
        timestamps = []
        for line_number, line in enumerate(stage.read_text().splitlines(), 1):
            event = json.loads(line)
            if event.get('timestamp') is not None:
                timestamps.append(int(event['timestamp']))
            part = event.get('part') or {}
            if event.get('type') == 'tool_use':
                call_id = part.get('callID')
                if call_id in calls:
                    continue
                calls.add(call_id)
                state = part.get('state') or {}
                arg = state.get('input') or {}
                command = str(arg.get('command') or '')
                target = str(arg.get('filePath') or '')
                tool_rows.append({'line': line_number, 'tool': part.get('tool'),
                                  'status': state.get('status'),
                                  'solver_target': (part.get('tool') in ('write', 'edit')
                                                    and target in ('solver.py', '/workspace/solver.py')),
                                  'bash_mentions_solver': part.get('tool') == 'bash' and 'solver.py' in command})
            elif event.get('type') == 'step_finish':
                finishes.append(part.get('reason'))
        score = task_scores[task_id]
        tasks.append({
            'task_id': task_id, 'complete_in_host_score': score['complete'],
            'top2_hits': score['top2_hits'], 'query_count': score['query_count'],
            'stage_path': stage.relative_to(task_dir).as_posix(),
            'stage_bytes': stage.stat().st_size, 'stage_sha256': digest(stage),
            'stage_event_lines': len(stage.read_text().splitlines()),
            'stage_span_seconds_observed': round((max(timestamps)-min(timestamps))/1000, 3) if timestamps else None,
            'deduplicated_tool_calls': len(tool_rows),
            'tool_rows': tool_rows, 'step_finish_reasons': finishes,
            'files': files,
        })
    if len(tasks) != 6 or len({t['task_id'] for t in tasks}) != 6:
        raise ValueError('expected exactly six distinct saved recovery-stage traces')
    result = {
        'schema': 'opencode-c15-loop-recovery-scratch-v1', 'run_id': RUN,
        'scope': 'Six copied recovery-stage scratch trees only; HTTP root/helper content is separate.',
        'terminal_receipt_sha256': digest(TERMINAL),
        'tasks': tasks,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
