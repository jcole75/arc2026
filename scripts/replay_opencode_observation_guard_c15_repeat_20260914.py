#!/usr/bin/env python3
"""Read-only, label-free replay of the frozen c15 repeat rescue traces."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from replay_opencode_observation_guard_20260913 import replay


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
ARCHIVE = RUNS / f'{RUN_ID}_capture_archive'
BUNDLE = RUNS / f'{RUN_ID}_prepared/bundle'
OUTPUT = ROOT / 'docs/experiments/opencode_observation_guard_replay_c15_repeat_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    tasks = list(json.loads((BUNDLE / 'challenges.json').read_text()))
    if len(tasks) != 30 or len(set(tasks)) != 30:
        raise ValueError('expected the frozen 30-task panel')
    rows = []
    for task in tasks:
        matches = (list(ARCHIVE.glob(f'scratch_*/{task}')) +
                   list(ARCHIVE.glob(f'scratch_*/scratch_{task}')))
        if len(matches) > 1:
            raise ValueError(f'ambiguous scratch tree for {task}')
        if not matches:
            rows.append({'task_id': task, 'status': 'scratch_missing'})
            continue
        scratch = matches[0]
        event = scratch / '.sandbox/no_write_rescue.events.jsonl'
        if not event.is_file():
            rows.append({'task_id': task, 'status': 'no_rescue_event_log'})
            continue
        rows.append({'task_id': task, 'status': 'replayed',
                     'window12': replay(scratch, 12),
                     'window24': replay(scratch, 24)})
    result = {
        'schema': 'opencode-guard-c15-offline-replay-v1',
        'run_id': RUN_ID,
        'source_archive': str(ARCHIVE),
        'bundle_manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'guard_source_sha256': sha(ROOT / 'src/modules/opencode_arc_efficiency.py'),
        'replay_source_sha256': sha(ROOT / 'scripts/replay_opencode_observation_guard_20260913.py'),
        'task_count': len(tasks),
        'status': 'offline_diagnostic_not_runtime_or_score_result',
        'caveat': 'Saved final solver.py cannot reconstruct mutation timing; inspect original event logs and audit receipts before treating a trigger as safe.',
        'rows': rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)
    for window in ('window12', 'window24'):
        triggered = [(row['task_id'], row[window]['first_trigger']['completed_tool_index'],
                      row[window]['completed_tools']) for row in rows
                     if row['status'] == 'replayed' and row[window]['first_trigger']]
        print(window, 'triggered', len(triggered), triggered)


if __name__ == '__main__':
    main()
