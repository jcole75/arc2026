#!/usr/bin/env python3
"""Measure where the unchanged-observation guard would fire in saved legacy rescues."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from replay_opencode_observation_guard_20260913 import replay


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive')
OUTPUT = ROOT / 'docs/experiments/opencode_observation_guard_replay_legacy_full30_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    rows = []
    seen = set()
    for half in ('scratch_assigned', 'scratch_last15'):
        for scratch in sorted((ARCHIVE / half).glob('scratch_*')):
            task_id = scratch.name.removeprefix('scratch_')
            if task_id in seen:
                raise ValueError(f'Duplicate task across disjoint halves: {task_id}')
            seen.add(task_id)
            path = scratch / '.sandbox/no_write_rescue.events.jsonl'
            if not path.is_file():
                continue
            row = {'task_id': task_id, 'half': half,
                   'window12': replay(scratch, 12),
                   'window24': replay(scratch, 24)}
            rows.append(row)
    guard_source = ROOT / 'src/modules/opencode_arc_efficiency.py'
    result = {
        'source_archive': str(ARCHIVE),
        'source_manifest_sha256': sha(ARCHIVE / 'HTTP_CAPTURE_SHA256_MANIFEST.json'),
        'guard_source': str(guard_source),
        'guard_source_sha256': sha(guard_source),
        'status': 'offline_replay_not_inference_result',
        'note': 'Only an exact unchanged command/result is detected. Saved final solver state cannot reconstruct mutation timing; inspect trigger prefixes and exclude any with prior mutation.',
        'scratch_tasks_seen': len(seen),
        'rescue_traces': len(rows),
        'rows': rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    summary = {window: sum(bool(r[window]['first_trigger']) for r in rows)
               for window in ('window12', 'window24')}
    print(json.dumps({'output': str(OUTPUT), 'scratch_tasks_seen': len(seen),
                      'rescue_traces': len(rows), 'triggers': summary}))


if __name__ == '__main__':
    main()
