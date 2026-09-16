#!/usr/bin/env python3
"""Replay the guard on the frozen stripped-repeat rescue traces, without labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from replay_opencode_observation_guard_20260913 import replay


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_capture_archive'
OUTPUT = ROOT / 'docs/experiments/opencode_observation_guard_replay_stripped_repeat_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mutation_events(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        event = json.loads(line)
        part = event.get('part', event)
        if not isinstance(part, dict):
            continue
        state = part.get('state') or {}
        if (part.get('type') == 'tool'
                and part.get('tool') in {'write', 'edit', 'apply_patch', 'commit_solver'}
                and state.get('status') in {'completed', 'error'}):
            rows.append({'event_line': line_number, 'tool': part['tool'],
                         'status': state['status']})
    return rows


def main() -> None:
    rows = []
    for group in ('scratch_first15', 'scratch_last15'):
        for scratch in sorted((ARCHIVE / group).glob('scratch_*')):
            event = scratch / '.sandbox/no_write_rescue.events.jsonl'
            if not event.is_file():
                continue
            rows.append({'task_id': scratch.name.removeprefix('scratch_'),
                         'group': group, 'event_log_sha256': sha(event),
                         'mutations': mutation_events(event),
                         'window12': replay(scratch, 12),
                         'window24': replay(scratch, 24)})
    result = {
        'schema': 'opencode-guard-stripped-offline-replay-v1',
        'run_id': RUN_ID,
        'source_archive': str(ARCHIVE),
        'guard_source_sha256': sha(ROOT / 'src/modules/opencode_arc_efficiency.py'),
        'replay_source_sha256': sha(ROOT / 'scripts/replay_opencode_observation_guard_20260913.py'),
        'status': 'offline_diagnostic_not_runtime_or_score_result',
        'caveat': 'A triggered guard would resume the model with a recovery prompt. Saved traces cannot predict that continuation or wall-clock savings.',
        'rows': rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)
    for window in ('window12', 'window24'):
        print(window, [(r['task_id'], r[window]['first_trigger']['completed_tool_index'],
                        [m['event_line'] for m in r['mutations']]) for r in rows
                       if r[window]['first_trigger']])


if __name__ == '__main__':
    main()
