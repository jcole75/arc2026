#!/usr/bin/env python3
"""Replay saved rescue tool events through the existing observation guard."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from modules.opencode_arc_efficiency import RepeatedObservationGuard  # noqa: E402

SCRATCH = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_prompt_short_n30_c16_20260913_v1_capture_archive/scratch_audit_last15')
OUTPUT = ROOT / 'docs/experiments/opencode_observation_guard_replay_short_last15_20260913.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(scratch: Path, window: int) -> dict:
    path = scratch / '.sandbox/no_write_rescue.events.jsonl'
    guard = RepeatedObservationGuard(scratch, repeats=6, window=window)
    first = None
    tools = 0
    mutations_before_trigger = 0
    events = 0
    for events, line in enumerate(path.read_text().splitlines(), 1):
        event = json.loads(line)
        part = event.get('part', event)
        state = part.get('state') or {}
        if part.get('type') == 'tool' and state.get('status') in ('completed', 'error'):
            tools += 1
            if part.get('tool') in ('write', 'edit', 'apply_patch', 'commit_solver') and first is None:
                mutations_before_trigger += 1
        if first is None:
            receipt = guard.observe(event)
            if receipt:
                first = {'event_line': events, 'completed_tool_index': tools, **receipt}
    return {'event_log': str(path), 'event_log_sha256': sha(path),
            'events': events, 'completed_tools': tools,
            'mutations_before_trigger': mutations_before_trigger,
            'first_trigger': first}


def main() -> None:
    rows = []
    for scratch in sorted(SCRATCH.glob('scratch_*')):
        if not (scratch / '.sandbox/no_write_rescue.events.jsonl').is_file():
            continue
        rows.append({'task_id': scratch.name.removeprefix('scratch_'),
                     'window12': replay(scratch, 12),
                     'window24': replay(scratch, 24)})
    result = {'source': str(SCRATCH), 'guard_source': str(ROOT / 'src/modules/opencode_arc_efficiency.py'),
              'guard_source_sha256': sha(ROOT / 'src/modules/opencode_arc_efficiency.py'),
              'status': 'offline_replay_not_inference_result',
              'note': 'A saved final solver file cannot reconstruct mutation timing. Inspect each trigger against the original event log before claiming an avoided loop.',
              'rows': rows}
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
