#!/usr/bin/env python3
"""Measure post-trigger trace exposure without claiming counterfactual savings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1_trace_archive/scratch')
SOURCE = ROOT / 'docs/experiments/opencode_generic_dsl_exact_loop_replay_20260914.json'
OUTPUT = ROOT / 'docs/experiments/opencode_generic_dsl_loop_exposure_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(row: dict, window: int) -> dict | None:
    trigger = row[f'window{window}']['first_trigger_before_mutation']
    if trigger is None:
        return None
    task = row['task_id']
    path = ARCHIVE / f'scratch_{task}' / '.sandbox/no_write_rescue.events.jsonl'
    if sha(path) != row['event_log_sha256']:
        raise ValueError(f'archive changed: {task}')
    events = [json.loads(line) for line in path.read_text().splitlines()]
    line = trigger['line']
    if not 1 <= line <= len(events):
        raise ValueError(f'bad trigger line: {task}')
    trigger_event = events[line - 1]
    trigger_ts = trigger_event['timestamp']
    last_ts = max(e['timestamp'] for e in events if isinstance(e.get('timestamp'), (int, float)))
    later_calls = []
    later_mutations = []
    for i, event in enumerate(events[line:], line + 1):
        part = event.get('part', event)
        state = part.get('state') or {}
        if part.get('type') != 'tool' or state.get('status') not in ('completed', 'error'):
            continue
        later_calls.append((i, part.get('tool')))
        if part.get('tool') in {'write', 'edit', 'apply_patch', 'commit_solver'}:
            later_mutations.append(i)
    return {
        'task_id': task,
        'window': window,
        'event_sha256': row['event_log_sha256'],
        'trigger_line': line,
        'trigger_completed_tool': trigger['completed_tool'],
        'trigger_timestamp_ms': trigger_ts,
        'last_event_timestamp_ms': last_ts,
        'post_trigger_trace_seconds': round((last_ts - trigger_ts) / 1000, 3),
        'post_trigger_completed_tool_events': len(later_calls),
        'post_trigger_explicit_mutation_lines': later_mutations,
        'task_complete_at_cutoff': row['complete'],
    }


def main() -> None:
    source = json.loads(SOURCE.read_text())
    rows = [measured for row in source['rows'] for window in (12, 24)
            if (measured := measure(row, window)) is not None]
    result = {
        'schema': 'opencode-dsl-loop-exposure-v1',
        'source_replay_sha256': sha(SOURCE),
        'source_run_id': source['run_id'],
        'rows': rows,
        'limits': [
            'Post-trigger elapsed time is observed trace exposure, not time a recovery would save.',
            'Concurrent task runtime cannot be summed into startup-inclusive run savings.',
            'A later unrecorded model continuation or changed trajectory is not reconstructed.',
            'Replay stops before its first possible solver mutation; bash side effects may be missed.',
        ],
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
