#!/usr/bin/env python3
"""Host-only audit of the public L4 run recovered from a stopped Vast disk."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from score_opencode_query_weighted import score_submission


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--challenges', required=True, type=Path)
    parser.add_argument('--solutions', required=True, type=Path)
    args = parser.parse_args()
    root = args.archive
    run = root / 'arc-l4-original-eval15-v5-20260907'
    copy_check = (root / 'v5-rsync-checksum.txt').read_text()
    assert all(text in copy_check for text in (
        'Number of created files: 0',
        'Number of regular files transferred: 0',
        'Total transferred file size: 0 bytes',
    ))
    panel = read(run / 'public_panel.json')
    panel_ids = panel['confirm_task_ids']
    assert panel['panel_role'] == 'confirm'
    assert len(panel_ids) == len(set(panel_ids)) == 15
    challenge_path = run / 'bundle/challenges.json'
    assert sha(challenge_path) == panel['source']['sha256']
    frozen = read(challenge_path)
    assert set(frozen) == set(panel_ids)
    assert all(all(set(test) == {'input'} for test in task['test'])
               for task in frozen.values())
    all_challenges = read(args.challenges)
    assert all(frozen[task_id] == all_challenges[task_id] for task_id in panel_ids)
    challenges = {task_id: all_challenges[task_id] for task_id in panel_ids}
    submission_path = run / 'public/pilot/submission.json'
    records_path = run / 'public/pilot/records.json'
    submission = read(submission_path)
    records = read(records_path)
    normalized_sha = hashlib.sha256(json.dumps(
        submission, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert records['metadata']['last_checkpoint_submission_sha256'] == normalized_sha
    assert len(records['records']) == 0
    score = score_submission(submission, challenges, read(args.solutions))
    failure = read(run / 'ERROR.json')
    assert failure['type'] == 'TimeoutExpired'

    task_rows = []
    for path in sorted((run / 'public/pilot/scratch').glob('scratch_*')):
        event_path = path / '.sandbox/opencode.events.jsonl'
        events = [json.loads(line) for line in event_path.read_text().splitlines() if line]
        start = next((event['timestamp'] for event in events
                      if event.get('type') == 'step_start'), None)
        first_text = next((event['timestamp'] for event in events
                           if event.get('type') == 'text'), None)
        tool_events = [event for event in events if event.get('type') == 'tool_use']
        outputs = '\n'.join(str(event.get('part', {}).get('state', {}).get('output', ''))
                            for event in tool_events)
        task_rows.append({
            'task_id': path.name.removeprefix('scratch_'),
            'event_count': len(events),
            'tool_calls': len(tool_events),
            'first_text_seconds': round((first_text - start) / 1000, 1)
            if first_text is not None and start is not None else None,
            'workspace_unreadable_in_tool_output':
                '/workspace/arc_data.json' in outputs or '/workspace/solver.py' in outputs,
        })
    assert len(task_rows) == 15
    assert {row['task_id'] for row in task_rows} == set(panel_ids)
    receipt = {
        'schema': 'vast-stopped-l4-public-v5-host-recovery-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'instance_id': 50192591,
        'archive': str(root),
        'v5_rsync_checksum_log_sha256': sha(root / 'v5-rsync-checksum.txt'),
        'submission_sha256': sha(submission_path),
        'records_sha256': sha(records_path),
        'normalized_submission_sha256': normalized_sha,
        'source_challenge_sha256': sha(challenge_path),
        'score': score,
        'saved_completed_task_records': len(records['records']),
        'task_traces': task_rows,
        'traces_with_text': sum(row['first_text_seconds'] is not None for row in task_rows),
        'traces_with_unreadable_workspace':
            sum(row['workspace_unreadable_in_tool_output'] for row in task_rows),
        'terminal_error_type': failure['type'],
        'interpretation': 'timeout and sandbox failures; zero saved predictions, not a solver-quality estimate',
        'query_labels_used_only_host_side': True,
    }
    output = root / 'V5_HOST_RECOVERY_AUDIT.json'
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({
        'score': score,
        'traces_with_text': receipt['traces_with_text'],
        'traces_with_unreadable_workspace': receipt['traces_with_unreadable_workspace'],
    }))


if __name__ == '__main__':
    main()
