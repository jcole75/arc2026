#!/usr/bin/env python3
"""Audit completed guard recoveries against host-only scoring receipts.

This report is diagnostic. A successful guarded task does not establish that
the recovery caused the solve, and censored tasks remain unknown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def summarize(run_dir: Path) -> dict:
    records_path = run_dir / 'text/pilot/records.json'
    score_path = run_dir / 'HOST_SCORE.json'
    records_bytes = records_path.read_bytes()
    score_bytes = score_path.read_bytes()
    record_file = json.loads(records_bytes)
    records = record_file['records']
    score = json.loads(score_bytes)
    if record_file.get('metadata', {}).get('last_checkpoint_submission_sha256') != score.get('submission_sha256'):
        raise ValueError('records and host score refer to different submission checkpoints')
    scored = {row['task_id']: row for row in score['task_rows']}
    by_task: dict[str, dict] = {}
    for record in records:
        task_id = record['task_id']
        stages = record.get('stages') or []
        recoveries = [
            {'stage': stage.get('name'), 'stage_seconds': stage.get('seconds'),
             'receipt': receipt}
            for stage in stages
            for receipt in (stage.get('model_result', {}).get('observation_recoveries') or [])
        ]
        final_source = record.get('solver_source_final')
        final_sha = hashlib.sha256(final_source.encode()).hexdigest() if isinstance(final_source, str) else None
        current = by_task.get(task_id)
        row = {
            'task_id': task_id, 'query_count': scored[task_id]['query_count'],
            'record_rows': 1, 'seconds': record.get('seconds'),
            'training_ok_final': record.get('training_ok_final'),
            'final_solver_sha256': final_sha,
            'recovery_count': len(recoveries), 'recoveries': recoveries,
            'complete_in_host_score': scored[task_id]['complete'],
            'host_top1_hits': scored[task_id]['top1_hits'],
            'host_top2_hits': scored[task_id]['top2_hits'],
        }
        if current is None:
            by_task[task_id] = row
        else:
            # Multiple query records share the same task-level trajectory.
            if any(current[k] != row[k] for k in row if k != 'record_rows'):
                raise ValueError(f'inconsistent task-level records for {task_id}')
            current['record_rows'] += 1
    for task_id, row in by_task.items():
        if row['record_rows'] != row['query_count']:
            raise ValueError(f'incomplete query records for {task_id}')
    if len(by_task) != score['complete_tasks'] or sum(row['top2_hits'] for row in scored.values()) != score['top2_hits']:
        raise ValueError('record coverage or host score total mismatch')
    return {
        'schema': 'opencode-repetition-recovery-audit-v1',
        'run_id': score['run_id'],
        'records_sha256': hashlib.sha256(records_bytes).hexdigest(),
        'host_score_sha256': hashlib.sha256(score_bytes).hexdigest(),
        'checkpoint_elapsed_seconds_approx': score['elapsed_seconds_approx'],
        'complete_tasks': score['complete_tasks'],
        'top2_hits': score['top2_hits'],
        'task_rows': [by_task[task_id] for task_id in sorted(by_task)],
        'caveat': 'A guard trigger followed by a changed solver and correct host output is observational only. '
                  'It does not establish a causal gain over an unguarded stochastic run.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = summarize(args.run_dir)
    encoded = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end='')


if __name__ == '__main__':
    main()
