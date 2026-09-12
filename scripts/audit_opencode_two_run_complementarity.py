#!/usr/bin/env python3
"""Host-only two-attempt complementarity audit for matched ARC OpenCode runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def verified_run(control: Path, archive: Path, arm: str) -> dict:
    plan = read(control / 'PLAN.json')
    challenge_path = control / 'challenges.json'
    if hashlib.sha256(challenge_path.read_bytes()).hexdigest() != plan['challenge_sha256']:
        raise ValueError(f'challenge digest mismatch: {control}')
    challenges = read(challenge_path)
    submission = read(archive / arm / 'pilot/submission.json')
    records = read(archive / arm / 'pilot/records.json')
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
                                       separators=(',', ':')).encode()).hexdigest()
    if records.get('metadata', {}).get('last_checkpoint_submission_sha256') != digest:
        raise ValueError(f'submission/records digest mismatch: {archive}')
    if set(submission) != set(challenges):
        raise ValueError(f'submission tasks differ from challenge: {archive}')
    score = read(control / 'live_score/OFFICIAL_QUERY_SCORE.json')
    if (not score.get('run_terminal') or not score.get('submission_consistent_with_records') or
            score.get('submission_sha256') != digest):
        raise ValueError(f'official host score is not final and consistent: {control}')
    live = read(control / 'live_score/LIVE_SCORE.json')
    rows = {row['task_id']: row for row in live['arms'][arm]['task_rows']}
    if set(rows) != set(challenges):
        raise ValueError(f'host score rows differ from challenge: {control}')
    return {'plan': plan, 'challenges': challenges, 'submission': submission,
            'score': score, 'rows': rows, 'submission_sha256': digest}


def audit(first: dict, second: dict, solutions: dict) -> dict:
    if first['plan']['challenge_sha256'] != second['plan']['challenge_sha256']:
        raise ValueError('panels are not identical')
    challenges = first['challenges']
    if set(challenges) != set(second['challenges']):
        raise ValueError('task IDs differ')
    first_hits, second_hits = set(), set()
    query_count = 0
    for task_id, challenge in challenges.items():
        targets = solutions[task_id]
        if len(targets) != len(challenge['test']):
            raise ValueError(f'solution query count differs: {task_id}')
        a = first['submission'][task_id]
        b = second['submission'][task_id]
        if len(a) != len(targets) or len(b) != len(targets):
            raise ValueError(f'submission query count differs: {task_id}')
        for index, target in enumerate(targets):
            query_count += 1
            if a[index].get('attempt_1') == target:
                first_hits.add((task_id, index))
            if b[index].get('attempt_1') == target:
                second_hits.add((task_id, index))
    if len(first_hits) != first['score']['current']['top1_query_hits']:
        raise ValueError('first top-1 recount differs from host score')
    if len(second_hits) != second['score']['current']['top1_query_hits']:
        raise ValueError('second top-1 recount differs from host score')
    first_training_pass = {task_id for task_id, row in first['rows'].items()
                           if row.get('training_ok') is True}
    first_wall = first['score']['current']['elapsed_seconds']
    second_wall = second['score']['current']['elapsed_seconds']
    return {
        'schema': 'opencode-two-run-complementarity-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'retrospective host-only score of frozen submissions; no new inference',
        'query_labels_used_only_host_side': True,
        'panel_challenge_sha256': first['plan']['challenge_sha256'],
        'task_count': len(challenges),
        'query_count': query_count,
        'first_run_id': first['plan']['run_id'],
        'second_run_id': second['plan']['run_id'],
        'first_submission_sha256': first['submission_sha256'],
        'second_submission_sha256': second['submission_sha256'],
        'first_top1_hits': len(first_hits),
        'second_top1_hits': len(second_hits),
        'overlap_hits': len(first_hits & second_hits),
        'first_only_hits': len(first_hits - second_hits),
        'second_only_hits': len(second_hits - first_hits),
        'deterministic_two_attempt_hits': len(first_hits | second_hits),
        'first_training_pass_tasks': len(first_training_pass),
        'first_training_fail_tasks': len(challenges) - len(first_training_pass),
        'second_only_hits_on_first_training_fail': sum(
            task_id not in first_training_pass for task_id, _ in second_hits - first_hits),
        'second_only_task_ids': sorted({task_id for task_id, _ in second_hits - first_hits}),
        'first_charged_wall_seconds': first_wall,
        'second_charged_wall_seconds': second_wall,
        'sum_of_separate_run_walls_seconds': first_wall + second_wall,
        'separate_run_sum_hits_per_hour': len(first_hits | second_hits) * 3600 / (first_wall + second_wall),
        'runtime_warning': 'Separate full-run wall sum is diagnostic, not measured selective-fallback runtime.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ('first', 'second'):
        parser.add_argument(f'--{prefix}-control', type=Path, required=True)
        parser.add_argument(f'--{prefix}-archive', type=Path, required=True)
        parser.add_argument(f'--{prefix}-arm', required=True)
    parser.add_argument('--solutions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        verified_run(args.first_control, args.first_archive, args.first_arm),
        verified_run(args.second_control, args.second_archive, args.second_arm),
        read(args.solutions),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
