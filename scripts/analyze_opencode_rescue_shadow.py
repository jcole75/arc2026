#!/usr/bin/env python3
"""Host-only shadow analysis of a frozen pre-rescue elapsed-time rule.

This observes completed records; it does not route, interrupt or score agents.
The estimated rescue time is task-stage time, not saved wall-clock GPU time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(records: dict, score: dict, challenges: dict, threshold: float) -> dict:
    if not score.get('run_terminal'):
        raise ValueError('host score must be terminal')
    if set(score['panel_ids']) != set(challenges):
        raise ValueError('host score and challenge panel differ')
    arm = score['arms'].get('original')
    if not arm or not arm.get('frozen'):
        raise ValueError('frozen original-arm score required')
    if len(arm['task_rows']) != len(challenges):
        raise ValueError('host score does not cover full panel')
    by_task = {}
    for record in records['records']:
        task_id = record['task_group_id']
        if task_id not in challenges:
            raise ValueError(f'unexpected task: {task_id}')
        if task_id in by_task:
            prior = by_task[task_id]
            if prior.get('seconds') != record.get('seconds') or prior.get('stages') != record.get('stages'):
                raise ValueError(f'inconsistent shared-solver records: {task_id}')
        else:
            by_task[task_id] = record
    score_rows = {row['task_id']: row for row in arm['task_rows']}
    if set(score_rows) != set(challenges):
        raise ValueError('host score task IDs differ from challenge panel')
    result_rows = []
    unready_record_groups = 0
    for task_id in challenges:
        record = by_task.get(task_id)
        score_row = score_rows[task_id]
        if record is None:
            if score_row['ready']:
                raise ValueError(f'score ready without a record: {task_id}')
            continue
        if not score_row['ready']:
            unready_record_groups += 1
            continue
        stages = {stage['name']: stage for stage in record.get('stages') or []}
        solver = stages.get('solver') or {}
        solver_seconds = solver.get('seconds')
        if not isinstance(solver_seconds, (int, float)):
            raise ValueError(f'missing solver-stage clock: {task_id}')
        rescued = bool(record.get('no_write_rescue_ran'))
        rescue_seconds = (stages.get('no_write_rescue') or {}).get('seconds', 0)
        if rescued and not isinstance(rescue_seconds, (int, float)):
            raise ValueError(f'missing rescue-stage clock: {task_id}')
        query_count = len(challenges[task_id]['test'])
        top2_hits = round(score_row['top2_points'] * query_count)
        if abs(top2_hits - score_row['top2_points'] * query_count) > 1e-6:
            raise ValueError(f'non-integral query hits: {task_id}')
        would_skip = rescued and solver_seconds > threshold
        result_rows.append({
            'task_id': task_id,
            'query_count': query_count,
            'top2_query_hits_observed': top2_hits,
            'solver_stage_seconds_pre_rescue': round(solver_seconds, 3),
            'rescue_ran': rescued,
            'rescue_stage_seconds_observed': round(rescue_seconds, 3),
            'rescue_training_fit_observed': bool(record.get('no_write_rescue_training_ok_immediate')),
            'shadow_would_skip_rescue': would_skip,
        })
    skip = [row for row in result_rows if row['shadow_would_skip_rescue']]
    rescued = [row for row in result_rows if row['rescue_ran']]
    return {
        'schema': 'opencode-rescue-shadow-v1',
        'threshold_solver_stage_seconds': threshold,
        'panel_task_count': len(challenges),
        'scored_task_groups': len(result_rows),
        'unready_record_groups_excluded': unready_record_groups,
        'rescue_groups_observed': len(rescued),
        'shadow_skipped_rescue_groups': len(skip),
        'observed_rescue_stage_seconds_on_shadow_skipped_groups': round(
            sum(row['rescue_stage_seconds_observed'] for row in skip), 3),
        'observed_training_fits_in_shadow_skipped_groups': sum(
            row['rescue_training_fit_observed'] for row in skip),
        'observed_top2_query_hits_in_shadow_skipped_groups': sum(
            row['top2_query_hits_observed'] for row in skip),
        'score_denominator_queries': sum(len(task['test']) for task in challenges.values()),
        'limitations': (
            'Post-hoc shadow analysis of recorded groups only. Skipped rescue calls were actually run; '
            'their stage seconds are not predicted wall-clock savings. In-flight groups may be censored. '
            'Changing admission or model contention can change subsequent predictions.'),
        'tasks': result_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--score', type=Path, required=True)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--threshold-seconds', type=float, default=1300.0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        json.loads(args.records.read_text()),
        json.loads(args.score.read_text()),
        json.loads(args.challenges.read_text()),
        args.threshold_seconds,
    )
    result['input_sha256'] = {
        'records': sha256(args.records),
        'score': sha256(args.score),
        'challenges': sha256(args.challenges),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'tasks'}, sort_keys=True))


if __name__ == '__main__':
    main()
