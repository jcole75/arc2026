#!/usr/bin/env python3
"""Export a frozen OpenCode run's host-observed admission and completion clock.

Workspace start is a proxy for admission, and completion is first observer
sighting. This intentionally contains no test answers or query scores.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def positive_time(value) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def build_timeline(plan: dict, admission: dict, records: dict, budget: dict) -> dict:
    run_id = plan['run_id']
    if admission.get('run_id') != run_id or budget.get('run_id') != run_id:
        raise ValueError('run identity mismatch')
    order = admission['task_order']
    if len(order) != plan['task_count'] or len(set(order)) != len(order):
        raise ValueError('task order does not cover frozen plan')
    starts = admission['starts']
    completions = admission['completed_first_seen']
    if not set(starts).issubset(order) or not set(completions).issubset(starts):
        raise ValueError('admission evidence contains unexpected task')
    queued = positive_time(records.get('metadata', {}).get('started_unix'))
    terminal_start = positive_time(budget.get('started_unix'))
    elapsed = positive_time(budget.get('actual_elapsed_seconds'))
    if queued is None or terminal_start is None or elapsed is None:
        raise ValueError('queue or terminal clock missing')
    terminal = terminal_start + elapsed
    observations = sorted(admission.get('observations') or [],
                          key=lambda row: row['observed_unix'])
    rows = []
    for ordinal, task_id in enumerate(order, 1):
        started = positive_time(starts.get(task_id))
        completed = positive_time(completions.get(task_id))
        if started is not None and started < queued - admission['poll_interval_seconds']:
            raise ValueError(f'workspace starts before task queue: {task_id}')
        if completed is not None and (started is None or completed < started):
            raise ValueError(f'invalid completion sighting: {task_id}')
        next_observation = next((row for row in observations
                                 if started is not None and
                                 row['observed_unix'] >= started), None)
        rows.append({
            'task_id': task_id,
            'order': ordinal,
            'queued_unix': queued,
            'workspace_start_proxy_unix': started,
            'queue_wait_proxy_seconds': round(max(0, started - queued), 3)
            if started is not None else None,
            'completion_first_seen_unix': completed,
            'active_duration_proxy_seconds': round(max(0, completed - started), 3)
            if started is not None and completed is not None else None,
            'active_slots_at_next_observation': next_observation.get('active')
            if next_observation else None,
            'next_observation_unix': next_observation.get('observed_unix')
            if next_observation else None,
            'status': ('completed' if completed is not None else
                       'budget_censored_inflight' if started is not None else
                       'budget_censored_unadmitted'),
        })
    queued_observations = [row for row in observations if row.get('queued', 0) > 0
                           and row.get('admitted', 0) >= plan['concurrency']]
    # The observer samples the worker queue. Weight each sample by the time
    # until the next sample; do not present this as GPU or request occupancy.
    queued_intervals = [
        (max(0.0, next_row['observed_unix'] - row['observed_unix']),
         min(plan['concurrency'], max(0, row['active'])))
        for row, next_row in zip(observations, observations[1:])
        if row.get('queued', 0) > 0 and row.get('admitted', 0) >= plan['concurrency']
    ]
    observed_seconds = sum(seconds for seconds, _ in queued_intervals)
    occupied_slot_seconds = sum(seconds * active for seconds, active in queued_intervals)
    available_slot_seconds = observed_seconds * plan['concurrency']
    return {
        'schema': 'opencode-admission-timeline-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'run_id': run_id,
        'task_count': len(order),
        'concurrency': plan['concurrency'],
        'queue_created_unix': queued,
        'terminal_unix': terminal,
        'terminal_elapsed_seconds': elapsed,
        'terminal_status': budget.get('status'),
        'start_basis': admission.get('worker_start_proxy'),
        'completion_basis': admission.get('completion_time_basis'),
        'poll_interval_seconds': admission.get('poll_interval_seconds'),
        'observation_limitations': 'Workspace start is a proxy; completion is first sighting, bounded by polling delay.',
        'summary': {
            'admitted': len(starts),
            'completed': len(completions),
            'censored_inflight': sum(row['status'] == 'budget_censored_inflight' for row in rows),
            'censored_unadmitted': sum(row['status'] == 'budget_censored_unadmitted' for row in rows),
            'queued_observations_after_full_admission': len(queued_observations),
            'full_slots_in_those_observations': sum(
                row['active'] == plan['concurrency'] for row in queued_observations),
        },
        'worker_admission_occupancy': {
            'basis': 'poll-sampled active worker slots while queued work remained after initial admission',
            'observed_seconds': round(observed_seconds, 3),
            'occupied_slot_seconds': round(occupied_slot_seconds, 3),
            'available_slot_seconds': round(available_slot_seconds, 3),
            'occupancy_fraction': (
                occupied_slot_seconds / available_slot_seconds
                if available_slot_seconds > 0 else None),
            'tasks_admitted_after_initial_wave': max(0, len(starts) - plan['concurrency']),
            'limitations': 'Polling can miss short empty-slot intervals; worker occupancy is not GPU occupancy.',
        },
        'tasks': rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.control / 'PLAN.json')
    admission = read(args.control / 'live_score/ADMISSION_STATE.json')
    records = read(args.archive / args.arm / 'pilot/records.json')
    budget = read(args.archive / 'BUDGET_RESULT.json')
    result = build_timeline(plan, admission, records, budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(args.output), 'summary': result['summary']}))


if __name__ == '__main__':
    main()
