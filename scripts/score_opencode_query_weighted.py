#!/usr/bin/env python3
"""Add Kaggle's output-weighted score to a host-only OpenCode score ledger.

The existing observer's task-macro points are frozen historical diagnostics.
This reads only local challenge/solution and immutable host-score checkpoints;
it never writes to a solver bundle or remote machine.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

SOLUTIONS = Path('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json')


def read(path: Path):
    return json.loads(path.read_text())


def atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.query-score-',
                                     delete=False) as handle:
        json.dump(payload, handle, sort_keys=True, indent=2)
        handle.write('\n')
        temp = Path(handle.name)
    os.replace(temp, path)


def score_checkpoint(checkpoint: dict, challenges: dict) -> dict:
    query_total = sum(len(task['test']) for task in challenges.values())
    rows = checkpoint['task_rows']
    by_id = {row['task_id']: row for row in rows}
    if set(by_id) != set(challenges) or len(rows) != len(challenges):
        raise ValueError('checkpoint does not cover the frozen panel')
    result = {'elapsed_seconds': checkpoint.get('checkpoint_startup_inclusive_seconds'),
              'checkpoint_unix': checkpoint.get('checkpoint_unix'),
              'complete_tasks': checkpoint.get('complete_tasks'),
              'query_count': query_total,
              'task_count': len(challenges)}
    for n in (1, 2):
        hits_float = sum(float(by_id[task_id][f'top{n}_points']) * len(task['test'])
                         for task_id, task in challenges.items())
        hits = round(hits_float)
        if not math.isclose(hits_float, hits, abs_tol=1e-6):
            raise ValueError('checkpoint task fractions do not reconstruct whole query hits')
        result[f'top{n}_query_hits'] = hits
        result[f'top{n}_query_rate'] = hits / query_total
        result[f'top{n}_task_macro_points'] = checkpoint[f'official_top{n}_points']
    return result


def score_submission(submission: dict, challenges: dict, solutions: dict) -> dict:
    if set(submission) != set(challenges):
        raise ValueError('submission keys do not cover the frozen panel')
    total = sum(len(task['test']) for task in challenges.values())
    hits = {1: 0, 2: 0}
    for task_id, task in challenges.items():
        rows = submission[task_id]
        targets = solutions[task_id]
        if len(rows) != len(targets) or len(rows) != len(task['test']):
            raise ValueError(f'submission query count differs for {task_id}')
        for row, target in zip(rows, targets):
            for n in (1, 2):
                hits[n] += int(any(row.get(f'attempt_{k}') == target
                                   for k in range(1, n + 1)))
    return {'query_count': total, 'top1_query_hits': hits[1],
            'top1_query_rate': hits[1] / total, 'top2_query_hits': hits[2],
            'top2_query_rate': hits[2] / total}


def once(control: Path, archive: Path, arm: str) -> dict:
    challenges_path = control / 'challenges.json'
    challenges = read(challenges_path)
    plan = read(control / 'PLAN.json')
    if hashlib.sha256(challenges_path.read_bytes()).hexdigest() != plan['challenge_sha256']:
        raise ValueError('frozen challenge SHA-256 mismatch')
    solutions = read(SOLUTIONS)
    if not set(challenges).issubset(solutions):
        raise ValueError('host solutions lack panel tasks')
    checkpoint_dir = control / 'live_score/checkpoints' / arm
    checkpoints = [score_checkpoint(read(path), challenges)
                   for path in sorted(checkpoint_dir.glob('*.json'))]
    live = read(control / 'live_score/LIVE_SCORE.json')
    arm_state = (live.get('arms') or {}).get(arm) or {}
    result = {
        'schema': 'opencode-kaggle-query-weighted-host-score-v1',
        'run_id': plan['run_id'], 'arm': arm,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'query_labels_used_only_host_side': True,
        'query_count': sum(len(task['test']) for task in challenges.values()),
        'task_count': len(challenges),
        'curve': checkpoints,
        'curve_basis': 'immutable observer checkpoints, reconstructed from task query fractions',
        'task_macro_diagnostic_is_not_kaggle_metric': True,
        'run_terminal': live.get('run_terminal', False),
        'current': checkpoints[-1] if checkpoints else None,
    }
    submission_path = archive / arm / 'pilot/submission.json'
    records_path = archive / arm / 'pilot/records.json'
    if submission_path.is_file() and records_path.is_file():
        submission = read(submission_path)
        records = read(records_path)
        digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
                                          separators=(',', ':')).encode()).hexdigest()
        if records.get('metadata', {}).get('last_checkpoint_submission_sha256') == digest:
            result['submission'] = score_submission(submission, challenges, solutions)
            result['submission_sha256'] = digest
            result['submission_consistent_with_records'] = True
        else:
            result['submission_consistent_with_records'] = False
    if result['run_terminal'] and result.get('submission_consistent_with_records'):
        # The last prediction often precedes a budget cutoff by minutes.  A
        # score/time curve must carry its unchanged score through the charged
        # terminal clock, or it overstates points per hour.
        budget_path = archive / 'BUDGET_RESULT.json'
        budget = read(budget_path) if budget_path.is_file() else {}
        if budget and budget.get('run_id') != plan['run_id']:
            raise ValueError('terminal budget receipt belongs to another run')
        elapsed = budget.get('actual_elapsed_seconds') or (
            (arm_state.get('clock') or {}).get('startup_inclusive_elapsed_seconds'))
        if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed >= 0:
            previous = result['current']
            if previous is None or elapsed + 1e-6 >= previous['elapsed_seconds']:
                terminal = {
                    'elapsed_seconds': elapsed,
                    'checkpoint_unix': (budget.get('started_unix', 0) + elapsed)
                    if budget else None,
                    'complete_tasks': arm_state.get('complete_tasks', 0),
                    'query_count': result['query_count'],
                    'task_count': result['task_count'],
                    'top1_query_hits': result['submission']['top1_query_hits'],
                    'top1_query_rate': result['submission']['top1_query_rate'],
                    'top2_query_hits': result['submission']['top2_query_hits'],
                    'top2_query_rate': result['submission']['top2_query_rate'],
                    'terminal': True,
                    'terminal_status': budget.get('status') or live.get('status'),
                    'score_basis': 'hash-consistent saved submission',
                }
                result['curve'].append(terminal)
                result['current'] = terminal
                result['terminal_elapsed_seconds'] = elapsed
                result['curve_basis'] += '; hash-consistent terminal submission at charged wall clock'
    if len(plan.get('arms') or []) > 1:
        out = control / 'live_score' / f'OFFICIAL_QUERY_SCORE_{arm}.json'
    else:
        out = control / 'live_score/OFFICIAL_QUERY_SCORE.json'
    atomic_json(out, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=30.0)
    args = parser.parse_args()
    while True:
        try:
            result = once(args.control, args.archive, args.arm)
        except FileNotFoundError as exc:
            # A score watcher can be started while the frozen run is queued.
            # The archive observer creates this receipt only after admission.
            if not args.watch or exc.filename != str(
                    args.control / 'live_score/LIVE_SCORE.json'):
                raise
            time.sleep(args.interval)
            continue
        print(json.dumps({'run_id': result['run_id'], 'current': result['current'],
                          'run_terminal': result['run_terminal']}), flush=True)
        if not args.watch or result['run_terminal']:
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
