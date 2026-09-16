#!/usr/bin/env python3
"""Compare two host-scored ARC runs on the same frozen panel.

This reads local scorer checkpoints only. It never reads query labels, and it
reports censored/missing task rows rather than treating them as failed solves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    rows = {r['task_id']: r for r in data['task_rows']}
    if len(rows) != data['task_count']:
        raise ValueError(f'{path}: task-row count mismatch')
    if sum(r['query_count'] for r in rows.values()) != data['query_count']:
        raise ValueError(f'{path}: query-row count mismatch')
    if sum((r.get('top2_hits') or 0) for r in rows.values()) != data['top2_hits']:
        raise ValueError(f'{path}: top-2 hit mismatch')
    return data


def compare(left: dict, right: dict, *, seed: int = 20260914, draws: int = 10000) -> dict:
    a = {r['task_id']: r for r in left['task_rows']}
    b = {r['task_id']: r for r in right['task_rows']}
    if a.keys() != b.keys() or left['query_count'] != right['query_count']:
        raise ValueError('runs do not share the same task IDs and query count')
    for task_id in a:
        if a[task_id]['query_count'] != b[task_id]['query_count']:
            raise ValueError(f'query count differs for {task_id}')
    ids = sorted(a)
    delta = [int(b[t].get('top2_hits') or 0) - int(a[t].get('top2_hits') or 0) for t in ids]
    left_task_points = sum((a[t].get('top2_hits') or 0) / a[t]['query_count'] for t in ids)
    right_task_points = sum((b[t].get('top2_hits') or 0) / b[t]['query_count'] for t in ids)
    rng = random.Random(seed)
    samples = sorted(sum(delta[rng.randrange(len(delta))] for _ in ids) for _ in range(draws))
    return {
        'schema': 'opencode-paired-host-score.v1',
        'left_run_id': left['run_id'], 'right_run_id': right['run_id'],
        'task_count': len(ids), 'query_count': left['query_count'],
        'left_top1_hits': left['top1_hits'], 'right_top1_hits': right['top1_hits'],
        'left_top2_hits': left['top2_hits'], 'right_top2_hits': right['top2_hits'],
        'left_top2_task_points': left_task_points,
        'right_top2_task_points': right_task_points,
        'left_complete_tasks': left['complete_tasks'], 'right_complete_tasks': right['complete_tasks'],
        'top2_hit_delta_right_minus_left': sum(delta),
        'right_wins': [t for t, d in zip(ids, delta) if d > 0],
        'left_wins': [t for t, d in zip(ids, delta) if d < 0],
        'nonzero_task_deltas': {t: d for t, d in zip(ids, delta) if d},
        'complete_in_both': sum(bool(a[t]['complete']) and bool(b[t]['complete']) for t in ids),
        'complete_only_left': sum(bool(a[t]['complete']) and not bool(b[t]['complete']) for t in ids),
        'complete_only_right': sum(not bool(a[t]['complete']) and bool(b[t]['complete']) for t in ids),
        'cluster_bootstrap': {
            'unit': 'task', 'draws': draws, 'seed': seed,
            'p025_delta_hits': samples[int(0.025 * draws)],
            'p975_delta_hits': samples[min(draws - 1, int(0.975 * draws))],
            'caveat': 'Within-panel task uncertainty only; one inference seed cannot measure run-to-run stochasticity.',
        },
        'caveat': 'Uncompleted rows contribute zero to official panel score but their solvability is unknown. Compare run terminal status and startup-inclusive score curves separately.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = compare(load(args.left), load(args.right))
    encoded = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end='')


if __name__ == '__main__':
    main()
