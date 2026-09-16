#!/usr/bin/env python3
"""Compare host-scored OpenCode checkpoint curves within one charged budget.

Checkpoint timestamps bound when a score was reached; they are not exact task
completion times. This script reads host score receipts, never query labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_curve(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'{path}: no checkpoints')
    first = rows[0]
    first_panel = {r['task_id']: r['query_count'] for r in first['task_rows']}
    if len(first_panel) != first['task_count'] or sum(first_panel.values()) != first['query_count']:
        raise ValueError(f'{path}: invalid task panel')
    previous_time = -1.0
    previous_hits = -1
    for row in rows:
        if (row['run_id'] != first['run_id'] or row['task_count'] != first['task_count']
                or row['query_count'] != first['query_count']):
            raise ValueError(f'{path}: run or panel changed within curve')
        panel = {r['task_id']: r['query_count'] for r in row['task_rows']}
        if panel != first_panel or len(row['task_rows']) != len(first_panel):
            raise ValueError(f'{path}: task panel changed within curve')
        t = row['elapsed_seconds_approx']
        hits = row['top2_hits']
        if not isinstance(t, (int, float)) or not isinstance(hits, int):
            raise ValueError(f'{path}: invalid checkpoint types')
        if not 0 <= t or t <= previous_time or not previous_hits <= hits <= first['query_count']:
            raise ValueError(f'{path}: nonmonotonic checkpoint')
        if row.get('labels_used_only_in_local_host_scorer') is not True:
            raise ValueError(f'{path}: not a host-only score receipt')
        previous_time, previous_hits = t, hits
    return rows


def score_interval(curve: list[dict], horizon: float) -> dict:
    """Bound the score at a horizon using adjacent observations."""
    before = [r for r in curve if r['elapsed_seconds_approx'] <= horizon]
    after = next((r for r in curve if r['elapsed_seconds_approx'] > horizon), None)
    lower = before[-1]['top2_hits'] if before else 0
    upper = after['top2_hits'] if after else None
    return {'horizon_seconds': horizon, 'observed_lower_hits': lower,
            'next_observed_upper_hits': upper,
            'last_checkpoint_seconds': before[-1]['elapsed_seconds_approx'] if before else None,
            'next_checkpoint_seconds': after['elapsed_seconds_approx'] if after else None}


def first_reached(curve: list[dict], hits: int) -> dict | None:
    for index, row in enumerate(curve):
        if row['top2_hits'] >= hits:
            prior = curve[index - 1] if index else None
            return {'hits': hits, 'after_seconds': prior['elapsed_seconds_approx'] if prior else 0,
                    'by_seconds': row['elapsed_seconds_approx']}
    return None


def summarize(curve: list[dict], budget: float, horizons: list[float]) -> dict:
    if budget <= 0 or any(not 0 <= t <= budget for t in horizons):
        raise ValueError('invalid charged budget or horizon')
    in_budget = [r for r in curve if r['elapsed_seconds_approx'] <= budget]
    return {
        'run_id': curve[0]['run_id'], 'task_count': curve[0]['task_count'],
        'query_count': curve[0]['query_count'], 'checkpoints': len(curve),
        'last_in_budget_checkpoint_seconds': in_budget[-1]['elapsed_seconds_approx'] if in_budget else None,
        'last_in_budget_observed_top2_hits': in_budget[-1]['top2_hits'] if in_budget else 0,
        'horizons': [score_interval(curve, t) for t in horizons],
        'first_reached_in_budget': [first_reached(in_budget, n) for n in range(
            1, max((r['top2_hits'] for r in in_budget), default=0) + 1)],
    }


def compare(left: list[dict], right: list[dict], budget: float, horizons: list[float]) -> dict:
    left_panel = {r['task_id']: r['query_count'] for r in left[0]['task_rows']}
    right_panel = {r['task_id']: r['query_count'] for r in right[0]['task_rows']}
    if left_panel != right_panel:
        raise ValueError('curves use different task panels')
    return {'schema': 'opencode-score-time-checkpoint-comparison-v1',
            'budget_seconds': budget, 'left': summarize(left, budget, horizons),
            'right': summarize(right, budget, horizons),
            'caveat': 'Between checkpoints, score is bounded but exact completion time is unknown. '
                      'These are host-only scores; this comparison does not control run-to-run stochasticity.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left_curve', type=Path)
    parser.add_argument('right_curve', type=Path)
    parser.add_argument('--budget-seconds', type=float, default=3600)
    parser.add_argument('--horizon-seconds', type=float, action='append')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    horizons = sorted(set(args.horizon_seconds or [900, 1800, 2700, args.budget_seconds]))
    result = compare(load_curve(args.left_curve), load_curve(args.right_curve),
                     args.budget_seconds, horizons)
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end='')


if __name__ == '__main__':
    main()
