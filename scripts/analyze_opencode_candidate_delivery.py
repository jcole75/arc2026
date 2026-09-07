#!/usr/bin/env python3
"""Offline frozen-dashboard selection gap; query labels never leave this scorer."""
import argparse
import hashlib
import json
from pathlib import Path

FIELDS = ('attempt_1', 'attempt_2', 'precommit_answer', 'code_final', 'code_before_reconcile')


def grid(value):
    return (isinstance(value, list) and 1 <= len(value) <= 30
            and all(isinstance(row, list) and 1 <= len(row) <= 30 for row in value)
            and len({len(row) for row in value}) == 1
            and all(type(c) is int and 0 <= c <= 9 for row in value for c in row))


def clean(task):
    audit = task.get('audit') or {}
    return (audit.get('protocol_clean_normalized', task.get('protocol_clean')) is True
            and not audit.get('solver_output_inspection_attempts')
            and not audit.get('genuine_successful_forbidden_execution'))


def analyze(payload, solutions):
    if payload.get('state', {}).get('active') is not False or payload.get('state', {}).get('final') is not True:
        raise ValueError('dashboard is not a terminal snapshot')
    tasks = payload['tasks']
    ids = [t['task_id'] for t in tasks]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('empty or duplicate task panel')
    totals = dict(delivered_points=0., oracle_points=0., strict_delivered_points=0.,
                  strict_oracle_points=0., delivered_query_hits=0, oracle_query_hits=0,
                  missing_second_slots=0, duplicate_second_slots=0, unclean_tasks=0)
    rows = []
    for task in tasks:
        tid = task['task_id']
        truth = solutions[tid]
        queries = {int(q['test_index']): q for q in task['queries']}
        if (len(queries) != len(task['queries']) or set(queries) != set(range(len(truth)))
                or int(task['test_count']) != len(truth)):
            raise ValueError('query manifest mismatch')
        delivered = oracle = missing = duplicate = 0
        for i, gold in enumerate(truth):
            q = queries[i]
            if not grid(gold) or q.get('gold') != gold:
                raise ValueError('dashboard gold differs from independent solutions')
            candidates = [q.get(f) for f in FIELDS if grid(q.get(f))]
            delivered += any(grid(q.get(f)) and q[f] == gold for f in FIELDS[:2])
            oracle += any(c == gold for c in candidates)
            missing += not grid(q.get('attempt_2'))
            duplicate += grid(q.get('attempt_2')) and q.get('attempt_2') == q.get('attempt_1')
        ok = clean(task)
        n = len(truth)
        totals['delivered_points'] += delivered / n
        totals['oracle_points'] += oracle / n
        totals['strict_delivered_points'] += delivered / n if ok else 0
        totals['strict_oracle_points'] += oracle / n if ok else 0
        totals['delivered_query_hits'] += delivered
        totals['oracle_query_hits'] += oracle
        totals['missing_second_slots'] += missing
        totals['duplicate_second_slots'] += duplicate
        totals['unclean_tasks'] += not ok
        rows.append(dict(task_id=tid, queries=n, delivered_hits=delivered,
                         frozen_pool_oracle_hits=oracle, protocol_clean=ok))
    totals['task_count'] = len(tasks)
    totals['query_count'] = sum(r['queries'] for r in rows)
    totals['selection_gap_points'] = totals['oracle_points'] - totals['delivered_points']
    totals['strict_selection_gap_points'] = totals['strict_oracle_points'] - totals['strict_delivered_points']
    totals['delivered_task_macro'] = totals['delivered_points'] / len(tasks)
    totals['oracle_task_macro'] = totals['oracle_points'] / len(tasks)
    wall = payload['state'].get('wall_seconds')
    return dict(summary=totals, tasks=rows, wall_seconds=wall,
                scope='Frozen saved precommit, pre-reconcile code, final code and delivered slots only; not every intermediate solver or cross-run union.',
                deadline=dict(status='not_identifiable_from_this_snapshot',
                              reason='Per-task durations are not global candidate publication timestamps. No cutoff curve is inferred from durations.',
                              final_snapshot_wall_seconds=wall))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dashboard', type=Path, action='append', required=True)
    parser.add_argument('--solutions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('refusing overwrite')
    paths = args.dashboard + [args.solutions]
    blobs = {str(p): p.read_bytes() for p in paths}
    solutions = json.loads(blobs[str(args.solutions)])
    results = {str(p): analyze(json.loads(blobs[str(p)]), solutions) for p in args.dashboard}
    for p in paths:
        if p.read_bytes() != blobs[str(p)]:
            raise ValueError('input changed while scoring')
    report = dict(schema='opencode-frozen-candidate-delivery-v1',
                  label_scope='offline diagnostic only; no labels or scored candidates admitted to generation/training',
                  source_sha256={p: hashlib.sha256(b).hexdigest() for p, b in blobs.items()},
                  results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({p: r['summary'] for p, r in results.items()}, indent=2))


if __name__ == '__main__':
    main()
