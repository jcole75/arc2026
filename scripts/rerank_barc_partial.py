#!/usr/bin/env python3
"""Rank retained BARC programs by training verification; score in a separate invocation."""
import argparse
import collections
import concurrent.futures
import json
from pathlib import Path
import time

import eval_barc_arc15_hard10 as barc


# Reuse the same isolated executor, numerical packages, and per-program limits.
WORKER = barc.WORKER.split('try:\n    matches =')[0] + r'''
checks = []
for pair in payload['train']:
    try:
        output = run(pair['input'])
        expected = np.asarray(pair['output'])
        actual = np.asarray(output)
        shape = actual.shape == expected.shape
        checks.append({'exact': output == pair['output'], 'shape': shape,
                       'cell_accuracy': float(np.mean(actual == expected)) if shape else 0.0,
                       'valid': True})
    except Exception as e:
        checks.append({'exact': False, 'shape': False, 'cell_accuracy': 0.0,
                       'valid': False, 'error': type(e).__name__ + ': ' + str(e)[:300]})
try:
    prediction = run(payload['test_input'])
    test_error = None
except Exception as e:
    prediction = None
    test_error = type(e).__name__ + ': ' + str(e)[:300]
print(json.dumps({'train_pass': all(c['exact'] for c in checks), 'checks': checks,
                  'prediction': prediction, 'test_error': test_error}))
'''


def rank_key(result):
    checks = result.get('checks', [])
    return (sum(c['exact'] for c in checks), sum(c['shape'] for c in checks),
            sum(c['cell_accuracy'] for c in checks))


def select(results):
    groups = collections.defaultdict(list)
    for i, result in enumerate(results):
        if result.get('prediction') is None or not any(c['valid'] for c in result.get('checks', [])):
            continue
        groups[json.dumps(result['prediction'])].append((rank_key(result), i))
    ranked = []
    for grid, members in groups.items():
        best = max(rank for rank, _ in members)
        best_indices = [i for rank, i in members if rank == best]
        ranked.append({'grid': json.loads(grid), 'training_rank': list(best),
                       'votes_at_best_rank': len(best_indices), 'candidate_indices': best_indices,
                       'first_index': min(best_indices)})
    ranked.sort(key=lambda g: (tuple(g['training_rank']), g['votes_at_best_rank'], -g['first_index']), reverse=True)
    return ranked[:2]


def rank(args):
    assert (args.run_root / 'generation_complete.json').exists()
    protocol = {
        'source_run': str(args.run_root), 'source_protocol_sha256': barc.digest(args.run_root / 'protocol.json'),
        'ranking': ['exact_training_pair_count', 'matching_training_shape_count',
                    'sum_of_per_pair_cell_accuracy_with_wrong_shapes_scoring_zero',
                    'votes_for_same_prediction_among_programs_at_the_same_best_training_rank',
                    'earliest_sample_index'],
        'selection': 'Top two distinct test predictions, at least one valid training execution and valid test output required',
        'generation': 'No new samples, no code repair; reuse all 64 saved samples per task',
        'test_labels': 'Not opened during ranking; separate score invocation',
        'script_sha256': barc.digest(__file__),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'protocol.json').exists():
        assert json.loads((args.output / 'protocol.json').read_text()) == protocol
    barc.save(args.output / 'protocol.json', protocol)
    data = json.loads(barc.CHALLENGES.read_text())
    assert barc.digest(barc.CHALLENGES) == json.loads((args.run_root / 'protocol.json').read_text())['challenge_sha256']
    barc.WORKER = WORKER
    for tid in barc.TASKS:
        for qi in range(len(data[tid]['test'])):
            target = args.output / f'{tid}_{qi}.json'
            if target.exists():
                continue
            start = time.time()
            original = json.loads((args.run_root / f'{tid}_{qi}.json').read_text())
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda s: barc.execute(s['code'], data[tid], qi, args.output), original['samples']))
            chosen = select(results)
            barc.save(target, {'task_id': tid, 'test_index': qi, 'executions': results,
                              'top2': chosen, 'seconds': time.time() - start})
            print('RANKED', tid, 'top ranks', [g['training_rank'] for g in chosen], flush=True)
    barc.save(args.output / 'ranking_complete.json', {'finished_at': time.time()})


def score(args):
    assert (args.output / 'ranking_complete.json').exists()
    gold = json.loads(barc.SOLUTIONS.read_text())
    records = []
    for tid in barc.TASKS:
        queries = []
        for qi, answer in enumerate(gold[tid]):
            r = json.loads((args.output / f'{tid}_{qi}.json').read_text())
            grids = [g['grid'] for g in r['top2']]
            queries.append({'test_index': qi, 'top1': bool(grids and grids[0] == answer),
                            'top2': answer in grids, 'selected_training_ranks': [g['training_rank'] for g in r['top2']]})
        records.append({'task_id': tid, 'queries': queries, 'top1': all(q['top1'] for q in queries),
                        'top2': all(q['top2'] for q in queries)})
    result = {'tasks': len(records), 'tasks_top1': sum(r['top1'] for r in records),
              'tasks_top2': sum(r['top2'] for r in records), 'records': records,
              'solutions_sha256': barc.digest(barc.SOLUTIONS)}
    barc.save(args.output / 'score.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['rank', 'score'])
    parser.add_argument('--run-root', type=Path, default=barc.RUN)
    parser.add_argument('--output', type=Path, default=barc.RUN / 'partial_verification')
    args = parser.parse_args()
    (rank if args.mode == 'rank' else score)(args)
