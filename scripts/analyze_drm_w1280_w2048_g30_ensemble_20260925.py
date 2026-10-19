#!/usr/bin/env python3
"""Freeze label-blind group-30 DRM ensemble rankings, then score on the host."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
OUT = RUNS / 'drm_w1280_w2048_g30_saved_ensemble_20260925'
W1280 = RUNS / 'drm_w1280_step1600k_proven_adamatan2_20260813/airv_ladder'
W2048 = RUNS / 'drm-holdout30-inventory-20260813/drm_w2048_step1800k_matched_w1280_112k_20260813/airv_ladder'
SOURCES = {
    'w1280_airv32': W1280 / 'airv32/step_3500/evaluators/ARC',
    'w1280_airv128': W1280 / 'airv128/step_3500/evaluators/ARC',
    'w2048_airv32': W2048 / 'airv32/step_3500/evaluators/ARC',
}
PAIRS = {
    'matched_airv32': ('w1280_airv32', 'w2048_airv32'),
    'best_saved_views': ('w1280_airv128', 'w2048_airv32'),
}
POOL_METHODS = ('raw_vote', 'equal_source_vote', 'equal_source_rrf60')


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def grid_hash(grid):
    # Same byte contract as dataset/build_arc_dataset.py, independent of numpy.
    return hashlib.sha256(bytes((len(grid), len(grid[0]))) + bytes(c for row in grid for c in row)).hexdigest()


def valid(grid):
    return (isinstance(grid, list) and 1 <= len(grid) <= 30
            and all(isinstance(row, list) and 1 <= len(row) <= 30 for row in grid)
            and len(set(map(len, grid))) == 1
            and all(type(c) is int and 0 <= c <= 9 for row in grid for c in row))


def key(task, index):
    return f'{task.split("::")[-1]}/{index}'


def main():
    started = time.monotonic()
    assert Path('/media/jcole75/8T').is_mount()
    OUT.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location('drm_ensemble_analysis', ROOT / 'drm/DenoisingRecursionModels/scripts/analyze_heterogeneous_arc_ensemble.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    source_objects = {}
    slots = {}
    grid_lookup = {}
    receipts = {}
    raw_diagnostics = {}
    source_rankings = {}
    invalid_attempts = {}
    for name, directory in SOURCES.items():
        diagnostics_path = directory / 'candidate_diagnostics.json'
        submission_path = directory / 'submission.json'
        diagnostics = read(diagnostics_path)
        raw_diagnostics[name] = diagnostics
        submission = {t.split('::')[-1]: v for t, v in read(submission_path).items()}
        slots[name] = {}
        invalid_attempts[name] = []
        for task, rows in submission.items():
            for i, row in enumerate(rows):
                q = key(task, i)
                values = []
                for attempt in ('attempt_1', 'attempt_2'):
                    grid = row[attempt]
                    if valid(grid):
                        h = grid_hash(grid)
                        grid_lookup.setdefault(q, {})[h] = grid
                        values.append(h)
                    else:
                        values.append(None)
                        invalid_attempts[name].append(f'{q}/{attempt}')
                slots[name][q] = values
        # Strict allowlist: labels and correct_rank never enter the ranker.
        queries = {}
        for query in diagnostics['queries']:
            assert query['task_group'] == 'arc2_holdout30'
            qkey = (query['task_name'], query['query_index'])
            candidates = [{field: row[field] for field in ('prediction_hash', 'vote_count', 'mean_score')}
                          for row in query['ranked_candidates']]
            queries[qkey] = {'task_name': qkey[0], 'query_index': qkey[1],
                            'candidate_count': query['candidate_count'], 'ranked_candidates': candidates}
        source_objects[name] = module.Source(name.split('_')[0], name, str(diagnostics_path), queries)
        source_rankings[name] = {key(*q): [r['prediction_hash'] for r in v['ranked_candidates']] for q, v in queries.items()}
        receipts[name] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (diagnostics_path, submission_path)}
    queries = set(slots['w2048_airv32'])
    assert len(queries) == 50 and all(set(v) == queries for v in slots.values())
    frozen = {}
    completeness = {}
    for pair, (small, large) in PAIRS.items():
        analysis = module.analyze([source_objects[small], source_objects[large]], pass_ks=(1, 2))
        completeness[pair] = analysis['pool_completeness']
        rankings = {method: {key(q['task_name'], q['query_index']): q['methods'][method]['top_hashes'][:2]
                            for q in analysis['queries']} for method in POOL_METHODS}
        for method in ('one_each', 'top2_rrf60'):
            rankings[method] = {}
            for q in sorted(queries):
                small_valid = list(dict.fromkeys(h for h in slots[small][q] if h))
                large_valid = list(dict.fromkeys(h for h in slots[large][q] if h))
                assert small_valid and large_valid
                if method == 'one_each':
                    # W2048 first; if top grids agree, use its next distinct grid.
                    order = [large_valid[0], small_valid[0]] + large_valid[1:] + small_valid[1:]
                    chosen = list(dict.fromkeys(order))[:2]
                else:
                    scores = {}
                    for source in (large_valid, small_valid):
                        for rank, h in enumerate(source, 1):
                            scores[h] = scores.get(h, 0.0) + 1 / (60 + rank)
                    chosen = sorted(scores, key=lambda h: (-scores[h],
                        large_valid.index(h) if h in large_valid else 999,
                        small_valid.index(h) if h in small_valid else 999, h))[:2]
                rankings[method][q] = chosen
        frozen[pair] = rankings
    # Persist ranking receipts before opening the real solutions.
    dump(OUT / 'protocol.json', {'sources': receipts, 'pairs': PAIRS, 'methods': list(POOL_METHODS) + ['one_each', 'top2_rrf60'],
        'label_policy': 'Correctness fields dropped by allowlist; rankings frozen before host solutions opened.',
        'two_attempts_per_query': True, 'no_gpu_run': True})
    dump(OUT / 'rankings.json', frozen)
    ranking_sha = hashlib.sha256((OUT / 'rankings.json').read_bytes()).hexdigest()
    materialized = {}
    for pair, methods in frozen.items():
        for method, rankings in methods.items():
            missing = [(q, h) for q, ranks in rankings.items() for h in ranks if h not in grid_lookup[q]]
            receipt = {'selected_grids_unavailable': len(missing)}
            if not missing:
                submission = {}
                for q in sorted(queries, key=lambda q: (q.split('/')[0], int(q.split('/')[1]))):
                    task, index = q.split('/')
                    rows = submission.setdefault(task, [])
                    assert len(rows) == int(index)
                    rows.append({'attempt_1': grid_lookup[q][rankings[q][0]],
                                 'attempt_2': grid_lookup[q][rankings[q][-1]]})
                destination = OUT / f'{pair}__{method}__submission.json'
                dump(destination, submission)
                receipt['submission_path'] = str(destination)
                receipt['submission_sha256'] = hashlib.sha256(destination.read_bytes()).hexdigest()
            materialized[pair, method] = receipt
    gold_path = ROOT / 'dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json'
    gold = read(gold_path)
    truth = {key(task, i): grid_hash(grid) for task, rows in gold.items() for i, grid in enumerate(rows)}
    assert set(truth) == queries and len(gold) == 30

    def score(rankings):
        hits1 = sorted(q for q in queries if rankings[q] and rankings[q][0] == truth[q])
        hits2 = sorted(q for q in queries if truth[q] in rankings[q][:2])
        return {'top1': len(hits1), 'top2': len(hits2), 'hits1': hits1, 'hits2': hits2}

    for name, diagnostics in raw_diagnostics.items():
        for query in diagnostics['queries']:
            q = key(query['task_name'], query['query_index'])
            for row in query['ranked_candidates']:
                assert row['is_correct'] == (row['prediction_hash'] == truth[q])
        assert score(source_rankings[name])['top2'] == score(slots[name])['top2']
    report = {'sources': {n: score(s) for n, s in slots.items()}, 'pairs': {},
              'invalid_source_attempts': invalid_attempts, 'rankings_sha256': ranking_sha,
              'solutions_sha256_host_only': hashlib.sha256(gold_path.read_bytes()).hexdigest(),
              'pool_completeness': completeness}
    for pair, methods in frozen.items():
        small, large = PAIRS[pair]
        both = set(report['sources'][small]['hits2']) & set(report['sources'][large]['hits2'])
        union = set(report['sources'][small]['hits2']) | set(report['sources'][large]['hits2'])
        pair_report = {'oracle_top2_union': sorted(union), 'top2_overlap': sorted(both), 'methods': {}}
        for method, rankings in methods.items():
            values = score(rankings)
            values['gains_over_w2048'] = sorted(set(values['hits2']) - set(report['sources'][large]['hits2']))
            values['losses_vs_w2048'] = sorted(set(report['sources'][large]['hits2']) - set(values['hits2']))
            values.update(materialized[pair, method])
            if 'submission_path' in values:
                submission = read(Path(values['submission_path']))
                # Grid equality check independent of hash-based scoring.
                assert sum(any(row[a] == expected for a in ('attempt_1', 'attempt_2'))
                           for task, truths in gold.items() for row, expected in zip(submission[task], truths)) == values['top2']
            pair_report['methods'][method] = values
        report['pairs'][pair] = pair_report
    assert ranking_sha == hashlib.sha256((OUT / 'rankings.json').read_bytes()).hexdigest()
    report['cpu_analysis_seconds'] = time.monotonic() - started
    dump(OUT / 'report.json', report)
    print(json.dumps({'sources': {k: {m: v[m] for m in ('top1','top2')} for k,v in report['sources'].items()},
        'pairs': {k: {'oracle_top2_union': len(v['oracle_top2_union']), 'top2_overlap': len(v['top2_overlap']),
                     'methods': {m: {n:r[n] for n in ('top1','top2','selected_grids_unavailable','gains_over_w2048','losses_vs_w2048')} for m,r in v['methods'].items()}}
                  for k,v in report['pairs'].items()}}, indent=2))


if __name__ == '__main__':
    main()
