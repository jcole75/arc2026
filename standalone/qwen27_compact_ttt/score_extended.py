#!/usr/bin/env python3
"""Score a TERMINAL compact Qwen smoke in a separate, CPU-only process."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from standalone.qwen27_compact_ttt.protocol import atomic_json, sha256
from standalone.qwen27_compact_ttt.extended_protocol import canonical_prediction


def key(grid):
    return tuple(map(tuple, grid)) if grid else None


def score_arm(arm, targets):
    rows = arm['records']
    queries = []
    for i, target in enumerate(targets):
        candidates = [canonical_prediction(row['prediction'], row['geometry'], row['color_map'])
                      for row in rows if row['test_index'] == i]
        valid = [g for g in candidates if g is not None]
        counts = Counter(key(g) for g in valid)
        # Counter preserves declared view order when vote counts tie.
        ranked = counts.most_common()
        best = ranked[0][0] if ranked else None
        expected = key(target)
        hits = int(best == expected)
        same_shape = best is not None and len(best) == len(target) and len(best[0]) == len(target[0])
        correct_pixels = (sum(a == b for r, s in zip(best, target) for a, b in zip(r, s))
                          if same_shape else 0)
        queries.append({'test_index': i, 'top1_exact': bool(hits),
                        'top2_exact': any(g == expected for g, _ in ranked[:2]),
                        'any_view_exact': any(key(g) == expected for g in valid),
                        'parsed_views':len(valid), 'top1_votes':ranked[0][1] if ranked else 0,
                        'correct_pixels':correct_pixels, 'target_pixels':sum(map(len,target)),
                        'same_shape':same_shape})
    return {'queries':queries, 'top1_query_hits':sum(q['top1_exact'] for q in queries),
            'top2_query_hits':sum(q['top2_exact'] for q in queries),
            'any_view_query_hits':sum(q['any_view_exact'] for q in queries),
            'parsed_views':sum(q['parsed_views'] for q in queries),
            'expected_views':len(rows), 'pixel_accuracy':sum(q['correct_pixels'] for q in queries)/sum(q['target_pixels'] for q in queries),
            'inference_seconds':arm['seconds'], 'completion_tokens':sum(r['completion_tokens'] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--solutions', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = json.loads(args.run.read_text())
    if result['status'] != 'complete':
        raise ValueError('Refuse to score a nonterminal generator')
    if result['query_labels_visible'] is not False:
        raise ValueError('Missing label-safe receipt')
    directory=args.run.parent
    if (directory/'COMPLETE').read_text().strip()!=sha256(args.run):
        raise ValueError('Completion digest mismatch')
    if set(result['arms'])!={'pretrained500_airv32','pretrained500_ttt128_airv32'}:
        raise ValueError('Expected exactly pretrained and TTT arms')
    if [r['step'] for r in result['training']]!=list(range(1,629)):
        raise ValueError('Expected exactly 628 completed updates')
    protocol=json.loads((directory/'protocol.json').read_text())
    if protocol['schema'] != 'qwen27-compact-pt500-ttt128-airv32-v1':
        raise ValueError('Wrong experiment schema')
    if sha256(directory/'encoded_rows.json') != protocol['encoded_rows_sha256']:
        raise ValueError('Encoded rows changed')
    if sha256(directory/'challenges.json') != protocol['challenge_sha256']:
        raise ValueError('Challenge changed')
    rows=json.loads((directory/'encoded_rows.json').read_text())['training']
    if len(rows)!=628 or len(protocol['views'])!=32:
        raise ValueError('Wrong frozen budgets')
    for index,(row,receipt) in enumerate(zip(rows,result['training'])):
        phase='pretraining' if index<500 else 'ttt'
        if row['phase']!=phase or receipt['phase']!=phase or row['task_id']!=receipt['task_id']:
            raise ValueError('Training schedule mismatch')
        if (row['task_id']==result['task_id']) != (phase=='ttt'):
            raise ValueError('Pretraining and TTT task overlap')
    for name,digest in result['pretrained_adapter_files'].items():
        if sha256(directory/'pretrained_adapter'/name)!=digest:
            raise ValueError('Pretrained checkpoint hash mismatch')
    if sha256(directory/'final_optimizer.pt')!=result['final_optimizer_sha256']:
        raise ValueError('Final optimizer hash mismatch')
    challenges=json.loads((directory/'challenges.json').read_text())
    expected={(i,v) for i in range(len(challenges[result['task_id']]['test'])) for v in protocol['views']}
    for arm in result['arms'].values():
        actual=[(r['test_index'],r['view']) for r in arm['records']]
        if len(actual)!=len(expected) or set(actual)!=expected:
            raise ValueError('Incomplete or duplicate AIRV views')
    for name,digest in protocol['source_hashes'].items():
        if sha256(directory/'source'/name)!=digest:
            raise ValueError('Archived source hash mismatch')
    for name,digest in result['adapter_files'].items():
        if sha256(directory/'adapter'/name)!=digest:
            raise ValueError('Adapter hash mismatch')
    targets = json.loads(args.solutions.read_text())[result['task_id']]
    report = {'status':'complete', 'scope':'one-public-training-task-500pretrain-128ttt-32airv',
              'run_sha256':sha256(args.run), 'solutions_sha256':sha256(args.solutions),
              'task_id':result['task_id'],
              'arms':{name:score_arm(arm, targets) for name, arm in result['arms'].items()},
              'training':result['training'], 'peak_memory_gib':result['peak_memory_gib']}
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
