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
from src.modules.qwen38_light_ttt_airv import inverse_grid


def key(grid):
    return tuple(map(tuple, grid)) if grid else None


def score_arm(arm, targets):
    rows = arm['records']
    queries = []
    for i, target in enumerate(targets):
        candidates = [inverse_grid(row['prediction'], row['view'])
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
    if set(result['arms'])!={'base_airv4','ttt4_airv4'}:
        raise ValueError('Expected exactly base and four-update arms')
    if [r['step'] for r in result['training']]!=[1,2,3,4]:
        raise ValueError('Expected exactly four completed updates')
    protocol=json.loads((directory/'protocol.json').read_text())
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
    report = {'status':'complete', 'scope':'one-public-training-task-systems-smoke',
              'run_sha256':sha256(args.run), 'solutions_sha256':sha256(args.solutions),
              'task_id':result['task_id'],
              'arms':{name:score_arm(arm, targets) for name, arm in result['arms'].items()},
              'training':result['training'], 'peak_memory_gib':result['peak_memory_gib']}
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
