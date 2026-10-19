#!/usr/bin/env python3
"""Training-only top-two policy over sample-budget prefixes; host-side scoring."""
import argparse
import json
import os
from pathlib import Path


def evaluate(challenges, attempts, budgets):
    result = {}
    for k in budgets:
        outcomes = []
        for task, challenge in challenges.items():
            choices = [r for r in attempts if r['task_id'] == task and int(r['sample_index']) < k]
            def rank(row):
                v = row['normalized']['verification']
                pixels = v.get('train_pair_pixel_accuracy') or []
                return (bool(v.get('demo_exact')), sum(v.get('train_pair_exact') or []),
                        sum(pixels) / len(pixels) if pixels else 0,
                        bool(v.get('execution_ok')), -len(row['completion']), -int(row['sample_index']))
            ordered = sorted(choices, key=rank, reverse=True)
            selected, seen = [], set()
            for row in ordered:
                identity = row['normalized']['code_sha256']
                if identity in seen:
                    continue
                seen.add(identity)
                selected.append(row)
                if len(selected) == 2:
                    break
            count = len(challenge['test'])
            hits = sum(any(r['normalized']['verification']['test_query_exact'][i] for r in selected) for i in range(count))
            first_hits = sum(selected[0]['normalized']['verification']['test_query_exact']) if selected else 0
            outcomes.append({'top1_hits': first_hits, 'task_id': task, 'selected_samples': [r['sample_index'] for r in selected],
                             'training_verified': any(r['normalized']['verification'].get('demo_exact') for r in selected),
                             'top2_hits': hits, 'query_count': count})
        result[str(k)] = {'top1_hits': sum(r['top1_hits'] for r in outcomes), 'top2_hits': sum(r['top2_hits'] for r in outcomes),
                          'query_count': sum(r['query_count'] for r in outcomes),
                          'training_verified_tasks': sum(r['training_verified'] for r in outcomes), 'tasks': outcomes}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    args = p.parse_args()
    challenges = json.loads((args.root/'challenges.json').read_text())
    attempts_path = args.root / 'search/scored_attempts.jsonl'
    partial = not attempts_path.exists()
    if partial:
        attempts_path = args.root / 'search/scored_progress.jsonl'
    attempts = []
    for line in attempts_path.read_text().splitlines():
        try:
            attempts.append(json.loads(line))
        except json.JSONDecodeError:
            if not partial:
                raise
    plan = json.loads((args.root / 'search/generation_plan.json').read_text())
    maximum = int(plan['samples_per_task'])
    result = {'selection_policy': 'training fit, exact pair count, mean pixel accuracy, execution validity, shorter response, sample index; distinct code hashes',
              'retrospective_on_v2': 'multiseq4_' in args.root.name, 'budgets': evaluate(challenges, attempts, [k for k in [1,2,4,8,16] if k <= maximum])}
    summary_path = args.root / 'search/summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    result['status'] = 'partial_scoring' if partial else 'scoring_complete'
    result['scored_candidates'] = len(attempts)
    result['generation'] = summary.get('generation')
    result['charged_seconds'] = None
    if (args.root / 'CLEANUP_CONFIRMED_UNIX').exists():
        result['charged_seconds'] = float((args.root / 'CLEANUP_CONFIRMED_UNIX').read_text()) - float((args.root / 'STARTED_UNIX').read_text())
    release = args.root / 'GPU_RELEASE_CONFIRMED_UNIX'
    result['gpu_occupancy_seconds'] = float(release.read_text()) - float((args.root / 'STARTED_UNIX').read_text()) if release.exists() else None
    result['cpu_scoring_overlaps_successor'] = release.exists()
    final_budget = result['budgets'][str(maximum)]
    result['top1_hits'] = final_budget['top1_hits']
    result['top2_hits'] = final_budget['top2_hits']
    result['query_count'] = final_budget['query_count']
    result['top2_outputs_per_hour'] = final_budget['top2_hits'] * 3600 / result['charged_seconds'] if result['charged_seconds'] else None
    result['score_curve'] = []
    progress_path = args.root / 'search/scored_progress.jsonl'
    if progress_path.exists():
        accumulated = []
        start = float((args.root / 'STARTED_UNIX').read_text())
        for line in progress_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            accumulated.append(row)
            score = evaluate(challenges, accumulated, [maximum])[str(maximum)]
            result['score_curve'].append({
                'seconds': max(0, float(row['scored_unix']) - start),
                'top1_hits': score['top1_hits'], 'top2_hits': score['top2_hits'],
                'complete_tasks': sum(sum(r['task_id'] == task for r in accumulated) >= maximum for task in challenges),
                'scored_candidates': len(accumulated), 'query_count': score['query_count'],
            })
    result['curve_clock'] = 'host verifier result available; includes startup and sequential scoring overhead'
    temporary = args.root / f'SAMPLE_BUDGET_POLICY.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(result,indent=2)+'\n')
    temporary.replace(args.root / 'SAMPLE_BUDGET_POLICY.json')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='tasks'} for k,v in result['budgets'].items()},indent=2))
