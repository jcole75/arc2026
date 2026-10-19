#!/usr/bin/env python3
"""Host-side policy accounting; picks candidates using training receipts only."""
import argparse
import json
from pathlib import Path


def rows(path):
    result = []
    if path.exists():
        for line in path.read_text().splitlines(keepends=True):
            if path.name == 'scored_progress.jsonl' and not line.endswith('\n'):
                continue
            if line.strip():
                result.append(json.loads(line))
    return result


def analyze(root):
    challenges = json.loads((root / 'challenges.json').read_text())
    selection = json.loads((root / 'selection.json').read_text())
    search = {(r['task_id'], r['sample_index']): r['normalized']['verification'] for r in rows(root / 'search/scored_attempts.jsonl')}
    repair_path = root / 'reasoning_repair/scored_attempts.jsonl'
    if not repair_path.exists():
        repair_path = root / 'reasoning_repair/scored_progress.jsonl'
    repaired = {r['task_id']: r['normalized']['verification'] for r in rows(repair_path)}
    details = []
    for row in selection['selections']:
        task = row['task_id']
        chosen = row.get('selected')
        base = search.get((task, chosen['sample_index'])) if chosen else None
        repair = repaired.get(task)
        # Frozen policy: keep training-perfect base; otherwise repair first, base second.
        candidates = ([base, repair] if base and base.get('demo_exact') else [repair, base])
        candidates = [c for c in candidates if c is not None][:2]
        count = len(challenges[task]['test'])
        first = list(candidates[0]['test_query_exact']) if candidates else [False] * count
        top2 = [any(c['test_query_exact'][i] for c in candidates) for i in range(count)]
        details.append({'task_id': task, 'outputs': count, 'top1_hits': sum(first), 'top2_hits': sum(top2),
                        'training_verified': any(c.get('demo_exact') for c in candidates),
                        'base_sample': chosen['sample_index'] if chosen else None,
                        'repair_available': repair is not None})
    complete = (root / 'COMPLETE').exists()
    elapsed = None
    cleanup_path = root / 'CLEANUP_CONFIRMED_UNIX'
    if not cleanup_path.exists() and ('contract' in root.name or 'public_dev15' in root.name):
        cleanup_path = root / 'FINISHED_UNIX'
    if complete and cleanup_path.exists():
        elapsed = float(cleanup_path.read_text()) - float((root / 'STARTED_UNIX').read_text())
    tokens = 0
    for folder in ['search', 'reasoning_repair']:
        summary_path = root / folder / 'summary.json'
        if summary_path.exists():
            tokens += int(json.loads(summary_path.read_text()).get('generation', {}).get('completion_tokens') or 0)
        elif folder == 'reasoning_repair':
            tokens += sum(int((r.get('usage') or {}).get('completion_tokens') or 0) for r in rows(root / folder / 'generation_attempts.jsonl'))
    hits = sum(d['top2_hits'] for d in details)
    return {'status': 'complete' if complete else 'provisional_repair_pending',
            'policy': 'training-perfect base first, otherwise repair first; selected base as second answer; no query-based candidate choice',
            'task_count': len(challenges), 'query_count': sum(len(c['test']) for c in challenges.values()),
            'top1_hits': sum(d['top1_hits'] for d in details), 'top2_hits': hits,
            'charged_seconds': elapsed, 'top2_outputs_per_hour': hits * 3600 / elapsed if elapsed else None,
            'completion_tokens': tokens, 'tasks': details,
            'limitations': ['Public-evaluation development panel; not untouched confirmation.' if 'public_dev15' in root.name else 'Mixed development panel, not public-eval evidence.', 'Selection used D4 tie-breaks; v1 alone skipped one invalid-output candidate due to diagnostic normalization.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = analyze(args.root)
    (args.root / 'POLICY_RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'tasks'}, indent=2))
