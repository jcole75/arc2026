#!/usr/bin/env python3
"""Freeze label-free continuous-admission order controls for one ARC panel."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from scripts.opencode_early_snapshot_queue import sanitize_task


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(challenges: dict, features: dict, *, seed: int) -> dict:
    if features.get('schema') != 'arc-triage-visible-features-v1':
        raise ValueError('unsupported visible-feature receipt')
    if features.get('query_outputs_read') is not False or features.get('scores_read') is not False:
        raise ValueError('visible-feature receipt is not label-safe')
    task_features = features.get('task_features')
    if not isinstance(task_features, dict) or set(task_features) != set(challenges):
        raise ValueError('feature and challenge task identities differ')
    for task in challenges.values():
        sanitize_task(task)
    native = list(challenges)
    if any(type(task_features[task_id]['visible_cells']) is not int
           or task_features[task_id]['visible_cells'] <= 0 for task_id in native):
        raise ValueError('invalid visible-cell feature')
    random_order = native.copy()
    random.Random(seed).shuffle(random_order)
    index = {task_id: i for i, task_id in enumerate(native)}
    size_order = sorted(native, key=lambda task_id: (
        task_features[task_id]['visible_cells'], index[task_id],
    ))
    return {
        'schema': 'opencode-label-free-admission-orders-v1',
        'seed': seed, 'task_count': len(native),
        'query_count': sum(len(task['test']) for task in challenges.values()),
        'score_or_outcome_read': False, 'selector_fitted': False,
        'orders': {
            'challenge_order': native,
            'seeded_random': random_order,
            'visible_cells_ascending': size_order,
        },
        'visible_size_definition': 'sum of cells in all visible training inputs/outputs and test inputs',
        'note': 'A frozen order receipt, not a solve-rate result or an independent confirmation panel.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path('/media/jcole75/8T').resolve()):
        raise ValueError('order receipt must be stored on approved 8T volume')
    challenges = json.loads(args.challenges.read_text())
    features = json.loads(args.features.read_text())
    if sha(args.challenges) != features.get('challenge_sha256'):
        raise ValueError('challenge hash differs from feature source')
    result = build(challenges, features, seed=args.seed)
    result.update({
        'challenges_sha256': sha(args.challenges),
        'features_sha256': sha(args.features),
        'implementation_sha256': sha(Path(__file__)),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
