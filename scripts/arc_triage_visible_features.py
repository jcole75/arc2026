"""Cheap, label-safe task features for a shadow screening comparison.

These features do not rank tasks or fit a router. Query outputs are rejected.
Training outputs are visible demonstrations and may inform structural features.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

try:
    from scripts.opencode_early_snapshot_queue import sanitize_task
except ModuleNotFoundError:
    from opencode_early_snapshot_queue import sanitize_task


def grid_features(grid):
    if (not isinstance(grid, list) or not grid or not isinstance(grid[0], list)
            or not grid[0] or any(not isinstance(row, list) or len(row) != len(grid[0]) for row in grid)):
        raise ValueError('grid must be nonempty and rectangular')
    values = [v for row in grid for v in row]
    if any(type(v) is not int or not 0 <= v <= 9 for v in values):
        raise ValueError('grid colors must be integers from 0 to 9')
    counts = Counter(values)
    cells = len(values)
    return {
        'height': len(grid), 'width': len(grid[0]), 'cells': cells,
        'palette_size': len(counts),
        'modal_color_fraction': max(counts.values()) / cells,
        'color_entropy_bits': -sum((n / cells) * math.log2(n / cells) for n in counts.values()),
    }


def visible_features(task):
    sanitize_task(task)
    train = task['train']
    if not train:
        raise ValueError('training demonstrations are required')
    grids = [p[k] for p in train for k in ('input', 'output')]
    grids.extend(p['input'] for p in task['test'])
    stats = [grid_features(g) for g in grids]
    same_shape = []
    ratios = []
    for pair in train:
        src, dst = pair['input'], pair['output']
        ratios.append((len(dst) * len(dst[0])) / (len(src) * len(src[0])))
        if len(src) == len(dst) and len(src[0]) == len(dst[0]):
            changed = sum(a != b for ra, rb in zip(src, dst) for a, b in zip(ra, rb))
            same_shape.append(changed / (len(src) * len(src[0])))
    result = {
        'training_pair_count': len(train), 'query_count': len(task['test']),
        'visible_cells': sum(s['cells'] for s in stats),
        'max_grid_cells': max(s['cells'] for s in stats),
        'mean_palette_size': sum(s['palette_size'] for s in stats) / len(stats),
        'mean_color_entropy_bits': sum(s['color_entropy_bits'] for s in stats) / len(stats),
        'mean_modal_color_fraction': sum(s['modal_color_fraction'] for s in stats) / len(stats),
        'training_shape_change_fraction': 1 - len(same_shape) / len(train),
        'mean_training_output_input_area_ratio': sum(ratios) / len(ratios),
        'mean_changed_cell_fraction_same_shape': sum(same_shape) / len(same_shape) if same_shape else None,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--challenge-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.challenges.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.challenge_sha256:
        raise ValueError('challenge hash mismatch')
    if not args.output.resolve().is_relative_to(Path('/media/jcole75/8T').resolve()):
        raise ValueError('feature artifacts must be stored on approved 8T volume')
    tasks = json.loads(raw)
    payload = {
        'schema': 'arc-triage-visible-features-v1',
        'challenge_sha256': args.challenge_sha256,
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_outputs_read': False, 'scores_read': False, 'routing_performed': False,
        'task_features': {task_id: visible_features(task) for task_id, task in tasks.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
