#!/usr/bin/env python3
"""Host-only shape and cell diagnostics for completed paired TTT candidate files."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics


DEFAULT_ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-visible-ttt-paired3-20260913')
LABELS = Path('/home/jcole75/arc2026/data/arc-agi-1-5_solutions.json')
TASKS = ('task_93', 'task_72', 'task_14')
ARMS = ('baseline', 'ttt512')


def diagnose(root: Path, candidate_dir: Path) -> dict:
    plan_file = root / 'PLAN.json'
    plan = json.loads(plan_file.read_text())
    assert plan['task_ids'] == list(TASKS) and plan['arms'] == list(ARMS)
    labels = json.loads(LABELS.read_text())
    result = {
        'schema': 'diffusiongemma-visible-ttt-shape-diagnostic-v1',
        'run_id': plan['run_id'],
        'plan_sha256': hashlib.sha256(plan_file.read_bytes()).hexdigest(),
        'host_only_query_labels': True,
        'not_an_arc2_evaluation_score': True,
        'items': [],
    }
    for task_id in TASKS:
        target = labels[task_id][0]
        target_shape = [len(target), len(target[0])]
        target_cells = [cell for row in target for cell in row]
        background = Counter(target_cells).most_common(1)[0][0]
        foreground_cells = sum(cell != background for cell in target_cells)
        for arm in ARMS:
            file = candidate_dir / f'{task_id}-{arm}.jsonl'
            if not file.exists():
                continue
            raw = file.read_bytes()
            assert raw.endswith(b'\n')
            rows = [json.loads(line) for line in raw.splitlines()]
            assert len(rows) == 256
            assert all(row['task_id'] == task_id and row['arm'] == arm for row in rows)
            accuracies = []
            closest = None
            parsed = 0
            for row in rows:
                grid = row['prediction']
                if not isinstance(grid, list) or not grid:
                    continue
                parsed += 1
                if len(grid) != target_shape[0] or any(
                    not isinstance(candidate_row, list) or len(candidate_row) != target_shape[1]
                    for candidate_row in grid
                ):
                    continue
                correct = sum(
                    actual == expected
                    for actual_row, target_row in zip(grid, target)
                    for actual, expected in zip(actual_row, target_row)
                )
                foreground_correct = sum(
                    actual == expected and expected != background
                    for actual_row, target_row in zip(grid, target)
                    for actual, expected in zip(actual_row, target_row)
                )
                accuracies.append(correct / len(target_cells))
                if closest is None or (correct, foreground_correct) > closest:
                    closest = (correct, foreground_correct)
            result['items'].append({
                'task_id': task_id,
                'arm': arm,
                'candidate_sha256': hashlib.sha256(raw).hexdigest(),
                'samples': len(rows),
                'parsed': parsed,
                'target_shape': target_shape,
                'same_shape': len(accuracies),
                'best_same_shape_cell_accuracy': max(accuracies) if accuracies else None,
                'best_same_shape_foreground_recall': (
                    closest[1] / foreground_cells if closest and foreground_cells else None
                ),
                'target_foreground_cells': foreground_cells,
                'median_same_shape_cell_accuracy': statistics.median(accuracies) if accuracies else None,
                'exact_candidates': sum(accuracy == 1 for accuracy in accuracies),
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--candidate-dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    directory = args.candidate_dir or args.root / 'generation'
    payload = diagnose(args.root, directory)
    if args.output:
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(payload, indent=2) + '\n')
        temp.replace(args.output)
    else:
        print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
