#!/usr/bin/env python3
"""Audit code-SFT visible pairs against holdout30 under D4 and color renaming.

This compares only visible training examples; no hidden query output is read.
It is a content-level exposure screen, not proof against semantic paraphrases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

try:
    from scripts.diffusiongemma_arc_aug64 import GEOMETRIES, geometry_grid
except ModuleNotFoundError:  # Direct `python scripts/...` execution.
    from diffusiongemma_arc_aug64 import GEOMETRIES, geometry_grid


ROOT = Path(__file__).resolve().parents[1]
PAIR = re.compile(r'(?m)^Input:\n((?:[a-j]+\n)+)\nOutput:\n((?:[a-j]+\n)+)')
GRID_BLOCK = re.compile(r'(?m)((?:^[a-j]{1,256}\n)+)')


def decode(rows: str) -> list[list[int]]:
    grid = [[ord(char) - 97 for char in line] for line in rows.splitlines()]
    if not grid or not 1 <= len(grid) <= 256 or not 1 <= len(grid[0]) <= 256:
        raise ValueError('invalid board dimensions')
    if any(len(row) != len(grid[0]) for row in grid):
        raise ValueError('ragged board')
    return grid


def parse_visible_pairs(prompt: str) -> tuple[list[tuple[list[list[int]], list[list[int]]]], int]:
    pairs = []
    rejected = 0
    for source, target in PAIR.findall(prompt):
        try:
            pairs.append((decode(source), decode(target)))
        except ValueError:
            rejected += 1
    return pairs, rejected


def shape(grid):
    return len(grid), len(grid[0])


def pair_signature(source, target):
    """A pair invariant to a common D4 transform and injective color rename."""
    options = []
    for geometry in GEOMETRIES:
        a, b = geometry_grid(source, geometry), geometry_grid(target, geometry)
        colors = {}
        sequence = []
        for grid in (a, b):
            for row in grid:
                for color in row:
                    if color not in colors:
                        colors[color] = len(colors)
                    sequence.append(colors[color])
        options.append((shape(a), shape(b), tuple(sequence)))
    return min(options)


def grid_signature(grid):
    options = []
    for geometry in GEOMETRIES:
        board = geometry_grid(grid, geometry)
        colors = {}
        sequence = []
        for row in board:
            for color in row:
                if color not in colors:
                    colors[color] = len(colors)
                sequence.append(colors[color])
        options.append((shape(board), tuple(sequence)))
    return min(options)


def parse_grid_blocks(prompt: str):
    boards = []
    for match in GRID_BLOCK.findall(prompt):
        try:
            boards.append(decode(match))
        except ValueError:
            pass
    return boards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    holdout_ids = json.loads((ROOT / 'data/arc2_holdout30_task_ids.json').read_text())['task_ids']
    challenges = json.loads((ROOT / 'data/arc-agi-2_evaluation_challenges.json').read_text())
    assert len(holdout_ids) == 30
    holdout_pairs = {
        task_id: {pair_signature(pair['input'], pair['output']) for pair in challenges[task_id]['train']}
        for task_id in holdout_ids
    }
    holdout_grids = {
        task_id: {grid_signature(grid)
                  for pair in challenges[task_id]['train']
                  for grid in (pair['input'], pair['output'])}
        for task_id in holdout_ids
    }
    flagged = []
    grid_flagged = []
    parsed_counts = []
    grid_counts = []
    no_grid_block_source_uuids = []
    rejected_pairs = 0
    rows = 0
    for line in args.corpus.open():
        row = json.loads(line)
        rows += 1
        pairs, rejected = parse_visible_pairs(row['messages'][0]['content'])
        rejected_pairs += rejected
        parsed_counts.append(len(pairs))
        signatures = {pair_signature(source, target) for source, target in pairs}
        grids = parse_grid_blocks(row['messages'][0]['content'])
        grid_counts.append(len(grids))
        if not grids:
            no_grid_block_source_uuids.append(row['source_uuid'])
        grid_signatures = {grid_signature(grid) for grid in grids}
        for task_id, reference in holdout_pairs.items():
            matches = len(signatures & reference)
            if matches:
                flagged.append({'source_uuid': row['source_uuid'],
                                'holdout_task_id': task_id,
                                'matching_pair_signatures': matches})
            grid_matches = len(grid_signatures & holdout_grids[task_id])
            if grid_matches:
                grid_flagged.append({'source_uuid': row['source_uuid'],
                                     'holdout_task_id': task_id,
                                     'matching_grid_signatures': grid_matches})
    receipt = {
        'schema': 'diffusiongemma-code-sft-holdout30-d4-palette-content-audit-v4',
        'corpus_sha256': hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        'code_rows': rows, 'holdout_tasks': len(holdout_ids),
        'rows_with_no_parsed_visible_pairs': sum(count == 0 for count in parsed_counts),
        'rows_with_no_parsed_grid_blocks': sum(count == 0 for count in grid_counts),
        'no_grid_block_source_uuids': no_grid_block_source_uuids,
        'pairs_rejected_for_invalid_dimensions': rejected_pairs,
        'parsed_visible_pair_min': min(parsed_counts),
        'parsed_visible_pair_max': max(parsed_counts),
        'single_pair_matches': sum(item['matching_pair_signatures'] == 1 for item in flagged),
        'multiple_pair_matches': sum(item['matching_pair_signatures'] >= 2 for item in flagged),
        'single_grid_matches': sum(item['matching_grid_signatures'] == 1 for item in grid_flagged),
        'multiple_grid_matches': sum(item['matching_grid_signatures'] >= 2 for item in grid_flagged),
        'flagged': flagged,
        'grid_flagged': grid_flagged,
        'limit': 'D4 and color-renaming content signatures; other augmentations and semantic paraphrases remain possible. A single grid match is weak evidence.',
        'query_answers_read': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in (
        'code_rows', 'rows_with_no_parsed_visible_pairs',
        'single_pair_matches', 'multiple_pair_matches',
        'rows_with_no_parsed_grid_blocks', 'single_grid_matches',
        'multiple_grid_matches')}))


if __name__ == '__main__':
    main()
