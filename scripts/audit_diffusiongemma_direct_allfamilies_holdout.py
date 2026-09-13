#!/usr/bin/env python3
"""Audit selected direct-grid SFT rows against fixed ARC-2 holdout30 grids."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digits(grid):
    return '\n'.join(''.join(str(cell) for cell in row) for row in grid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', required=True, type=Path)
    args = parser.parse_args()
    holdout = json.loads((ROOT / 'data/arc2_holdout30_task_ids.json').read_text())['task_ids']
    challenges = json.loads((ROOT / 'data/arc-agi-2_evaluation_challenges.json').read_text())
    signatures = {
        task_id: {
            digits(board) for pair in challenges[task_id]['train']
            for board in (pair['input'], pair['output'])
            if len(board) * len(board[0]) >= 9
        }
        for task_id in holdout
    }
    rows = [json.loads(line) for line in args.corpus.read_text().splitlines() if line]
    flagged = []
    for row in rows:
        assert row['source_id'] not in holdout
        texts = {str(msg['content']).strip() for msg in row['messages']}
        for task_id, target in signatures.items():
            matches = target & texts
            if len(matches) >= 2:
                flagged.append({'source_id': row['source_id'],
                                'puzzle_name': row['puzzle_name'],
                                'holdout_task_id': task_id,
                                'matched_train_grids': len(matches)})
    receipt = {
        'schema': 'diffusiongemma-direct-allfamilies-holdout-audit-v1',
        'corpus_sha256': hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        'selected_rows': len(rows), 'unique_source_ids': len({r['source_id'] for r in rows}),
        'holdout_ids': len(holdout), 'source_id_matches': 0,
        'rows_matching_two_exact_visible_grids': len(flagged),
        'flagged': flagged,
        'limit': 'Exact grid strings only; transformed or semantically equivalent tasks are not ruled out.',
    }
    out = args.corpus.with_suffix('.holdout_audit.json')
    out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in (
        'selected_rows', 'unique_source_ids', 'holdout_ids',
        'source_id_matches', 'rows_matching_two_exact_visible_grids')}))


if __name__ == '__main__':
    main()
