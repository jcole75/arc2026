#!/usr/bin/env python3
"""Check exact holdout30 grid overlap in selected NVIDIA code SFT prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path('/home/jcole75/arc2026')
DEFAULT_CORPUS = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-pilot-20260912/train.jsonl')
IDS = ROOT / 'data/arc2_holdout30_task_ids.json'
CHALLENGES = ROOT / 'data/arc-agi-2_evaluation_challenges.json'


def signature(grid: list[list[int]]) -> str:
    return '\n'.join(''.join('abcdefghij'[cell] for cell in row) for row in grid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', type=Path, default=DEFAULT_CORPUS)
    args = parser.parse_args()
    corpus = args.corpus
    holdout = json.loads(IDS.read_text())['task_ids']
    challenges = json.loads(CHALLENGES.read_text())
    assert len(holdout) == 30
    signatures = {
        task_id: [signature(board)
                  for pair in challenges[task_id]['train']
                  for board in (pair['input'], pair['output'])
                  if len(board) * len(board[0]) >= 9]
        for task_id in holdout
    }
    rows = [json.loads(line) for line in corpus.read_text().splitlines() if line]
    flagged = []
    for row in rows:
        prompt = row['messages'][0]['content']
        for task_id, candidates in signatures.items():
            matching = [value for value in candidates if value in prompt]
            if len(matching) >= 2:
                flagged.append({'source_uuid': row['source_uuid'], 'holdout_task_id': task_id,
                                'matched_train_grids': len(matching)})
    receipt = {
        'schema': 'diffusiongemma-code-pilot-holdout-exact-grid-audit-v1',
        'selected_code_rows': len(rows), 'holdout_tasks': len(holdout),
        'flagged_rows': flagged,
        'note': 'Exact grid strings only; augmented/transformed content or paraphrases are not ruled out.',
    }
    out = corpus.with_suffix('.holdout_audit.json')
    out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'selected_code_rows': len(rows), 'flagged': len(flagged), 'out': str(out)}))


if __name__ == '__main__':
    main()
