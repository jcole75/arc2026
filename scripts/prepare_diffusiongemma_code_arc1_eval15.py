#!/usr/bin/env python3
"""Freeze a random ARC-1 evaluation panel disjoint from code SFT visible grids."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_diffusiongemma_code_pair_overlap import (
    grid_signature, pair_signature, parse_grid_blocks, parse_visible_pairs,
)


SEED = 20260913


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert not args.output.exists(), 'panel output is immutable'
    corpus_pairs = set()
    corpus_grids = set()
    corpus_rows = 0
    for line in args.corpus.open():
        row = json.loads(line)
        prompt = row['messages'][0]['content']
        pairs, rejected = parse_visible_pairs(prompt)
        if rejected:
            raise ValueError('invalid SFT visible grid in source corpus')
        corpus_pairs.update(pair_signature(source, target) for source, target in pairs)
        corpus_grids.update(grid_signature(grid) for grid in parse_grid_blocks(prompt))
        corpus_rows += 1
    source = ROOT / 'data/arc-agi-1_evaluation_challenges.json'
    challenges = json.loads(source.read_text())
    clean = []
    pair_excluded = grid_excluded = 0
    for task_id, task in challenges.items():
        assert all(set(query) == {'input'} for query in task['test'])
        pairs = {pair_signature(pair['input'], pair['output']) for pair in task['train']}
        grids = {grid_signature(grid) for pair in task['train']
                 for grid in (pair['input'], pair['output'])}
        grids.update(grid_signature(query['input']) for query in task['test'])
        pair_match = bool(pairs & corpus_pairs)
        grid_match = bool(grids & corpus_grids)
        pair_excluded += pair_match
        grid_excluded += grid_match
        if not pair_match and not grid_match:
            clean.append(task_id)
    assert len(clean) >= 15
    selected = sorted(random.Random(SEED).sample(sorted(clean), 15))
    panel_challenges = {tid: challenges[tid] for tid in selected}
    args.output.mkdir(parents=True)
    challenge_path = args.output / 'challenges.json'
    challenge_path.write_text(json.dumps(panel_challenges, separators=(',', ':')) + '\n')
    panel = {
        'schema': 'diffusiongemma-code-arc1-eval15-disjoint-v1',
        'task_ids': selected,
        'challenge_sha256': sha(challenge_path.read_bytes()),
        'source': 'ARC-AGI-1 public evaluation challenges; fixed-seed sample among D4/color-disjoint code-SFT candidates',
        'source_challenges_sha256': sha(source.read_bytes()),
        'code_sft_corpus_sha256': sha(args.corpus.read_bytes()),
        'seed': SEED, 'eligible_tasks': len(clean),
        'pair_excluded_tasks': pair_excluded, 'grid_excluded_tasks': grid_excluded,
        'screened_tasks': len(challenges),
        'limit': 'content signature screen excludes D4 and palette-renaming grid overlaps; semantic paraphrase overlap remains possible',
        'query_answers_read': False,
    }
    (args.output / 'PANEL.json').write_text(json.dumps(panel, indent=2) + '\n')
    print(json.dumps({'selected': selected, 'eligible_tasks': len(clean),
                      'pair_excluded_tasks': pair_excluded,
                      'grid_excluded_tasks': grid_excluded}))


if __name__ == '__main__':
    main()
