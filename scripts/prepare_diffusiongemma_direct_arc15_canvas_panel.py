#!/usr/bin/env python3
"""Freeze a source-disjoint ARC-1.5 mechanism panel using visible grids only."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from audit_llada_nvarc_v2_visible_family_overlap import (
    canonical_pair_hash, corpus_pairs, pair_hash,
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2) + '\n').encode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--challenges', required=True, type=Path)
    parser.add_argument('--train-jsonl', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=20260913)
    parser.add_argument('--max-visible-output-cells', type=int, default=180)
    args = parser.parse_args()
    assert args.max_visible_output_cells > 0
    assert not args.output_dir.exists(), 'fresh immutable panel directory required'
    challenges = json.loads(args.challenges.read_text())
    assert len(challenges) == 100
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in challenges.values()), 'test outputs present in challenges'

    exact: dict[str, set[str]] = defaultdict(set)
    normalized: dict[str, set[str]] = defaultdict(set)
    source_rows = source_pairs = 0
    for line in args.train_jsonl.open():
        row = json.loads(line)
        source_rows += 1
        source_id = str(row['source_id'])
        for input_grid, output_grid in corpus_pairs(row['messages']):
            exact[pair_hash(input_grid, output_grid)].add(source_id)
            normalized[canonical_pair_hash(input_grid, output_grid)].add(source_id)
            source_pairs += 1
    assert source_rows == 2232 and source_pairs > source_rows

    audit = {}
    eligible = []
    for task_id, task in challenges.items():
        train = task['train']
        assert train and task['test']
        max_output_cells = max(len(pair['output']) * len(pair['output'][0])
                               for pair in train)
        exact_sources = set()
        normalized_sources = set()
        for pair in train:
            exact_sources.update(exact.get(pair_hash(pair['input'], pair['output']), ()))
            normalized_sources.update(normalized.get(
                canonical_pair_hash(pair['input'], pair['output']), ()))
        audit[task_id] = {
            'visible_train_pairs': len(train),
            'test_inputs': len(task['test']),
            'max_visible_output_cells': max_output_cells,
            'exact_matching_source_ids': sorted(exact_sources),
            'd4_color_matching_source_ids': sorted(normalized_sources),
        }
        if not exact_sources and not normalized_sources \
                and max_output_cells <= args.max_visible_output_cells:
            eligible.append(task_id)
    assert all(not row['exact_matching_source_ids']
               and not row['d4_color_matching_source_ids'] for row in audit.values())
    assert len(eligible) >= 15
    eligible.sort(key=lambda task_id: int(task_id.split('_')[-1]))
    random.Random(args.seed).shuffle(eligible)
    task_ids = eligible[:15]
    panel_challenges = {task_id: challenges[task_id] for task_id in task_ids}
    panel = {
        'schema': 'diffusiongemma-direct-arc15-canvas-panel-v1',
        'task_ids': task_ids,
        'task_count': len(task_ids),
        'query_count': sum(len(challenges[task_id]['test']) for task_id in task_ids),
        'source_file': str(args.challenges),
        'source_sha256': sha(args.challenges),
        'direct_sft_source_sha256': sha(args.train_jsonl),
        'seed': args.seed,
        'selection_rule': ('shuffle numeric task-ID order after excluding all exact or '
                           'D4/color matching visible pairs and requiring every visible '
                           f'training output to have <= {args.max_visible_output_cells} cells'),
        'eligible_task_count': len(eligible),
        'excluded_by_visible_canvas_proxy': len(challenges) - len(eligible),
        'query_labels_used': False,
        'limit': ('Visible output cells are a proxy, not actual tokenizer target length '
                  'or a guarantee about unseen test-output dimensions; semantic task '
                  'overlap and foundation-model pretraining exposure remain unknown.'),
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'challenges.json').write_bytes(json_bytes(panel_challenges))
    panel['challenges_sha256'] = sha(args.output_dir / 'challenges.json')
    (args.output_dir / 'PANEL.json').write_bytes(json_bytes(panel))
    (args.output_dir / 'VISIBLE_OVERLAP_AUDIT.json').write_bytes(json_bytes({
        'schema': 'diffusiongemma-direct-arc15-visible-overlap-v1',
        'source_rows': source_rows, 'source_visible_pairs': source_pairs,
        'source_unique_exact_pairs': len(exact),
        'source_unique_d4_color_pairs': len(normalized),
        'challenge_file_sha256': sha(args.challenges),
        'train_jsonl_sha256': sha(args.train_jsonl),
        'all_100_task_rows': audit,
        'selected_task_ids': task_ids,
        'solutions_file_read': False,
    }))
    print(json.dumps({'panel': panel, 'output_dir': str(args.output_dir)}))


if __name__ == '__main__':
    main()
