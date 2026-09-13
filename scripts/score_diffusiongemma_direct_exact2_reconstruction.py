#!/usr/bin/env python3
"""Host-only diagnostic for exact-length-SFT reconstruction of trained episodes."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-recon15-20260913')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    prompts = json.loads((ROOT / 'data/PROMPTS.json').read_text())
    targets = json.loads((ROOT / 'TARGETS_HOST_ONLY.json').read_text())
    records_path = ROOT / 'generation/records.jsonl'
    records = [json.loads(x) for x in records_path.read_text().splitlines()]
    assert (ROOT / 'generation/COMPLETED').is_file()
    assert plan['schema'] == 'diffusiongemma-direct-insample-reconstruction-v1'
    assert sha(ROOT / 'data/PROMPTS.json') == plan['prompts_sha256']
    assert len(prompts) == len(targets) == 15 and len(records) == 240
    ids = [row['item_id'] for row in prompts]
    assert set(targets) == set(ids)
    assert [(row['item_id'], row['sample_index']) for row in records] == [
        (item_id, index) for item_id in ids for index in range(16)
    ]
    result = []
    for item_id in ids:
        rows = [row for row in records if row['item_id'] == item_id]
        target = targets[item_id]
        votes = Counter(json.dumps(row['prediction'], separators=(',', ':'))
                        for row in rows if row['prediction'] is not None)
        first = {key: next(row['sample_index'] for row in rows
                           if json.dumps(row['prediction'], separators=(',', ':')) == key)
                 for key in votes}
        ordered = sorted(votes, key=lambda key: (-votes[key], first[key]))
        selected = [json.loads(key) for key in ordered[:2]]
        matching_shape = [row['prediction'] for row in rows
                          if isinstance(row['prediction'], list)
                          and len(row['prediction']) == len(target)
                          and all(len(out) == len(label)
                                  for out, label in zip(row['prediction'], target))]
        best_cell_acc = max((sum(a == b for out, label in zip(pred, target)
                                 for a, b in zip(out, label)) /
                             sum(len(label) for label in target)
                             for pred in matching_shape), default=None)
        result.append({
            'item_id': item_id,
            'source_id': next(row['source_id'] for row in prompts if row['item_id'] == item_id),
            'parsed_samples': sum(row['prediction'] is not None for row in rows),
            'distinct_parsed_grids': len(votes),
            'selected_top1_exact': bool(selected and selected[0] == target),
            'selected_top2_exact': target in selected,
            'oracle_exact_at_16': any(row['prediction'] == target for row in rows),
            'matching_shape_samples': len(matching_shape),
            'best_cell_accuracy_at_16': best_cell_acc,
        })
    payload = {
        'schema': 'diffusiongemma-direct-insample-reconstruction-host-v1',
        'run_id': plan['run_id'], 'source': 'previously trained rows only',
        'not_an_arc_evaluation_score': True,
        'item_count': len(result), 'samples_per_item': 16,
        'selected_top1_exact': sum(x['selected_top1_exact'] for x in result),
        'selected_top2_exact': sum(x['selected_top2_exact'] for x in result),
        'oracle_exact_at_16': sum(x['oracle_exact_at_16'] for x in result),
        'records_sha256': sha(records_path),
        'target_sha256_host_only': sha(ROOT / 'TARGETS_HOST_ONLY.json'),
        'per_item': result,
    }
    (ROOT / 'HOST_DIAGNOSTIC.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({key: payload[key] for key in
                      ('item_count', 'selected_top1_exact', 'selected_top2_exact',
                       'oracle_exact_at_16')}, indent=2))


if __name__ == '__main__':
    main()
