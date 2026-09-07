#!/usr/bin/env python3
"""Freeze an input-only public-evaluation transfer panel before reading labels."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'data/arc-agi-2_evaluation_challenges.json'
    tasks = json.loads(source.read_text())
    excluded = set(json.loads((ROOT / 'data/arc2_holdout30_task_ids.json').read_text())['task_ids'])
    # Inventory mentions are provenance only: some files list the entire eval
    # set, so a mention cannot establish that a task was previously evaluated.
    prior = json.loads((ROOT / 'eval_out/opencode_pro_phase0_retry1_bundle_20260904/split_manifest.json').read_text())
    sources = {}
    mentioned = set()
    for relative in sorted(prior['metadata_sha256']):
        path = ROOT / relative
        raw = path.read_bytes()
        mentioned.update(re.findall(r'(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])', raw.decode(errors='replace')))
        sources[relative] = hashlib.sha256(raw).hexdigest()
    def size(tid):
        return sum(len(row) for p in tasks[tid]['train'] for g in (p['input'], p['output']) for row in g) + sum(len(row) for p in tasks[tid]['test'] for row in p['input'])
    eligible = sorted(set(tasks) - excluded, key=lambda tid: (size(tid), tid))
    assert len(eligible) >= 15
    ids = eligible[:15]
    subset = {tid: tasks[tid] for tid in ids}
    assert all(set(p) == {'input'} for t in subset.values() for p in t['test'])
    out = ROOT / 'eval_out/opencode_board_encoding_eval15_20260905'
    out.mkdir(exist_ok=False)
    manifest = {
        'schema': 'opencode-encoding-eval15-transfer-v1',
        'source': str(source.relative_to(ROOT)), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_tasks': len(tasks), 'selection': '15 smallest tasks outside holdout30 by total visible grid cells; tie by task ID',
        'selection_uses_answers_or_model_success': False,
        'development_ids': [], 'confirmation_ids': ids,
        'visible_cells': {tid: size(tid) for tid in ids},
        'eligible_count': len(eligible), 'excluded_eval_ids': sorted(set(tasks) & excluded),
        'selected_ids_mentioned_in_historical_metadata': sorted(set(ids) & mentioned),
        'historical_inventory_hashes': sources,
        'historical_coverage': 'excludes holdout30 only; no claim these public eval tasks have never been used historically or in model pretraining',
        'query_labels_in_bundle': False,
        'scope': 'smallest-eligible public evaluation transfer check; not representative full evaluation accuracy',
    }
    (out / 'challenges.json').write_text(json.dumps(subset, separators=(',', ':')) + '\n')
    (out / 'split_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'EVALUATION_PANEL').write_text('confirmation\n')
    (out / 'SHA256SUMS').write_text(''.join(hashlib.sha256((out / n).read_bytes()).hexdigest() + '  ' + n + '\n' for n in ('challenges.json', 'split_manifest.json', 'EVALUATION_PANEL')))
    print(json.dumps({k: manifest[k] for k in ('source_tasks', 'eligible_count', 'confirmation_ids', 'visible_cells')}))


if __name__ == '__main__':
    main()
