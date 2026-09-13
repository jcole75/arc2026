#!/usr/bin/env python3
"""Preserve the established DiffusionGemma dev15 and untouched confirm15."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRIOR = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-holdout30-split-20260913')
OUT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-holdout30-prior-confirmation-20260913')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, payload: dict) -> None:
    with path.open('x') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main() -> None:
    if OUT.exists():
        raise SystemExit(f'refusing to overwrite {OUT}')
    prior_manifest_path = PRIOR / 'MANIFEST.json'
    prior_manifest = json.loads(prior_manifest_path.read_text())
    assert prior_manifest['schema'] == 'diffusiongemma-clean-holdout30-split-v1'
    counts_path = PRIOR / 'SOURCE_ID_COUNTS.json'
    source = json.loads(counts_path.read_text())
    assert source['train_sha256'] == prior_manifest['train_sha256']
    old_panel_path = ROOT / 'eval_out/diffusiongemma_direct_pilot_holdout_dev15/PANEL.json'
    old_panel = json.loads(old_panel_path.read_text())
    old_challenge_path = ROOT / 'eval_out/diffusiongemma_direct_pilot_holdout_dev15/challenges.json'
    assert sha(old_challenge_path) == old_panel['challenge_sha256']
    holdout_path = ROOT / 'data/arc2_holdout30_task_ids.json'
    holdout = set(json.loads(holdout_path.read_text())['task_ids'])
    development = old_panel['task_ids']
    assert len(development) == len(set(development)) == 15
    assert set(development) <= holdout
    confirmation = sorted(holdout - set(development))
    assert len(confirmation) == 15
    assert not any(task_id in source['counts'] for task_id in holdout)
    challenges_path = ROOT / 'data/arc-agi-2_evaluation_challenges.json'
    challenges = json.loads(challenges_path.read_text())
    assert all(set(q) == {'input'} for task_id in holdout
               for q in challenges[task_id]['test'])
    assert sum(len(challenges[task_id]['test']) for task_id in development) == 25
    assert sum(len(challenges[task_id]['test']) for task_id in confirmation) == 25
    OUT.mkdir(parents=True)
    for name, ids in [('development15', development), ('confirmation15', confirmation)]:
        sub = OUT / name
        sub.mkdir()
        write_new(sub / 'challenges.json', {task_id: challenges[task_id] for task_id in ids})
    manifest = {
        'schema': 'diffusiongemma-prior-dev-untouched-confirmation-v1',
        'purpose': 'retain the already used DiffusionGemma dev15 and reserve its complementary 15 tasks',
        'source_train_sha256': source['train_sha256'],
        'source_id_counts_sha256': sha(counts_path),
        'holdout_ids_sha256': sha(holdout_path),
        'source_challenges_sha256': sha(challenges_path),
        'prior_dev_panel_sha256': sha(old_panel_path),
        'prior_dev_challenges_sha256': sha(old_challenge_path),
        'superseded_random_split_manifest_sha256': sha(prior_manifest_path),
        'panels': {
            name: {'task_ids': ids, 'challenge_sha256': sha(OUT / name / 'challenges.json'),
                   'query_count': sum(len(challenges[task_id]['test']) for task_id in ids)}
            for name, ids in [('development15', development), ('confirmation15', confirmation)]
        },
        'confirmation_unused_by_prior_diffusion_pilots': True,
        'confirmation_not_claimed_historically_unseen_across_other_research': True,
        'source_id_disjoint_from_direct_sft': True,
        'query_labels_read': False,
    }
    write_new(OUT / 'MANIFEST.json', manifest)
    write_new(PRIOR / 'SUPERSEDED_FOR_CONFIRMATION.json', {
        'reason': '9 of random-split confirmation tasks appeared in the prior DiffusionGemma dev15',
        'prior_dev_overlap_ids': sorted(set(prior_manifest['panels']['confirmation15']['task_ids'])
                                        & set(development)),
        'replacement_manifest': str(OUT / 'MANIFEST.json'),
        'replacement_manifest_sha256': sha(OUT / 'MANIFEST.json'),
    })
    print(json.dumps({'manifest': str(OUT / 'MANIFEST.json'),
                      'manifest_sha256': sha(OUT / 'MANIFEST.json'),
                      'development_queries': 25, 'confirmation_queries': 25,
                      'superseded_confirmation_dev_overlap': 9}, sort_keys=True))


if __name__ == '__main__':
    main()
