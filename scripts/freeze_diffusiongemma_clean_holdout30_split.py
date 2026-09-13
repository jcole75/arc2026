#!/usr/bin/env python3
"""Audit direct-SFT source exposure and freeze two prompt-only holdout panels."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-holdout30-split-20260913')
TRAIN_REMOTE = ('/lambda/nfs/east-3/arc2026-drm/runs/'
                'opencode_diffusiongemma_direct_allfamilies2_4ep_20260913/data/train.jsonl')
HOLDOUT_AUDIT_REMOTE = TRAIN_REMOTE.replace('train.jsonl', 'train.holdout_audit.json')
SSH = ['ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'ConnectTimeout=8',
       'ubuntu@192.222.56.189', 'python3', '-']
PANELS = {
    'historical_random15': ROOT / 'eval_out/opencode_rlm_matched_public_pairs_20260908/random15/challenges.json',
    'historical_confirmation15': ROOT / 'eval_out/opencode_confirmation15_public30_disjoint_20260912/challenges.json',
    'historical_public30': ROOT / 'eval_out/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/challenges.json',
}
SEED = 20260913


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main() -> None:
    if OUT.exists():
        raise SystemExit(f'refusing to overwrite frozen panel: {OUT}')
    remote_code = '''
import collections, hashlib, json
p = %r
a = %r
counts = collections.Counter(json.loads(line)['source_id'] for line in open(p))
print(json.dumps({'train_sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest(),
                  'source_counts': counts, 'holdout_audit': json.load(open(a))}))
''' % (TRAIN_REMOTE, HOLDOUT_AUDIT_REMOTE)
    remote = subprocess.run(SSH, input=remote_code, text=True, capture_output=True,
                            check=True, timeout=45)
    evidence = json.loads(remote.stdout)
    train_plan_path = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-4ep-20260913/PLAN.json')
    train_plan = json.loads(train_plan_path.read_text())
    if evidence['train_sha256'] != train_plan['train_sha256']:
        raise ValueError('live source does not match frozen SFT plan')
    holdout_path = ROOT / 'data/arc2_holdout30_task_ids.json'
    holdout = json.loads(holdout_path.read_text())['task_ids']
    if len(holdout) != 30 or len(set(holdout)) != 30:
        raise ValueError('holdout IDs are not a unique 30')
    counts = evidence['source_counts']
    audit = evidence['holdout_audit']
    if (audit['corpus_sha256'] != evidence['train_sha256'] or
            audit['source_id_matches'] != 0 or
            audit['rows_matching_two_exact_visible_grids'] != 0):
        raise ValueError('reserved holdout30 exposure screen did not pass')
    if set(holdout) & set(counts):
        raise ValueError('reserved holdout source ID occurs in SFT')
    source_challenges_path = ROOT / 'data/arc-agi-2_evaluation_challenges.json'
    challenges = json.loads(source_challenges_path.read_text())
    if not set(holdout) <= set(challenges):
        raise ValueError('holdout task missing from public challenge file')
    if not all(set(test) == {'input'} for task_id in holdout
               for test in challenges[task_id]['test']):
        raise ValueError('query label found in public challenge file')
    exposure = {}
    for name, path in PANELS.items():
        ids = list(json.loads(path.read_text()))
        matches = {task_id: counts[task_id] for task_id in ids if counts.get(task_id)}
        exposure[name] = {
            'challenge_sha256': sha(path), 'tasks': len(ids),
            'source_ids_in_direct_sft': len(matches),
            'training_rows_from_panel_sources': sum(matches.values()),
            'exposed_task_ids': sorted(matches),
        }
    shuffled = sorted(holdout)
    random.Random(SEED).shuffle(shuffled)
    development = shuffled[:15]
    confirmation = shuffled[15:]
    assert len(development) == len(confirmation) == 15
    OUT.mkdir(parents=True)
    for name, ids in [('development15', development), ('confirmation15', confirmation)]:
        part = OUT / name
        part.mkdir()
        write_new(part / 'challenges.json', {task_id: challenges[task_id] for task_id in ids})
    manifest = {
        'schema': 'diffusiongemma-clean-holdout30-split-v1',
        'purpose': 'prospective source-disjoint direct-SFT development and confirmation panels',
        'not_an_arc_score': True,
        'random_seed': SEED, 'split_rule': 'sort 30 IDs, Python Random(seed).shuffle, first 15 and last 15',
        'source_challenge_sha256': sha(source_challenges_path),
        'holdout_ids_sha256': sha(holdout_path),
        'train_sha256': evidence['train_sha256'],
        'train_plan_sha256': sha(train_plan_path),
        'prior_exact_grid_audit': {
            'source_id_matches': audit['source_id_matches'],
            'rows_matching_two_exact_visible_grids': audit['rows_matching_two_exact_visible_grids'],
            'limit': audit['limit'],
        },
        'historical_panel_exposure': exposure,
        'panels': {
            name: {'task_ids': ids, 'challenge_sha256': sha(OUT / name / 'challenges.json'),
                   'query_count': sum(len(challenges[task_id]['test']) for task_id in ids)}
            for name, ids in [('development15', development), ('confirmation15', confirmation)]
        },
        'historical_exposure_caveat': 'Disjoint from this SFT by source ID; past experiment exposure and semantic paraphrases not ruled out.',
        'query_labels_read': False,
    }
    write_new(OUT / 'MANIFEST.json', manifest)
    print(json.dumps({'manifest': str(OUT / 'MANIFEST.json'),
                      'manifest_sha256': sha(OUT / 'MANIFEST.json'),
                      'historical_panel_exposure': exposure,
                      'clean_query_counts': {name: panel['query_count']
                                             for name, panel in manifest['panels'].items()}},
                     indent=2))


if __name__ == '__main__':
    main()
