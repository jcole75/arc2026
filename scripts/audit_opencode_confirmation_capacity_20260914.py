#!/usr/bin/env python3
"""Audit label-free confirmation capacity after the newer c15 public30 panel.

This reads challenge IDs and frozen exposure receipts, never query solutions,
task scores, predictions, or model output. It does not change frozen panels.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE = ROOT / 'data/arc-agi-2_evaluation_challenges.json'
PROVENANCE = ROOT / 'docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json'
HOLDOUT = ROOT / 'docs/experiments/arc2_holdout30_label_free_panels_v1.json'
RANDOM15 = ROOT / 'eval_out/opencode_rlm_matched_public_pairs_20260908/random15/challenges.json'
OLD_PUBLIC30 = ROOT / 'eval_out/opencode_rlm27_ctx65k_n30_c12_seed1846_20260912/challenges.json'
SMALLEST15 = ROOT / 'eval_out/opencode_original_fullconcurrency_eval15_20260906/challenges.json'
DEFERRED15 = ROOT / 'eval_out/opencode_rlm_matched_public_pairs_20260908/confirmation15/challenges.json'
CURRENT30 = RUNS / 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1_prepared/bundle/challenges.json'
PREVIOUS_CONFIRMATION = ROOT / 'docs/experiments/opencode_confirmation15_public30_disjoint_20260912.json'
OUTPUT = ROOT / 'docs/experiments/opencode_confirmation_capacity_after_c15_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keys(path: Path) -> set[str]:
    return set(json.loads(path.read_text()))


def main() -> None:
    source = keys(SOURCE)
    provenance = json.loads(PROVENANCE.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    previous = json.loads(PREVIOUS_CONFIRMATION.read_text())
    if len(source) != 120 or provenance['full120']['prior_evaluation_direct_scored_count'] != 120:
        raise ValueError('public source or prior-evaluation exposure changed')
    exclusions = {
        'known_training_or_collection': set().union(
            *(set(item['task_ids']) for item in provenance['known_exposure_sets'].values())),
        'prior_holdout30': set(holdout['dev_task_ids'] + holdout['confirm_task_ids']),
        'current_random15': keys(RANDOM15),
        'older_public30_tuning': keys(OLD_PUBLIC30),
        'prior_smallest15': keys(SMALLEST15),
        'prior_deferred_confirmation15': keys(DEFERRED15),
        'current_c15_public30_tuning': keys(CURRENT30),
    }
    old_exclusions = set().union(*(value for name, value in exclusions.items()
                                   if name != 'current_c15_public30_tuning'))
    old_eligible = source - old_exclusions
    eligible = sorted(old_eligible - exclusions['current_c15_public30_tuning'])
    selected = set(previous['task_ids'])
    if len(old_eligible) != 16 or len(eligible) != 12 or len(selected) != 15:
        raise ValueError('frozen exposure sets do not match the audited capacity')
    if not selected <= old_eligible:
        raise ValueError('previous confirmation panel does not match its claimed exclusion set')
    result = {
        'schema': 'opencode-confirmation-capacity-after-c15-v1',
        'status': 'label_free_exposure_audit_not_a_new_confirmation_panel',
        'source_sha256': sha(SOURCE), 'source_task_count': len(source),
        'previous_confirmation_manifest_sha256': sha(PREVIOUS_CONFIRMATION),
        'current_c15_challenge_sha256': sha(CURRENT30),
        'current_c15_task_count': len(exclusions['current_c15_public30_tuning']),
        'previous_selected_count': len(selected),
        'previous_selected_current_c15_overlap': sorted(selected & exclusions['current_c15_public30_tuning']),
        'previous_eligible_count': len(old_eligible),
        'previous_eligible_current_c15_overlap': sorted(old_eligible & exclusions['current_c15_public30_tuning']),
        'strict_remaining_count': len(eligible),
        'strict_remaining_task_ids': eligible,
        'exclusion_counts': {name: len(value) for name, value in exclusions.items()},
        'exclusion_source_sha256': {
            'provenance': sha(PROVENANCE), 'holdout': sha(HOLDOUT),
            'random15': sha(RANDOM15), 'older_public30': sha(OLD_PUBLIC30),
            'smallest15': sha(SMALLEST15), 'deferred15': sha(DEFERRED15),
        },
        'prior_direct_generated_and_scored_public120': True,
        'answer_or_score_filter_used': False,
        'decision': ('The 2026-09-12 confirmation15 is not disjoint from the current c15 tuning panel. '
                     'Only 12 public-evaluation tasks satisfy all current task-ID exclusions; '
                     'none is historically untouched because all 120 have direct prior evaluation evidence. '
                     'Do not call a future public-evaluation 15-task result genuinely unexposed.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('previous confirmation overlap', result['previous_selected_current_c15_overlap'])
    print('strict current capacity', len(eligible))


if __name__ == '__main__':
    main()
