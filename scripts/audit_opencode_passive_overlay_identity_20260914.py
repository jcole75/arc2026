#!/usr/bin/env python3
"""Rebuild the sealed passive run's ordinary and overlaid submissions."""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5'
BUNDLE = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN}_prepared/bundle'
OUT = ROOT / 'eval_out' / RUN
RECEIPT = ROOT / 'docs/experiments/opencode_passive_overlay_identity_20260914.json'


def load(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def main() -> None:
    if not BUNDLE.is_dir():
        raise FileNotFoundError(BUNDLE)
    sys.path.insert(0, str(BUNDLE))
    ensemble = importlib.import_module('src.modules.nvarc_opencode_ensemble')
    publication = importlib.import_module('scripts.opencode_passive_publication')
    source_paths = [Path(inspect.getfile(module)) for module in (ensemble, publication)]
    if any(BUNDLE not in path.parents for path in source_paths):
        raise RuntimeError('audit did not load frozen bundle implementation')

    records_path = OUT / 'text/pilot/records.json'
    submission_path = OUT / 'text/pilot/submission.json'
    challenges_path = BUNDLE / 'challenges.json'
    baseline_path = BUNDLE / 'empty_baseline.json'
    records, submission = load(records_path), load(submission_path)
    challenges, primary = load(challenges_path), load(baseline_path)
    budget, score = load(OUT / 'BUDGET_RESULT.json'), load(OUT / 'HOST_SCORE.json')
    if (budget['status'] != 'budget_censored' or not budget['terminal_marker_observed']
            or score['run_id'] != RUN or score['submission_sha256'] != canonical_sha(submission)
            or budget['post_stop_snapshot']['files']['submission.json']['sha256'] != sha(submission_path)):
        raise RuntimeError('sealed submission identity failed')
    slots = ensemble.classify_nvarc_slots(primary, challenges)
    cutoff = records['metadata']['passive_candidate_capture']['cutoff_unix']
    variants = {}
    for clean in (True, False):
        ordinary, merge_stats = ensemble.merge_nvarc_with_opencode(
            primary, records['records'], challenges, slots, require_clean_protocol=clean)
        overlaid, overlay_stats = publication.overlay_passive_candidates(
            ordinary, records['passive_candidates'], challenges, slots, cutoff_unix=cutoff)
        variants[str(clean).lower()] = {
            'ordinary_equals_scored_submission': ordinary == submission,
            'overlay_equals_scored_submission': overlaid == submission,
            'overlay_changed_any_slot': ordinary != overlaid,
            'ordinary_canonical_sha256': canonical_sha(ordinary),
            'overlaid_canonical_sha256': canonical_sha(overlaid),
            'ordinary_filled_attempt_1': merge_stats['filled_attempt_1'],
            'ordinary_filled_attempt_2': merge_stats['filled_attempt_2'],
            'overlay_stats': overlay_stats,
        }
    if any(not row['ordinary_equals_scored_submission']
           or not row['overlay_equals_scored_submission']
           or row['overlay_changed_any_slot']
           or row['overlay_stats']['filled_attempt_1']
           or row['overlay_stats']['filled_attempt_2'] for row in variants.values()):
        raise RuntimeError('capture overlay identity claim not reproduced')
    receipt = {
        'schema': 'opencode-passive-overlay-identity-v1',
        'run_id': RUN,
        'status': 'sealed_ordinary_and_overlay_identical_to_scored_submission',
        'source_sha256': {str(path): sha(path) for path in source_paths},
        'inputs_sha256': {str(path): sha(path) for path in (
            challenges_path, baseline_path, records_path, submission_path)},
        'scored_submission_canonical_sha256': canonical_sha(submission),
        'cutoff_unix': cutoff,
        'variants': variants,
        'interpretation': ('The observed treatment trajectory has zero direct '
                           'final-slot contribution from the capture bank. This '
                           'does not estimate the capture policy on other seeds '
                           'or its indirect scheduling effect.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
