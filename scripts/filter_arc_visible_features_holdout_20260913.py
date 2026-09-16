#!/usr/bin/env python3
"""Exclude fixed ARC holdout identities before selector development."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = Path('/media/jcole75/8T/arc2026-runs/opencode_harness_selection_public30_visible_features_20260913.json')
HOLDOUT = ROOT / 'data/arc2_holdout30_task_ids.json'
OUTPUT = Path('/media/jcole75/8T/arc2026-runs/opencode_harness_selection_public30_holdout_excluded_features_20260913.json')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    features = json.loads(FEATURES.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    assert features['schema'] == 'arc-triage-visible-features-v1'
    assert features['query_outputs_read'] is False and features['scores_read'] is False
    all_features = features['task_features']
    assert len(all_features) == 30
    holdout_ids = set(holdout['task_ids'])
    excluded = sorted(holdout_ids & set(all_features))
    eligible = {task_id: value for task_id, value in all_features.items()
                if task_id not in holdout_ids}
    assert len(eligible) + len(excluded) == 30 and not (set(eligible) & holdout_ids)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    result = {
        'schema': 'opencode-harness-selector-eligible-visible-features-v1',
        'source_features': str(FEATURES), 'source_features_sha256': sha(FEATURES),
        'holdout_file': str(HOLDOUT), 'holdout_sha256': sha(HOLDOUT),
        'challenge_sha256': features['challenge_sha256'],
        'excluded_holdout_task_ids': excluded,
        'excluded_count': len(excluded), 'eligible_count': len(eligible),
        'task_features': eligible,
        'query_outputs_read': False, 'scores_read': False,
        'selector_fitted': False,
        'note': 'This exposed public30 is a development diagnostic; exclusion only protects selector training from the fixed holdout30 identities.',
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
