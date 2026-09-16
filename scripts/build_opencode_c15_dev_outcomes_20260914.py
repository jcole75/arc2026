#!/usr/bin/env python3
"""Join two host-scored c15 runs to holdout-excluded development features."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
OLD_ID = 'opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912'
NEW_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
FEATURES = ARCHIVE / 'opencode_harness_selection_public30_holdout_excluded_features_20260913.json'
CHALLENGES = ARCHIVE / f'{NEW_ID}_prepared/bundle/challenges.json'
HOLDOUT = ROOT / 'data/arc2_holdout30_task_ids.json'
OLD_SCORE = ROOT / 'eval_out' / OLD_ID / 'live_score/LIVE_SCORE.json'
OLD_OFFICIAL = ROOT / 'eval_out' / OLD_ID / 'live_score/OFFICIAL_QUERY_SCORE.json'
NEW_SCORE = ROOT / 'eval_out' / NEW_ID / 'HOST_SCORE.json'
OLD_BUDGET = ARCHIVE / OLD_ID / 'BUDGET_RESULT.json'
NEW_BUDGET = ROOT / 'eval_out' / NEW_ID / 'BUDGET_RESULT.json'
OUTPUT = ARCHIVE / 'opencode_harness_c15_dev21_censored_outcomes_20260914_v1.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def outcome(complete: bool, hits: int, queries: int) -> str:
    if not complete:
        return 'censored_unreturned'
    return 'complete_full_hit' if hits == queries else 'complete_partial_hit' if hits else 'complete_no_hit'


def build(challenges: dict, feature_receipt: dict, holdout_ids: set[str],
          historical_rows: list[dict], repeat_rows: list[dict]) -> dict:
    features = feature_receipt['task_features']
    if set(features) & holdout_ids or not set(features) <= set(challenges):
        raise ValueError('selector development features overlap holdout or mismatch challenges')
    old = {r['task_id']: r for r in historical_rows}
    new = {r['task_id']: r for r in repeat_rows}
    if set(old) != set(challenges) or set(new) != set(challenges):
        raise ValueError('score rows do not cover the full frozen panel')
    rows = []
    for task_id in challenges:
        if task_id not in features:
            continue
        queries = len(challenges[task_id]['test'])
        old_complete = old[task_id]['ready'] is True
        old_hits_float = float(old[task_id].get('top2_points') or 0) * queries
        old_hits = round(old_hits_float)
        if abs(old_hits_float - old_hits) > 1e-7:
            raise ValueError('historical task score does not map to integer query hits')
        new_complete = new[task_id]['complete'] is True
        new_hits = new[task_id]['top2_hits']
        if not (0 <= old_hits <= queries and type(new_hits) is int and 0 <= new_hits <= queries):
            raise ValueError('invalid output hit count')
        rows.append({
            'task_id': task_id, 'visible_features': features[task_id], 'query_count': queries,
            'historical': {'complete': old_complete, 'observed_top2_hits': old_hits,
                           'outcome': outcome(old_complete, old_hits, queries),
                           'task_seconds_if_complete': old[task_id].get('seconds') if old_complete else None},
            'repeat': {'complete': new_complete, 'observed_top2_hits': new_hits,
                       'outcome': outcome(new_complete, new_hits, queries)},
        })
    return {
        'schema': 'opencode-c15-dev21-censored-outcomes-v1',
        'task_count': len(rows), 'full_panel_task_count': len(challenges),
        'full_panel_query_count': sum(len(t['test']) for t in challenges.values()),
        'rows': rows, 'selector_fitted': False, 'confirmation_data_used': False,
        'query_labels_used_only_by_prior_host_scorers': True,
        'censoring_rule': 'Unreturned tasks have observed hits but unknown later solvability; do not label them unsolvable.',
        'scope': 'exposed ARC-2 public30 development diagnostic, excluding fixed holdout30 identities',
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    challenges, features, holdout = load(CHALLENGES), load(FEATURES), load(HOLDOUT)
    historical, official, repeat = load(OLD_SCORE)['arms']['text'], load(OLD_OFFICIAL), load(NEW_SCORE)
    if (features['challenge_sha256'] != sha(CHALLENGES)
            or features['holdout_sha256'] != sha(HOLDOUT)
            or features['eligible_count'] != 21
            or features['query_outputs_read'] is not False or features['scores_read'] is not False):
        raise ValueError('input feature or holdout receipt mismatch')
    if (not official['run_terminal'] or official['current']['top2_query_hits'] != 13
            or not official['submission_consistent_with_records']
            or repeat['top2_hits'] != 9 or repeat['complete_tasks'] != 12
            or load(OLD_BUDGET)['status'] != 'budget_censored'
            or load(NEW_BUDGET)['status'] != 'budget_censored'):
        raise ValueError('c15 source runs are not the verified terminal outcomes')
    if sum(round((r.get('top2_points') or 0) * len(challenges[r['task_id']]['test']))
           for r in historical['task_rows']) != 13:
        raise ValueError('historical task rows disagree with official query score')
    result = build(challenges, features, set(holdout['task_ids']),
                   historical['task_rows'], repeat['task_rows'])
    result['sources_sha256'] = {str(p): sha(p) for p in
        (CHALLENGES, FEATURES, HOLDOUT, OLD_SCORE, OLD_OFFICIAL, NEW_SCORE, OLD_BUDGET, NEW_BUDGET)}
    result['implementation_sha256'] = sha(Path(__file__))
    with OUTPUT.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
