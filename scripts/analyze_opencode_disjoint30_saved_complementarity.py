#!/usr/bin/env python3
"""Host-only overlap audit of two saved disjoint30 OpenCode submissions.

Never place this script or its host solution file in a solver bundle. The
aggregate union is an oracle upper bound on these saved outputs, not a
deployable selection policy or an independent confirmation score.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path('/home/jcole75/arc2026')
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
RUNS = {
    'rlm': ('opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912', 'text'),
    'original_sjf': ('opencode_original_n30_disjoint_seed20260913_20260913', 'original'),
}
CHALLENGE_ORDER_RUN_ID = 'opencode_original_n30_challengeorder_20260913'
OUTPUT = ROOT / 'docs/experiments/opencode_disjoint30_saved_complementarity_20260913.json'


def load_arm(run_id: str, arm: str) -> tuple[bytes, dict, dict]:
    control = ROOT / 'eval_out' / run_id
    plan = json.loads((control / 'PLAN.json').read_text())
    challenge_bytes = (control / 'challenges.json').read_bytes()
    assert plan['run_id'] == run_id
    assert hashlib.sha256(challenge_bytes).hexdigest() == plan['challenge_sha256']
    challenge = json.loads(challenge_bytes)
    assert len(challenge) == 30 and sum(len(t['test']) for t in challenge.values()) == 43
    assert all(all(set(q) == {'input'} for q in task['test'])
               for task in challenge.values())
    submission = json.loads((ARCHIVE / run_id / arm / 'pilot/submission.json').read_text())
    records = json.loads((ARCHIVE / run_id / arm / 'pilot/records.json').read_text())
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()
    assert records['metadata']['last_checkpoint_submission_sha256'] == digest
    assert set(submission) == set(challenge)
    score = json.loads((control / 'live_score/OFFICIAL_QUERY_SCORE.json').read_text())
    assert score['run_terminal'] and score['submission_consistent_with_records']
    assert score['submission_sha256'] == digest
    return challenge_bytes, submission, {
        'run_id': run_id, 'arm': arm, 'challenge_sha256': plan['challenge_sha256'],
        'submission_sha256': digest,
        'terminal_status': score['current'].get('terminal_status'),
        'terminal_elapsed_seconds': score['terminal_elapsed_seconds'],
        'complete_tasks': score['current']['complete_tasks'],
        'top2_query_hits': score['submission']['top2_query_hits'],
    }


def main() -> None:
    challenge_bytes, rlm, rlm_receipt = load_arm(*RUNS['rlm'])
    other_bytes, original, original_receipt = load_arm(*RUNS['original_sjf'])
    assert challenge_bytes == other_bytes
    challenge = json.loads(challenge_bytes)
    targets = json.loads((ROOT / 'data/arc-agi-2_evaluation_solutions.json').read_text())
    assert set(challenge).issubset(targets)
    counts = {'both': 0, 'rlm_only': 0, 'original_only': 0, 'neither': 0}
    groups = {'both': 0, 'rlm_only': 0, 'original_only': 0, 'neither': 0}
    for task_id, task in challenge.items():
        pair = [False, False]
        assert len(rlm[task_id]) == len(original[task_id]) == len(targets[task_id]) == len(task['test'])
        for index, target in enumerate(targets[task_id]):
            a = any(rlm[task_id][index].get(f'attempt_{n}') == target for n in (1, 2))
            b = any(original[task_id][index].get(f'attempt_{n}') == target for n in (1, 2))
            key = ('both' if a and b else 'rlm_only' if a else
                   'original_only' if b else 'neither')
            counts[key] += 1
            pair[0] |= a
            pair[1] |= b
        group_key = ('both' if all(pair) else 'rlm_only' if pair[0] else
                     'original_only' if pair[1] else 'neither')
        groups[group_key] += 1
    assert sum(counts.values()) == 43 and sum(groups.values()) == 30
    assert counts['both'] + counts['rlm_only'] == rlm_receipt['top2_query_hits']
    assert counts['both'] + counts['original_only'] == original_receipt['top2_query_hits']
    first_waves = {}
    for label, run_id in (
        ('visible_sjf', RUNS['original_sjf'][0]),
        ('challenge_order', CHALLENGE_ORDER_RUN_ID),
    ):
        control = ROOT / 'eval_out' / run_id
        assert (control / 'challenges.json').read_bytes() == challenge_bytes
        admission = json.loads((control / 'live_score/ADMISSION_STATE.json').read_text())
        assert admission['run_id'] == run_id and admission['concurrency'] == 15
        starts = admission['starts']
        assert len(starts) >= 15 and set(starts).issubset(challenge)
        first = sorted(starts, key=lambda task_id: (starts[task_id], task_id))[:15]
        query_count = sum(len(challenge[task_id]['test']) for task_id in first)
        hits = sum(any(original[task_id][index].get(f'attempt_{n}') == target
                       for n in (1, 2))
                   for task_id in first
                   for index, target in enumerate(targets[task_id]))
        first_waves[label] = {
            'task_count': 15, 'query_count': query_count,
            'original_sjf_saved_submission_top2_hits': hits,
            'remaining_query_count': 43 - query_count,
            'remaining_original_sjf_saved_submission_top2_hits':
                original_receipt['top2_query_hits'] - hits,
            'first_wave_admission_spread_seconds':
                max(starts[task_id] for task_id in first) - min(starts[task_id] for task_id in first),
        }
    payload = {
        'schema': 'opencode-disjoint30-saved-complementarity-v1',
        'panel_challenge_sha256': hashlib.sha256(challenge_bytes).hexdigest(),
        'task_count': 30, 'query_count': 43,
        'runs': {'rlm': rlm_receipt, 'original_sjf': original_receipt},
        'query_overlap': counts, 'task_group_overlap': groups,
        'original_sjf_saved_submission_by_admission_wave': first_waves,
        'saved_output_oracle_union_top2_query_hits': 43 - counts['neither'],
        'saved_output_oracle_union_top2_rate': (43 - counts['neither']) / 43,
        'query_labels_used_only_host_side': True,
        'deployable_selector_measured': False,
        'limitations': [
            'The original run used visible shortest-job-first order; the RLM run used challenge order.',
            'RLM was budget-censored with incomplete groups; this is a union of saved outputs only.',
            'Oracle union assumes knowledge of query labels and is not a usable inference policy.',
            'The exposed panel is not independent confirmation.',
            'First-wave comparison scores the same original SJF submission under two visible-only admission memberships; it is selection evidence, not a causal runtime or current-control score.',
        ],
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'query_overlap': counts,
                      'saved_output_oracle_union_top2_query_hits': payload['saved_output_oracle_union_top2_query_hits'],
                      'saved_output_oracle_union_top2_rate': payload['saved_output_oracle_union_top2_rate']},
                     sort_keys=True))


if __name__ == '__main__':
    main()
