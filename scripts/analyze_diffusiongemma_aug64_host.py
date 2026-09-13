#!/usr/bin/env python3
"""Host-only candidate-pool analysis; never deploy solutions to a model worker."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from score_opencode_query_weighted import score_submission


def vote_two(attempts: list[dict]) -> dict:
    count = Counter(json.dumps(a['prediction'], separators=(',', ':'))
                    for a in attempts if a['prediction'] is not None)
    first_index = {}
    for index, attempt in enumerate(attempts):
        if attempt['prediction'] is not None:
            first_index.setdefault(json.dumps(attempt['prediction'], separators=(',', ':')), index)
    ranked = sorted(count, key=lambda key: (-count[key], first_index[key]))
    return {'attempt_1': json.loads(ranked[0]) if ranked else [],
            'attempt_2': json.loads(ranked[1]) if len(ranked) > 1 else []}


def analyze(records: list[dict], challenges: dict, solutions: dict) -> dict:
    task_ids = list(dict.fromkeys(row['task_id'] for row in records))
    assert task_ids and set(task_ids).issubset(challenges)
    assert all(all(set(query) == {'input'} for query in challenges[task_id]['test'])
               for task_id in task_ids)
    seen = {(row['task_id'], row['test_index']) for row in records}
    assert len(seen) == len(records)
    expected = {(task_id, index) for task_id in task_ids
                for index in range(len(challenges[task_id]['test']))}
    assert seen == expected, 'incomplete candidate run'
    arms = {'global_vote': {}, 'identity_palette_vote': {}, 'identity_plus_global': {}}
    oracle_all = 0
    oracle_identity = 0
    per_query = []
    for task_id in task_ids:
        rows = [row for row in records if row['task_id'] == task_id]
        rows.sort(key=lambda row: row['test_index'])
        for arm in arms:
            arms[arm][task_id] = []
        for row in rows:
            attempts = row['attempts']
            assert len(attempts) == 64
            identity = [a for a in attempts if a['view'].endswith(':p0')]
            assert len(identity) == 8
            global_slot = vote_two(attempts)
            identity_slot = vote_two(identity)
            combined = {'attempt_1': identity_slot['attempt_1'],
                        'attempt_2': global_slot['attempt_1']}
            if combined['attempt_2'] == combined['attempt_1']:
                combined['attempt_2'] = identity_slot['attempt_2']
            for arm, slot in [('global_vote', global_slot),
                              ('identity_palette_vote', identity_slot),
                              ('identity_plus_global', combined)]:
                arms[arm][task_id].append(slot)
            answer = solutions[task_id][row['test_index']]
            all_hit = any(a['prediction'] == answer for a in attempts)
            identity_hit = any(a['prediction'] == answer for a in identity)
            oracle_all += all_hit
            oracle_identity += identity_hit
            per_query.append({'task_id': task_id, 'test_index': row['test_index'],
                              'exact_candidates_all64': sum(a['prediction'] == answer for a in attempts),
                              'exact_candidates_identity8': sum(a['prediction'] == answer for a in identity),
                              'global_vote_top2': answer in global_slot.values(),
                              'identity_vote_top2': answer in identity_slot.values(),
                              'identity_plus_global_top2': answer in combined.values(),
                              'parsed_candidates': sum(a['prediction'] is not None for a in attempts),
                              'generation_errors': sum(a['error'] is not None for a in attempts)})
    subset = {task_id: challenges[task_id] for task_id in task_ids}
    answers = {task_id: solutions[task_id] for task_id in task_ids}
    return {'schema': 'diffusiongemma-aug64-host-analysis-v1',
            'task_ids': task_ids, 'query_count': len(per_query),
            'scores': {arm: score_submission(submission, subset, answers)
                       for arm, submission in arms.items()},
            'oracle_all64_queries': oracle_all,
            'oracle_identity8_queries': oracle_identity,
            'per_query': per_query,
            'submissions': arms}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--solutions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.records.read_text()),
                     json.loads(args.challenges.read_text()),
                     json.loads(args.solutions.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'submissions'},
                     indent=2))


if __name__ == '__main__':
    main()
