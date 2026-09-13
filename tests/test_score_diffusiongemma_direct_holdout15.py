"""Integrity and fixed-denominator checks for direct-grid host scoring."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.score_diffusiongemma_direct_holdout15 import score


def write_json(path: Path, value):
    path.write_text(json.dumps(value) + '\n')


def fixture(tmp_path):
    generated = tmp_path / 'generated'
    generated.mkdir()
    challenges = {'a': {'train': [], 'test': [{'input': [[1]]}]},
                  'b': {'train': [], 'test': [{'input': [[2]]}]}}
    solutions = {'a': [[[3]]], 'b': [[[4]]]}
    challenge_path = tmp_path / 'challenges.json'
    solutions_path = tmp_path / 'solutions.json'
    plan_path = tmp_path / 'PLAN.json'
    write_json(challenge_path, challenges)
    write_json(solutions_path, solutions)
    write_json(plan_path, {
        'run_id': 'synthetic', 'panel_ids': ['a', 'b'],
        'task_count': 2, 'query_count': 2,
        'challenge_sha256': hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
    })
    records = [
        {'task_id': 'a', 'test_index': 0, 'elapsed_seconds_since_start': 3.0,
         'attempts': [{'prediction': [[3]]}, {'prediction': [[0]]}]},
        {'task_id': 'b', 'test_index': 0, 'elapsed_seconds_since_start': 5.0,
         'attempts': [{'prediction': [[0]]}, {'prediction': [[4]]}]},
    ]
    submission = {'a': [{'attempt_1': [[3]], 'attempt_2': [[0]]}],
                  'b': [{'attempt_1': [[0]], 'attempt_2': [[4]]}]}
    write_json(generated / 'records.json', records)
    write_json(generated / 'submission.json', submission)
    (generated / 'STARTED').write_text('10\n')
    (generated / 'COMPLETED').write_text('16\n')
    return generated, challenge_path, solutions_path, plan_path


def test_score_uses_all_queries_and_terminal_clock(tmp_path):
    result = score(*fixture(tmp_path))
    assert result['top1_query_hits'] == 1
    assert result['top2_query_hits'] == 2
    assert result['top2_query_rate'] == 1
    assert [point['top2_query_hits'] for point in result['curve']] == [1, 2, 2]
    assert result['curve'][-1]['elapsed_seconds_since_generator_start'] == 6


def test_rejects_submission_different_from_saved_predictions(tmp_path):
    generated, challenges, solutions, plan = fixture(tmp_path)
    submission_path = generated / 'submission.json'
    submission = json.loads(submission_path.read_text())
    submission['b'][0]['attempt_2'] = [[5]]
    write_json(submission_path, submission)
    with pytest.raises(ValueError, match='submission and immutable record differ'):
        score(generated, challenges, solutions, plan)
