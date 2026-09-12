from scripts.score_opencode_query_weighted import score_checkpoint, score_submission


def test_multi_query_task_uses_output_weighted_denominator():
    challenges = {
        'one': {'test': [{'input': [[0]]}]},
        'two': {'test': [{'input': [[0]]}, {'input': [[0]]}]},
    }
    checkpoint = {
        'task_rows': [
            {'task_id': 'one', 'top1_points': 0, 'top2_points': 0},
            {'task_id': 'two', 'top1_points': 0.5, 'top2_points': 0.5},
        ],
        'official_top1_points': 0.5,
        'official_top2_points': 0.5,
    }
    reconstructed = score_checkpoint(checkpoint, challenges)
    assert reconstructed['top2_task_macro_points'] == 0.5
    assert reconstructed['top2_query_hits'] == 1
    assert reconstructed['top2_query_rate'] == 1 / 3

    solutions = {'one': [[[1]]], 'two': [[[1]], [[2]]]}
    submission = {
        'one': [{'attempt_1': [[0]], 'attempt_2': [[0]]}],
        'two': [
            {'attempt_1': [[0]], 'attempt_2': [[1]]},
            {'attempt_1': [[0]], 'attempt_2': [[0]]},
        ],
    }
    exact = score_submission(submission, challenges, solutions)
    assert exact['top1_query_hits'] == 0
    assert exact['top2_query_hits'] == 1
    assert exact['top2_query_rate'] == reconstructed['top2_query_rate']
