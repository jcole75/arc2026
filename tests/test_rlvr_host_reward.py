import pytest
from scripts.rlvr_host_verifier import score_training_predictions
from scripts.rlvr_harness_reward import verified_reward, has_learning_signal

TASK = {'train': [{'input': [[0, 0]], 'output': [[1, 0]]},
                  {'input': [[0]], 'output': [[2]]}]}


def metrics(predictions):
    return score_training_predictions(TASK, [{'index': i, 'prediction': p, 'input_mutated': False}
                                            for i, p in enumerate(predictions)], source_written=True)


def test_all_pair_scores_computed_from_predictions():
    result = metrics([[[0, 0]], [[2]]])
    assert result['pair_accuracies'] == [.5, 1]
    assert result['exact_pairs'] == 1


def test_cannot_get_credit_from_exception_or_missing_receipt():
    rows = [{'index': 0, 'prediction': [[1, 0]], 'input_mutated': False,
             'exception': 'training pair 1: MISMATCH matched=99/100 accuracy=.99'},
            {'index': 1, 'prediction': [[2]], 'input_mutated': True}]
    assert score_training_predictions(TASK, rows, source_written=True)['exact_pairs'] == 0
    with pytest.raises(ValueError, match='complete'):
        score_training_predictions(TASK, rows[:1], source_written=True)


def test_wrong_shapes_and_bool_cells_are_zero():
    assert metrics([[[True, 0]], [[2, 0]]])['pair_accuracies'] == [0, 0]


def test_correct_output_dominates_shaping_even_with_arbitrary_token_cost():
    good = metrics([[[1, 0]], [[2]]])
    bad = metrics([None, None])
    hit = verified_reward(query_exact_fraction=1/3, query_count=3,
                          generated_tokens=10**9, metrics=bad)
    wrong = verified_reward(query_exact_fraction=0, query_count=3, generated_tokens=0, metrics=good)
    assert hit['correct_outputs'] == 1
    assert hit['reward'] > wrong['reward']


def test_no_token_penalty_for_failed_programs_or_length_only_failure_update():
    m = metrics([[[0, 0]], None])
    a = verified_reward(query_exact_fraction=0, query_count=1, generated_tokens=20, metrics=m)
    b = verified_reward(query_exact_fraction=0, query_count=1, generated_tokens=100000, metrics=m)
    assert a['reward'] == b['reward']
    assert not has_learning_signal([{'valid': True, 'reward_components': a}, {'valid': True, 'reward_components': b}])


def test_reward_respects_multiple_test_outputs():
    m = metrics([None, None])
    two = verified_reward(query_exact_fraction=2/3, query_count=3, generated_tokens=0, metrics=m)
    one = verified_reward(query_exact_fraction=1, query_count=1, generated_tokens=0, metrics=m)
    assert two['reward'] == 2 * one['reward']
