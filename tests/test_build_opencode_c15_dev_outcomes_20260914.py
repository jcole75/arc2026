import pytest

from scripts.build_opencode_c15_dev_outcomes_20260914 import build


def test_unreturned_development_task_is_censored_not_negative():
    challenges = {
        'dev': {'test': [{'input': [[1]]}]},
        'held': {'test': [{'input': [[2]]}]},
    }
    features = {'task_features': {'dev': {'visible_cells': 3}}}
    historical = [
        {'task_id': 'dev', 'ready': False, 'top2_points': 0},
        {'task_id': 'held', 'ready': True, 'top2_points': 1},
    ]
    repeat = [
        {'task_id': 'dev', 'complete': True, 'top2_hits': 1},
        {'task_id': 'held', 'complete': True, 'top2_hits': 1},
    ]
    result = build(challenges, features, {'held'}, historical, repeat)
    assert result['task_count'] == 1
    assert result['rows'][0]['historical']['outcome'] == 'censored_unreturned'
    assert result['rows'][0]['repeat']['outcome'] == 'complete_full_hit'
    assert result['selector_fitted'] is False
    assert result['confirmation_data_used'] is False


def test_holdout_feature_or_missing_score_row_is_rejected():
    challenges = {'held': {'test': [{'input': [[2]]}]}}
    with pytest.raises(ValueError, match='overlap holdout'):
        build(challenges, {'task_features': {'held': {}}}, {'held'},
              [{'task_id': 'held', 'ready': False}],
              [{'task_id': 'held', 'complete': False, 'top2_hits': 0}])
    with pytest.raises(ValueError, match='score rows'):
        build(challenges, {'task_features': {}}, {'held'}, [], [])
