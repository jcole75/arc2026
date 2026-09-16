import copy

import pytest

from scripts.build_opencode_selection_order_baselines import build


def _data():
    task = {'train': [{'input': [[1]], 'output': [[2]]}], 'test': [{'input': [[1]]}]}
    challenges = {task_id: copy.deepcopy(task) for task_id in ('a', 'b', 'c')}
    features = {
        'schema': 'arc-triage-visible-features-v1',
        'query_outputs_read': False, 'scores_read': False,
        'task_features': {task_id: {'visible_cells': cells}
                          for task_id, cells in (('a', 20), ('b', 10), ('c', 10))},
    }
    return challenges, features


def test_frozen_orders_use_only_visible_size_and_seed():
    challenges, features = _data()
    result = build(challenges, features, seed=7)
    assert result['orders']['challenge_order'] == ['a', 'b', 'c']
    assert result['orders']['visible_cells_ascending'] == ['b', 'c', 'a']
    assert result['orders']['seeded_random'] == build(challenges, features, seed=7)['orders']['seeded_random']
    assert result['score_or_outcome_read'] is False
    assert result['selector_fitted'] is False


def test_order_freeze_rejects_score_exposure_and_query_labels():
    challenges, features = _data()
    features['scores_read'] = True
    with pytest.raises(ValueError, match='not label-safe'):
        build(challenges, features, seed=7)
    features['scores_read'] = False
    challenges['a']['test'][0]['output'] = [[9]]
    with pytest.raises((ValueError, AssertionError)):
        build(challenges, features, seed=7)
