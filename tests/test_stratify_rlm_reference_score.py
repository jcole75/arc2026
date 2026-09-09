import pytest

from stratify_rlm_reference_score import stratify


def test_strata_keep_task_macro_weighting_and_reconcile():
    status = {'status': 'complete', 'expected_tasks': 2,
              'official_top1_points': .5, 'official_top2_points': 1.5,
              'rows': [{'task_id': 'a', 'complete': True, 'query_count': 2,
                        'official_top1_points': .5, 'official_top2_points': .5},
                       {'task_id': 'b', 'complete': True, 'query_count': 1,
                        'official_top1_points': 0, 'official_top2_points': 1}]}
    groups = stratify(status, {'known_exposure_sets': {'training': {'task_ids': ['a']}}})
    assert groups[0]['official_top2_rate'] == .5
    assert groups[1]['official_top2_rate'] == 1
    status['official_top2_points'] = 2
    with pytest.raises(ValueError, match='reconcile'):
        stratify(status, {'known_exposure_sets': {}})


def test_live_reference_is_not_final_evidence():
    with pytest.raises(ValueError, match='completed'):
        stratify({'status': 'running'}, {})
