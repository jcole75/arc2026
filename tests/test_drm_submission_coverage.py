import pytest

from scripts.drm_submission_coverage import summarize_coverage


def fixtures(status='complete'):
    return ({'a': {'test': [{}]}}, {'a': [{'attempt_1': [[1]], 'attempt_2': [[2]]}]},
            {'status': status, 'cohorts': {'g': {'task_ids': ['a'], 'status': status}}})


def test_complete():
    assert summarize_coverage(*fixtures())['full_drm_coverage']


def test_shaped_fallback_not_success():
    result = summarize_coverage(*fixtures('failed'))
    assert not result['full_drm_coverage']
    assert result['both_empty'] == 0


def test_duplicate_partition_rejected():
    a, b, c = fixtures()
    c['cohorts']['g']['task_ids'].append('a')
    with pytest.raises(ValueError):
        summarize_coverage(a, b, c)


@pytest.mark.parametrize('grid', [[[True]], [[10]], [[1], [2, 3]], 'bad'])
def test_malformed_grid(grid):
    a, b, c = fixtures()
    b['a'][0]['attempt_2'] = grid
    with pytest.raises(ValueError):
        summarize_coverage(a, b, c)
