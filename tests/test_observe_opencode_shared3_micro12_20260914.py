from scripts.observe_opencode_shared3_micro12_20260914 import official_points


def test_official_points_average_queries_within_each_task():
    rows = [
        {'query_count': 3, 'top2_hits': 2},
        {'query_count': 1, 'top2_hits': 1},
        {'query_count': 2, 'top2_hits': 0},
    ]
    assert official_points(rows, 'top2_hits') == 2 / 3 + 1


def test_official_points_rejects_impossible_hit_count():
    import pytest

    with pytest.raises(ValueError, match='Invalid task row'):
        official_points([{'query_count': 1, 'top1_hits': 2}], 'top1_hits')
