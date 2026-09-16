from scripts.opencode_matched_time_observations import at_time


def row(t, hits):
    return dict(elapsed_seconds_approx=t, top1_hits=hits, top2_hits=hits,
                complete_tasks=1, task_count=1, query_count=2,
                task_rows=[dict(top2_hits=hits, query_count=2)])


def test_no_future_score_and_explicit_missing():
    assert at_time([row(601, 2)], 600)['available'] is False
    value = at_time([row(590, 1), row(601, 2)], 600)
    assert value['top2_hits'] == 1
    assert value['last_recorded_change_age_seconds'] == 10
    assert value['official_top2_points'] == 0.5


def test_latest_observation_does_not_oracle_keep_best_score():
    assert at_time([row(580, 2), row(590, 0)], 600)['top2_hits'] == 0
