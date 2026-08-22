from __future__ import annotations

from scripts.build_holdout30_padded_group_suites import extra_eval_ids, select_ttt_ids


def test_select_ttt_ids_keeps_holdout_order_and_takes_eval_extras() -> None:
    holdout = ["h1", "h2", "h3"]
    evaluation = ["e1", "h1", "e2", "h2", "e3", "h3", "e4"]
    assert extra_eval_ids(holdout, evaluation) == ["e1", "e2", "e3", "e4"]
    assert select_ttt_ids(holdout, evaluation, 0) == holdout
    assert select_ttt_ids(holdout, evaluation, 2) == ["h1", "h2", "h3", "e1", "e2"]
    assert select_ttt_ids(holdout, evaluation, 4) == ["h1", "h2", "h3", "e1", "e2", "e3", "e4"]
