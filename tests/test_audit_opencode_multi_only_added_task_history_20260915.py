import json

from scripts.audit_opencode_multi_only_added_task_history_20260915 import collect


def test_collect_counts_returned_and_censored_without_treatment(tmp_path):
    prep = {
        "retained_source_multi_test_task_ids": [f"r{i}" for i in range(12)],
        "task_ids": [*[f"r{i}" for i in range(12)], "a", "b"],
    }
    run = tmp_path / "prior"
    run.mkdir()
    (run / "OBSERVER_TERMINAL.json").write_text("{}")
    (run / "HOST_SCORE.json").write_text(json.dumps({"task_rows": [
        {"task_id": "a", "complete": True, "query_count": 2, "top2_hits": 1},
        {"task_id": "b", "complete": False, "query_count": 2, "top2_hits": None},
    ]}))
    result = collect(prep, [run / "HOST_SCORE.json"], {"prior"})
    assert result["added_task_count"] == 2
    assert result["tasks_with_prior_returned_observations"] == 1
    assert result["prior_terminal_panel_task_observations"] == 2
    assert result["prior_returned_task_observations"] == 1
    assert result["prior_censored_task_observations"] == 1
    assert result["prior_returned_query_opportunities"] == 2
    assert result["prior_top2_correct_outputs"] == 1
    assert result["matched_full_rescue_on_history"] == {
        "run_ids": ["prior"],
        "panel_task_observations": 2,
        "returned_task_observations": 1,
        "censored_task_observations": 1,
        "returned_query_opportunities": 2,
        "top2_correct_outputs": 1,
    }
