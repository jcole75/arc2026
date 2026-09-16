import json

import pytest

from scripts.summarize_opencode_shadow_allocation_features import summarize


def feature_file(path, run_id, task_id, *, passed, hits):
    path.write_text(json.dumps({
        "schema": "opencode-shadow-allocation-features-v1",
        "run_id": run_id,
        "recorded_task_count": 1,
        "rows": [{
            "task_id": task_id,
            "features": {"solver_progress_training_only": {
                "record_available": True,
                "pre_rescue_solver_stage": {"elapsed_seconds": 20, "total_tokens": 5},
                "first_candidate_boundary": {"available": True, "training_passed": passed},
            }},
            "retrospective_action": {
                "rescue_ran": True,
                "first_candidate_repair_ran": True,
                "first_candidate_repair_seconds": 100,
                "post_repair_host_execution": {"training_ok": True},
                "first_observed_training_diagnostic": {
                    "available": True, "classification": "mismatch",
                },
            },
            "retrospective_host_only": {
                "complete": True, "query_count": 2, "top2_hits": hits,
            },
        }],
    }))


def test_summary_counts_unique_tasks_and_repeated_task_runs(tmp_path):
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    feature_file(one, "run1", "task", passed=False, hits=1)
    feature_file(two, "run2", "task", passed=True, hits=2)
    result = summarize([one, two])
    assert result["run_count"] == 2
    assert result["unique_task_count"] == 1
    assert result["task_run_record_count"] == 2
    assert result["total_top2_hits_observed"] == 3
    assert result["descriptive_groups"]["first_candidate_training_passed"]["False"]["top2_hits"] == 1
    repair = result["observed_completed_repair_duration"]
    assert repair["task_run_records"] == 2
    assert repair["unique_tasks"] == 1
    assert repair["observed_completion_curve"][0]["top2_hits_from_later_completed_records"] == 3
    assert repair["observed_completion_curve"][1]["top2_hits_from_those_records"] == 3
    assert repair["causal_timeout_estimate"] is False
    assert result["decision"].startswith("do_not_fit")


def test_conflicting_duplicate_run_is_rejected(tmp_path):
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    feature_file(one, "run", "a", passed=False, hits=0)
    feature_file(two, "run", "b", passed=True, hits=1)
    with pytest.raises(ValueError, match="conflicting duplicate"):
        summarize([one, two])
