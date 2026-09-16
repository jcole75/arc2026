import json

import pytest

from scripts.extract_opencode_shadow_allocation_features import (
    extract,
    retrospective_action,
)


def task(value=1):
    return {
        "train": [{"input": [[0, value]], "output": [[value], [0]]}],
        "test": [{"input": [[0, value], [value, 0]]}],
    }


def record(task_id="a"):
    return {
        "task_group_id": task_id,
        "seconds": 15.0,
        "solver_source_initial": "def transform(grid):\n    return grid\n",
        "solver_source_final": "def transform(grid):\n    return grid\n",
        "training_ok_final": True,
        "no_write_rescue_ran": True,
        "host_execution_feedback": [{
            "stage": "initial_solver_execution", "executed": True,
            "training_ok": False, "error": None,
        }],
        "stages": [{
            "name": "solver", "seconds": 10.0,
            "model_result": {
                "stop_reason": "artifact",
                "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                "usage_accounting": {
                    "scope": "completed_steps_only",
                    "interrupted_generation_tokens_included": False,
                },
            },
        }, {
            "name": "no_write_rescue", "seconds": 5.0,
            "model_result": {
                "first_candidate_stop": {
                    "captured": True, "source_sha256": "candidate", "training_passed": False,
                },
                "source_snapshot_journal": [{
                    "source_sha256": "candidate", "source_bytes": 41,
                    "elapsed_stage_seconds": 4.5,
                }],
                "usage": {"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
                "usage_accounting": {"scope": "completed_steps_only"},
            },
        }, {
            "name": "first_candidate_thinking_repair", "seconds": 7.0,
            "model_result": {
                "usage": {"input_tokens": 50, "output_tokens": 25, "total_tokens": 75},
                "usage_accounting": {"scope": "completed_steps_only"},
            },
        }],
        "tool_trace": [{
            "stage": "repair", "arguments": {"command": "python3 tests.py"},
            "output": (
                "FAILED on training pairs (training labels only):\n"
                "training pair 0: MISMATCH matched=3/4 accuracy=0.7500\n"
                "training pair 1: MISMATCH matched=8/10 accuracy=0.8000\n"
            ),
        }],
    }


def score(run_id="run"):
    return {
        "run_id": run_id,
        "task_rows": [
            {"task_id": "a", "complete": True, "query_count": 1,
             "top1_hits": 0, "top2_hits": 1},
            {"task_id": "b", "complete": False, "query_count": 1,
             "top1_hits": 0, "top2_hits": 0},
        ],
    }


def test_extract_separates_label_safe_features_from_host_outcomes():
    challenges = {"a": task(1), "b": task(2)}
    records = {"records": [record(), {**record(), "task_id": "a-query-1"}]}

    result = extract(records, score(), challenges, run_id="run", sealed=True)

    assert result["panel_task_count"] == 2
    assert result["recorded_task_count"] == 1
    assert result["completed_task_count"] == 1
    assert result["feature_policy"]["query_labels_in_features"] is False
    rows = {row["task_id"]: row for row in result["rows"]}
    a = rows["a"]
    assert a["features"]["static_inference_visible"]["training_shape_change_count"] == 1
    progress = a["features"]["solver_progress_training_only"]
    assert progress["pre_rescue_solver_stage"]["elapsed_seconds"] == 10.0
    assert progress["pre_rescue_solver_stage"]["total_tokens"] == 120
    assert progress["pre_rescue_solver_stage"]["usage_lower_bound"] is True
    assert progress["first_candidate_boundary"]["elapsed_stage_seconds"] == 4.5
    assert progress["first_candidate_boundary"]["source_bytes"] == 41
    assert progress["first_candidate_boundary"]["training_passed"] is False
    diagnostic = a["retrospective_action"]["first_observed_training_diagnostic"]
    assert diagnostic["pair_accuracy_min"] == 0.75
    assert diagnostic["pair_accuracy_mean"] == pytest.approx(0.775)
    assert a["retrospective_action"]["first_candidate_repair_seconds"] == 7.0
    assert a["retrospective_action"]["first_candidate_repair_total_tokens"] == 75
    assert a["retrospective_host_only"]["top2_hits"] == 1
    assert rows["b"]["retrospective_host_only"]["outcome_status"] == "not_returned_or_not_admitted"


def test_censored_return_is_not_classified_as_failure():
    challenges = {"a": task(1), "b": task(2)}
    rows = [record("a"), record("b")]

    result = extract({"records": rows}, score(), challenges, run_id="run", sealed=True)

    by_id = {row["task_id"]: row for row in result["rows"]}
    assert by_id["b"]["retrospective_host_only"]["outcome_status"] == "returned_but_incomplete_or_censored"


def test_inconsistent_grouped_records_are_rejected():
    second = record()
    second["seconds"] = 99.0
    with pytest.raises(ValueError, match="inconsistent grouped records"):
        extract({"records": [record(), second]}, score(), {"a": task(), "b": task()},
                run_id="run", sealed=True)


def test_unsealed_host_outcomes_are_rejected():
    with pytest.raises(ValueError, match="sealed"):
        extract({"records": []}, score(), {"a": task(), "b": task()},
                run_id="run", sealed=False)


def test_pass_diagnostic_maps_to_one_without_mismatch_values():
    row = record()
    row["tool_trace"][0]["output"] = (
        "ALL 3 training pairs: PASSED\nTRAINING_ONLY_VERIFICATION=true\n"
    )
    diagnostic = retrospective_action(row)["first_observed_training_diagnostic"]
    assert diagnostic["classification"] == "pass"
    assert diagnostic["pair_accuracy_min"] == 1.0
    assert diagnostic["pair_accuracy_mean"] == 1.0
