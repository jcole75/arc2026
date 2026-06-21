from pathlib import Path
import types
import sys

sys.modules.setdefault("joblib", types.ModuleType("joblib"))

try:
    from src.modules.pipeline_orchestrator import _build_task_coverage_details
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.pipeline_orchestrator import _build_task_coverage_details  # type: ignore


def test_build_task_coverage_details_classifies_drop_stages_and_keeps_samples():
    loaded_task_keys = ["task_1_0", "task_2_0", "task_3_0", "task_4_0"]
    aggregated_predictions = {
        "task_1_0": [[[1]]],
        "task_2_0": [],
        "task_3_0": [],
        "task_4_0": [],
    }
    task_postprocess_debug = {
        "task_1_0": {
            "challenge_id": "task_1",
            "raw_outputs": 2,
            "parsed_outputs": 2,
            "valid_outputs": 1,
            "zero_length_outputs": 0,
            "parse_failed_outputs": 0,
            "invalid_decoded_outputs": 1,
            "samples": [],
        },
        "task_2_0": {
            "challenge_id": "task_2",
            "raw_outputs": 3,
            "parsed_outputs": 0,
            "valid_outputs": 0,
            "zero_length_outputs": 1,
            "parse_failed_outputs": 3,
            "invalid_decoded_outputs": 0,
            "samples": [{"stage": "parse_failed", "raw_text_preview": "oops"}],
        },
        "task_3_0": {
            "challenge_id": "task_3",
            "raw_outputs": 4,
            "parsed_outputs": 4,
            "valid_outputs": 0,
            "zero_length_outputs": 0,
            "parse_failed_outputs": 0,
            "invalid_decoded_outputs": 4,
            "samples": [{"stage": "invalid_decoded", "raw_text_preview": "grid"}],
        },
        "task_4_0": {
            "challenge_id": "task_4",
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
            "zero_length_outputs": 0,
            "parse_failed_outputs": 0,
            "invalid_decoded_outputs": 0,
            "notebook_written_prediction_files": 2,
            "notebook_decoded_prediction_groups": 0,
            "samples": [],
        },
    }
    scoring_result = {
        "task_results": [
            {"task_id": "task_1", "attempted": True, "top1_score": 1.0, "top2_score": 1.0, "top_max_score": 0.0},
            {"task_id": "task_2", "attempted": False, "top1_score": 0.0, "top2_score": 0.0, "top_max_score": 0.0},
            {"task_id": "task_3", "attempted": False, "top1_score": 0.0, "top2_score": 0.0, "top_max_score": 0.0},
            {"task_id": "task_4", "attempted": False, "top1_score": 0.0, "top2_score": 0.0, "top_max_score": 0.0},
        ],
        "vote_metadata": {"task_1_0": {"total_predictions": 1}},
    }

    coverage = _build_task_coverage_details(
        loaded_task_keys,
        aggregated_predictions,
        task_postprocess_debug,
        scoring_result,
    )

    assert coverage["attempted_task_ids"] == ["task_1"]
    assert coverage["unattempted_task_ids"] == ["task_2", "task_3", "task_4"]
    assert coverage["incorrect_task_ids"] == ["task_2", "task_3", "task_4"]
    assert coverage["top1_solved_tasks"] == 1
    assert coverage["top2_solved_tasks"] == 1
    assert coverage["top_max_solved_tasks"] == 0
    assert coverage["unattempted_reason_summary"] == {
        "all_parse_failed": 1,
        "no_notebook_decoded_output": 1,
        "no_valid_prediction": 1,
    }
    details = {item["task_id"]: item for item in coverage["unattempted_task_details"]}
    assert details["task_2"]["stage"] == "all_parse_failed"
    assert details["task_2"]["raw_outputs"] == 3
    assert details["task_2"]["parse_failed_outputs"] == 3
    assert details["task_2"]["samples"] == [
        {"stage": "parse_failed", "raw_text_preview": "oops", "task_key": "task_2_0"}
    ]
    assert details["task_3"]["stage"] == "no_valid_prediction"
    assert details["task_3"]["parsed_outputs"] == 4
    assert details["task_3"]["invalid_decoded_outputs"] == 4
    assert details["task_4"]["stage"] == "no_notebook_decoded_output"
    assert details["task_4"]["notebook_written_prediction_files"] == 2
    assert details["task_4"]["notebook_decoded_prediction_groups"] == 0


def test_build_task_coverage_details_reports_item_timeouts():
    loaded_task_keys = ["task_1_0", "task_2_0"]
    aggregated_predictions = {"task_1_0": [[[1]]], "task_2_0": []}
    task_postprocess_debug = {
        "task_2_0": {
            "challenge_id": "task_2",
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
            "notebook_timed_out": True,
            "timeout_reason": "puzzle_timeout",
            "timeout_elapsed_seconds": 1204.5,
        }
    }
    scoring_result = {
        "task_results": [
            {"task_id": "task_1", "attempted": True, "top1_score": 1.0, "top2_score": 1.0, "top_max_score": 1.0},
            {"task_id": "task_2", "attempted": False, "top1_score": 0.0, "top2_score": 0.0, "top_max_score": 0.0},
        ],
        "item_results": [
            {"task_id": "task_1", "item_index": 0, "attempted": True},
            {"task_id": "task_2", "item_index": 0, "attempted": False},
        ],
    }

    coverage = _build_task_coverage_details(
        loaded_task_keys,
        aggregated_predictions,
        task_postprocess_debug,
        scoring_result,
    )

    assert coverage["unattempted_item_reason_summary"] == {"timed_out": 1}
    assert coverage["timed_out_item_ids"] == ["task_2_0"]
    assert coverage["per_item"]["task_2_0"]["stage"] == "timed_out"
    assert coverage["per_item"]["task_2_0"]["timeout_reason"] == "puzzle_timeout"
