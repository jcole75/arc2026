from pathlib import Path
import sys

try:
    from src.main_implicit_grid_search import (
        _coerce_filter_value,
        _parse_parameter_filters,
        _extract_grid_score_from_stats,
        _select_combinations_for_resume,
        _select_rows_from_report,
    )
    from src.modules.implicit_grid_reporting import (
        _extract_task_coverage_details,
        build_html_report,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.main_implicit_grid_search import _coerce_filter_value, _extract_grid_score_from_stats  # type: ignore
    from src.main_implicit_grid_search import _parse_parameter_filters  # type: ignore
    from src.main_implicit_grid_search import _select_combinations_for_resume, _select_rows_from_report  # type: ignore
    from src.modules.implicit_grid_reporting import (  # type: ignore
        _extract_task_coverage_details,
        build_html_report,
    )


def test_select_rows_from_report_handles_last_and_status_filters():
    rows = [
        {"run_id": "r1", "combination_id": 0, "base_combination_id": 0, "status": "success", "parameters_used": {"a": 1}},
        {"run_id": "r2", "combination_id": 1, "base_combination_id": 0, "status": "failed", "parameters_used": {"a": 2}},
        {"run_id": "r3", "combination_id": 2, "base_combination_id": 1, "status": "failed", "parameters_used": {"a": 3}},
    ]

    assert len(_select_rows_from_report(rows, resume_last=2, resume_run_ids=None, resume_parameter_filters={}, resume_statuses=None, resume_base_combination_ids=[], resume_indices=[])) == 2
    assert [row["run_id"] for row in _select_rows_from_report(rows, resume_last=2, resume_run_ids=None, resume_parameter_filters={}, resume_statuses=None, resume_base_combination_ids=[], resume_indices=[])] == ["r2", "r3"]
    assert [row["run_id"] for row in _select_rows_from_report(rows, resume_run_ids="r1,r3", resume_last=None, resume_parameter_filters={}, resume_statuses=None, resume_base_combination_ids=[], resume_indices=[])] == ["r1", "r3"]
    assert [row["run_id"] for row in _select_rows_from_report(rows, resume_last=None, resume_run_ids=None, resume_parameter_filters={}, resume_statuses={"failed"}, resume_base_combination_ids=[], resume_indices=[])] == ["r2", "r3"]
    assert [
        row["run_id"]
        for row in _select_rows_from_report(
            rows,
            resume_last=None,
            resume_run_ids=None,
            resume_parameter_filters={"a": 1},
            resume_statuses=None,
            resume_base_combination_ids=[],
            resume_indices=[],
        )
    ] == ["r1"]


def test_parse_parameter_filters_and_values():
    filters = _parse_parameter_filters("ensembling.use_distinct_ensemble_items=False, training.learning_rate=0.1")
    assert filters == {
        "ensembling.use_distinct_ensemble_items": False,
        "training.learning_rate": 0.1,
    }
    assert _coerce_filter_value("true") is True
    assert _coerce_filter_value("False") is False
    assert _coerce_filter_value("1") == 1
    assert _coerce_filter_value("0.25") == 0.25
    assert _coerce_filter_value("null") is None


def test_select_combinations_for_resume_reuses_matching_parameters(monkeypatch):
    from src.modules import config as cfg

    combined = [
        {
            "combination_id": 0,
            "model_settings": {"/kaggle/input/codet5_small": {"ensembling": {"use_distinct_ensemble_items": True}}},
            "augmentation_config": {"combine": {}},
            "parameters_used": {"ensembling.use_distinct_ensemble_items": True},
        },
        {
            "combination_id": 1,
            "model_settings": {"/kaggle/input/codet5_small": {"ensembling": {"use_distinct_ensemble_items": False}}},
            "augmentation_config": {"combine": {}},
            "parameters_used": {"ensembling.use_distinct_ensemble_items": False},
        },
    ]
    rows = [
        {
            "combination_id": 10,
            "base_combination_id": 0,
            "run_id": "run-0",
            "status": "failed",
            "parameters_used": {"ensembling.use_distinct_ensemble_items": True},
        },
        {
            "combination_id": 11,
            "base_combination_id": 1,
            "run_id": "run-1",
            "status": "failed",
            "parameters_used": {"ensembling.use_distinct_ensemble_items": False},
        },
    ]

    monkeypatch.setattr(cfg, "MODEL_SETTINGS", {"/kaggle/input/codet5_small": {"ensembling": {"use_distinct_ensemble_items": True}}})
    monkeypatch.setattr(cfg, "AUGMENTATION_CONFIG", {})

    replay = _select_combinations_for_resume(combined, rows)
    assert [row["combination_id"] for row in replay] == [10, 11]
    assert [row["base_combination_id"] for row in replay] == [0, 1]
    assert replay[0]["source_run_id"] == "run-0"
    assert replay[1]["source_run_id"] == "run-1"


def test_extract_grid_score_uses_attempted_stats_for_grid_reporting():
    cached_stats = {
        "attempted_tasks": 2,
        "total_tasks": 100,
        "attempted_percentage": 2.0,
        "attempted_top1_score": 0.5,
        "attempted_top2_score": 1.0,
        "attempted_top_max_score": 1.0,
        "attempted_pixel_accuracy_top1": 0.25,
        "attempted_pixel_accuracy_top2": 0.5,
        "overall_top1_score": 0.01,
        "overall_top2_score": 0.02,
        "overall_top_max_score": 0.03,
        "overall_pixel_accuracy_top1": 0.04,
        "overall_pixel_accuracy_top2": 0.05,
        "average_correct_answer_position": 1.5,
        "median_correct_answer_position": 1.0,
    }

    score = _extract_grid_score_from_stats(cached_stats)

    assert score["top1_score"] == 0.5
    assert score["top2_score"] == 1.0
    assert score["top_max_score"] == 1.0
    assert score["pixel_acc_top1"] == 0.25
    assert score["pixel_acc_top2"] == 0.5
    assert score["num_test_cases"] == 2
    assert score["attempted_tasks"] == 2
    assert score["total_tasks"] == 100
    assert score["attempted_percentage"] == 2.0
    assert score["avg_correct_position"] == 1.5
    assert score["median_correct_position"] == 1.0


def test_extract_grid_score_falls_back_to_overall_stats_when_attempted_missing():
    cached_stats = {
        "total_tasks": 100,
        "overall_top1_score": 0.01,
        "overall_top2_score": 0.02,
        "overall_top_max_score": 0.03,
        "overall_pixel_accuracy_top1": 0.04,
        "overall_pixel_accuracy_top2": 0.05,
    }

    score = _extract_grid_score_from_stats(cached_stats)

    assert score["top1_score"] == 0.01
    assert score["top2_score"] == 0.02
    assert score["top_max_score"] == 0.03
    assert score["pixel_acc_top1"] == 0.04
    assert score["pixel_acc_top2"] == 0.05
    assert score["num_test_cases"] == 100
    assert score["attempted_tasks"] == 100
    assert score["total_tasks"] == 100
    assert score["attempted_percentage"] is None


def test_build_html_report_escapes_run_title_without_shadowing_html_module():
    combinations = [
        {
            "combination_id": 0,
            "parameters_used": {"general.use_notebook_runner": True},
            "status": "success",
            "duration_sec": 1.23,
            "score": {
                "top1_score": 1.0,
                "top2_score": 1.0,
                "top_max_score": 1.0,
                "pixel_acc_top1": 1.0,
                "pixel_acc_top2": 1.0,
                "num_test_cases": 1,
                "attempted_tasks": 1,
                "loaded_tasks": 20,
                "unattempted_tasks": 19,
                "top1_solved_tasks": 1,
                "unattempted_task_ids": ["task_2", "task_3"],
                "incorrect_task_ids": ["task_2", "task_3"],
                "unattempted_task_details": [
                    {
                        "task_id": "task_2",
                        "stage": "all_parse_failed",
                        "raw_outputs": 8,
                        "parsed_outputs": 0,
                        "valid_outputs": 0,
                        "final_prediction_count": 0,
                        "samples": [
                            {
                                "stage": "parse_failed",
                                "task_key": "task_2_0",
                                "raw_text_preview": "bad raw",
                                "parsed_preview": "",
                                "decoder_preview": "{}",
                            }
                        ],
                    }
                ],
                "unattempted_reason_summary": {"no_final_prediction": 19},
                "top2_solved_tasks": 1,
                "top_max_solved_tasks": 1,
                "total_tasks": 1,
                "attempted_percentage": 100.0,
            },
            "submission_path": "/tmp/submission.json",
            "run_id": "run_123",
            "run_title": "Grid <unsafe> & check",
        }
    ]

    report_html = build_html_report("Title", "run_123", combinations, "report")

    assert "Grid &lt;unsafe&gt; &amp; check" in report_html
    assert "Grid <unsafe> & check" not in report_html
    assert "Loaded: 20" in report_html
    assert "Attempted: 1" in report_html
    assert "Unattempted: 19" in report_html
    assert "Top-1 Solved: 1" in report_html
    assert "Unattempted Reasons: no_final_prediction=19" in report_html
    assert "task_2, task_3" in report_html
    assert "Incorrect IDs (Top-2)" in report_html
    assert "Unattempted Diagnostics" in report_html
    assert "task_2" in report_html
    assert "all_parse_failed" in report_html
    assert "bad raw" in report_html
    assert "Top-2 Solved: 1" in report_html
    assert "Top-Max Solved: 1" in report_html


def test_extract_task_coverage_details_reports_unattempted_ids_and_reason_summary():
    data = {
        "task_stats": {
            "loaded_task_keys": ["task_1_0", "task_2_0", "task_3_0"],
            "loaded_challenge_ids": ["task_1", "task_2", "task_3"],
        },
        "scoring_results": {
            "task_results": [
                {
                    "task_id": "task_1",
                    "attempted": True,
                    "top1_score": 1.0,
                    "top2_score": 1.0,
                    "top_max_score": 0.5,
                    "pixel_accuracy_top2": 1.0,
                    "max_attempts_used": 2,
                },
                {
                    "task_id": "task_2",
                    "attempted": False,
                    "top1_score": 0.0,
                    "top2_score": 0.0,
                    "top_max_score": 0.0,
                    "pixel_accuracy_top2": 0.25,
                    "max_attempts_used": 5,
                },
            ],
            "vote_metadata": {
                "task_1_0": {"total_predictions": 2},
            },
        },
    }

    coverage = _extract_task_coverage_details(data)

    assert coverage["attempted_task_ids"] == ["task_1"]
    assert coverage["unattempted_task_ids"] == ["task_2", "task_3"]
    assert coverage["incorrect_task_ids"] == ["task_2", "task_3"]
    assert coverage["top1_solved_tasks"] == 1
    assert coverage["top2_solved_tasks"] == 1
    assert coverage["top_max_solved_tasks"] == 0
    assert coverage["top1_solved_task_ids"] == ["task_1"]
    assert coverage["top2_solved_task_ids"] == ["task_1"]
    assert coverage["top_max_solved_task_ids"] == []
    assert coverage["top1_incorrect_task_ids"] == ["task_2", "task_3"]
    assert coverage["top2_incorrect_task_ids"] == ["task_2", "task_3"]
    assert coverage["top_max_incorrect_task_ids"] == ["task_1", "task_2", "task_3"]
    assert coverage["unattempted_reason_summary"] == {
        "missing_task_result": 1,
        "no_final_prediction": 1,
    }
    assert coverage["unattempted_task_details"] == [
        {
            "task_id": "task_2",
            "max_attempts_used": 5,
            "pixel_accuracy_top2": 0.25,
            "reason": "no_final_prediction",
            "vote_metadata_present": False,
        },
        {
            "task_id": "task_3",
            "reason": "missing_task_result",
            "vote_metadata_present": False,
        },
    ]
