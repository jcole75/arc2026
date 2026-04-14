from pathlib import Path
import sys

try:
    from src.main_implicit_grid_search import _extract_grid_score_from_stats
    from src.modules.implicit_grid_reporting import (
        _extract_task_coverage_details,
        build_html_report,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.main_implicit_grid_search import _extract_grid_score_from_stats  # type: ignore
    from src.modules.implicit_grid_reporting import (  # type: ignore
        _extract_task_coverage_details,
        build_html_report,
    )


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
