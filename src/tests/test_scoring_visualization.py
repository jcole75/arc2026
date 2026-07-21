from __future__ import annotations

import sys
from pathlib import Path

try:
    from src.modules.scoring import (
        _grid_mismatch_positions,
        _item_results_by_task,
        _leaderboard_rows_from_grid_report,
        _prediction_grid_html,
        _select_task_focus_item_index,
        _task_report_sort_key,
        generate_html_report,
        generate_leaderboard_html,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.scoring import (  # type: ignore
        _grid_mismatch_positions,
        _item_results_by_task,
        _leaderboard_rows_from_grid_report,
        _prediction_grid_html,
        _select_task_focus_item_index,
        _task_report_sort_key,
        generate_html_report,
        generate_leaderboard_html,
    )


def test_grid_mismatch_positions_marks_same_shape_value_errors():
    assert _grid_mismatch_positions([[1, 2], [3, 4]], [[1, 9], [3, 4]]) == [(0, 1)]


def test_grid_mismatch_positions_marks_missing_prediction_cells():
    pred = [[1, 2]]
    correct = [[1, 2, 3], [4, 5, 6]]

    assert _grid_mismatch_positions(pred, correct) == [(0, 2), (1, 0), (1, 1), (1, 2)]


def test_grid_mismatch_positions_marks_extra_prediction_cells():
    pred = [[1, 2, 3], [4, 5, 6]]
    correct = [[1, 2]]

    assert _grid_mismatch_positions(pred, correct) == [(0, 2), (1, 0), (1, 1), (1, 2)]


def test_task_focus_item_prefers_later_top2_hit():
    scoring_results = {
        "item_results": [
            {
                "task_id": "b6f77b65",
                "item_index": 0,
                "top1_score": 0.0,
                "top2_score": 0.0,
                "top_max_score": 0.0,
                "pixel_accuracy_top1": 0.82,
                "pixel_accuracy_top2": 0.84,
                "attempted": True,
            },
            {
                "task_id": "b6f77b65",
                "item_index": 1,
                "top1_score": 0.0,
                "top2_score": 1.0,
                "top_max_score": 1.0,
                "pixel_accuracy_top1": 0.90,
                "pixel_accuracy_top2": 1.0,
                "attempted": True,
            },
            {
                "task_id": "b6f77b65",
                "item_index": 2,
                "top1_score": 0.0,
                "top2_score": 0.0,
                "top_max_score": 0.0,
                "pixel_accuracy_top1": 0.95,
                "pixel_accuracy_top2": 0.96,
                "attempted": True,
            },
        ]
    }

    rows_by_task = _item_results_by_task(scoring_results)

    assert _select_task_focus_item_index({"task_id": "b6f77b65"}, rows_by_task) == 1


def test_task_report_sort_prefers_top2_before_topmax():
    topmax_only = {
        "attempted": True,
        "top2_score": 0.0,
        "pixel_accuracy_top2": 0.99,
        "top1_score": 0.0,
        "top_max_score": 1.0,
    }
    top2_hit = {
        "attempted": True,
        "top2_score": 0.5,
        "pixel_accuracy_top2": 0.50,
        "top1_score": 0.0,
        "top_max_score": 0.5,
    }

    assert sorted([topmax_only, top2_hit], key=_task_report_sort_key) == [top2_hit, topmax_only]


def test_prediction_grid_html_renders_color_cells_and_wrong_marker():
    html = _prediction_grid_html([[1, 0], [2, 2]], [[1, 1], [2, 2]])

    assert "mini-arc-grid" in html
    assert "mini-arc-cell wrong" in html
    assert "#1f77b4" in html


def _minimal_scoring_stats() -> dict:
    stats = {
        "total_tasks": 1,
        "total_items": 1,
        "attempted_tasks": 1,
        "attempted_items": 1,
        "attempted_percentage": 100.0,
        "attempted_item_percentage": 100.0,
        "attempted_top1_score": 1.0,
        "attempted_top2_score": 1.0,
        "attempted_top_max_score": 1.0,
        "attempted_max_attempts_avg": 1.0,
        "attempted_item_top1_score": 1.0,
        "attempted_item_top2_score": 1.0,
        "attempted_item_top_max_score": 1.0,
        "attempted_item_max_attempts_avg": 1.0,
        "overall_top1_score": 1.0,
        "overall_top2_score": 1.0,
        "overall_top_max_score": 1.0,
        "overall_max_attempts_avg": 1.0,
        "overall_item_top1_score": 1.0,
        "overall_item_top2_score": 1.0,
        "overall_item_top_max_score": 1.0,
        "overall_item_max_attempts_avg": 1.0,
    }
    for prefix in ("attempted", "overall"):
        for idx in range(1, 6):
            stats[f"{prefix}_pixel_accuracy_top{idx}"] = 1.0
    return stats


def test_html_report_embeds_browser_task_data_without_pngs(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_DISABLE_LEADERBOARD", "1")
    challenges_path = tmp_path / "sample_challenges.json"
    solutions_path = tmp_path / "sample_solutions.json"
    submission_path = tmp_path / "submission.json"
    output_dir = tmp_path / "report"
    challenges_path.write_text(
        '{"task_a":{"train":[{"input":[[1]],"output":[[2]]}],"test":[{"input":[[3]]}]}}',
        encoding="utf-8",
    )
    solutions_path.write_text('{"task_a":[[[4]]]}', encoding="utf-8")
    submission_path.write_text('{"task_a":[{"attempt_1":[[4]],"attempt_2":[[3]]}]}', encoding="utf-8")
    scoring_results = {
        "overall_stats": _minimal_scoring_stats(),
        "position_stats": {},
        "task_results": [
            {
                "task_id": "task_a",
                "pixel_accuracy_top1": 1.0,
                "pixel_accuracy_top2": 1.0,
                "top1_score": 1.0,
                "top2_score": 1.0,
                "attempted": True,
            }
        ],
        "item_results": [],
        "vote_metadata": {},
    }

    report_path = generate_html_report(
        scoring_results,
        str(challenges_path),
        str(submission_path),
        str(output_dir),
        top_n=1,
    )

    assert report_path is not None
    html = Path(report_path).read_text(encoding="utf-8")
    assert "arc-task-data" in html
    assert "arc-task-canvas" in html
    assert "Rendered in the browser" in html
    assert "rank_1_task_task_a.png" not in html
    assert not list(output_dir.glob("rank_*_task_*.png"))


def test_leaderboard_rows_from_grid_report_and_html_filters(tmp_path):
    rows = _leaderboard_rows_from_grid_report(
        {
            "title": "T5Gemma ARC2 holdout30 eval",
            "run_id": "grid_1",
            "generated": "2026-07-06T12:00:00",
            "combinations": [
                {
                    "combination_id": 0,
                    "run_title": "t5gemma_combo0",
                    "status": "success",
                    "duration_sec": 12.5,
                    "score": {
                        "top1_score": 0.1,
                        "top2_score": 0.2,
                        "top_max_score": 0.3,
                        "pixel_acc_top2": 0.8,
                        "attempted_tasks": 30,
                        "total_tasks": 30,
                    },
                }
            ],
        },
        "test_reports/t5gemma_arc2_30.json",
    )

    assert rows[0]["dataset"] == "ARC 2 holdout 30"
    assert rows[0]["top2"] == 0.2

    path = generate_leaderboard_html(rows, str(tmp_path))
    assert path is not None
    html = Path(path).read_text(encoding="utf-8")
    assert "leaderboard-model-filter" in html
    assert "leaderboard-dataset-filter" in html
    assert "leaderboard-sort-1" in html
    assert "Date/Time" in html
    assert ">Items<" in html
    assert "ARC 2 holdout 30" in html


def test_html_report_keeps_checkpoint_series_out_of_run_details(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_DISABLE_LEADERBOARD", "1")
    import src.modules.scoring as scoring_module

    monkeypatch.setattr(
        scoring_module,
        "load_leaderboard_result_rows",
        lambda *_args, **_kwargs: [
            {
                "status": "success",
                "title": "t5gemma2 checkpoint step1387500",
                "source_path": "test_reports/t5gemma2_checkpoint_step1387500.json",
                "top1": 0.1,
                "top2": 0.2,
                "top_max": 0.3,
                "pixel_top2": 0.8,
                "task_attempted": 30,
                "task_total": 30,
            }
        ],
    )

    challenges_path = tmp_path / "sample_challenges.json"
    solutions_path = tmp_path / "sample_solutions.json"
    submission_path = tmp_path / "submission.json"
    output_dir = tmp_path / "report"
    challenges_path.write_text(
        '{"task_a":{"train":[{"input":[[1]],"output":[[2]]}],"test":[{"input":[[3]]}]}}',
        encoding="utf-8",
    )
    solutions_path.write_text('{"task_a":[[[4]]]}', encoding="utf-8")
    submission_path.write_text('{"task_a":[{"attempt_1":[[4]],"attempt_2":[[3]]}]}', encoding="utf-8")

    report_path = generate_html_report(
        {
            "overall_stats": _minimal_scoring_stats(),
            "position_stats": {},
            "task_results": [
                {
                    "task_id": "task_a",
                    "pixel_accuracy_top1": 1.0,
                    "pixel_accuracy_top2": 1.0,
                    "top1_score": 1.0,
                    "top2_score": 1.0,
                    "attempted": True,
                }
            ],
            "item_results": [],
            "vote_metadata": {},
        },
        str(challenges_path),
        str(submission_path),
        str(output_dir),
        top_n=1,
        run_log_data={
            "models": [
                {
                    "model_basename": "current-model",
                    "runs": [
                        {
                            "run_number": 1,
                            "duration": 1.0,
                            "final_score": 1.0,
                            "final_solved": 1,
                            "total_tasks": 1,
                            "active_tasks_after": 0,
                            "ttt_items": 2,
                            "inference_items": 3,
                        }
                    ],
                }
            ]
        },
    )

    html = Path(report_path).read_text(encoding="utf-8")
    assert "Checkpoint Evaluation Results" not in html
    assert "Run Progress Summary" in html
    assert "Model current-model Run 1" in html
