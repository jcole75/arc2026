from __future__ import annotations

import sys
from pathlib import Path

try:
    from src.modules.scoring import (
        _grid_mismatch_positions,
        _item_results_by_task,
        _prediction_grid_html,
        _select_task_focus_item_index,
        _task_report_sort_key,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.scoring import (  # type: ignore
        _grid_mismatch_positions,
        _item_results_by_task,
        _prediction_grid_html,
        _select_task_focus_item_index,
        _task_report_sort_key,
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
