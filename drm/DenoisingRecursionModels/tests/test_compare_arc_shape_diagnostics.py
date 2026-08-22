import pytest
from scripts.compare_arc_shape_diagnostics import compare


def _report(rows: list[tuple[str, int, bool, float, tuple[int, int]]]) -> dict:
    return {
        "rows": [
            {
                "task_group": "group",
                "task_id": task,
                "query_index": query,
                "any_shape_correct": shape,
                "best_aligned_cell_accuracy": cell,
                "attempts": [{"shape": list(attempt_shape)}],
            }
            for task, query, shape, cell, attempt_shape in rows
        ]
    }


def test_paired_shape_comparison_preserves_task_clusters() -> None:
    source = _report(
        [
            ("a", 0, False, 0.0, (30, 30)),
            ("a", 1, False, 0.2, (30, 30)),
            ("b", 0, True, 0.8, (2, 2)),
        ]
    )
    treatment = _report(
        [
            ("a", 0, True, 0.7, (3, 3)),
            ("a", 1, True, 0.6, (4, 4)),
            ("b", 0, True, 0.9, (2, 2)),
        ]
    )

    result = compare(source, treatment, bootstrap_samples=200, seed=7)
    overall = result["groups"]["all"]
    assert overall["task_count"] == 2
    assert overall["query_count"] == 3
    assert overall["shape_transitions"] == {
        "gain": 2,
        "loss": 0,
        "both_wrong": 0,
        "both_correct": 1,
    }
    assert overall["shape_coverage"]["delta"] == pytest.approx(2 / 3)
    assert overall["best_shape_aligned_cell_accuracy"]["delta"] == pytest.approx(
        0.4
    )
    assert overall["full_canvas_attempt_fraction"]["delta"] == pytest.approx(-2 / 3)
    assert result["bootstrap"]["unit"] == "whole ARC task"
