import pytest

from scripts.report_opencode_c15_multi_only_preserve_current_20260915 import (
    common_task_comparison,
    output_coverage,
)


def run(rows):
    return {"task_rows": rows}


def test_common_task_comparison_keeps_full_shared_output_denominator():
    ids = [f"t{i}" for i in range(12)]
    treatment = run({
        task_id: {"query_count": 3 if i == 0 else 2, "complete": i < 5,
                  "top2_hits": 3 if i == 0 else (2 if i == 1 else 0)}
        for i, task_id in enumerate(ids)
    })
    source = run({
        task_id: {"query_count": 3 if i == 0 else 2, "complete": i < 4,
                  "top2_hits": 2 if i == 0 else (1 if i == 2 else 0)}
        for i, task_id in enumerate(ids)
    })
    result = common_task_comparison(treatment, source, ids)
    assert result["query_count"] == 25
    assert result["treatment_top2_correct_outputs"] == 5
    assert result["source_top2_correct_outputs"] == 3
    assert result["treatment_complete_tasks"] == 5
    assert result["source_complete_tasks"] == 4


def test_common_task_comparison_rejects_query_mismatch():
    ids = [f"t{i}" for i in range(12)]
    left = {task_id: {"query_count": 2, "complete": False} for task_id in ids}
    right = {task_id: {"query_count": 2, "complete": False} for task_id in ids}
    right["t0"]["query_count"] = 3
    with pytest.raises(RuntimeError, match="query-count mismatch"):
        common_task_comparison(run(left), run(right), ids)


def test_output_coverage_keeps_censored_outputs_and_largest_contributor():
    value = {
        "query_count": 7,
        "top1_correct_outputs": 2,
        "top2_correct_outputs": 3,
        "top1_fully_solved_tasks": 1,
        "top2_fully_solved_tasks": 1,
        "task_rows": {
            "a": {"query_count": 3, "complete": True, "top2_hits": 2},
            "b": {"query_count": 2, "complete": True, "top2_hits": 1},
            "c": {"query_count": 2, "complete": False, "top2_hits": 0},
        },
    }
    result = output_coverage(value)
    assert result["returned_outputs"] == 5
    assert result["censored_outputs"] == 2
    assert result["top2_fraction_of_all_outputs"] == pytest.approx(3 / 7)
    assert result["top2_fraction_of_returned_outputs"] == pytest.approx(3 / 5)
    assert result["largest_top2_task_contributor"] == {"task_id": "a", "top2_hits": 2}
    assert result["top2_correct_outputs_after_removing_largest_contributor"] == 1
