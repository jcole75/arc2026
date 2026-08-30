import pytest

from scripts.analyze_rma_seed_stability import compare_paired_branches


def test_compare_paired_branches_reports_task_gap_stability() -> None:
    first = {
        "by_task": {
            "a": {"shuffled_minus_correct": 1.0},
            "b": {"shuffled_minus_correct": -1.0},
        }
    }
    second = {
        "by_task": {
            "a": {"shuffled_minus_correct": 2.0},
            "b": {"shuffled_minus_correct": -2.0},
        }
    }

    result = compare_paired_branches(first, second)

    assert result["pearson_task_gap"] == pytest.approx(1.0)
    assert result["spearman_task_gap"] == pytest.approx(1.0)
    assert result["sign_agreement_fraction"] == pytest.approx(1.0)
    assert result["mean_absolute_gap_difference"] == pytest.approx(1.0)
    assert result["mean_gap"] == pytest.approx({"first": 0.0, "second": 0.0})
    assert result["largest_absolute_task_share"] == pytest.approx(
        {"first": 0.5, "second": 0.5}
    )
    assert result["leave_one_task_out_pearson"]["minimum"] is None
    assert result["leave_one_task_out_pearson"]["by_removed_task"] == {
        "a": None,
        "b": None,
    }


def test_compare_paired_branches_reports_leave_one_task_out_leverage() -> None:
    first = {
        "by_task": {
            "a": {"shuffled_minus_correct": 1.0},
            "b": {"shuffled_minus_correct": 2.0},
            "c": {"shuffled_minus_correct": 3.0},
            "outlier": {"shuffled_minus_correct": 20.0},
        }
    }
    second = {
        "by_task": {
            "a": {"shuffled_minus_correct": 1.0},
            "b": {"shuffled_minus_correct": 2.0},
            "c": {"shuffled_minus_correct": 3.0},
            "outlier": {"shuffled_minus_correct": -20.0},
        }
    }

    result = compare_paired_branches(first, second)

    assert result["spearman_task_gap"] == pytest.approx(-0.2)
    assert result["leave_one_task_out_pearson"]["maximum"] == pytest.approx(1.0)
    assert (
        result["leave_one_task_out_pearson"]["maximum_when_removing"]
        == "outlier"
    )
