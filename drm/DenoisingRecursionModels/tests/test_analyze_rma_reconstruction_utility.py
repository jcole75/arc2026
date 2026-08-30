import pytest

from scripts.analyze_rma_reconstruction_utility import (
    parse_logged_losses,
    summarize_rows,
)


def test_parse_logged_losses_ignores_non_step_lines() -> None:
    text = """
[finetune] setup lm_loss=9
[finetune] set=all step=25/100 lm_loss=0.25 accuracy=0.9
[finetune] set=all step=50/100 lm_loss=1.5e-1 accuracy=0.95
"""
    assert parse_logged_losses(text) == [0.25, 0.15]


def test_summarize_rows_reports_rank_and_linear_correlations() -> None:
    rows = [
        {
            "train_final_lm_loss": value,
            "train_tail4_lm_loss": value,
            "train_final_exact_accuracy": 1 - value,
            "shuffled_minus_correct": -value,
            "no_read_minus_correct": -2 * value,
        }
        for value in (1.0, 2.0, 4.0, 8.0)
    ]

    summary = summarize_rows(rows)

    assert summary["cells"] == 4
    assert summary["correlations"]["train_final_lm_loss"][
        "shuffled_minus_correct"
    ]["pearson"] == pytest.approx(-1.0)
    assert summary["correlations"]["train_tail4_lm_loss"][
        "no_read_minus_correct"
    ]["spearman"] == pytest.approx(-1.0)
    assert summary["correlations"]["train_tail4_lm_loss"][
        "no_read_minus_correct"
    ]["leave_one_out_spearman_range"] == pytest.approx([-1.0, -1.0])
    assert summary["correlations"]["train_final_exact_accuracy"][
        "shuffled_minus_correct"
    ]["spearman"] == pytest.approx(1.0)
