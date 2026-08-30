import pytest

from scripts.analyze_rma_calibration_panel import seed_cohort, selection_audit


def test_selection_audit_reports_concordance_and_selected_rank() -> None:
    rows = [
        {
            "result": "rma_seed42_a",
            "arm": "a",
            "split": 1,
            "calibration_lm_loss": 1.0,
            "shuffled_minus_correct": 3.0,
            "no_read_minus_correct": 0.0,
        },
        {
            "result": "rma_seed42_b",
            "arm": "b",
            "split": 1,
            "calibration_lm_loss": 2.0,
            "shuffled_minus_correct": 2.0,
            "no_read_minus_correct": 2.0,
        },
        {
            "result": "rma_seed42_c",
            "arm": "c",
            "split": 1,
            "calibration_lm_loss": 3.0,
            "shuffled_minus_correct": 1.0,
            "no_read_minus_correct": 1.0,
        },
    ]

    audit = selection_audit(rows)

    assert audit["pairwise"]["shuffled_minus_correct"]["concordance"] == 1.0
    assert audit["pairwise"]["no_read_minus_correct"]["concordance"] == pytest.approx(1 / 3)
    assert audit["selected"]["shuffled_minus_correct_rank"] == 1
    assert audit["selected"]["no_read_minus_correct_rank"] == 3
    assert seed_cohort(rows[0]) == "split1_seed42"
