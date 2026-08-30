import pytest

from scripts.analyze_rma_support_causal_calibration import combine_rows, selection_audit


def _row(name: str, loss: float, query: float) -> dict:
    return {
        "result": name,
        "arm": name,
        "report": name,
        "calibration_lm_loss": loss,
        "shuffled_minus_correct": query,
        "no_read_minus_correct": query,
    }


def test_combine_rows_builds_robust_min_gap() -> None:
    correct = [_row("a", 1.0, 2.0)]
    shuffled = [_row("a", 1.3, 2.0)]
    no_read = [_row("a", 1.2, 2.0)]

    row = combine_rows(correct, shuffled, no_read)[0]

    assert row["support_shuffled_minus_correct"] == pytest.approx(0.3)
    assert row["support_no_read_minus_correct"] == pytest.approx(0.2)
    assert row["support_causal_min_gap"] == pytest.approx(0.2)


def test_selection_audit_prefers_larger_support_gap() -> None:
    rows = [
        {**_row("a", 1.0, 2.0), "support_causal_min_gap": 0.3},
        {**_row("b", 1.0, 1.0), "support_causal_min_gap": 0.1},
    ]

    audit = selection_audit(rows, "support_causal_min_gap")

    assert audit["pairwise"]["shuffled_minus_correct"]["concordance"] == 1.0
    assert audit["selected"]["shuffled_minus_correct_rank"] == 1
