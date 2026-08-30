from __future__ import annotations

import pytest
import torch

from scripts.analyze_rma_arc1_paired_losses import paired_loss_summary


def test_paired_loss_summary_reports_task_level_alignment() -> None:
    correct = torch.tensor([99.0, 1.0, 2.0, 4.0, 3.0])
    shuffled = torch.tensor([0.0, 1.5, 2.5, 3.0, 4.0])
    identifiers = torch.tensor([0, 1, 1, 2, 2])
    names = ["<blank>", "suite::a", "suite::b"]

    summary = paired_loss_summary(
        correct,
        shuffled,
        identifiers,
        names,
        bootstrap_samples=1_000,
        seed=3,
    )

    assert summary["rows"] == 4
    assert summary["tasks"] == 2
    assert summary["shuffled_minus_correct"] == pytest.approx(0.25)
    assert summary["fraction_rows_correct_better"] == pytest.approx(0.75)
    assert summary["tasks_correct_better"] == 1
    assert summary["by_task"]["a"]["shuffled_minus_correct"] == pytest.approx(0.5)
    assert summary["by_task"]["b"]["shuffled_minus_correct"] == pytest.approx(0.0)


def test_paired_loss_summary_rejects_unpaired_rows() -> None:
    with pytest.raises(ValueError, match="matching one-dimensional"):
        paired_loss_summary(
            torch.zeros(2),
            torch.zeros(3),
            torch.zeros(2, dtype=torch.long),
            ["blank"],
        )
