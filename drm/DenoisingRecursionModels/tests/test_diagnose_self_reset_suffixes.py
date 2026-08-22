from __future__ import annotations

import pytest
import torch

from models.losses import IGNORE_LABEL_ID
from scripts.diagnose_self_reset_suffixes import _arm_summary


def test_arm_summary_reports_mixed_exact_coverage_and_real_action_compute() -> None:
    labels = torch.full((2, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[:, 0] = 2
    predictions = torch.zeros(2, 8, 900, dtype=torch.long)
    predictions[0, 0, 0] = 2

    summary = _arm_summary(
        predictions,
        labels,
        action_steps=torch.tensor([128, 96]),
        suffix_start=4,
    )

    assert summary["candidate_exact_fraction"] == pytest.approx(1 / 16)
    assert summary["pass_at_1_support"] == pytest.approx(0.5)
    assert summary["pass_at_max_support"] == pytest.approx(0.5)
    assert summary["mixed_outcome_fraction"] == pytest.approx(0.5)
    assert summary["all_wrong_fraction"] == pytest.approx(0.5)
    assert summary["suffix_exact_fraction"] == 0.0
    assert summary["mean_candidate_action_steps_per_prompt"] == 112.0
    assert summary["total_candidate_action_steps"] == 224
