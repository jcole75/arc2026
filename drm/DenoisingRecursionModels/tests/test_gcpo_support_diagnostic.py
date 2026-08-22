from __future__ import annotations

import pytest
import torch

from scripts.diagnose_gcpo_support_credit import summarize_gcpo_actions


def test_gcpo_summary_promotes_stable_edit_focused_credit() -> None:
    # Two prompts with two prompt-major augmented views each.  Every row has
    # mean-one credit and assigns more credit to cells that actually change.
    weights = torch.tensor(
        [
            [1.4, 0.6, 1.2, 0.8],
            [1.3, 0.7, 1.1, 0.9],
            [1.2, 0.8, 1.4, 0.6],
            [1.1, 0.9, 1.3, 0.7],
        ],
        dtype=torch.float32,
    )
    forward_kl = torch.tensor(
        [
            [0.20, 0.01, 0.12, 0.03],
            [0.18, 0.02, 0.10, 0.04],
            [0.11, 0.03, 0.21, 0.01],
            [0.10, 0.04, 0.19, 0.02],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([[1, 2, 3, 4]]).repeat(4, 1)
    inputs = torch.tensor([[0, 2, 0, 4]]).repeat(4, 1)
    tokens = torch.tensor([[1, 0, 3, 0]]).repeat(4, 1)

    summary = summarize_gcpo_actions(
        weights,
        forward_kl,
        tokens,
        inputs,
        labels,
        augmentation_views=2,
    )

    assert summary["row_count"] == 4
    assert summary["paired_view_count"] == 2
    assert summary["nondegenerate_row_fraction"] == pytest.approx(1.0)
    assert summary["coefficient_mean"] == pytest.approx(1.0)
    assert summary["coefficient_edit_lift"] > 0
    assert summary["paired_view_positive_edit_lift_fraction"] == pytest.approx(1.0)
    assert summary["recommend_matched_training_arm"] is True


def test_gcpo_summary_rejects_misaligned_action_tensors() -> None:
    weights = torch.ones((2, 4))
    with pytest.raises(ValueError, match="do not align"):
        summarize_gcpo_actions(
            weights,
            torch.ones((2, 3)),
            torch.ones((2, 4), dtype=torch.long),
            torch.ones((2, 4), dtype=torch.long),
            torch.ones((2, 4), dtype=torch.long),
            augmentation_views=2,
        )


def test_gcpo_summary_requires_complete_view_groups() -> None:
    values = torch.ones((3, 2))
    tokens = torch.ones((3, 2), dtype=torch.long)
    with pytest.raises(ValueError, match="do not partition"):
        summarize_gcpo_actions(
            values,
            values,
            tokens,
            tokens,
            tokens,
            augmentation_views=2,
        )
