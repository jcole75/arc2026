import torch

from models.losses import (
    arc_grid_shape_match,
    padding_reconstruction_loss,
    stablemax_cross_entropy,
    weighted_token_loss,
)


def test_eos_weight_changes_relative_valid_token_contribution() -> None:
    logits = torch.tensor(
        [[[0.0, -2.0, 2.0], [0.0, -2.0, 2.0]]], dtype=torch.float32
    )
    labels = torch.tensor([[1, 2]])
    valid = torch.ones_like(labels, dtype=torch.bool)
    ordinary, ordinary_divisor = weighted_token_loss(
        stablemax_cross_entropy,
        logits,
        labels,
        valid,
        eos_loss_weight=1.0,
    )
    weighted, weighted_divisor = weighted_token_loss(
        stablemax_cross_entropy,
        logits,
        labels,
        valid,
        eos_loss_weight=4.0,
    )
    assert ordinary_divisor.item() == 2
    assert weighted_divisor.item() == 5
    assert weighted.item() > ordinary.item()


def test_padding_reconstruction_targets_token_zero_only_on_padding() -> None:
    logits = torch.tensor(
        [[[4.0, 0.0], [0.0, 4.0], [4.0, 0.0]]], dtype=torch.float32
    )
    padding_mask = torch.tensor([[True, False, True]])
    loss = padding_reconstruction_loss(
        stablemax_cross_entropy,
        logits,
        padding_mask,
    )
    assert loss.shape == (1,)
    assert loss.item() < 0.2


def test_arc_grid_shape_match_is_translation_invariant() -> None:
    labels = torch.full((2, 16), -100)
    predictions = torch.zeros((2, 16), dtype=torch.long)
    label_canvas = labels.view(2, 4, 4)
    prediction_canvas = predictions.view(2, 4, 4)

    label_canvas[0, 0:2, 1:4] = 2
    prediction_canvas[0, 2:4, 0:3] = 7
    label_canvas[1, 0:2, 0:2] = 2
    prediction_canvas[1, 0:3, 0:2] = 7

    assert arc_grid_shape_match(predictions, labels).tolist() == [True, False]
