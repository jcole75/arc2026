"""A compact target-independent query change-map objective.

The predictor consumes only the padded query input and an optional task vector.
Gold output tokens are accepted only by ``change_map_loss`` to construct the
training target; they never enter the predictor.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .feature_heads import GridFeatureContextEncoder


class ChangeMapTargets(NamedTuple):
    changed: torch.Tensor
    valid: torch.Tensor
    aligned: torch.Tensor


def aligned_change_targets(
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> ChangeMapTargets:
    """Build change targets only for aligned same-canvas input/output grids."""
    if inputs.shape != labels.shape or inputs.ndim != 2:
        raise ValueError("inputs and labels must have matching [batch, sequence] shapes")
    input_cells = (inputs >= 2) & (inputs <= 11)
    output_cells = (labels >= 2) & (labels <= 11)
    aligned = (input_cells == output_cells).all(dim=1)
    valid = output_cells & aligned.unsqueeze(1)
    changed = (inputs != labels) & valid
    return ChangeMapTargets(changed=changed, valid=valid, aligned=aligned)


class TargetIndependentChangeMap(nn.Module):
    """Predict an aligned edit mask without reading query labels/decode state."""

    def __init__(
        self,
        *,
        vocab_size: int,
        task_dim: int,
        channels: int = 64,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.context = GridFeatureContextEncoder(
            vocab_size=vocab_size,
            puzzle_dim=task_dim,
            channels=channels,
            num_blocks=num_blocks,
        )
        self.head = nn.Linear(channels, 1)

    def forward(
        self,
        query_inputs: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> torch.Tensor:
        valid = (query_inputs >= 2) & (query_inputs <= 11)
        context_dtype = self.context.token_embedding.weight.dtype
        _global_context, spatial_context = self.context(
            query_inputs,
            valid,
            task_vector.to(context_dtype),
        )
        return self.head(spatial_context).squeeze(-1).flatten(1).to(torch.float32)


def change_map_loss(
    logits: torch.Tensor,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return balanced BCE+Dice loss and detached diagnostics."""
    targets = aligned_change_targets(inputs, labels)
    if logits.shape != inputs.shape:
        raise ValueError(
            f"logits must match input shape {tuple(inputs.shape)}, got {tuple(logits.shape)}"
        )
    valid_f = targets.valid.to(logits.dtype)
    target_f = targets.changed.to(logits.dtype)
    valid_count = valid_f.sum()

    bce = F.binary_cross_entropy_with_logits(
        logits,
        target_f,
        reduction="none",
    )
    bce_loss = (bce * valid_f).sum() / valid_count.clamp_min(1.0)

    probabilities = torch.sigmoid(logits) * valid_f
    target_masked = target_f * valid_f
    intersection = (probabilities * target_masked).sum(dim=1)
    denominator = probabilities.sum(dim=1) + target_masked.sum(dim=1)
    per_item_dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    aligned_count = targets.aligned.sum()
    dice_loss = (
        per_item_dice * targets.aligned.to(per_item_dice.dtype)
    ).sum() / aligned_count.clamp_min(1)
    loss = bce_loss + dice_loss

    with torch.no_grad():
        decisions = logits >= 0
        correct = ((decisions == targets.changed) & targets.valid).sum()
        accuracy = correct.to(torch.float32) / valid_count.clamp_min(1.0)
        changed_fraction = target_f.sum() / valid_count.clamp_min(1.0)
    diagnostics = {
        "change_map_bce": bce_loss.detach(),
        "change_map_dice": dice_loss.detach(),
        "change_map_aligned_fraction": targets.aligned.to(torch.float32).mean(),
        "change_map_valid_cells": valid_count.detach(),
        "change_map_accuracy": accuracy.detach(),
        "change_map_changed_fraction": changed_fraction.detach(),
    }
    return loss, diagnostics
