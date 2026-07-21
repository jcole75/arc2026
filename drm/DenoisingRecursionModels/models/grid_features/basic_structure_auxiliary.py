"""Target-independent basic ARC structure prediction.

The predictor reads only the padded query input and support-derived task
vector. Gold labels are used exclusively to construct loss targets.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .change_map_auxiliary import change_map_loss
from .feature_heads import GridFeatureContextEncoder, GridFeatureHeads

GRID_SIDE = 30
NUM_COLORS = 10


class TargetIndependentBasicStructure(nn.Module):
    """Predict cheap output-structure families without decode-state access."""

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
        self.heads = GridFeatureHeads(context_dim=channels, dropout=0.0)

    def forward(
        self,
        query_inputs: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        valid = (query_inputs >= 2) & (query_inputs <= 11)
        context_dtype = self.context.token_embedding.weight.dtype
        global_context, spatial_context = self.context(
            query_inputs,
            valid,
            task_vector.to(context_dtype),
        )
        return self.heads(global_context, spatial_context)


def basic_structure_targets(
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Construct GPU-native targets for the first four feature stages."""
    if inputs.shape != labels.shape or inputs.ndim != 2:
        raise ValueError("inputs and labels must have matching [batch, sequence] shapes")
    if inputs.shape[1] != GRID_SIDE * GRID_SIDE:
        raise ValueError(f"expected {GRID_SIDE * GRID_SIDE} cells")

    batch_size = labels.shape[0]
    input_valid = (inputs >= 2) & (inputs <= 11)
    output_valid = (labels >= 2) & (labels <= 11)
    input_grid_valid = input_valid.view(batch_size, GRID_SIDE, GRID_SIDE)
    output_grid_valid = output_valid.view(batch_size, GRID_SIDE, GRID_SIDE)

    input_rows = input_grid_valid.any(dim=2)
    input_columns = input_grid_valid.any(dim=1)
    output_rows = output_grid_valid.any(dim=2)
    output_columns = output_grid_valid.any(dim=1)
    output_height = output_rows.sum(dim=1)
    output_width = output_columns.sum(dim=1)
    same_size = (input_rows.sum(dim=1) == output_height) & (
        input_columns.sum(dim=1) == output_width
    )

    output_colors = (labels - 2).clamp(min=0, max=NUM_COLORS - 1).long()
    output_one_hot = F.one_hot(
        output_colors,
        num_classes=NUM_COLORS,
    ).to(torch.float32)
    output_one_hot = output_one_hot * output_valid.unsqueeze(-1)
    color_counts = output_one_hot.sum(dim=1)
    palette_present = color_counts > 0
    valid_cell_count = output_valid.sum(dim=1, keepdim=True).clamp_min(1)
    color_mass = color_counts / valid_cell_count
    num_colors = palette_present.sum(dim=1)

    aligned = (input_valid == output_valid).all(dim=1)
    change_valid = output_valid & aligned.unsqueeze(1)
    change_mask = (inputs != labels) & change_valid

    input_colors = (inputs - 2).clamp(min=0, max=NUM_COLORS - 1).long()
    transition_index = input_colors * NUM_COLORS + output_colors
    transition_weights = (
        input_valid & output_valid & aligned.unsqueeze(1)
    ).to(torch.float32)
    transition_flat = torch.zeros(
        batch_size,
        NUM_COLORS * NUM_COLORS,
        device=labels.device,
        dtype=torch.float32,
    ).scatter_add(1, transition_index, transition_weights)
    transition_matrix = transition_flat.view(
        batch_size,
        NUM_COLORS,
        NUM_COLORS,
    )
    transition_matrix = transition_matrix / transition_weights.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(1).unsqueeze(-1)

    output_one_hot_grid = output_one_hot.view(
        batch_size,
        GRID_SIDE,
        GRID_SIDE,
        NUM_COLORS,
    )
    row_denominator = output_grid_valid.sum(dim=2).clamp_min(1).unsqueeze(-1)
    column_denominator = output_grid_valid.sum(dim=1).clamp_min(1).unsqueeze(-1)
    row_color_mass = output_one_hot_grid.sum(dim=2) / row_denominator
    column_color_mass = output_one_hot_grid.sum(dim=1) / column_denominator

    return {
        "output_height": output_height,
        "output_width": output_width,
        "palette_present": palette_present,
        "color_mass": color_mass,
        "num_colors": num_colors,
        "same_size": same_size,
        "change_mask": change_mask.view(batch_size, GRID_SIDE, GRID_SIDE),
        "change_mask_valid": change_valid.view(batch_size, GRID_SIDE, GRID_SIDE),
        "aligned_edits_available": aligned,
        "transition_matrix": transition_matrix,
        "row_color_mass": row_color_mass,
        "column_color_mass": column_color_mass,
        "valid_rows": output_rows,
        "valid_columns": output_columns,
    }


def basic_structure_loss(
    predictions: Mapping[str, torch.Tensor],
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return a normalized multi-family loss and detached diagnostics."""
    targets = basic_structure_targets(inputs, labels)
    losses: dict[str, torch.Tensor] = {}

    losses["dimensions"] = 0.5 * (
        F.cross_entropy(
            predictions["output_height_logits"],
            targets["output_height"].long() - 1,
        )
        + F.cross_entropy(
            predictions["output_width_logits"],
            targets["output_width"].long() - 1,
        )
    )
    losses["palette"] = F.binary_cross_entropy_with_logits(
        predictions["palette_logits"],
        targets["palette_present"].float(),
    )
    losses["color_mass"] = F.smooth_l1_loss(
        torch.softmax(predictions["color_mass_logits"], dim=-1),
        targets["color_mass"],
    )
    losses["num_colors"] = F.cross_entropy(
        predictions["num_colors_logits"],
        targets["num_colors"].long() - 1,
    )
    losses["same_size"] = F.binary_cross_entropy_with_logits(
        predictions["same_size_logits"],
        targets["same_size"].float(),
    )

    change_loss, change_diagnostics = change_map_loss(
        predictions["change_mask_logits"].flatten(1),
        inputs,
        labels,
    )
    losses["change_mask"] = change_loss

    aligned = targets["aligned_edits_available"].bool()
    transition_prediction = torch.softmax(
        predictions["transition_logits"].flatten(1),
        dim=-1,
    ).view_as(predictions["transition_logits"])
    transition_per_item = F.smooth_l1_loss(
        transition_prediction,
        targets["transition_matrix"],
        reduction="none",
    ).mean(dim=(1, 2))
    losses["transition"] = (
        transition_per_item * aligned.to(transition_per_item.dtype)
    ).sum() / aligned.sum().clamp_min(1)

    row_prediction = torch.softmax(
        predictions["row_color_mass_logits"],
        dim=-1,
    )
    column_prediction = torch.softmax(
        predictions["column_color_mass_logits"],
        dim=-1,
    )
    row_error = F.smooth_l1_loss(
        row_prediction,
        targets["row_color_mass"],
        reduction="none",
    ).mean(dim=-1)
    column_error = F.smooth_l1_loss(
        column_prediction,
        targets["column_color_mass"],
        reduction="none",
    ).mean(dim=-1)
    row_mask = targets["valid_rows"].to(row_error.dtype)
    column_mask = targets["valid_columns"].to(column_error.dtype)
    losses["projections"] = 0.5 * (
        (row_error * row_mask).sum() / row_mask.sum().clamp_min(1)
        + (column_error * column_mask).sum()
        / column_mask.sum().clamp_min(1)
    )

    weights = {
        "dimensions": 1.0,
        "palette": 0.7,
        "color_mass": 0.4,
        "num_colors": 0.3,
        "same_size": 0.3,
        "change_mask": 1.0,
        "transition": 0.7,
        "projections": 0.5,
    }
    weight_sum = sum(weights.values())
    weighted_loss = sum(weights[name] * loss for name, loss in losses.items())
    normalized_loss = weighted_loss / weight_sum

    with torch.no_grad():
        height_predictions = predictions["output_height_logits"].argmax(dim=-1) + 1
        width_predictions = predictions["output_width_logits"].argmax(dim=-1) + 1
        dimension_accuracy = (
            (height_predictions == targets["output_height"])
            & (width_predictions == targets["output_width"])
        ).to(torch.float32).mean()
        palette_accuracy = (
            (predictions["palette_logits"] >= 0)
            == targets["palette_present"]
        ).to(torch.float32).mean()

    diagnostics = {
        **{f"structure_{name}_loss": loss.detach() for name, loss in losses.items()},
        "structure_loss": normalized_loss.detach(),
        "structure_dimension_accuracy": dimension_accuracy,
        "structure_palette_accuracy": palette_accuracy,
        "structure_aligned_fraction": aligned.to(torch.float32).mean(),
        "structure_change_accuracy": change_diagnostics["change_map_accuracy"],
    }
    return normalized_loss, diagnostics
