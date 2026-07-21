"""Losses for the deterministic ARC feature targets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Tuple

import torch
import torch.nn.functional as F

COUNT_OVERFLOW_CLASS = 16


@dataclass
class FeatureLossWeights:
    dimensions: float = 1.0
    palette: float = 0.7
    color_mass: float = 0.4
    num_colors: float = 0.3
    same_size: float = 0.3
    change_mask: float = 1.0
    transition: float = 0.7
    projections: float = 0.5
    components_4: float = 0.5
    components_8: float = 0.3
    holes: float = 0.5
    component_areas: float = 0.3
    symmetry: float = 0.2
    repetition: float = 0.2


def _mean_masked(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(values.dtype)
    return (values * mask_f).sum() / mask_f.sum().clamp_min(1.0)


def _dice_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    mask_f = mask.to(probs.dtype)
    probs = probs * mask_f
    target = target.to(probs.dtype) * mask_f
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dim=dims)
    denom = probs.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)).mean()


def _count_class(values: torch.Tensor) -> torch.Tensor:
    return values.long().clamp(min=0, max=COUNT_OVERFLOW_CLASS)


def compute_feature_loss(
    predictions: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    weights: FeatureLossWeights | None = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return weighted loss and detached per-family diagnostics.

    The caller should apply a small global multiplier (start at 0.10-0.20) when
    adding this to DRM's grid loss, and ramp it during the first 10% of training.
    """
    w = weights or FeatureLossWeights()
    losses: Dict[str, torch.Tensor] = {}

    losses["dimensions"] = 0.5 * (
        F.cross_entropy(
            predictions["output_height_logits"], targets["output_height"].long() - 1
        )
        + F.cross_entropy(
            predictions["output_width_logits"], targets["output_width"].long() - 1
        )
    )
    losses["palette"] = F.binary_cross_entropy_with_logits(
        predictions["palette_logits"], targets["palette_present"].float()
    )
    losses["color_mass"] = F.smooth_l1_loss(
        torch.softmax(predictions["color_mass_logits"], dim=-1),
        targets["color_mass"].float(),
    )
    losses["num_colors"] = F.cross_entropy(
        predictions["num_colors_logits"], targets["num_colors"].long() - 1
    )
    losses["same_size"] = F.binary_cross_entropy_with_logits(
        predictions["same_size_logits"], targets["same_size"].float()
    )

    aligned = targets["aligned_edits_available"].bool()
    change_valid = targets["change_mask_valid"].bool() & aligned[:, None, None]
    change_bce = F.binary_cross_entropy_with_logits(
        predictions["change_mask_logits"],
        targets["change_mask"].float(),
        reduction="none",
    )
    losses["change_mask"] = _mean_masked(change_bce, change_valid) + _dice_loss(
        predictions["change_mask_logits"], targets["change_mask"], change_valid
    )

    transition_pred = torch.softmax(
        predictions["transition_logits"].flatten(1), dim=-1
    ).view_as(predictions["transition_logits"])
    transition_per_item = F.smooth_l1_loss(
        transition_pred, targets["transition_matrix"].float(), reduction="none"
    ).mean(dim=(1, 2))
    losses["transition"] = _mean_masked(transition_per_item, aligned)

    row_pred = torch.softmax(predictions["row_color_mass_logits"], dim=-1)
    col_pred = torch.softmax(predictions["column_color_mass_logits"], dim=-1)
    row_err = F.smooth_l1_loss(
        row_pred, targets["row_color_mass"].float(), reduction="none"
    ).mean(dim=-1)
    col_err = F.smooth_l1_loss(
        col_pred, targets["column_color_mass"].float(), reduction="none"
    ).mean(dim=-1)
    losses["projections"] = 0.5 * (
        _mean_masked(row_err, targets["valid_rows"].bool())
        + _mean_masked(col_err, targets["valid_columns"].bool())
    )

    losses["components_4"] = F.cross_entropy(
        predictions["component_count_4_logits"].flatten(0, 1),
        _count_class(targets["component_count_4"]).flatten(),
    )
    losses["components_8"] = F.cross_entropy(
        predictions["component_count_8_logits"].flatten(0, 1),
        _count_class(targets["component_count_8"]).flatten(),
    )
    losses["holes"] = F.cross_entropy(
        predictions["hole_count_logits"].flatten(0, 1),
        _count_class(targets["hole_count"]).flatten(),
    )
    losses["component_areas"] = F.smooth_l1_loss(
        torch.sigmoid(predictions["top_component_area_logits"]),
        targets["top_component_area_fraction"].float(),
    )

    symmetry_err = F.smooth_l1_loss(
        torch.sigmoid(predictions["symmetry_error_logits"]),
        targets["symmetry_error"].float(),
        reduction="none",
    )
    losses["symmetry"] = _mean_masked(
        symmetry_err, targets["symmetry_available"].bool()
    )

    repetition_losses = [
        F.cross_entropy(
            predictions["num_unique_rows_logits"],
            targets["num_unique_rows"].long() - 1,
        ),
        F.cross_entropy(
            predictions["num_unique_columns_logits"],
            targets["num_unique_columns"].long() - 1,
        ),
        F.cross_entropy(
            predictions["horizontal_period_logits"],
            targets["horizontal_period"].long() - 1,
        ),
        F.cross_entropy(
            predictions["vertical_period_logits"],
            targets["vertical_period"].long() - 1,
        ),
    ]
    losses["repetition"] = torch.stack(repetition_losses).mean()

    weighted = (
        w.dimensions * losses["dimensions"]
        + w.palette * losses["palette"]
        + w.color_mass * losses["color_mass"]
        + w.num_colors * losses["num_colors"]
        + w.same_size * losses["same_size"]
        + w.change_mask * losses["change_mask"]
        + w.transition * losses["transition"]
        + w.projections * losses["projections"]
        + w.components_4 * losses["components_4"]
        + w.components_8 * losses["components_8"]
        + w.holes * losses["holes"]
        + w.component_areas * losses["component_areas"]
        + w.symmetry * losses["symmetry"]
        + w.repetition * losses["repetition"]
    )
    diagnostics = {name: value.detach() for name, value in losses.items()}
    diagnostics["feature_loss_weighted"] = weighted.detach()
    return weighted, diagnostics
