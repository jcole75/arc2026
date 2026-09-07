#!/usr/bin/env python3
"""Architecture-neutral task-ID conditioning for encoder-decoder models.

The module deliberately does not know about ARC serialization, tokenizers, or
model classes.  It supplies a fresh zero-initialized residual for each task
and, optionally, each task/augmentation view, then adds that residual to the
first attended encoder token without changing sequence length or positions.
"""

from __future__ import annotations

import torch
from torch import nn


class GroupwiseTaskResidual(nn.Module):
    """Fresh task/view rows indexed by ``task * views + view``.

    ``shared`` trains one row per task and fixes augmentation rows at zero.
    ``factorized`` trains a task row plus a task-specific augmentation row.
    ``flat`` trains only the composite task/augmentation rows.
    """

    def __init__(self, *, tasks: int, views: int, hidden_size: int, mode: str) -> None:
        super().__init__()
        if min(tasks, views, hidden_size) < 1:
            raise ValueError("residual dimensions must be positive")
        self.tasks = tasks
        self.views = views
        self.hidden_size = hidden_size
        self.mode = mode
        self.task = nn.Parameter(torch.zeros(tasks, hidden_size))
        self.augmentation = nn.Parameter(torch.zeros(tasks, views, hidden_size))
        if mode == "shared":
            self.augmentation.requires_grad_(False)
        elif mode == "flat":
            self.task.requires_grad_(False)
        elif mode != "factorized":
            raise ValueError(f"unknown residual mode: {mode}")

    def forward(self, composite_ids: torch.Tensor) -> torch.Tensor:
        if composite_ids.ndim != 1:
            raise ValueError("composite IDs must be a rank-1 tensor")
        if composite_ids.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise TypeError("composite IDs must use an integer dtype")
        task_index = torch.div(composite_ids, self.views, rounding_mode="floor")
        view_index = torch.remainder(composite_ids, self.views)
        if torch.any(task_index < 0) or torch.any(task_index >= self.tasks):
            raise IndexError("composite task/view ID is out of range")
        task_rows = self.task.index_select(0, task_index)
        augmentation_rows = self.augmentation[task_index, view_index]
        if self.mode == "flat":
            return augmentation_rows
        return task_rows + augmentation_rows


def add_first_attended_residual(
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    """Add one residual per example to its first non-padding encoder token."""

    if embeddings.ndim != 3:
        raise ValueError("embeddings must have shape [batch, sequence, hidden]")
    if attention_mask.ndim != 2:
        raise ValueError("attention mask must have shape [batch, sequence]")
    if residual.ndim != 2:
        raise ValueError("residual must have shape [batch, hidden]")
    batch, sequence, hidden = embeddings.shape
    if attention_mask.shape != (batch, sequence):
        raise ValueError("attention mask shape does not match embeddings")
    if residual.shape != (batch, hidden):
        raise ValueError("residual shape does not match embeddings")
    attended = attention_mask != 0
    if not bool(torch.all(torch.any(attended, dim=1))):
        raise ValueError("every example must contain at least one attended token")
    first = attended.to(dtype=torch.int64).argmax(dim=1)
    selector = torch.nn.functional.one_hot(first, num_classes=sequence).to(
        device=embeddings.device, dtype=embeddings.dtype
    )
    return embeddings + selector.unsqueeze(-1) * residual.to(
        device=embeddings.device, dtype=embeddings.dtype
    ).unsqueeze(1)


def conditioned_encoder_embeddings(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    residuals: GroupwiseTaskResidual,
    composite_ids: torch.Tensor,
) -> torch.Tensor:
    """Embed encoder IDs and apply the selected task/view residual."""

    embedding_layer = model.get_input_embeddings()
    if embedding_layer is None:
        raise ValueError("model does not expose an input embedding layer")
    embeddings = embedding_layer(input_ids)
    return add_first_attended_residual(
        embeddings, attention_mask, residuals(composite_ids)
    )
