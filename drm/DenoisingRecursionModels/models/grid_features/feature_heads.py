"""Low-cost, target-independent feature heads for a DRM/TRM candidate reranker.

Important: this branch must not consume the corrupted target/decode latent during
training. It takes only the query input, its valid-cell mask, and an optional
puzzle/support representation.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from .arc_features import MAX_GRID_SIZE, NUM_COLORS, TOP_K_COMPONENTS

COUNT_CLASSES = 17  # 0..15 and 16+


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = max(1, min(8, channels // 8))
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class GridFeatureContextEncoder(nn.Module):
    """Cheap 2-D context branch, typically well below 2M parameters.

    `input_ids` is a padded [B, 900] tensor. `valid_mask` marks real cells.
    `puzzle_vector` can be the raw per-task embedding in the original DRM, or a
    support-set encoder output in a later ID-free model.
    """

    def __init__(
        self,
        vocab_size: int,
        puzzle_dim: int = 0,
        channels: int = 128,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.token_embedding = nn.Embedding(vocab_size, channels)
        self.row_embedding = nn.Embedding(MAX_GRID_SIZE, channels)
        self.column_embedding = nn.Embedding(MAX_GRID_SIZE, channels)
        self.valid_projection = nn.Conv2d(1, channels, kernel_size=1)
        self.puzzle_projection = (
            nn.Linear(puzzle_dim, channels, bias=False) if puzzle_dim > 0 else None
        )
        self.blocks = nn.Sequential(
            *[ResidualConvBlock(channels) for _ in range(num_blocks)]
        )
        self.final_norm = nn.GroupNorm(max(1, min(8, channels // 8)), channels)

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        puzzle_vector: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if input_ids.ndim == 2:
            input_ids = input_ids.view(-1, MAX_GRID_SIZE, MAX_GRID_SIZE)
        if valid_mask.ndim == 2:
            valid_mask = valid_mask.view(-1, MAX_GRID_SIZE, MAX_GRID_SIZE)
        if input_ids.shape[-2:] != (MAX_GRID_SIZE, MAX_GRID_SIZE):
            raise ValueError(f"Expected padded 30x30 input, got {tuple(input_ids.shape)}")

        batch = input_ids.shape[0]
        device = input_ids.device
        row = self.row_embedding(torch.arange(MAX_GRID_SIZE, device=device))
        col = self.column_embedding(torch.arange(MAX_GRID_SIZE, device=device))

        x = self.token_embedding(input_ids.long())
        x = x + row.view(1, MAX_GRID_SIZE, 1, -1)
        x = x + col.view(1, 1, MAX_GRID_SIZE, -1)
        if self.puzzle_projection is not None:
            if puzzle_vector is None:
                raise ValueError("puzzle_vector is required when puzzle_dim > 0")
            x = x + self.puzzle_projection(puzzle_vector).view(batch, 1, 1, -1)

        x = x.permute(0, 3, 1, 2).contiguous()
        valid = valid_mask.to(dtype=x.dtype).unsqueeze(1)
        x = x + self.valid_projection(valid)
        x = self.final_norm(self.blocks(x))

        denom = valid.sum(dim=(2, 3)).clamp_min(1.0)
        global_context = (x * valid).sum(dim=(2, 3)) / denom
        spatial_context = x.permute(0, 2, 3, 1).contiguous()
        return global_context, spatial_context


class GridFeatureHeads(nn.Module):
    """Prediction heads for the six proposed feature families."""

    def __init__(self, context_dim: int = 128, dropout: float = 0.0) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, context_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(context_dim * 2, context_dim),
            nn.GELU(),
        )

        def linear(size: int) -> nn.Linear:
            return nn.Linear(context_dim, size)

        self.output_height = linear(MAX_GRID_SIZE)
        self.output_width = linear(MAX_GRID_SIZE)
        self.palette = linear(NUM_COLORS)
        self.color_mass = linear(NUM_COLORS)
        self.num_colors = linear(NUM_COLORS)
        self.same_size = linear(1)
        self.transition = linear(NUM_COLORS * NUM_COLORS)

        self.component_count_4 = linear(NUM_COLORS * COUNT_CLASSES)
        self.component_count_8 = linear(NUM_COLORS * COUNT_CLASSES)
        self.hole_count = linear(NUM_COLORS * COUNT_CLASSES)
        self.top_component_area = linear(NUM_COLORS * TOP_K_COMPONENTS)

        self.symmetry_error = linear(5)
        self.num_unique_rows = linear(MAX_GRID_SIZE)
        self.num_unique_columns = linear(MAX_GRID_SIZE)
        self.horizontal_period = linear(MAX_GRID_SIZE)
        self.vertical_period = linear(MAX_GRID_SIZE)

        self.change_mask = nn.Linear(context_dim, 1)
        self.row_color_mass = nn.Linear(context_dim, NUM_COLORS)
        self.column_color_mass = nn.Linear(context_dim, NUM_COLORS)

    def forward(
        self, global_context: torch.Tensor, spatial_context: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        h = self.trunk(global_context)
        batch = h.shape[0]

        # Local heads use the context encoder's 2-D representation.
        change_mask_logits = self.change_mask(spatial_context).squeeze(-1)
        row_context = spatial_context.mean(dim=2)  # [B, 30, D]
        column_context = spatial_context.mean(dim=1)  # [B, 30, D]

        return {
            "output_height_logits": self.output_height(h),
            "output_width_logits": self.output_width(h),
            "palette_logits": self.palette(h),
            "color_mass_logits": self.color_mass(h),
            "num_colors_logits": self.num_colors(h),
            "same_size_logits": self.same_size(h).squeeze(-1),
            "change_mask_logits": change_mask_logits,
            "transition_logits": self.transition(h).view(
                batch, NUM_COLORS, NUM_COLORS
            ),
            "row_color_mass_logits": self.row_color_mass(row_context),
            "column_color_mass_logits": self.column_color_mass(column_context),
            "component_count_4_logits": self.component_count_4(h).view(
                batch, NUM_COLORS, COUNT_CLASSES
            ),
            "component_count_8_logits": self.component_count_8(h).view(
                batch, NUM_COLORS, COUNT_CLASSES
            ),
            "hole_count_logits": self.hole_count(h).view(
                batch, NUM_COLORS, COUNT_CLASSES
            ),
            "top_component_area_logits": self.top_component_area(h).view(
                batch, NUM_COLORS, TOP_K_COMPONENTS
            ),
            "symmetry_error_logits": self.symmetry_error(h),
            "num_unique_rows_logits": self.num_unique_rows(h),
            "num_unique_columns_logits": self.num_unique_columns(h),
            "horizontal_period_logits": self.horizontal_period(h),
            "vertical_period_logits": self.vertical_period(h),
        }
