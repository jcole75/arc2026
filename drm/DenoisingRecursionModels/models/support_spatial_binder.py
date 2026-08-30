"""Support-grounded component selector bound to a frozen position interface."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from models.factorized_typed_workspace import FactorizedTypedWorkspace


class SupportSpatialBinder(nn.Module):
    feature_size = 21
    num_positions = 16

    def __init__(self, synthetic_checkpoint: str | Path) -> None:
        super().__init__()
        payload = torch.load(
            Path(synthetic_checkpoint), map_location="cpu", weights_only=False
        )
        config = payload["config"]
        grid_tokens = config.get("grid_tokens")
        if grid_tokens is None:
            grid_tokens = int(config["grid_side"]) ** 2
        self.factorized_core = FactorizedTypedWorkspace(
            control_size=config["control_size"],
            position_size=config["position_size"],
            value_size=config["value_size"],
            grid_tokens=grid_tokens,
            num_values=config["num_values"],
            num_tokens=config["num_tokens"],
            rank=config["rank"],
            temperature=config.get("temperature", 1.0),
        )
        self.factorized_core.load_state_dict(payload["workspace"])
        self.factorized_core.requires_grad_(False)
        self.register_buffer(
            "position_codec", payload["codec"]["position"].float(), persistent=True
        )
        self.selector = nn.Sequential(
            nn.Linear(self.feature_size, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.position_head = nn.Sequential(
            nn.Linear(self.feature_size, 64),
            nn.GELU(),
            nn.Linear(64, self.num_positions),
        )

    def trainable_parameter_names(self) -> list[str]:
        return [
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        ]

    def _bottleneck_logits(
        self, direct_logits: torch.Tensor, *, target: bool
    ) -> torch.Tensor:
        probability = torch.softmax(direct_logits, dim=-1)
        position_state = probability @ self.position_codec
        query_layer = (
            self.factorized_core.target_query
            if target
            else self.factorized_core.source_query
        )
        query = query_layer(position_state).float()
        keys = self.factorized_core.position_key(self.position_codec).float()
        return query @ keys.transpose(0, 1) / math.sqrt(self.factorized_core.rank)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 2 or features.shape[-1] != self.feature_size:
            raise ValueError(
                f"features must have shape [batch, {self.feature_size}]"
            )
        direct = self.position_head(features)
        return {
            "selection_logits": self.selector(features).squeeze(-1),
            "direct_position_logits": direct,
            "source_bottleneck_logits": self._bottleneck_logits(
                direct, target=False
            ),
            "target_bottleneck_logits": self._bottleneck_logits(
                direct, target=True
            ),
        }
