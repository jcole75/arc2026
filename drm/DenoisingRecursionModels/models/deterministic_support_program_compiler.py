"""Exact symbolic compiler into frozen factorized value/position interfaces."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from models.factorized_typed_workspace import FactorizedTypedWorkspace


class DeterministicSupportProgramCompiler(nn.Module):
    """Compile support consensus without learned parameters."""

    def __init__(self, synthetic_checkpoint: str | Path) -> None:
        super().__init__()
        payload = torch.load(
            Path(synthetic_checkpoint), map_location="cpu", weights_only=False
        )
        config = payload["config"]
        self.factorized_core = FactorizedTypedWorkspace(
            control_size=config["control_size"],
            position_size=config["position_size"],
            value_size=config["value_size"],
            grid_tokens=int(config.get("grid_tokens", config["grid_side"] ** 2)),
            num_values=config["num_values"],
            num_tokens=config["num_tokens"],
            rank=config["rank"],
            temperature=config.get("temperature", 1.0),
        )
        self.factorized_core.load_state_dict(payload["workspace"])
        self.factorized_core.requires_grad_(False)
        self.register_buffer("position_codec", payload["codec"]["position"].float())
        self.register_buffer("value_codec", payload["codec"]["value"].float())

    def _position_logits(self, roles: torch.Tensor, *, target: bool) -> torch.Tensor:
        state = F.one_hot(roles.long(), 16).float() @ self.position_codec
        query_layer = (
            self.factorized_core.target_query
            if target
            else self.factorized_core.source_query
        )
        query = query_layer(state).float()
        keys = self.factorized_core.position_key(self.position_codec).float()
        return query @ keys.transpose(0, 1) / math.sqrt(self.factorized_core.rank)

    def _value_logits(self, roles: torch.Tensor) -> torch.Tensor:
        state = F.one_hot(roles.long(), 8).float() @ self.value_codec
        return self.factorized_core.cell_value_classifier(state).float()

    def compile(
        self,
        component_features: torch.Tensor,
        position_roles: torch.Tensor,
        color_roles: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if component_features.ndim != 2 or component_features.shape[-1] != 21:
            raise ValueError("component_features must have shape [records, 21]")
        if position_roles.shape != component_features.shape[:1]:
            raise ValueError("position roles must align with component records")
        if color_roles.ndim != 1:
            raise ValueError("color roles must be one-dimensional")
        selection = component_features[:, 0] >= 0.5
        return {
            "selection": selection,
            "direct_position_roles": position_roles.long(),
            "source_position_logits": self._position_logits(
                position_roles, target=False
            ),
            "target_position_logits": self._position_logits(
                position_roles, target=True
            ),
            "direct_color_roles": color_roles.long(),
            "value_bottleneck_logits": self._value_logits(color_roles),
        }
