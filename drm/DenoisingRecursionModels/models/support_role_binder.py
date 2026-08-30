"""Color-equivariant task-local role binder for ARC support demonstrations."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from models.factorized_typed_workspace import FactorizedTypedWorkspace


class SupportRoleBinder(nn.Module):
    """Bind relational ARC color features into a frozen categorical workspace.

    Candidate target roles share one scorer, so the module cannot attach a
    learned meaning to an ARC color ID or to a task-local role slot. The role
    logits are decoded to the frozen 64-dimensional value channel and then
    reclassified by the same frozen synthetic core used in the ARC wrapper.
    """

    candidate_feature_size = 10
    change_feature_size = 9
    num_roles = 8

    def __init__(self, pretrained_checkpoint: str | Path) -> None:
        super().__init__()
        checkpoint_path = Path(pretrained_checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"factorized workspace checkpoint not found: {checkpoint_path}"
            )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = payload.get("config", {})
        expected = {
            "control_size": 128,
            "position_size": 64,
            "value_size": 64,
            "grid_side": 4,
            "num_values": self.num_roles,
            "num_tokens": 4,
            "rank": 32,
        }
        mismatches = {
            key: (config.get(key), value)
            for key, value in expected.items()
            if config.get(key) != value
        }
        if mismatches:
            raise ValueError(f"incompatible factorized checkpoint: {mismatches}")
        self.factorized_core = FactorizedTypedWorkspace(
            control_size=128,
            position_size=64,
            value_size=64,
            grid_tokens=16,
            num_values=self.num_roles,
            num_tokens=4,
            rank=32,
        )
        self.factorized_core.load_state_dict(payload["workspace"], strict=True)
        self.factorized_core.requires_grad_(False)

        self.candidate_scorer = nn.Sequential(
            nn.Linear(self.candidate_feature_size, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.change_scorer = nn.Sequential(
            nn.Linear(self.change_feature_size, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        candidate_features: torch.Tensor,
        change_features: torch.Tensor,
        active_roles: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if candidate_features.ndim != 3 or candidate_features.shape[1:] != (
            self.num_roles,
            self.candidate_feature_size,
        ):
            raise ValueError("candidate_features must have shape [batch, 8, 10]")
        if change_features.shape != (
            candidate_features.shape[0],
            self.change_feature_size,
        ):
            raise ValueError("change_features must have shape [batch, 9]")
        if active_roles.shape != (
            candidate_features.shape[0],
            self.num_roles,
        ):
            raise ValueError("active_roles must have shape [batch, 8]")
        if not bool(active_roles.any(dim=-1).all()):
            raise ValueError("every record must expose at least one active role")

        direct_logits = self.candidate_scorer(candidate_features).squeeze(-1)
        direct_logits = direct_logits.masked_fill(~active_roles.bool(), -1e4)
        direct_probabilities = torch.softmax(direct_logits, dim=-1)
        value_vectors = self.factorized_core.value_decoder(direct_probabilities)
        bottleneck_logits = self.factorized_core.cell_value_classifier(value_vectors)
        bottleneck_logits = bottleneck_logits.masked_fill(~active_roles.bool(), -1e4)
        change_logits = self.change_scorer(change_features).squeeze(-1)
        return {
            "direct_logits": direct_logits,
            "direct_probabilities": direct_probabilities,
            "value_vectors": value_vectors,
            "bottleneck_logits": bottleneck_logits,
            "change_logits": change_logits,
        }

    def trainable_parameter_names(self) -> list[str]:
        return [name for name, parameter in self.named_parameters() if parameter.requires_grad]
