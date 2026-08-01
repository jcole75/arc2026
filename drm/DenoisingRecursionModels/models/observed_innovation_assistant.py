"""Observed-cell innovation feedback for recurrent ARC scratchpads.

This is deliberately narrower than the older free-form predictive residual:
the predictor may only compare its estimate with embeddings of *observed*
query cells.  The resulting continuous innovation is masked before it reaches
the assistant, and a zero-initialized output projection makes attaching the
module to an existing checkpoint an exact forward no-op.

``feedback_enabled=False`` is the reconstruction-only control.  It keeps the
same predictor and auxiliary reconstruction objective while removing the
innovation-to-state path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from models.layers import CastedLinear, rms_norm


@dataclass(frozen=True)
class ObservedInnovationAssistantOutput:
    """Result of one observed-cell reconstruction/feedback update.

    ``reconstruction_loss_per_example`` is unweighted for reporting.
    ``auxiliary_loss_per_example`` has the configured coefficient applied, so
    a caller that applies the module at several recurrence sites can average
    these tensors directly before adding one auxiliary term to task loss.
    """

    hidden_states: torch.Tensor
    reconstruction_loss_per_example: torch.Tensor
    auxiliary_loss_per_example: torch.Tensor
    diagnostics: dict[str, torch.Tensor]


class ObservedCellInnovationAssistant(nn.Module):
    """Predict observed embeddings and feed back their masked innovation.

    The module accepts grid tokens only: ``[batch, grid_tokens, hidden]``.
    Callers retain ownership of prefix tokens and must pass a boolean mask for
    the observed query cells.  Neither token/color IDs nor masked cells enter
    the innovation path, so this cannot accidentally turn a categorical color
    difference into a geometric latent direction.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        rank: int = 64,
        reconstruction_weight: float = 1.0,
        feedback_enabled: bool = True,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if rank <= 0:
            raise ValueError("rank must be positive")
        if reconstruction_weight < 0:
            raise ValueError("reconstruction_weight must be nonnegative")
        if norm_eps <= 0:
            raise ValueError("norm_eps must be positive")

        self.hidden_size = hidden_size
        self.rank = rank
        self.reconstruction_weight = reconstruction_weight
        self.feedback_enabled = feedback_enabled
        self.norm_eps = norm_eps

        # This predictor is trained only by the explicitly reported masked
        # reconstruction loss.  The assistant receives a detached innovation,
        # preventing answer loss from turning the predictor into an arbitrary
        # free-form controller.
        self.predictor_down = CastedLinear(hidden_size, rank, bias=False)
        self.predictor_up = CastedLinear(rank, hidden_size, bias=False)

        self.assistant_down = CastedLinear(hidden_size, rank, bias=False)
        self.assistant_up = CastedLinear(rank, hidden_size, bias=False)
        with torch.no_grad():
            self.assistant_up.weight.zero_()

    def _validate_inputs(
        self,
        hidden_states: torch.Tensor,
        observed_embeddings: torch.Tensor,
        observed_mask: torch.Tensor,
    ) -> None:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, grid_tokens, hidden]"
            )
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                "hidden_states hidden dimension does not match hidden_size"
            )
        if observed_embeddings.shape != hidden_states.shape:
            raise ValueError(
                "observed_embeddings must have the same shape as hidden_states"
            )
        if observed_mask.shape != hidden_states.shape[:2]:
            raise ValueError(
                "observed_mask must have shape [batch, grid_tokens]"
            )
        if observed_mask.dtype != torch.bool:
            raise ValueError("observed_mask must be boolean")

    def forward(
        self,
        hidden_states: torch.Tensor,
        observed_embeddings: torch.Tensor,
        observed_mask: torch.Tensor,
    ) -> ObservedInnovationAssistantOutput:
        """Return corrected states plus observed-only reconstruction signals."""

        self._validate_inputs(
            hidden_states,
            observed_embeddings,
            observed_mask,
        )
        mask = observed_mask.unsqueeze(-1)
        mask_float = mask.to(hidden_states.dtype)

        predicted_embeddings = self.predictor_up(
            F.silu(self.predictor_down(rms_norm(hidden_states, self.norm_eps)))
        )
        # Targets are detached so an auxiliary reconstruction loss cannot move
        # the token embedding basis merely to reduce the reported innovation.
        target_embeddings = observed_embeddings.detach()
        innovation = (target_embeddings - predicted_embeddings) * mask_float

        squared_error = innovation.to(torch.float32).square().sum(dim=(1, 2))
        observed_dimensions = (
            observed_mask.sum(dim=1).to(torch.float32) * self.hidden_size
        )
        reconstruction_loss_per_example = squared_error / observed_dimensions.clamp_min(1)
        auxiliary_loss_per_example = (
            reconstruction_loss_per_example * self.reconstruction_weight
        )

        if self.feedback_enabled:
            # Detaching here is intentional: the predictor is optimized by
            # reconstruction, while the assistant is optimized by the task.
            # The output projection is zero at initialization, yielding an
            # exact no-op while still admitting immediate gradient to it.
            correction = self.assistant_up(
                F.silu(self.assistant_down(innovation.detach()))
            ) * mask_float
            output_hidden_states = hidden_states + correction
        else:
            correction = torch.zeros_like(hidden_states)
            output_hidden_states = hidden_states

        observed_cells = observed_mask.sum().to(torch.float32)
        total_cells = torch.tensor(
            observed_mask.numel(),
            device=hidden_states.device,
            dtype=torch.float32,
        )
        diagnostics = {
            "reconstruction_rms": innovation.detach()
            .to(torch.float32)
            .square()
            .sum()
            .div(observed_dimensions.sum().clamp_min(1))
            .sqrt(),
            "innovation_rms": innovation.detach()
            .to(torch.float32)
            .square()
            .sum()
            .div(observed_dimensions.sum().clamp_min(1))
            .sqrt(),
            "assistant_correction_rms": correction.detach()
            .to(torch.float32)
            .square()
            .sum()
            .div(observed_dimensions.sum().clamp_min(1))
            .sqrt(),
            "observed_cell_fraction": observed_cells / total_cells,
            "observed_cells_per_example": observed_cells
            / max(hidden_states.shape[0], 1),
            "feedback_enabled": torch.tensor(
                float(self.feedback_enabled),
                device=hidden_states.device,
                dtype=torch.float32,
            ),
            "reconstruction_weight": torch.tensor(
                self.reconstruction_weight,
                device=hidden_states.device,
                dtype=torch.float32,
            ),
        }
        return ObservedInnovationAssistantOutput(
            hidden_states=output_hidden_states,
            reconstruction_loss_per_example=reconstruction_loss_per_example,
            auxiliary_loss_per_example=auxiliary_loss_per_example,
            diagnostics=diagnostics,
        )
