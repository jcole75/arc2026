"""Bounded train-time adversarial perturbations and assistant residuals.

The modules in this file deliberately add no Transformer applications.  They
operate on a recurrent latent around an existing dense block, are shared over
recurrence depth, and start with exactly zero output projections so checkpoint
continuations have a no-op step zero.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from models.layers import CastedLinear, rms_norm


AdversarialAssistantMode = Literal[
    "none",
    "assistant_only",
    "attack_only",
    "aar",
]


class _GradientReversal(torch.autograd.Function):
    """Identity in the forward pass and a scaled sign flip in backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        coefficient: float,
    ) -> torch.Tensor:
        ctx.coefficient = float(coefficient)
        return hidden_states

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return gradient.neg().mul(ctx.coefficient), None


def gradient_reverse(
    hidden_states: torch.Tensor,
    coefficient: float,
) -> torch.Tensor:
    """Apply a gradient-reversal layer without changing forward values."""
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError(
            "gradient-reversal coefficient must be finite and nonnegative"
        )
    return _GradientReversal.apply(hidden_states, float(coefficient))


class _ZeroInitLowRankResidual(nn.Module):
    """RMS-normalized low-rank residual with an exact zero-output start."""

    def __init__(self, hidden_size: int, rank: int, norm_eps: float) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if rank <= 0:
            raise ValueError("rank must be positive")
        if norm_eps <= 0:
            raise ValueError("norm_eps must be positive")
        self.down = CastedLinear(hidden_size, rank, bias=False)
        self.up = CastedLinear(rank, hidden_size, bias=False)
        self.norm_eps = float(norm_eps)
        with torch.no_grad():
            self.up.weight.zero_()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = rms_norm(hidden_states, self.norm_eps)
        return self.up(F.gelu(self.down(normalized)))


class AdversarialAssistantRecurrence(nn.Module):
    """A first-order min-max latent challenge plus an inference-time repairer.

    ``adversary`` only generates a bounded perturbation during the final
    gradient-window THINK calls. Its input is detached by the caller's
    contract, and gradient reversal makes the ordinary task objective maximize
    with respect to the adversary while minimizing with respect to the dense
    block and optional assistant. ``assistant`` is a conventional residual
    that remains active in evaluation.
    """

    VALID_MODES = {
        "none",
        "assistant_only",
        "attack_only",
        "aar",
    }

    def __init__(
        self,
        *,
        hidden_size: int,
        prefix_tokens: int,
        rank: int,
        mode: AdversarialAssistantMode,
        norm_eps: float,
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"unsupported AAR mode: {mode!r}")
        if prefix_tokens < 0:
            raise ValueError("prefix_tokens must be nonnegative")
        self.mode = mode
        self.prefix_tokens = int(prefix_tokens)
        self.has_adversary = mode in {"attack_only", "aar"}
        self.has_assistant = mode in {"assistant_only", "aar"}
        if self.has_adversary:
            self.adversary = _ZeroInitLowRankResidual(
                hidden_size,
                rank,
                norm_eps,
            )
        if self.has_assistant:
            self.assistant = _ZeroInitLowRankResidual(
                hidden_size,
                rank,
                norm_eps,
            )

    @staticmethod
    def _rms(hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.to(torch.float32).square().mean().sqrt()

    def apply_adversary(
        self,
        hidden_states: torch.Tensor,
        *,
        attack_mask: torch.Tensor,
        epsilon: float,
        grl_weight: float,
        prefix_tokens: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return a grid-only, bounded adversarially perturbed latent.

        The residual starts at zero.  A unit-offset safe norm is an
        intentional smooth-at-zero implementation of the documented raw/RMS
        direction: it caps the perturbation at ``epsilon * latent_rms`` while
        avoiding the undefined derivative of ``sqrt(mean(raw**2))`` at zero.
        """
        if not self.has_adversary:
            raise RuntimeError("AAR adversary was requested in a non-attack mode")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("AAR epsilon must be finite and nonnegative")
        if not math.isfinite(grl_weight) or grl_weight < 0:
            raise ValueError(
                "AAR gradient-reversal weight must be finite and nonnegative"
            )
        if attack_mask.ndim != 1 or attack_mask.shape[0] != hidden_states.shape[0]:
            raise ValueError("AAR attack_mask must have shape (batch_size,)")
        if attack_mask.dtype != torch.bool:
            raise ValueError("AAR attack_mask must be boolean")
        active_prefix_tokens = (
            self.prefix_tokens if prefix_tokens is None else int(prefix_tokens)
        )
        if active_prefix_tokens < 0:
            raise ValueError("AAR prefix_tokens must be nonnegative")
        if active_prefix_tokens >= hidden_states.shape[1]:
            raise ValueError("AAR prefix_tokens must leave at least one grid token")

        prefix = hidden_states[:, :active_prefix_tokens]
        grid = hidden_states[:, active_prefix_tokens:]
        raw = self.adversary(grid.detach())
        raw_squared_mean = raw.to(torch.float32).square().mean(
            dim=(1, 2), keepdim=True
        )
        raw_rms = raw_squared_mean.sqrt()
        # sqrt(mean(raw**2) + 1) has a finite zero derivative and is always
        # >= raw RMS, so it retains the hard epsilon-times-latent-RMS bound.
        safe_raw_norm = (raw_squared_mean + 1.0).sqrt()
        direction = raw / safe_raw_norm.to(raw.dtype)
        latent_rms = grid.detach().to(torch.float32).square().mean(
            dim=(1, 2), keepdim=True
        ).sqrt()
        delta = (
            direction
            * latent_rms.to(direction.dtype)
            * float(epsilon)
        )
        active = attack_mask.to(dtype=delta.dtype).view(-1, 1, 1)
        applied_delta = active * gradient_reverse(delta, grl_weight)
        attacked = torch.cat((prefix, grid + applied_delta), dim=1)
        diagnostics = {
            "attack_fraction": attack_mask.to(torch.float32).mean(),
            "perturbation_rms": self._rms(applied_delta),
            "perturbation_relative_rms": (
                self._rms(applied_delta)
                / self._rms(grid).clamp_min(1.0e-8)
            ),
            "raw_rms": raw_rms.detach().mean(),
            "epsilon": torch.tensor(
                epsilon,
                device=hidden_states.device,
                dtype=torch.float32,
            ),
            "grl_weight": torch.tensor(
                grl_weight,
                device=hidden_states.device,
                dtype=torch.float32,
            ),
        }
        return attacked, diagnostics

    def apply_assistant(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Apply the zero-start repair residual, retaining it at inference."""
        if not self.has_assistant:
            return hidden_states, {
                "correction_rms": torch.zeros(
                    (),
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
            }
        correction = self.assistant(hidden_states)
        return hidden_states + correction, {
            "correction_rms": self._rms(correction),
        }
