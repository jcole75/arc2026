"""Pure helpers for clean-tail recurrent-weight noise during DRM inference.

This module deliberately has no integration side effects.  The evaluator can
attach its returned batch controls immediately before each DRM model call.
Keeping the schedule separate makes its clean-tail boundary and coherent seed
semantics easy to test before it is wired into the live evaluation loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, MutableMapping

import torch


RELATIVE_STD_KEY = "coherent_recurrent_weight_noise_relative_std"
SEED_KEY = "coherent_recurrent_weight_noise_seed"
SCOPE_KEY = "coherent_recurrent_weight_noise_scope"


@dataclass(frozen=True)
class CleanTailWeightNoiseSchedule:
    """Hold one coherent perturbation, anneal it, then finish exactly clean.

    ``hold_calls`` and ``anneal_calls`` count model calls rather than optimizer
    steps.  Calls ``[0, hold_calls)`` use the full relative standard deviation.
    The following ``anneal_calls`` use a cosine ramp whose final call is zero.
    Every remaining call is exactly clean.  A fixed seed is reused at every
    nonzero scale so changing the scale does not change the noise direction.
    """

    relative_std: float
    seed: int
    hold_calls: int
    anneal_calls: int
    total_calls: int
    scope: str = "all"

    def __post_init__(self) -> None:
        if not math.isfinite(self.relative_std) or self.relative_std < 0:
            raise ValueError("relative_std must be finite and nonnegative")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.hold_calls < 0 or self.anneal_calls < 0:
            raise ValueError("hold_calls and anneal_calls must be nonnegative")
        if self.total_calls <= 0:
            raise ValueError("total_calls must be positive")
        if self.hold_calls + self.anneal_calls > self.total_calls:
            raise ValueError("hold plus anneal calls cannot exceed total calls")
        if self.scope not in {"all", "mlp"}:
            raise ValueError("scope must be 'all' or 'mlp'")

    @property
    def clean_tail_calls(self) -> int:
        return self.total_calls - self.hold_calls - self.anneal_calls

    def scale(self, call_index: int) -> float:
        """Return relative std for a zero-based model-call index."""

        if not 0 <= call_index < self.total_calls:
            raise IndexError("call_index outside schedule")
        if self.relative_std == 0:
            return 0.0
        if call_index < self.hold_calls:
            return self.relative_std
        anneal_index = call_index - self.hold_calls
        if anneal_index >= self.anneal_calls or self.anneal_calls == 0:
            return 0.0
        if self.anneal_calls == 1:
            return 0.0
        phase = anneal_index / (self.anneal_calls - 1)
        return self.relative_std * 0.5 * (1.0 + math.cos(math.pi * phase))

    def as_dict(self) -> dict[str, object]:
        return {
            "relative_std": self.relative_std,
            "seed": self.seed,
            "scope": self.scope,
            "hold_calls": self.hold_calls,
            "anneal_calls": self.anneal_calls,
            "clean_tail_calls": self.clean_tail_calls,
            "total_calls": self.total_calls,
            "scales": [self.scale(index) for index in range(self.total_calls)],
        }


def set_inference_weight_noise_controls(
    batch: MutableMapping[str, torch.Tensor],
    *,
    batch_size: int,
    relative_std: float,
    seed: int,
    scope: str = "all",
) -> None:
    """Attach one batch-coherent inference perturbation control in place.

    A zero scale removes all three keys.  That is stronger than attaching a
    tensor of zeros: it exercises the evaluator's ordinary clean path and
    guarantees the model clears its nonpersistent noise buffers.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not math.isfinite(relative_std) or relative_std < 0:
        raise ValueError("relative_std must be finite and nonnegative")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if scope not in {"all", "mlp"}:
        raise ValueError("scope must be 'all' or 'mlp'")

    if relative_std == 0:
        clear_inference_weight_noise_controls(batch)
        return

    reference = next((value for value in batch.values() if torch.is_tensor(value)), None)
    if reference is None:
        raise ValueError("batch must contain at least one tensor")
    device = reference.device
    batch[RELATIVE_STD_KEY] = torch.full(
        (batch_size,), relative_std, device=device, dtype=torch.float32
    )
    batch[SEED_KEY] = torch.full(
        (batch_size,), seed, device=device, dtype=torch.long
    )
    batch[SCOPE_KEY] = torch.full(
        (batch_size,), 0 if scope == "all" else 1, device=device, dtype=torch.long
    )


def clear_inference_weight_noise_controls(
    batch: MutableMapping[str, torch.Tensor],
) -> None:
    """Remove caller-owned inference perturbation controls if present."""

    batch.pop(RELATIVE_STD_KEY, None)
    batch.pop(SEED_KEY, None)
    batch.pop(SCOPE_KEY, None)


def scheduled_inference_model_call(
    model: Callable[..., Any],
    *,
    carry: Any,
    batch: MutableMapping[str, torch.Tensor],
    return_keys: set[str],
    schedule: CleanTailWeightNoiseSchedule | None,
    call_index: int,
) -> Any:
    """Call a DRM model under one scheduled, coherent perturbation scale.

    Controls are removed from the shared batch even when the model raises.
    The model's existing explicit-control path installs the same seeded noise
    direction at each nonzero scale and clears its nonpersistent buffers before
    every clean call. ``schedule=None`` is the ordinary evaluator path and does
    not add any controls.
    """

    if schedule is None:
        clear_inference_weight_noise_controls(batch)
        return model(carry=carry, batch=batch, return_keys=return_keys)

    relative_std = schedule.scale(call_index)
    set_inference_weight_noise_controls(
        batch,
        batch_size=_batch_size(batch),
        relative_std=relative_std,
        seed=schedule.seed,
        scope=schedule.scope,
    )
    try:
        return model(carry=carry, batch=batch, return_keys=return_keys)
    finally:
        clear_inference_weight_noise_controls(batch)


def _batch_size(batch: MutableMapping[str, torch.Tensor]) -> int:
    sizes = {
        int(value.shape[0])
        for value in batch.values()
        if torch.is_tensor(value) and value.ndim > 0
    }
    if not sizes:
        raise ValueError("batch must contain a non-scalar tensor")
    if len(sizes) != 1:
        raise ValueError("batch tensors disagree on batch size")
    return sizes.pop()
