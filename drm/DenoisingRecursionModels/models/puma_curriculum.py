"""Teacher-forced progressive-unmasking primitives for DRM experiments.

This module intentionally contains no training-loop state.  It provides the
label-safe transition that a later streaming curriculum can call after its
ordinary denoising forward pass.  Keeping the transition pure makes the main
PUMA invariant testable: the reveal *positions* depend only on the model's
visible-state logits, while clean targets are consulted only after selection
to fill those positions.

The implementation is PUMA-inspired rather than a claim of paper-faithful
revocable DRM training.  These transitions are monotone; a future revocable
variant must be named and evaluated separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class ProgressiveUnmaskingTransition:
    """One teacher-forced monotone transition for a batch of output grids."""

    tokens: torch.Tensor
    masked: torch.Tensor
    revealed: torch.Tensor
    confidence: torch.Tensor
    remaining_mask_fraction: torch.Tensor


class ProgressiveUnmaskingBuffer:
    """Per-row streaming teacher-forced chains with resumable tensor state.

    Incoming rows replace only chains that completed after the preceding
    transition.  All other rows retain the exact online-augmented example and
    support context with which their chain began.  The caller remains
    responsible for invoking :meth:`advance` once after every model update.
    """

    _FORMAT_VERSION = 1

    def __init__(
        self,
        *,
        mask_token_id: int,
        reveals_per_step: int,
        confidence_threshold: float | None = None,
    ) -> None:
        if mask_token_id < 0:
            raise ValueError("mask token id must be nonnegative")
        if reveals_per_step <= 0:
            raise ValueError("reveals per step must be positive")
        if confidence_threshold is not None and not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence threshold must be between zero and one")
        self.mask_token_id = int(mask_token_id)
        self.reveals_per_step = int(reveals_per_step)
        self.confidence_threshold = confidence_threshold
        self._batch: dict[str, torch.Tensor] | None = None
        self._tokens: torch.Tensor | None = None
        self._masked: torch.Tensor | None = None
        self._stage: torch.Tensor | None = None
        self._last_refreshed: torch.Tensor | None = None

    @staticmethod
    def _validate_tensor_batch(batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if "labels" not in batch:
            raise KeyError("progressive unmasking requires labels")
        if not batch:
            raise ValueError("progressive unmasking batch is empty")
        if any(not isinstance(value, torch.Tensor) for value in batch.values()):
            raise TypeError("progressive unmasking buffer accepts tensor batches only")
        labels = batch["labels"]
        if labels.ndim != 2 or labels.shape[0] == 0:
            raise ValueError("labels must have shape [nonempty batch, cells]")
        return {key: value for key, value in batch.items()}

    def _initialize(self, incoming: Mapping[str, torch.Tensor]) -> None:
        validated = self._validate_tensor_batch(incoming)
        self._batch = {
            key: value.detach().clone() for key, value in validated.items()
        }
        labels = self._batch["labels"]
        valid = labels != -100
        self._tokens, self._masked = initialize_progressive_unmasking_state(
            labels,
            valid,
            mask_token_id=self.mask_token_id,
        )
        self._stage = torch.zeros(
            labels.shape[0], device=labels.device, dtype=torch.long
        )
        self._last_refreshed = torch.ones(
            labels.shape[0], device=labels.device, dtype=torch.bool
        )

    def _refresh_complete_rows(
        self,
        incoming: Mapping[str, torch.Tensor],
    ) -> None:
        assert self._batch is not None
        assert self._tokens is not None
        assert self._masked is not None
        assert self._stage is not None
        validated = self._validate_tensor_batch(incoming)
        if set(validated) != set(self._batch):
            raise ValueError("incoming progressive batch keys changed")
        batch_size = self._batch["labels"].shape[0]
        if validated["labels"].shape[0] != batch_size:
            raise ValueError("incoming progressive batch size changed")
        refresh = ~self._masked.any(dim=-1)
        for key, stored in self._batch.items():
            fresh = validated[key]
            if fresh.shape != stored.shape or fresh.dtype != stored.dtype:
                raise ValueError(f"incoming progressive tensor changed for {key}")
            if stored.ndim > 0 and stored.shape[0] == batch_size:
                selector = refresh.view(
                    (batch_size,) + (1,) * (stored.ndim - 1)
                )
                self._batch[key] = torch.where(
                    selector,
                    fresh.detach(),
                    stored,
                ).clone()
            elif not torch.equal(fresh, stored):
                raise ValueError(
                    f"non-batched progressive tensor changed for {key}"
                )
        labels = self._batch["labels"]
        valid = labels != -100
        reset_tokens = torch.where(
            valid,
            torch.full_like(labels, self.mask_token_id),
            labels,
        )
        self._tokens = torch.where(refresh.unsqueeze(1), reset_tokens, self._tokens)
        self._masked = torch.where(refresh.unsqueeze(1), valid, self._masked)
        self._stage = torch.where(refresh, torch.zeros_like(self._stage), self._stage)
        self._last_refreshed = refresh

    def prepare_batch(
        self,
        incoming: Mapping[str, torch.Tensor],
        *,
        schedule_mask_ratios: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return the buffered clean batch with its current output state."""

        if self._batch is None:
            self._initialize(incoming)
        else:
            self._refresh_complete_rows(incoming)
        assert self._batch is not None
        assert self._tokens is not None
        assert self._masked is not None
        valid = self._batch["labels"] != -100
        remaining = (self._masked & valid).sum(dim=-1).to(torch.float32)
        remaining /= valid.sum(dim=-1).clamp_min(1).to(torch.float32)
        timesteps = nearest_mask_schedule_timestep(
            remaining,
            schedule_mask_ratios,
        )
        prepared = {
            key: value.clone() for key, value in self._batch.items()
        }
        prepared["drm_training_initial_tokens"] = self._tokens.clone()
        prepared["drm_training_initial_mask"] = self._masked.clone()
        prepared["drm_training_initial_timesteps"] = timesteps
        return prepared

    def advance(self, logits: torch.Tensor) -> ProgressiveUnmaskingTransition:
        """Advance every active row after the current optimizer forward."""

        if self._batch is None or self._tokens is None or self._masked is None:
            raise RuntimeError("prepare_batch must be called before advance")
        assert self._stage is not None
        labels = self._batch["labels"]
        active = self._masked.any(dim=-1)
        transition = progressive_teacher_forced_step(
            logits,
            labels,
            self._tokens,
            self._masked,
            labels != -100,
            mask_token_id=self.mask_token_id,
            reveals_per_step=self.reveals_per_step,
            confidence_threshold=self.confidence_threshold,
        )
        self._tokens = transition.tokens.detach().clone()
        self._masked = transition.masked.detach().clone()
        self._stage = self._stage + active.to(torch.long)
        return transition

    @property
    def stage(self) -> torch.Tensor:
        if self._stage is None:
            raise RuntimeError("progressive buffer is uninitialized")
        return self._stage.clone()

    @property
    def last_refreshed(self) -> torch.Tensor:
        if self._last_refreshed is None:
            raise RuntimeError("progressive buffer is uninitialized")
        return self._last_refreshed.clone()

    def state_dict(self) -> dict[str, Any]:
        if self._batch is None or self._tokens is None or self._masked is None:
            return {
                "format_version": self._FORMAT_VERSION,
                "mask_token_id": self.mask_token_id,
                "reveals_per_step": self.reveals_per_step,
                "confidence_threshold": self.confidence_threshold,
                "initialized": False,
            }
        assert self._stage is not None
        return {
            "format_version": self._FORMAT_VERSION,
            "mask_token_id": self.mask_token_id,
            "reveals_per_step": self.reveals_per_step,
            "confidence_threshold": self.confidence_threshold,
            "initialized": True,
            "batch": {
                key: value.detach().cpu().clone()
                for key, value in self._batch.items()
            },
            "tokens": self._tokens.detach().cpu().clone(),
            "masked": self._masked.detach().cpu().clone(),
            "stage": self._stage.detach().cpu().clone(),
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        device: torch.device | str,
    ) -> None:
        if int(state.get("format_version", -1)) != self._FORMAT_VERSION:
            raise ValueError("unsupported progressive buffer format")
        if int(state.get("mask_token_id", -1)) != self.mask_token_id:
            raise ValueError("progressive buffer mask token changed")
        if int(state.get("reveals_per_step", -1)) != self.reveals_per_step:
            raise ValueError("progressive buffer reveal quota changed")
        if state.get("confidence_threshold") != self.confidence_threshold:
            raise ValueError("progressive buffer confidence threshold changed")
        if not bool(state.get("initialized", True)):
            self._batch = None
            self._tokens = None
            self._masked = None
            self._stage = None
            self._last_refreshed = None
            return
        batch = state.get("batch")
        if not isinstance(batch, Mapping):
            raise ValueError("progressive buffer checkpoint has no batch")
        loaded_batch = {
            str(key): value.to(device=device).clone()
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        if len(loaded_batch) != len(batch):
            raise TypeError("progressive buffer checkpoint batch is not tensor-only")
        self._batch = self._validate_tensor_batch(loaded_batch)
        self._tokens = state["tokens"].to(device=device).clone()
        self._masked = state["masked"].to(device=device).clone()
        self._stage = state["stage"].to(device=device).clone()
        expected = self._batch["labels"].shape
        if self._tokens.shape != expected or self._masked.shape != expected:
            raise ValueError("progressive buffer checkpoint state shape changed")
        if self._masked.dtype != torch.bool:
            raise ValueError("progressive buffer checkpoint mask is not boolean")
        if self._stage.shape != (expected[0],):
            raise ValueError("progressive buffer checkpoint stage shape changed")
        self._last_refreshed = torch.zeros(
            expected[0], device=device, dtype=torch.bool
        )


def initialize_progressive_unmasking_state(
    clean_tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mask_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a fully masked valid region and its boolean mask.

    Positions outside ``valid_mask`` retain their clean sentinel value.  They
    are never eligible for selection and therefore cannot alter reveal order.
    """

    if clean_tokens.ndim != 2:
        raise ValueError("clean tokens must have shape [batch, cells]")
    if valid_mask.shape != clean_tokens.shape or valid_mask.dtype != torch.bool:
        raise ValueError("valid mask must be boolean and match clean tokens")
    if mask_token_id < 0:
        raise ValueError("mask token id must be nonnegative")
    masked = valid_mask.clone()
    tokens = torch.where(
        masked,
        torch.full_like(clean_tokens, int(mask_token_id)),
        clean_tokens,
    )
    return tokens, masked


def _clean_token_confidence(
    logits: torch.Tensor,
    *,
    mask_token_id: int,
) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, cells, vocabulary]")
    if not 0 <= mask_token_id < logits.shape[-1]:
        raise ValueError("mask token id is outside the vocabulary")
    clean_logits = logits.detach().to(torch.float32).clone()
    clean_logits[..., mask_token_id] = -torch.inf
    return torch.softmax(clean_logits, dim=-1).amax(dim=-1)


def progressive_teacher_forced_step(
    logits: torch.Tensor,
    clean_tokens: torch.Tensor,
    current_tokens: torch.Tensor,
    current_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mask_token_id: int,
    reveals_per_step: int,
    confidence_threshold: float | None = None,
) -> ProgressiveUnmaskingTransition:
    """Advance monotone chains using label-blind confidence selection.

    Each non-complete row reveals its ``reveals_per_step`` most-confident
    currently masked positions.  If ``confidence_threshold`` is set, every
    additional eligible position at or above that threshold is fast-forwarded
    in the same transition.  Only after this selection is fixed are the chosen
    positions filled from ``clean_tokens``.
    """

    if clean_tokens.ndim != 2:
        raise ValueError("clean tokens must have shape [batch, cells]")
    expected = clean_tokens.shape
    for name, tensor in (
        ("current tokens", current_tokens),
        ("current mask", current_mask),
        ("valid mask", valid_mask),
    ):
        if tensor.shape != expected:
            raise ValueError(f"{name} must match clean tokens")
    if current_mask.dtype != torch.bool or valid_mask.dtype != torch.bool:
        raise ValueError("current and valid masks must be boolean")
    if logits.shape[:2] != expected:
        raise ValueError("logits batch/cell dimensions must match clean tokens")
    if reveals_per_step <= 0:
        raise ValueError("reveals per step must be positive")
    if confidence_threshold is not None and not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence threshold must be between zero and one")
    if bool((current_mask & ~valid_mask).any()):
        raise ValueError("current mask contains an invalid position")
    if bool((current_tokens[current_mask] != int(mask_token_id)).any()):
        raise ValueError("currently masked positions must contain the mask token")

    confidence = _clean_token_confidence(logits, mask_token_id=mask_token_id)
    eligible = current_mask & valid_mask
    # Stable sorting gives deterministic raster-order tie breaking without
    # consulting clean targets.
    ranked = torch.argsort(
        confidence.masked_fill(~eligible, -torch.inf),
        dim=-1,
        descending=True,
        stable=True,
    )
    eligible_counts = eligible.sum(dim=-1)
    take_counts = eligible_counts.clamp(max=int(reveals_per_step))
    rank_index = torch.arange(
        expected[1], device=clean_tokens.device
    ).unsqueeze(0)
    take_by_rank = rank_index < take_counts.unsqueeze(1)
    revealed = torch.zeros_like(eligible)
    revealed.scatter_(dim=-1, index=ranked, src=take_by_rank)
    revealed &= eligible
    if confidence_threshold is not None:
        revealed |= eligible & (confidence >= float(confidence_threshold))

    next_tokens = torch.where(revealed, clean_tokens, current_tokens)
    next_mask = current_mask & ~revealed
    remaining = (next_mask & valid_mask).sum(dim=-1).to(torch.float32)
    valid_counts = valid_mask.sum(dim=-1).clamp_min(1).to(torch.float32)
    remaining /= valid_counts
    return ProgressiveUnmaskingTransition(
        tokens=next_tokens,
        masked=next_mask,
        revealed=revealed,
        confidence=confidence,
        remaining_mask_fraction=remaining,
    )


def nearest_mask_schedule_timestep(
    remaining_mask_fraction: torch.Tensor,
    schedule_mask_ratios: torch.Tensor,
) -> torch.Tensor:
    """Map realized mask fractions to their nearest discrete train timestep."""

    if remaining_mask_fraction.ndim != 1:
        raise ValueError("remaining mask fraction must have shape [batch]")
    if schedule_mask_ratios.ndim != 1 or schedule_mask_ratios.numel() == 0:
        raise ValueError("schedule mask ratios must be a nonempty vector")
    if bool(
        (~torch.isfinite(remaining_mask_fraction)).any()
        or (remaining_mask_fraction < 0).any()
        or (remaining_mask_fraction > 1).any()
    ):
        raise ValueError("remaining mask fractions must be finite in [0, 1]")
    ratios = schedule_mask_ratios.to(
        device=remaining_mask_fraction.device,
        dtype=torch.float32,
    )
    if bool(
        (~torch.isfinite(ratios)).any()
        or (ratios < 0).any()
        or (ratios > 1).any()
    ):
        raise ValueError("schedule mask ratios must be finite in [0, 1]")
    distance = (
        remaining_mask_fraction.to(torch.float32).unsqueeze(1)
        - ratios.unsqueeze(0)
    ).abs()
    return distance.argmin(dim=1).to(torch.long)
