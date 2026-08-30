"""CJ-DRM-lite: label-safe conjoint masked board reconstruction.

This branch is shared across both directions: reconstruct a partially corrupted
query input while seeing a corrupted proposed output, and reconstruct that
proposed output while seeing the corrupted known input.  It never reads query
labels, ``decode_latent``, or any target recurrent state.  The main multi-step
target DRM is unchanged and the pilot is reconstruction-only.

Corruption masks must be generated outside this module (training layer) with a
dedicated deterministic generator so ``rm.py`` does not consume uncontrolled
RNG.
"""

from __future__ import annotations

from dataclasses import dataclass

from models.grid_features.arc_features import MAX_GRID_SIZE
from models.grid_features.feature_heads import (
    GridFeatureContextEncoder,
    ResidualConvBlock,
)
from models.layers import CastedLinear, rms_norm
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class InputDenoisingOutput:
    """Result of one target-independent input reconstruction pass."""

    logits: torch.Tensor
    features: torch.Tensor
    feedback: torch.Tensor | None
    reconstruction_loss_per_example: torch.Tensor
    auxiliary_loss_per_example: torch.Tensor
    diagnostics: dict[str, torch.Tensor]


def valid_input_cell_mask(
    inputs: torch.Tensor,
    *,
    mask_token_id: int,
) -> torch.Tensor:
    """Boolean mask of ARC color cells (excludes pad, EOS, and MASK)."""

    return inputs.ge(2) & inputs.lt(mask_token_id)


def same_shape_negative_candidates(
    candidate_outputs: torch.Tensor,
    *,
    mask_token_id: int,
) -> torch.Tensor:
    """Build deterministic wrong candidates without changing canvas shape."""

    if candidate_outputs.ndim != 2:
        raise ValueError("candidate_outputs must have shape [batch, sequence]")
    color_count = mask_token_id - 2
    if color_count <= 1:
        raise ValueError("candidate vocabulary must contain at least two colors")
    valid = valid_input_cell_mask(
        candidate_outputs,
        mask_token_id=mask_token_id,
    )
    shifted_colors = 2 + torch.remainder(
        candidate_outputs.clamp_min(2) - 2 + 1,
        color_count,
    )
    negative = torch.where(valid, shifted_colors, candidate_outputs)
    if candidate_outputs.shape[0] > 1:
        rolled = torch.roll(candidate_outputs, 1, dims=0)
        rolled_valid = torch.roll(valid, 1, dims=0)
        same_shape = (valid == rolled_valid).all(dim=1)
        negative = torch.where(same_shape.unsqueeze(1), rolled, negative)
    return negative


def sample_input_corruption(
    clean_inputs: torch.Tensor,
    *,
    mask_token_id: int,
    clean_probability: float,
    mask_rates: tuple[float, ...] | list[float],
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample independent mild input corruption for one training batch.

    Regime schedule (default):
    * ``clean_probability`` mass keeps every cell clean (rate 0).
    * Remaining mass is split uniformly across ``mask_rates``.

    Returns ``(corrupted_inputs, corruption_mask, input_timesteps)`` where
    ``input_timesteps`` stores the per-example mask rate in ``[0, 1]``.
    """

    if clean_inputs.ndim != 2:
        raise ValueError("clean_inputs must have shape [batch, sequence]")
    if not 0.0 <= clean_probability <= 1.0:
        raise ValueError("clean_probability must be in [0, 1]")
    rates = tuple(float(rate) for rate in mask_rates)
    if not rates:
        raise ValueError("mask_rates must be non-empty when input denoising is on")
    if any(rate < 0.0 or rate > 1.0 for rate in rates):
        raise ValueError("each mask rate must be in [0, 1]")

    batch_size, _seq_len = clean_inputs.shape
    device = clean_inputs.device
    valid = valid_input_cell_mask(clean_inputs, mask_token_id=mask_token_id)

    regime = torch.rand(
        (batch_size,),
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    noisy_regime = regime >= clean_probability
    if rates:
        # Uniform assignment among rates for the non-clean mass.
        rate_index = torch.randint(
            0,
            len(rates),
            (batch_size,),
            device=device,
            generator=generator,
        )
        rate_table = torch.tensor(rates, device=device, dtype=torch.float32)
        selected_rates = rate_table[rate_index]
    else:
        selected_rates = torch.zeros(batch_size, device=device, dtype=torch.float32)
    input_timesteps = torch.where(
        noisy_regime,
        selected_rates,
        torch.zeros_like(selected_rates),
    )

    cell_noise = torch.rand(
        clean_inputs.shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    corruption_mask = valid & noisy_regime.unsqueeze(1) & (cell_noise < input_timesteps.unsqueeze(1))
    corrupted_inputs = torch.where(
        corruption_mask,
        torch.as_tensor(mask_token_id, device=device, dtype=clean_inputs.dtype),
        clean_inputs,
    )
    return corrupted_inputs, corruption_mask, input_timesteps


def sample_support_corruption(
    support_inputs: torch.Tensor,
    support_labels: torch.Tensor,
    support_mask: torch.Tensor,
    *,
    mask_token_id: int,
    mask_rates: tuple[float, ...] | list[float],
    generator: torch.Generator,
    corrupt_inputs: bool = True,
    corrupt_labels: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mildly mask support demonstration cells while keeping one clean pair.

    Returns
    -------
    corrupted_inputs, corrupted_labels, input_cell_mask, label_cell_mask
        Boolean cell masks are True where a valid color was replaced by MASK.
        Pair validity (``support_mask``) is unchanged: empty slots stay empty.
        At least one originally valid pair per example is left fully clean so
        the task is never reduced to pure noise.
    """

    if support_inputs.shape != support_labels.shape:
        raise ValueError("support inputs and labels must share a shape")
    if support_inputs.ndim != 3:
        raise ValueError("support tensors must have shape [batch, support, sequence]")
    if support_mask.shape != support_inputs.shape[:2]:
        raise ValueError("support_mask must have shape [batch, support]")
    rates = tuple(float(rate) for rate in mask_rates)
    if not rates:
        raise ValueError("mask_rates must be non-empty")
    if any(rate < 0.0 or rate > 1.0 for rate in rates):
        raise ValueError("each mask rate must be in [0, 1]")
    if not (corrupt_inputs or corrupt_labels):
        raise ValueError("at least one support side must be corruptible")

    batch_size, support_count, _seq = support_inputs.shape
    device = support_inputs.device
    pair_valid = support_mask.to(torch.bool)
    rate_table = torch.tensor(rates, device=device, dtype=torch.float32)
    rate_index = torch.randint(
        0,
        len(rates),
        (batch_size, support_count),
        device=device,
        generator=generator,
    )
    selected_rates = rate_table[rate_index]

    # Force one clean pair among valid slots (or no-op when an example has none).
    clean_pair = torch.zeros(
        (batch_size, support_count),
        device=device,
        dtype=torch.bool,
    )
    for batch_index in range(batch_size):
        valid_indices = torch.nonzero(pair_valid[batch_index], as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            continue
        pick = torch.randint(
            0,
            int(valid_indices.numel()),
            (1,),
            device=device,
            generator=generator,
        )
        clean_pair[batch_index, valid_indices[pick]] = True

    corruptible_pairs = pair_valid & ~clean_pair
    cell_noise_inputs = torch.rand(
        support_inputs.shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    cell_noise_labels = torch.rand(
        support_labels.shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    input_valid = valid_input_cell_mask(
        support_inputs.reshape(batch_size * support_count, -1),
        mask_token_id=mask_token_id,
    ).view(batch_size, support_count, -1)
    label_valid = valid_input_cell_mask(
        support_labels.reshape(batch_size * support_count, -1),
        mask_token_id=mask_token_id,
    ).view(batch_size, support_count, -1)
    # Labels may use ignore_id (-100) or pad outside the canvas; only colors
    # are eligible for masking.
    rate = selected_rates.unsqueeze(-1)
    input_cell_mask = corrupt_inputs & corruptible_pairs.unsqueeze(-1) & input_valid & (cell_noise_inputs < rate)
    label_cell_mask = corrupt_labels & corruptible_pairs.unsqueeze(-1) & label_valid & (cell_noise_labels < rate)
    mask_value = torch.as_tensor(mask_token_id, device=device, dtype=support_inputs.dtype)
    corrupted_inputs = torch.where(input_cell_mask, mask_value, support_inputs)
    corrupted_labels = torch.where(label_cell_mask, mask_value, support_labels)
    return (
        corrupted_inputs,
        corrupted_labels,
        input_cell_mask,
        label_cell_mask,
    )


def support_context_consistency_loss(
    clean_context: torch.Tensor,
    noisy_context: torch.Tensor,
    *,
    example_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pull noisy support encodings toward a stopped-gradient clean teacher.

    ``L = ||norm(c_τ) - sg(norm(c_0))||_2^2`` averaged over active examples.
    """

    if clean_context.shape != noisy_context.shape or clean_context.ndim != 2:
        raise ValueError("support contexts must have matching [batch, hidden] shapes")
    batch_size = clean_context.shape[0]
    if example_mask is None:
        example_mask = torch.ones(batch_size, device=clean_context.device, dtype=torch.bool)
    elif example_mask.shape != (batch_size,):
        raise ValueError("example_mask must have shape [batch]")
    if example_mask.dtype != torch.bool:
        raise ValueError("example_mask must be boolean")

    clean_norm = F.layer_norm(clean_context.to(torch.float32), (clean_context.shape[-1],))
    noisy_norm = F.layer_norm(noisy_context.to(torch.float32), (noisy_context.shape[-1],))
    per_example = (noisy_norm - clean_norm.detach()).square().mean(dim=-1)
    active = example_mask.to(torch.float32)
    denom = active.sum().clamp_min(1.0)
    loss = (per_example * active).sum() / denom
    with torch.no_grad():
        cosine = F.cosine_similarity(noisy_norm, clean_norm, dim=-1)
        diagnostics = {
            "context_consistency_loss": loss.detach(),
            "context_consistency_cosine": (cosine * active).sum() / denom,
            "context_consistency_active_fraction": active.mean(),
        }
    return per_example, diagnostics


def masked_token_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    corruption_mask: torch.Tensor,
) -> torch.Tensor:
    """Per-example mean CE over corrupted cells only (0 when none)."""

    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocab]")
    if targets.shape != logits.shape[:2]:
        raise ValueError("targets must match logits batch/sequence shape")
    if corruption_mask.shape != targets.shape:
        raise ValueError("corruption_mask must match targets shape")
    if corruption_mask.dtype != torch.bool:
        raise ValueError("corruption_mask must be boolean")

    token_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).to(torch.float32),
        targets.reshape(-1).long(),
        reduction="none",
    ).view_as(targets)
    mask_f = corruption_mask.to(torch.float32)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (token_loss * mask_f).sum(dim=1) / denom


class InputDenoisingAdapter(nn.Module):
    """Small 2-D adapter that reconstructs masked input cells categorically.

    The encoder never receives labels or target recurrence state.  When
    ``feedback_enabled=False`` the module reports logits and diagnostics only.
    When feedback is enabled, a zero-initialized low-rank projection produces an
    optional residual over *corrupted* cells for later experiments.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        task_dim: int,
        hidden_size: int,
        mask_token_id: int,
        channels: int = 64,
        num_blocks: int = 2,
        reconstruction_weight: float = 0.03,
        feedback_enabled: bool = False,
        feedback_rank: int = 64,
        candidate_conditioning: bool = False,
        candidate_fusion_blocks: int = 1,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if task_dim < 0:
            raise ValueError("task_dim must be nonnegative")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if reconstruction_weight < 0:
            raise ValueError("reconstruction_weight must be nonnegative")
        if feedback_rank <= 0:
            raise ValueError("feedback_rank must be positive")
        if candidate_fusion_blocks <= 0:
            raise ValueError("candidate_fusion_blocks must be positive")
        if not 0 <= mask_token_id < vocab_size:
            raise ValueError("mask_token_id must be a valid vocabulary index")

        self.vocab_size = vocab_size
        self.task_dim = task_dim
        self.hidden_size = hidden_size
        self.mask_token_id = mask_token_id
        self.channels = channels
        self.reconstruction_weight = reconstruction_weight
        self.feedback_enabled = feedback_enabled
        self.feedback_rank = feedback_rank
        self.candidate_conditioning = candidate_conditioning
        self.norm_eps = norm_eps

        self.context = GridFeatureContextEncoder(
            vocab_size=vocab_size,
            puzzle_dim=task_dim,
            channels=channels,
            num_blocks=num_blocks,
        )
        # Condition the spatial trunk on the independent input noise clock.
        self.timestep_proj = nn.Linear(1, channels, bias=True)
        self.token_head = nn.Linear(channels, vocab_size, bias=True)

        if candidate_conditioning:
            self.candidate_context = GridFeatureContextEncoder(
                vocab_size=vocab_size,
                puzzle_dim=task_dim,
                channels=channels,
                num_blocks=num_blocks,
            )
            self.candidate_fusion = nn.Sequential(
                nn.Conv2d(2 * channels, channels, kernel_size=1),
                *[ResidualConvBlock(channels) for _ in range(candidate_fusion_blocks)],
            )
        else:
            self.candidate_context = None
            self.candidate_fusion = None

        if feedback_enabled:
            self.feedback_down = CastedLinear(channels, feedback_rank, bias=False)
            self.feedback_up = CastedLinear(feedback_rank, hidden_size, bias=False)
            with torch.no_grad():
                self.feedback_up.weight.zero_()
        else:
            self.feedback_down = None
            self.feedback_up = None

    def _spatial_features(
        self,
        inputs: torch.Tensor,
        task_vector: torch.Tensor,
        timesteps: torch.Tensor,
        position_mask: torch.Tensor,
        candidate_outputs: torch.Tensor | None,
    ) -> torch.Tensor:
        context_dtype = self.context.token_embedding.weight.dtype
        # Training labels use ``IGNORE_LABEL_ID`` (-100) outside the output
        # canvas.  The position mask correctly excludes those cells, but an
        # embedding lookup happens before the spatial mask is applied.  Map
        # every excluded position to PAD before either directional encoder so
        # output-as-input reconstruction never indexes the vocabulary with an
        # ignore sentinel.
        safe_inputs = torch.where(
            position_mask,
            inputs,
            torch.zeros_like(inputs),
        )
        _global, spatial = self.context(
            safe_inputs,
            position_mask,
            task_vector.to(context_dtype),
        )
        # spatial: [B, 30, 30, C]
        time_bias = self.timestep_proj(timesteps.to(context_dtype).view(-1, 1)).view(
            inputs.shape[0], 1, 1, self.channels
        )
        spatial = spatial + time_bias
        if not self.candidate_conditioning:
            return spatial
        if candidate_outputs is None:
            raise ValueError("candidate_outputs are required for candidate-conditioned input denoising")
        if candidate_outputs.shape != inputs.shape:
            raise ValueError("candidate_outputs must match inputs shape")
        candidate_valid = valid_input_cell_mask(
            candidate_outputs,
            mask_token_id=self.mask_token_id,
        )
        safe_candidates = torch.where(
            candidate_valid,
            candidate_outputs,
            torch.zeros_like(candidate_outputs),
        )
        assert self.candidate_context is not None
        assert self.candidate_fusion is not None
        _candidate_global, candidate_spatial = self.candidate_context(
            safe_candidates,
            candidate_valid,
            task_vector.to(context_dtype),
        )
        fused = torch.cat((spatial, candidate_spatial), dim=-1)
        fused = fused.permute(0, 3, 1, 2).contiguous()
        return self.candidate_fusion(fused).permute(0, 2, 3, 1).contiguous()

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        clean_targets: torch.Tensor,
        corruption_mask: torch.Tensor,
        task_vector: torch.Tensor,
        timesteps: torch.Tensor,
        candidate_outputs: torch.Tensor | None = None,
    ) -> InputDenoisingOutput:
        """Predict categorical tokens for corrupted input cells only."""

        if inputs.shape != clean_targets.shape:
            raise ValueError("inputs and clean_targets must share a shape")
        if corruption_mask.shape != inputs.shape:
            raise ValueError("corruption_mask must match inputs shape")
        if corruption_mask.dtype != torch.bool:
            raise ValueError("corruption_mask must be boolean")
        if timesteps.shape != (inputs.shape[0],):
            raise ValueError("timesteps must have shape [batch]")
        if task_vector.shape[0] != inputs.shape[0]:
            raise ValueError("task_vector batch size must match inputs")
        if task_vector.shape[-1] != self.task_dim:
            raise ValueError("task_vector width must match task_dim")

        # Positions that participate in the 2-D grid: originally valid colors
        # (including cells that have been replaced by MASK).  Never treat
        # pad/EOS as grid content.
        originally_valid = valid_input_cell_mask(
            clean_targets,
            mask_token_id=self.mask_token_id,
        )
        position_mask = originally_valid
        # Hard guarantee: a masked cell's clean token ID must not reach the
        # encoder.  Callers must already have written the mask token.
        if corruption_mask.any() and (inputs[corruption_mask] != self.mask_token_id).any():
            raise RuntimeError("corrupted cells must carry the mask token id")

        spatial = self._spatial_features(
            inputs,
            task_vector,
            timesteps,
            position_mask,
            candidate_outputs,
        )
        batch_size = inputs.shape[0]
        features = spatial.reshape(batch_size, MAX_GRID_SIZE * MAX_GRID_SIZE, self.channels)
        if features.shape[1] != inputs.shape[1]:
            raise ValueError(f"sequence length {inputs.shape[1]} is not a padded 30x30 grid")
        logits = self.token_head(features).to(torch.float32)

        reconstruction_loss_per_example = masked_token_cross_entropy(
            logits,
            clean_targets,
            corruption_mask,
        )
        auxiliary_loss_per_example = reconstruction_loss_per_example * self.reconstruction_weight

        feedback = None
        if self.feedback_enabled:
            assert self.feedback_down is not None
            assert self.feedback_up is not None
            correction = self.feedback_up(F.silu(self.feedback_down(rms_norm(features, self.norm_eps))))
            feedback = correction * corruption_mask.unsqueeze(-1).to(correction.dtype)

        with torch.no_grad():
            masked_count = corruption_mask.sum().to(torch.float32)
            total_valid = originally_valid.sum().to(torch.float32)
            if masked_count > 0:
                preds = logits.argmax(dim=-1)
                correct = ((preds == clean_targets) & corruption_mask).sum().to(torch.float32)
                accuracy = correct / masked_count
            else:
                accuracy = torch.zeros((), device=inputs.device, dtype=torch.float32)
            diagnostics = {
                "masked_cell_fraction": masked_count / max(float(corruption_mask.numel()), 1.0),
                "masked_cells_per_example": masked_count / max(batch_size, 1),
                "valid_cell_fraction": total_valid / max(float(originally_valid.numel()), 1.0),
                "reconstruction_accuracy": accuracy,
                "mean_timestep": timesteps.to(torch.float32).mean(),
                "feedback_enabled": torch.tensor(
                    float(self.feedback_enabled),
                    device=inputs.device,
                    dtype=torch.float32,
                ),
                "candidate_conditioning_enabled": torch.tensor(
                    float(self.candidate_conditioning),
                    device=inputs.device,
                    dtype=torch.float32,
                ),
                "reconstruction_weight": torch.tensor(
                    self.reconstruction_weight,
                    device=inputs.device,
                    dtype=torch.float32,
                ),
            }
            if feedback is not None:
                feedback_dims = corruption_mask.sum(dim=1).to(torch.float32) * self.hidden_size
                diagnostics["feedback_rms"] = (
                    feedback.detach().to(torch.float32).square().sum().div(feedback_dims.sum().clamp_min(1)).sqrt()
                )
            else:
                diagnostics["feedback_rms"] = torch.zeros(
                    (),
                    device=inputs.device,
                    dtype=torch.float32,
                )

        return InputDenoisingOutput(
            logits=logits,
            features=features,
            feedback=feedback,
            reconstruction_loss_per_example=reconstruction_loss_per_example,
            auxiliary_loss_per_example=auxiliary_loss_per_example,
            diagnostics=diagnostics,
        )
