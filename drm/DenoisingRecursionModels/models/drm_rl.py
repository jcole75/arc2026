"""Policy and verifier utilities for mask-aware DRM reinforcement learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from models.losses import IGNORE_LABEL_ID, log_stablemax


@dataclass
class PolicyActions:
    """Actions sampled at one DRM denoising boundary."""

    tokens: torch.Tensor
    position_order: torch.Tensor
    keep_count: int
    token_log_prob: torch.Tensor
    position_log_prob: torch.Tensor
    token_entropy: torch.Tensor


def core_logits(core_outputs: tuple) -> torch.Tensor:
    """Extract logits without depending on optional core diagnostics outputs."""
    if len(core_outputs) < 2 or not isinstance(core_outputs[1], torch.Tensor):
        raise TypeError("recursive core outputs must contain logits at index 1")
    return core_outputs[1]


def repeat_batch(batch: Dict[str, torch.Tensor], repeats: int) -> Dict[str, torch.Tensor]:
    """Repeat each prompt contiguously for group-relative rollouts."""
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    return {
        key: value.repeat_interleave(repeats, dim=0)
        for key, value in batch.items()
    }


def _policy_log_probs(
    logits: torch.Tensor,
    *,
    mask_token_id: int,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("token temperature must be positive")
    vocab_size = logits.shape[-1]
    if not 0 <= mask_token_id < vocab_size:
        raise ValueError(
            f"mask_token_id={mask_token_id} is outside vocab size {vocab_size}"
        )

    legal_ids = torch.arange(vocab_size, device=logits.device) != mask_token_id
    legal_log_probs = log_stablemax(
        logits[..., legal_ids].to(torch.float32) / temperature,
        dim=-1,
    )
    full_log_probs = torch.full(
        logits.shape,
        -torch.inf,
        device=logits.device,
        dtype=legal_log_probs.dtype,
    )
    full_log_probs[..., legal_ids] = legal_log_probs
    return full_log_probs


def plackett_luce_log_prob(
    scores: torch.Tensor,
    order: torch.Tensor,
    keep_count: int,
) -> torch.Tensor:
    """Return the mean log-probability of an ordered prefix sampled without replacement.

    A full ordering lets the denominators be computed with one reverse
    ``logcumsumexp`` instead of a Python loop over grid positions.
    """
    if scores.ndim != 2 or order.shape != scores.shape:
        raise ValueError("scores and order must both have shape [batch, positions]")
    num_positions = scores.shape[1]
    if not 0 <= keep_count <= num_positions:
        raise ValueError("keep_count is outside the position range")
    if keep_count == 0 or keep_count == num_positions:
        return torch.zeros(
            scores.shape[0], device=scores.device, dtype=scores.dtype
        )

    ordered_scores = scores.gather(1, order)
    log_denominators = torch.flip(
        torch.logcumsumexp(torch.flip(ordered_scores, dims=(1,)), dim=1),
        dims=(1,),
    )
    selected_log_probs = (
        ordered_scores[:, :keep_count] - log_denominators[:, :keep_count]
    )
    return selected_log_probs.mean(dim=1)


def action_log_probs(
    logits: torch.Tensor,
    *,
    tokens: torch.Tensor,
    position_order: torch.Tensor,
    keep_count: int,
    mask_token_id: int,
    token_temperature: float,
    position_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute normalized token and position log-probabilities for actions."""
    if position_temperature <= 0:
        raise ValueError("position temperature must be positive")
    if tokens.shape != logits.shape[:-1]:
        raise ValueError("tokens must match the non-vocabulary logits dimensions")

    log_probs = _policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=token_temperature,
    )
    sampled_log_probs = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    num_positions = tokens.shape[1]
    if keep_count == num_positions:
        token_log_prob = sampled_log_probs.mean(dim=1)
    elif keep_count == 0:
        token_log_prob = torch.zeros(
            tokens.shape[0],
            device=tokens.device,
            dtype=sampled_log_probs.dtype,
        )
    else:
        selected = position_order[:, :keep_count]
        token_log_prob = sampled_log_probs.gather(1, selected).mean(dim=1)

    position_scores = sampled_log_probs / position_temperature
    position_log_prob = plackett_luce_log_prob(
        position_scores,
        position_order,
        keep_count,
    )

    finite_log_probs = torch.where(
        torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs)
    )
    probabilities = torch.where(
        torch.isfinite(log_probs), log_probs.exp(), torch.zeros_like(log_probs)
    )
    token_entropy = -(probabilities * finite_log_probs).sum(dim=-1).mean(dim=1)
    return token_log_prob, position_log_prob, token_entropy


@torch.no_grad()
def sample_actions(
    logits: torch.Tensor,
    *,
    keep_count: int,
    mask_token_id: int,
    token_temperature: float,
    position_temperature: float,
    generator: torch.Generator | None = None,
) -> PolicyActions:
    """Sample grid values and an ordered Plackett-Luce position action."""
    log_probs = _policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=token_temperature,
    )
    probabilities = log_probs.exp()
    flat_tokens = torch.multinomial(
        probabilities.reshape(-1, probabilities.shape[-1]),
        num_samples=1,
        replacement=True,
        generator=generator,
    )
    tokens = flat_tokens.reshape(*logits.shape[:-1])
    sampled_log_probs = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    position_scores = sampled_log_probs / position_temperature
    uniform = torch.rand(
        position_scores.shape,
        device=position_scores.device,
        dtype=position_scores.dtype,
        generator=generator,
    ).clamp_(min=torch.finfo(position_scores.dtype).tiny, max=1 - 1e-7)
    gumbels = -torch.log(-torch.log(uniform))
    position_order = torch.argsort(position_scores + gumbels, dim=1, descending=True)

    token_log_prob, position_log_prob, token_entropy = action_log_probs(
        logits,
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        mask_token_id=mask_token_id,
        token_temperature=token_temperature,
        position_temperature=position_temperature,
    )
    return PolicyActions(
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        token_log_prob=token_log_prob,
        position_log_prob=position_log_prob,
        token_entropy=token_entropy,
    )


def apply_position_action(
    tokens: torch.Tensor,
    position_order: torch.Tensor,
    *,
    keep_count: int,
    mask_token_id: int,
) -> torch.Tensor:
    """Commit the selected positions and remask every other position."""
    if tokens.shape != position_order.shape:
        raise ValueError("tokens and position_order must have identical shapes")
    if not 0 <= keep_count <= tokens.shape[1]:
        raise ValueError("keep_count is outside the position range")
    if keep_count == tokens.shape[1]:
        return tokens.clone()

    output = torch.full_like(tokens, mask_token_id)
    if keep_count:
        selected = position_order[:, :keep_count]
        output.scatter_(1, selected, tokens.gather(1, selected))
    return output


def arc_verifier_reward(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    grid_size: int = 30,
    exact_weight: float = 2.0,
    dimension_weight: float = 0.5,
    cell_weight: float = 1.0,
    invalid_weight: float = 0.25,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Score encoded ARC canvases without rewarding padded-background accuracy."""
    if predictions.shape != labels.shape or predictions.ndim != 2:
        raise ValueError("predictions and labels must have shape [batch, sequence]")
    if predictions.shape[1] != grid_size * grid_size:
        raise ValueError("sequence length does not match grid_size squared")

    valid_examples = (labels != IGNORE_LABEL_ID).any(dim=1)
    safe_labels = torch.where(labels == IGNORE_LABEL_ID, 0, labels)
    exact = ((predictions == safe_labels) | (labels == IGNORE_LABEL_ID)).all(dim=1)
    exact = exact & valid_examples

    pred_canvas = predictions.reshape(-1, grid_size, grid_size)
    label_canvas = safe_labels.reshape(-1, grid_size, grid_size)
    pred_cells = pred_canvas >= 2
    label_cells = label_canvas >= 2

    batch_size = predictions.shape[0]
    dimensions = torch.zeros(batch_size, device=predictions.device)
    cell_accuracy = torch.zeros_like(dimensions)
    invalid_fraction = torch.zeros_like(dimensions)

    for row in range(batch_size):
        target_positions = torch.nonzero(label_cells[row], as_tuple=False)
        predicted_positions = torch.nonzero(pred_cells[row], as_tuple=False)
        if target_positions.numel() == 0:
            continue

        target_min = target_positions.amin(dim=0)
        target_max = target_positions.amax(dim=0)
        target_shape = target_max - target_min + 1

        if predicted_positions.numel():
            predicted_shape = (
                predicted_positions.amax(dim=0)
                - predicted_positions.amin(dim=0)
                + 1
            )
            dimensions[row] = (predicted_shape == target_shape).all().to(torch.float32)

        r0, c0 = (int(value.item()) for value in target_min)
        r1, c1 = (int(value.item()) + 1 for value in target_max)
        target_region = label_canvas[row, r0:r1, c0:c1]
        predicted_region = pred_canvas[row, r0:r1, c0:c1]
        cell_accuracy[row] = (
            predicted_region == target_region
        ).to(torch.float32).mean()

        outside = pred_cells[row].clone()
        outside[r0:r1, c0:c1] = False
        invalid_fraction[row] = (
            outside.sum().to(torch.float32)
            / max(int(target_region.numel()), 1)
        ).clamp(max=1.0)

    reward = (
        exact_weight * exact.to(torch.float32)
        + dimension_weight * dimensions
        + cell_weight * cell_accuracy
        - invalid_weight * invalid_fraction
    )
    reward = torch.where(valid_examples, reward, torch.zeros_like(reward))
    return reward, {
        "exact": exact.to(torch.float32),
        "dimensions": dimensions,
        "cell_accuracy": cell_accuracy,
        "invalid_fraction": invalid_fraction,
    }


def group_relative_advantages(
    rewards: torch.Tensor,
    *,
    group_size: int,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize rewards within contiguous rollout groups."""
    if rewards.ndim != 1 or rewards.numel() % group_size:
        raise ValueError("rewards must be flat and divisible by group_size")
    grouped = rewards.reshape(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, correction=0, keepdim=True)
    active = std.squeeze(1) > epsilon
    advantages = torch.where(
        std > epsilon,
        centered / std.clamp_min(epsilon),
        torch.zeros_like(centered),
    )
    return advantages.reshape_as(rewards), active


def generalized_view_advantages(
    rewards: torch.Tensor,
    *,
    prompt_count: int,
    augmentation_views: int,
    group_size: int,
    minimum_weight: float = 0.5,
    consistency_weight: float = 0.25,
    generalization_coef: float = 1.0,
    local_advantage_coef: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Combine view-local GRPO credit with a coupled worst-view bundle.

    Input ordering is prompt, augmented view, rollout candidate. Candidate
    indices are coupled across equivalent views just as in the validated
    CodeT5 generalized-GRPO implementation.
    """
    expected = prompt_count * augmentation_views * group_size
    if rewards.ndim != 1 or rewards.numel() != expected:
        raise ValueError(f"expected {expected} flat rewards, found {rewards.shape}")
    if prompt_count <= 0 or augmentation_views <= 0 or group_size <= 1:
        raise ValueError("prompt/view counts must be positive and group size > 1")

    shaped = rewards.reshape(prompt_count, augmentation_views, group_size)
    local_centered = shaped - shaped.mean(dim=2, keepdim=True)
    local_std = shaped.std(dim=2, correction=0, keepdim=True)
    local_advantages = torch.where(
        local_std > 1e-6,
        local_centered / local_std.clamp_min(1e-6),
        torch.zeros_like(local_centered),
    )

    mean_reward = shaped.mean(dim=1)
    minimum_reward = shaped.amin(dim=1)
    view_std = shaped.std(dim=1, correction=0)
    consistency = 1.0 / (1.0 + view_std)
    bundle_reward = (
        mean_reward
        + minimum_weight * minimum_reward
        + consistency_weight * consistency
    )
    bundle_centered = bundle_reward - bundle_reward.mean(dim=1, keepdim=True)
    bundle_std = bundle_reward.std(dim=1, correction=0, keepdim=True)
    bundle_advantage = torch.where(
        bundle_std > 1e-6,
        bundle_centered / bundle_std.clamp_min(1e-6),
        torch.zeros_like(bundle_centered),
    )
    combined = (
        local_advantage_coef * local_advantages
        + generalization_coef * bundle_advantage[:, None, :]
    )
    active = (local_std.squeeze(2) > 1e-6) | (bundle_std > 1e-6)
    return combined.reshape_as(rewards), active, {
        "bundle_reward": bundle_reward,
        "mean_view_reward": mean_reward,
        "minimum_view_reward": minimum_reward,
        "view_consistency": consistency,
    }
