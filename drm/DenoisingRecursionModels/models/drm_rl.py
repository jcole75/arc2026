"""Policy and verifier utilities for mask-aware DRM reinforcement learning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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
    token_log_probs_by_value: torch.Tensor
    latent_action_log_prob: torch.Tensor
    latent_token_proposal_log_prob: torch.Tensor
    latent_position_prefix_log_prob: torch.Tensor


@dataclass
class SchedulerActions:
    """Position action drawn by a frozen-DRM revocable scheduler."""

    position_order: torch.Tensor
    keep_count: int | torch.Tensor
    position_log_prob: torch.Tensor


@dataclass
class DTRPOPairTransition:
    """One shared-time random-k transition for preferred/rejected grids."""

    visible_before: torch.Tensor
    newly_unmasked: torch.Tensor
    step_index: torch.Tensor
    state_reduction_scale: int


@dataclass
class BernoulliSchedulerActions:
    """Variable-cardinality nonempty commit action for an inference planner."""

    commit_mask: torch.Tensor
    log_prob: torch.Tensor
    keep_count: torch.Tensor


@dataclass
class SoarCommitBranches:
    """One paper-matched SOAR confidence/branching decision.

    The fixed second dimension is the beam-width allocation.  Parallel rows
    activate only slot zero; low-confidence rows activate one singleton commit
    per available top-K position.  Confidence sums and counts are sufficient
    for the decoder to rank complete beams by average cumulative confidence
    without retaining labels or model logits.
    """

    commit_masks: torch.Tensor
    active_branches: torch.Tensor
    parallel_mode: torch.Tensor
    confidence_sum: torch.Tensor
    commit_count: torch.Tensor


@dataclass
class SoarBeamSelection:
    """Top SOAR children after cumulative-confidence pruning."""

    parent_indices: torch.Tensor
    branch_indices: torch.Tensor
    active_beams: torch.Tensor
    score_sum: torch.Tensor
    step_count: torch.Tensor
    average_score: torch.Tensor
    best_from_parallel: torch.Tensor
    next_beam_size: torch.Tensor


@dataclass
class SelfRewardingSMCStep:
    """Adaptive resampling decision for one group of diffusion particles.

    ``ancestor_indices`` maps each next particle to its current parent. Rows
    that resample reset their local importance weights to zero, matching the
    official Self-Rewarding SMC implementation; rows that retain their
    particles keep the accumulated weights. Complete per-cell trajectory
    scores are separate state and must be gathered by these same ancestors.
    """

    incremental_log_weight: torch.Tensor
    updated_log_weight: torch.Tensor
    normalized_weight: torch.Tensor
    effective_sample_size: torch.Tensor
    resampled: torch.Tensor
    ancestor_indices: torch.Tensor
    next_log_weight: torch.Tensor


@dataclass
class RemediCorruption:
    """ARC adaptation of the two-noise RemeDi SFT forward process."""

    noisy_tokens: torch.Tensor
    mask_cells: torch.Tensor
    incorrect_cells: torch.Tensor
    clean_cells: torch.Tensor
    timesteps: torch.Tensor


@dataclass
class RemediConfidenceTargets:
    """Dense confidence labels for clean, incorrect, and masked cells."""

    targets: torch.Tensor
    clean_cells: torch.Tensor
    incorrect_cells: torch.Tensor
    mask_cells: torch.Tensor
    ground_truth_probability: torch.Tensor


@dataclass
class BackplayArcStates:
    """Nested later/more-corrupted ARC states for look-back correction."""

    later_tokens: torch.Tensor
    more_corrupted_tokens: torch.Tensor
    newly_masked_cells: torch.Tensor
    later_timesteps: torch.Tensor
    more_corrupted_timesteps: torch.Tensor


@dataclass
class BackplayArcArtifacts:
    """Model-generated artifacts inserted into the richer later state."""

    training_tokens: torch.Tensor
    selected_cells: torch.Tensor
    sampled_tokens: torch.Tensor
    proposal_confidence: torch.Tensor


def stability_weighted_scores(
    current_probabilities: torch.Tensor,
    previous_probabilities: torch.Tensor,
    *,
    penalty: float,
    base_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Stability-Weighted Decoding to per-cell utility scores.

    The SWD paper defines temporal instability as
    ``KL(previous || current)`` and modulates any positive base utility by
    ``exp(-penalty * instability)``.  Probability tensors retain the complete
    model vocabulary so callers can explicitly assign zero mass to absorbing
    states such as DRM's MASK token.
    """

    if current_probabilities.ndim != 3:
        raise ValueError("SWD probabilities must have shape [batch, cells, vocab]")
    if previous_probabilities.shape != current_probabilities.shape:
        raise ValueError("current and previous SWD probabilities must match")
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("SWD penalty must be finite and nonnegative")

    current = current_probabilities.to(torch.float32)
    previous = previous_probabilities.to(torch.float32)
    if not bool(torch.isfinite(current).all()) or not bool(torch.isfinite(previous).all()):
        raise ValueError("SWD probabilities must be finite")
    if bool((current < 0).any()) or bool((previous < 0).any()):
        raise ValueError("SWD probabilities must be nonnegative")

    current_mass = current.sum(dim=-1, keepdim=True)
    previous_mass = previous.sum(dim=-1, keepdim=True)
    if bool((current_mass <= 0).any()) or bool((previous_mass <= 0).any()):
        raise ValueError("each SWD distribution must have positive mass")
    current = current / current_mass
    previous = previous / previous_mass

    tiny = torch.finfo(torch.float32).tiny
    previous_positive = previous > 0
    previous_log = torch.where(
        previous_positive,
        previous.clamp_min(tiny).log(),
        torch.zeros_like(previous),
    )
    current_log = current.clamp_min(tiny).log()
    instability = torch.where(
        previous_positive,
        previous * (previous_log - current_log),
        torch.zeros_like(previous),
    ).sum(dim=-1).clamp_min(0.0)

    if base_scores is None:
        utility = current.max(dim=-1).values
    else:
        if base_scores.shape != current.shape[:2]:
            raise ValueError("SWD base scores must have shape [batch, cells]")
        utility = base_scores.to(torch.float32)
        if not bool(torch.isfinite(utility).all()) or bool((utility < 0).any()):
            raise ValueError("SWD base scores must be finite and nonnegative")

    weighted = utility * torch.exp(-float(penalty) * instability)
    return weighted, instability


def connected_component_confidence_seeds(
    confidences: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    grid_size: int,
) -> torch.Tensor:
    """Select every confidence-maximal seed in each 8-connected component.

    Component membership depends only on the non-padding spatial support, not
    on color identities.  The 8-neighbourhood and all-maxima tie rule commute
    with rotations/reflections, making this a D4-equivariant seed set even
    when a component contains exactly tied confidences.
    """

    if confidences.ndim != 2 or eligible_mask.shape != confidences.shape:
        raise ValueError("frontier confidences and eligibility must be [batch, cells]")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("frontier eligibility must be boolean")
    if grid_size <= 0 or grid_size * grid_size != confidences.shape[1]:
        raise ValueError("frontier grid size must match the flattened cells")
    values = confidences.detach().to(torch.float32)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("frontier confidences must be finite")

    # Crossing the Python/Torch scalar boundary once per cell is far more
    # expensive than the tiny 30x30 graph itself. Transfer each batch once and
    # traverse ordinary host arrays; this preserves the exact algorithm while
    # avoiding thousands of tensor synchronizations.
    eligible_cpu = eligible_mask.detach().to("cpu").numpy()
    confidence_cpu = values.detach().to("cpu").numpy()
    seeds_cpu = np.zeros_like(eligible_cpu, dtype=np.bool_)
    neighbours = tuple(
        (dr, dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if dr or dc
    )
    for batch_index in range(eligible_cpu.shape[0]):
        support = eligible_cpu[batch_index].reshape(grid_size, grid_size)
        scores = confidence_cpu[batch_index].reshape(grid_size, grid_size)
        visited = np.zeros_like(support, dtype=np.bool_)
        for row in range(grid_size):
            for column in range(grid_size):
                if not support[row, column] or visited[row, column]:
                    continue
                stack = [(row, column)]
                visited[row, column] = True
                component: list[tuple[int, int]] = []
                while stack:
                    current_row, current_column = stack.pop()
                    component.append((current_row, current_column))
                    for delta_row, delta_column in neighbours:
                        next_row = current_row + delta_row
                        next_column = current_column + delta_column
                        if not (
                            0 <= next_row < grid_size
                            and 0 <= next_column < grid_size
                        ):
                            continue
                        if support[next_row, next_column] and not visited[
                            next_row, next_column
                        ]:
                            visited[next_row, next_column] = True
                            stack.append((next_row, next_column))
                maximum = max(float(scores[r, c]) for r, c in component)
                for seed_row, seed_column in component:
                    if float(scores[seed_row, seed_column]) == maximum:
                        seeds_cpu[
                            batch_index,
                            seed_row * grid_size + seed_column,
                        ] = True
    return torch.from_numpy(seeds_cpu).to(device=eligible_mask.device)


def spatial_frontier_keep_mask(
    confidences: torch.Tensor,
    eligible_mask: torch.Tensor,
    committed_mask: torch.Tensor,
    seed_mask: torch.Tensor,
    keep_counts: torch.Tensor,
    *,
    grid_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill a fixed commit quota through a Chebyshev spatial frontier.

    Existing commits and one confidence-maximal seed per predicted component
    anchor the frontier.  A 3x3 max-pool expands the allowed region one
    Chebyshev radius at a time; confidence chooses cells only *within* the
    smallest radius that can satisfy the remaining quota.  A final global
    confidence fill is a fail-safe for degenerate eligibility changes.
    """

    if confidences.ndim != 2:
        raise ValueError("frontier confidences must be [batch, cells]")
    if any(
        mask.shape != confidences.shape
        for mask in (eligible_mask, committed_mask, seed_mask)
    ):
        raise ValueError("frontier masks must match confidences")
    if any(mask.dtype != torch.bool for mask in (eligible_mask, committed_mask, seed_mask)):
        raise ValueError("frontier masks must be boolean")
    if grid_size <= 0 or grid_size * grid_size != confidences.shape[1]:
        raise ValueError("frontier grid size must match the flattened cells")
    if keep_counts.shape != (confidences.shape[0],):
        raise ValueError("frontier keep counts must have shape [batch]")
    scores = confidences.to(torch.float32)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("frontier confidences must be finite")
    eligible_counts = eligible_mask.sum(dim=1)
    counts = keep_counts.to(device=confidences.device, dtype=torch.long)
    if bool((counts < 0).any()) or bool((counts > eligible_counts).any()):
        raise ValueError("frontier keep count exceeds eligible cells")

    selected = (committed_mask | seed_mask) & eligible_mask

    def trim_or_add(candidates: torch.Tensor, target_counts: torch.Tensor) -> None:
        for batch_index in range(scores.shape[0]):
            target = int(target_counts[batch_index])
            current = int(selected[batch_index].sum())
            if current >= target:
                if current > target:
                    positions = torch.where(selected[batch_index])[0]
                    order = torch.argsort(
                        scores[batch_index, positions],
                        descending=True,
                        stable=True,
                    )[:target]
                    selected[batch_index].zero_()
                    selected[batch_index, positions[order]] = True
                continue
            positions = torch.where(candidates[batch_index] & ~selected[batch_index])[0]
            if positions.numel() == 0:
                continue
            take = min(target - current, positions.numel())
            order = torch.argsort(
                scores[batch_index, positions],
                descending=True,
                stable=True,
            )[:take]
            selected[batch_index, positions[order]] = True

    # Resolve the rare case where all tied component maxima exceed the quota.
    trim_or_add(torch.zeros_like(eligible_mask), counts)
    region = selected.reshape(-1, 1, grid_size, grid_size).to(torch.float32)
    radii = torch.zeros(scores.shape[0], device=scores.device, dtype=torch.long)
    for radius in range(1, grid_size + 1):
        unfinished = selected.sum(dim=1) < counts
        if not bool(unfinished.any()):
            break
        region = F.max_pool2d(region, kernel_size=3, stride=1, padding=1)
        candidates = region.reshape_as(eligible_mask).bool() & eligible_mask
        before = selected.sum(dim=1)
        trim_or_add(candidates, counts)
        grew = selected.sum(dim=1) > before
        radii = torch.where(unfinished & grew, torch.full_like(radii, radius), radii)

    unfinished = selected.sum(dim=1) < counts
    if bool(unfinished.any()):
        trim_or_add(eligible_mask, counts)
        radii = torch.where(unfinished, torch.full_like(radii, grid_size), radii)
    if not torch.equal(selected.sum(dim=1), counts):
        raise RuntimeError("frontier decoder failed to satisfy its commit quota")
    return selected, radii


def time_annealed_conditioning_perturbation(
    conditioning: torch.Tensor,
    noise: torch.Tensor,
    remaining_fraction: torch.Tensor,
    *,
    maximum_scale: float = 0.2,
    mixing_coefficient: float = 0.9,
    start_remaining_fraction: float = 0.9,
    end_remaining_fraction: float = 0.3,
    schedule: str = "cosine",
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply paper-faithful TAPS conditioning noise with quality guards.

    DRM's reverse clock decreases from one (high noise) to zero (clean).  The
    perturbation is therefore maximal at ``start_remaining_fraction``, decays
    to zero at ``end_remaining_fraction``, and is exactly absent outside that
    early window.  Perturbed prefixes are rescaled to the original per-example
    mean/std, mixed with the clean prefix, and projected back to each token's
    original L2 norm as in TAPS Algorithm 1.
    """

    if conditioning.ndim != 3 or noise.shape != conditioning.shape:
        raise ValueError("TAPS conditioning and noise must have shape [batch, tokens, hidden]")
    if remaining_fraction.shape != (conditioning.shape[0],):
        raise ValueError("TAPS remaining fraction must have shape [batch]")
    if not math.isfinite(maximum_scale) or maximum_scale < 0:
        raise ValueError("TAPS maximum scale must be finite and nonnegative")
    if not math.isfinite(mixing_coefficient) or not 0 <= mixing_coefficient <= 1:
        raise ValueError("TAPS mixing coefficient must be in [0, 1]")
    if not (
        math.isfinite(start_remaining_fraction)
        and math.isfinite(end_remaining_fraction)
        and 0 <= end_remaining_fraction < start_remaining_fraction <= 1
    ):
        raise ValueError("TAPS remaining-fraction window must satisfy 0 <= end < start <= 1")
    if schedule not in {"linear", "cosine"}:
        raise ValueError("TAPS schedule must be linear or cosine")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("TAPS epsilon must be finite and positive")

    original = conditioning.to(torch.float32)
    gaussian = noise.to(torch.float32)
    remaining = remaining_fraction.to(torch.float32)
    if not bool(torch.isfinite(original).all()):
        raise ValueError("TAPS conditioning must be finite")
    if not bool(torch.isfinite(gaussian).all()):
        raise ValueError("TAPS noise must be finite")
    if not bool(torch.isfinite(remaining).all()) or bool(
        ((remaining < 0) | (remaining > 1)).any()
    ):
        raise ValueError("TAPS remaining fractions must lie in [0, 1]")
    if maximum_scale == 0 or mixing_coefficient == 0:
        return conditioning, conditioning.new_zeros(conditioning.shape[0])

    window = float(start_remaining_fraction - end_remaining_fraction)
    progress = (
        (remaining - float(end_remaining_fraction)) / window
    ).clamp(0.0, 1.0)
    active = (remaining <= float(start_remaining_fraction)) & (
        remaining > float(end_remaining_fraction)
    )
    if schedule == "cosine":
        progress = 0.5 - 0.5 * torch.cos(math.pi * progress)
    amplitude = (
        active.to(torch.float32) * float(maximum_scale) * progress
    )

    perturbed = original + amplitude[:, None, None] * gaussian
    reduce_dims = (1, 2)
    original_mean = original.mean(dim=reduce_dims, keepdim=True)
    original_std = original.std(dim=reduce_dims, correction=0, keepdim=True)
    perturbed_mean = perturbed.mean(dim=reduce_dims, keepdim=True)
    perturbed_std = perturbed.std(dim=reduce_dims, correction=0, keepdim=True)
    rescaled = (
        (perturbed - perturbed_mean) / perturbed_std.clamp_min(float(epsilon))
    ) * original_std + original_mean
    mixed = (
        float(mixing_coefficient) * rescaled
        + (1.0 - float(mixing_coefficient)) * original
    )
    original_norm = original.norm(dim=-1, keepdim=True)
    projected = mixed / mixed.norm(dim=-1, keepdim=True).clamp_min(
        float(epsilon)
    ) * original_norm
    output = torch.where(active[:, None, None], projected, original)
    return output.to(conditioning.dtype), amplitude.to(conditioning.dtype)


def tau_budget_commit_mask(
    confidences: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    threshold: float,
    budget_multiplier: float = 1.0,
    minimum_commit_count: int | torch.Tensor = 0,
) -> torch.Tensor:
    """Select the paper-faithful SLIM-RL cumulative-risk prefix.

    Candidates must first exceed ``threshold``.  Among candidates, the
    lowest-uncertainty prefix is committed while its cumulative uncertainty
    ``sum(1 - confidence)`` remains at most
    ``budget_multiplier * (1 - threshold)``.  If a row has eligible cells but
    no above-threshold candidate, its single highest-confidence cell is
    committed so iterative decoding cannot stall. ``minimum_commit_count`` is
    an explicit compatibility option for the released SLIM-RL decoder, which
    floors the risk-budget count at its static scheduled progress count even
    though that floor is absent from the paper's displayed algorithm.

    This utility is deliberately label-free and has no scheduler/cardinality
    coupling.  A caller that has a fixed denoising horizon remains responsible
    for forcing a clean final readout.
    """

    if confidences.ndim != 2 or eligible_mask.shape != confidences.shape:
        raise ValueError("confidences and eligible mask must be [batch, cells]")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("eligible mask must be boolean")
    if not 0.0 < threshold < 1.0:
        raise ValueError("tau-budget threshold must be strictly between zero and one")
    if budget_multiplier < 1.0:
        raise ValueError("tau-budget multiplier must be at least one")

    confidence = confidences.to(torch.float32)
    if not bool(torch.isfinite(confidence).all()):
        raise ValueError("tau-budget confidences must be finite")
    if bool(((confidence < 0) | (confidence > 1)).any()):
        raise ValueError("tau-budget confidences must lie in [0, 1]")

    candidates = eligible_mask & (confidence > threshold)
    uncertainty = (1.0 - confidence).masked_fill(~candidates, torch.inf)
    order = torch.argsort(uncertainty, dim=1, stable=True)
    ordered_uncertainty = uncertainty.gather(1, order)
    cumulative_uncertainty = ordered_uncertainty.cumsum(dim=1)
    budget = budget_multiplier * (1.0 - threshold)
    prefix_counts = (cumulative_uncertainty <= budget).sum(dim=1)

    ranks = torch.arange(confidence.shape[1], device=confidence.device).unsqueeze(0)
    selected_in_order = ranks < prefix_counts.unsqueeze(1)
    commit_mask = torch.zeros_like(eligible_mask)
    commit_mask.scatter_(1, order, selected_in_order)
    commit_mask &= candidates

    eligible_counts = eligible_mask.sum(dim=1)
    minimum_counts = torch.as_tensor(
        minimum_commit_count,
        device=confidence.device,
        dtype=torch.long,
    )
    if minimum_counts.ndim == 0:
        minimum_counts = minimum_counts.expand(confidence.shape[0])
    if minimum_counts.shape != (confidence.shape[0],):
        raise ValueError("minimum commit count must be scalar or [batch]")
    if bool((minimum_counts < 0).any()) or bool((minimum_counts > eligible_counts).any()):
        raise ValueError("minimum commit count exceeds eligible cells")
    need_floor = commit_mask.sum(dim=1) < minimum_counts
    if bool(need_floor.any()):
        confidence_order = torch.argsort(
            confidence.masked_fill(~eligible_mask, -torch.inf),
            dim=1,
            descending=True,
            stable=True,
        )
        floor_ranks = torch.arange(confidence.shape[1], device=confidence.device).unsqueeze(0)
        floor_in_order = floor_ranks < minimum_counts.unsqueeze(1)
        floor_mask = torch.zeros_like(eligible_mask)
        floor_mask.scatter_(1, confidence_order, floor_in_order)
        commit_mask = torch.where(need_floor.unsqueeze(1), floor_mask, commit_mask)

    stalled = eligible_mask.any(dim=1) & ~candidates.any(dim=1) & (minimum_counts == 0)
    if bool(stalled.any()):
        best_eligible = confidence.masked_fill(~eligible_mask, -torch.inf).argmax(dim=1)
        stalled_rows = torch.where(stalled)[0]
        commit_mask[stalled_rows, best_eligible[stalled_rows]] = True
    return commit_mask


def soar_commit_branches(
    confidences: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    threshold: float,
    beam_width: int = 2,
) -> SoarCommitBranches:
    """Construct the paper's parallel-or-branch SOAR reveal action.

    If at least one eligible position is above ``threshold``, every such
    position is revealed in parallel and the row collapses to one active beam.
    Otherwise the top ``beam_width`` eligible positions each form a singleton
    branch.  Empty rows produce no active branch.  Stable sorting makes equal
    confidence ties deterministic by raster position.

    This is a label-free *decision primitive*, not a complete DRM decoder.
    SOAR assumes monotone commitments, whereas standard DRM StepMerge is
    revocable.  Callers must therefore preserve committed cells explicitly and
    prune beams by cumulative average confidence if they want paper-matched
    inference; this helper deliberately does not smuggle SOAR into ordinary
    scheduled remasking.
    """

    if confidences.ndim != 2 or eligible_mask.shape != confidences.shape:
        raise ValueError("SOAR confidences and eligibility must be [batch, cells]")
    if confidences.shape[1] == 0:
        raise ValueError("SOAR requires at least one cell")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("SOAR eligibility must be boolean")
    if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("SOAR threshold must be finite and strictly between zero and one")
    if not isinstance(beam_width, int) or isinstance(beam_width, bool) or beam_width <= 0:
        raise ValueError("SOAR beam width must be a positive integer")

    confidence = confidences.to(torch.float32)
    if not bool(torch.isfinite(confidence).all()):
        raise ValueError("SOAR confidences must be finite")
    if bool(((confidence < 0) | (confidence > 1)).any()):
        raise ValueError("SOAR confidences must lie in [0, 1]")

    batch_size, cell_count = confidence.shape
    commit_masks = torch.zeros(
        batch_size,
        beam_width,
        cell_count,
        dtype=torch.bool,
        device=confidence.device,
    )
    active_branches = torch.zeros(
        batch_size,
        beam_width,
        dtype=torch.bool,
        device=confidence.device,
    )
    confidence_sum = torch.zeros(
        batch_size,
        beam_width,
        dtype=torch.float32,
        device=confidence.device,
    )
    commit_count = torch.zeros(
        batch_size,
        beam_width,
        dtype=torch.long,
        device=confidence.device,
    )

    above_threshold = eligible_mask & (confidence > float(threshold))
    parallel_mode = above_threshold.any(dim=1)
    if bool(parallel_mode.any()):
        rows = torch.where(parallel_mode)[0]
        selected = above_threshold.index_select(0, rows)
        commit_masks[rows, 0] = selected
        active_branches[rows, 0] = True
        confidence_sum[rows, 0] = (
            confidence.index_select(0, rows) * selected.to(confidence.dtype)
        ).sum(dim=1)
        commit_count[rows, 0] = selected.sum(dim=1)

    fallback_rows = torch.where(~parallel_mode & eligible_mask.any(dim=1))[0]
    if fallback_rows.numel():
        fallback_confidence = confidence.index_select(0, fallback_rows)
        fallback_eligible = eligible_mask.index_select(0, fallback_rows)
        order = torch.argsort(
            fallback_confidence.masked_fill(~fallback_eligible, -torch.inf),
            dim=1,
            descending=True,
            stable=True,
        )
        branch_slots = min(beam_width, cell_count)
        active_count = fallback_eligible.sum(dim=1).clamp_max(branch_slots)
        branch_indices = torch.arange(branch_slots, device=confidence.device)
        fallback_active = branch_indices.unsqueeze(0) < active_count.unsqueeze(1)
        chosen = order[:, :branch_slots]
        row_grid = fallback_rows.unsqueeze(1).expand_as(chosen)
        branch_grid = branch_indices.unsqueeze(0).expand_as(chosen)
        commit_masks[row_grid[fallback_active], branch_grid[fallback_active], chosen[fallback_active]] = True
        active_branches[fallback_rows, :branch_slots] = fallback_active
        chosen_confidence = fallback_confidence.gather(1, chosen)
        confidence_sum[fallback_rows, :branch_slots] = torch.where(
            fallback_active,
            chosen_confidence,
            torch.zeros_like(chosen_confidence),
        )
        commit_count[fallback_rows, :branch_slots] = fallback_active.to(torch.long)

    return SoarCommitBranches(
        commit_masks=commit_masks,
        active_branches=active_branches,
        parallel_mode=parallel_mode,
        confidence_sum=confidence_sum,
        commit_count=commit_count,
    )


def soar_prune_beam_candidates(
    previous_score_sum: torch.Tensor,
    previous_step_count: torch.Tensor,
    parent_active: torch.Tensor,
    branches: SoarCommitBranches,
) -> SoarBeamSelection:
    """Pool SOAR children and apply its dynamic candidate-size rule.

    Inputs are grouped as ``[prompt, beam]`` while ``branches`` is flattened
    parent-major as ``prompt * beam``. Candidate averages include one
    mean-confidence score per earlier reveal action, matching SOAR Equations
    6--7. The best child's origin determines the next candidate size:
    one after parallel decoding and the full preset width after position beam
    search.  Inactive output slots use index ``-1`` and zero statistics.
    """

    if previous_score_sum.ndim != 2:
        raise ValueError("SOAR beam history must be [prompt, beam]")
    if previous_step_count.shape != previous_score_sum.shape:
        raise ValueError("SOAR beam step counts must match score sums")
    if parent_active.shape != previous_score_sum.shape:
        raise ValueError("SOAR parent activity must match beam history")
    if parent_active.dtype != torch.bool:
        raise ValueError("SOAR parent activity must be boolean")
    if previous_step_count.dtype not in (torch.int32, torch.int64):
        raise ValueError("SOAR beam step counts must be integers")
    if bool((previous_step_count < 0).any()):
        raise ValueError("SOAR beam step counts must be nonnegative")
    previous_sum = previous_score_sum.to(torch.float32)
    if not bool(torch.isfinite(previous_sum).all()):
        raise ValueError("SOAR beam score sums must be finite")

    prompt_count, beam_width = previous_sum.shape
    if beam_width == 0:
        raise ValueError("SOAR beam width must be positive")
    expected_parent_count = prompt_count * beam_width
    if branches.commit_masks.ndim != 3:
        raise ValueError("SOAR branch masks must be [parent, branch, cell]")
    if branches.commit_masks.shape[:2] != (expected_parent_count, beam_width):
        raise ValueError("SOAR branches do not match the prompt/beam layout")
    if branches.active_branches.shape != (expected_parent_count, beam_width):
        raise ValueError("SOAR branch activity does not match the beam layout")
    if branches.confidence_sum.shape != (expected_parent_count, beam_width):
        raise ValueError("SOAR branch confidence sums do not match the beam layout")
    if branches.commit_count.shape != (expected_parent_count, beam_width):
        raise ValueError("SOAR branch commit counts do not match the beam layout")
    if branches.parallel_mode.shape != (expected_parent_count,):
        raise ValueError("SOAR parallel origins do not match the beam layout")
    if branches.active_branches.dtype != torch.bool:
        raise ValueError("SOAR branch activity must be boolean")
    if branches.commit_count.dtype not in (torch.int32, torch.int64):
        raise ValueError("SOAR branch commit counts must be integers")
    if not (
        previous_sum.device
        == previous_step_count.device
        == parent_active.device
        == branches.commit_masks.device
        == branches.active_branches.device
        == branches.parallel_mode.device
        == branches.confidence_sum.device
        == branches.commit_count.device
    ):
        raise ValueError("SOAR beam tensors must share one device")

    branch_active = branches.active_branches.reshape(
        prompt_count, beam_width, beam_width
    ) & parent_active.unsqueeze(-1)
    branch_count = branches.commit_count.reshape(
        prompt_count, beam_width, beam_width
    )
    if bool((branch_count < 0).any()) or bool(
        (branch_active & (branch_count <= 0)).any()
    ):
        raise ValueError("active SOAR branches must commit at least one cell")
    branch_sum = branches.confidence_sum.to(torch.float32).reshape(
        prompt_count, beam_width, beam_width
    )
    if not bool(torch.isfinite(branch_sum).all()):
        raise ValueError("SOAR branch confidence sums must be finite")

    # SOAR Equation 6 adds one action score per decoding step. For a parallel
    # reveal, Equation 7 defines that action score as the *mean* confidence of
    # the positions revealed together; it is not weighted by token count.
    action_score = branch_sum / branch_count.clamp_min(1).to(torch.float32)
    total_sum = previous_sum.unsqueeze(-1) + action_score
    total_count = previous_step_count.unsqueeze(-1) + branch_active.to(torch.long)
    average = total_sum / total_count.clamp_min(1).to(torch.float32)
    candidate_average = average.masked_fill(~branch_active, -torch.inf).reshape(
        prompt_count, beam_width * beam_width
    )
    order = torch.argsort(
        candidate_average,
        dim=1,
        descending=True,
        stable=True,
    )
    ordered_active = branch_active.reshape(
        prompt_count, beam_width * beam_width
    ).gather(1, order)
    ordered_parent = torch.div(order, beam_width, rounding_mode="floor")
    ordered_branch = order.remainder(beam_width)
    parallel_by_parent = branches.parallel_mode.reshape(prompt_count, beam_width)
    ordered_parallel = parallel_by_parent.gather(1, ordered_parent)
    has_candidate = ordered_active[:, 0]
    best_from_parallel = has_candidate & ordered_parallel[:, 0]
    requested_size = torch.where(
        best_from_parallel,
        torch.ones(prompt_count, dtype=torch.long, device=previous_sum.device),
        torch.full(
            (prompt_count,),
            beam_width,
            dtype=torch.long,
            device=previous_sum.device,
        ),
    )
    available = branch_active.sum(dim=(1, 2))
    next_beam_size = torch.minimum(requested_size, available)
    ranks = torch.arange(beam_width, device=previous_sum.device).unsqueeze(0)
    selected_active = ranks < next_beam_size.unsqueeze(1)
    selected_parent = ordered_parent[:, :beam_width]
    selected_branch = ordered_branch[:, :beam_width]

    flat_sum = total_sum.reshape(prompt_count, beam_width * beam_width)
    flat_count = total_count.reshape(prompt_count, beam_width * beam_width)
    selected_sum = flat_sum.gather(1, order[:, :beam_width])
    selected_count = flat_count.gather(1, order[:, :beam_width])
    selected_average = candidate_average.gather(1, order[:, :beam_width])
    selected_parent = torch.where(
        selected_active, selected_parent, torch.full_like(selected_parent, -1)
    )
    selected_branch = torch.where(
        selected_active, selected_branch, torch.full_like(selected_branch, -1)
    )
    selected_sum = torch.where(selected_active, selected_sum, torch.zeros_like(selected_sum))
    selected_count = torch.where(
        selected_active, selected_count, torch.zeros_like(selected_count)
    )
    selected_average = torch.where(
        selected_active,
        selected_average,
        torch.zeros_like(selected_average),
    )
    return SoarBeamSelection(
        parent_indices=selected_parent,
        branch_indices=selected_branch,
        active_beams=selected_active,
        score_sum=selected_sum,
        step_count=selected_count,
        average_score=selected_average,
        best_from_parallel=best_from_parallel,
        next_beam_size=next_beam_size,
    )


def self_rewarding_smc_resample_step(
    log_weights: torch.Tensor,
    accepted_log_confidences: torch.Tensor,
    accepted_cells: torch.Tensor,
    *,
    ess_threshold_fraction: float = 0.5,
    resampling_enabled: bool = True,
    generator: torch.Generator | None = None,
) -> SelfRewardingSMCStep:
    """Accumulate confidence weights and adaptively resample particles.

    Shapes are ``[prompt, particle]`` for ``log_weights`` and
    ``[prompt, particle, cell]`` for accepted-cell tensors. The incremental
    score is the sum of sampled-token log probabilities for cells newly
    committed by a *monotone* diffusion transition. This deliberately does
    not guess how a revocable DRM transition should account for a cell that is
    later changed or remasked.

    Resampling uses multinomial ancestors when
    ``ESS < ess_threshold_fraction * particle_count`` (strictly less, as in
    the paper's implementation). A resampled row resets its local importance
    weights, while an untouched row carries the updated weights forward.
    """

    if log_weights.ndim != 2:
        raise ValueError("SMC log weights must have shape [prompt, particle]")
    if accepted_log_confidences.ndim != 3:
        raise ValueError(
            "SMC accepted log confidences must have shape [prompt, particle, cell]"
        )
    if accepted_cells.shape != accepted_log_confidences.shape:
        raise ValueError("SMC accepted-cell mask must match log confidences")
    if accepted_cells.dtype != torch.bool:
        raise ValueError("SMC accepted-cell mask must be boolean")
    if accepted_log_confidences.shape[:2] != log_weights.shape:
        raise ValueError("SMC particle layout does not match log weights")
    if log_weights.shape[1] <= 0:
        raise ValueError("SMC requires at least one particle")
    if not (
        log_weights.device
        == accepted_log_confidences.device
        == accepted_cells.device
    ):
        raise ValueError("SMC tensors must share one device")
    if not math.isfinite(ess_threshold_fraction) or not (
        0.0 < ess_threshold_fraction <= 1.0
    ):
        raise ValueError("SMC ESS threshold fraction must lie in (0, 1]")

    prior = log_weights.to(torch.float32)
    confidence = accepted_log_confidences.to(torch.float32)
    if not bool(torch.isfinite(prior).all()):
        raise ValueError("SMC log weights must be finite")
    if bool((accepted_cells & ~torch.isfinite(confidence)).any()):
        raise ValueError("accepted SMC log confidences must be finite")
    if bool((accepted_cells & (confidence > 1e-6)).any()):
        raise ValueError("accepted SMC log confidences must be nonpositive")

    incremental = torch.where(
        accepted_cells,
        confidence,
        torch.zeros_like(confidence),
    ).sum(dim=-1)
    updated = prior + incremental
    normalized = torch.softmax(updated, dim=1)
    ess = normalized.square().sum(dim=1).reciprocal()
    particle_count = log_weights.shape[1]
    resampled = torch.zeros(
        log_weights.shape[0], dtype=torch.bool, device=log_weights.device
    )
    if resampling_enabled and particle_count > 1:
        resampled = ess < float(ess_threshold_fraction * particle_count)

    identity = torch.arange(
        particle_count, dtype=torch.long, device=log_weights.device
    ).expand(log_weights.shape[0], -1)
    ancestors = identity.clone()
    for row in torch.where(resampled)[0].tolist():
        ancestors[row] = torch.multinomial(
            normalized[row],
            num_samples=particle_count,
            replacement=True,
            generator=generator,
        )
    next_log_weight = updated.gather(1, ancestors)
    next_log_weight = torch.where(
        resampled.unsqueeze(1),
        torch.zeros_like(next_log_weight),
        next_log_weight,
    )
    return SelfRewardingSMCStep(
        incremental_log_weight=incremental,
        updated_log_weight=updated,
        normalized_weight=normalized,
        effective_sample_size=ess,
        resampled=resampled,
        ancestor_indices=ancestors,
        next_log_weight=next_log_weight,
    )


def self_rewarding_smc_final_particle(
    trajectory_log_confidences: torch.Tensor,
    committed_cells: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the maximum cumulative-confidence particle per prompt.

    The official decoder retains full token log probabilities through
    resampling and chooses the largest final sum; callers must gather both
    tensors with every resampling decision's ``ancestor_indices``.
    """

    if trajectory_log_confidences.ndim != 3:
        raise ValueError("SMC trajectory scores must be [prompt, particle, cell]")
    if committed_cells.shape != trajectory_log_confidences.shape:
        raise ValueError("SMC committed-cell mask must match trajectory scores")
    if committed_cells.dtype != torch.bool:
        raise ValueError("SMC committed-cell mask must be boolean")
    scores = trajectory_log_confidences.to(torch.float32)
    if bool((committed_cells & ~torch.isfinite(scores)).any()):
        raise ValueError("committed SMC trajectory scores must be finite")
    if bool((committed_cells & (scores > 1e-6)).any()):
        raise ValueError("committed SMC trajectory log confidences must be nonpositive")
    cumulative = torch.where(
        committed_cells,
        scores,
        torch.zeros_like(scores),
    ).sum(dim=-1)
    return cumulative.argmax(dim=1), cumulative


def bacd_commit_mask(
    confidences: torch.Tensor,
    eligible_mask: torch.Tensor,
    confidence_sum: torch.Tensor,
    confidence_count: torch.Tensor,
    *,
    lower_threshold: float,
    upper_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded Adaptive Confidence Decoding selection for one boundary.

    The threshold for each row is the mean confidence recorded when earlier
    cells were committed, clipped to ``[lower_threshold, upper_threshold]``.
    The first boundary therefore uses the upper threshold. If nothing clears
    the adaptive threshold, the highest-confidence eligible cell is committed.
    """

    if confidences.ndim != 2 or eligible_mask.shape != confidences.shape:
        raise ValueError("BACD confidences and eligible mask must be [batch, cells]")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("BACD eligible mask must be boolean")
    if confidence_sum.shape != (confidences.shape[0],):
        raise ValueError("BACD confidence sum must be [batch]")
    if confidence_count.shape != confidence_sum.shape:
        raise ValueError("BACD confidence count must be [batch]")
    if not 0.0 < lower_threshold <= upper_threshold < 1.0:
        raise ValueError("BACD thresholds must satisfy 0 < lower <= upper < 1")
    confidence = confidences.to(torch.float32)
    if not bool(torch.isfinite(confidence).all()):
        raise ValueError("BACD confidences must be finite")
    if bool(((confidence < 0) | (confidence > 1)).any()):
        raise ValueError("BACD confidences must lie in [0, 1]")
    if bool((confidence_count < 0).any()):
        raise ValueError("BACD confidence counts must be nonnegative")

    previous_mean = confidence_sum.to(torch.float32) / confidence_count.to(torch.float32).clamp_min(1)
    threshold = torch.where(
        confidence_count > 0,
        previous_mean,
        torch.full_like(previous_mean, upper_threshold),
    ).clamp(min=lower_threshold, max=upper_threshold)
    commit_mask = eligible_mask & (confidence > threshold.unsqueeze(1))
    stalled = eligible_mask.any(dim=1) & ~commit_mask.any(dim=1)
    if bool(stalled.any()):
        best = confidence.masked_fill(~eligible_mask, -torch.inf).argmax(dim=1)
        rows = torch.where(stalled)[0]
        commit_mask[rows, best[rows]] = True
    return commit_mask, threshold


def entropy_budget_commit_mask(
    entropies: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    budget: float,
) -> torch.Tensor:
    """Select the lowest-entropy prefix under the joint-information bound.

    This is the categorical analogue of the DiffusionGemma entropy-budget
    sampler.  It is deliberately distinct from :func:`tau_budget_commit_mask`:
    there is no confidence threshold or cardinality schedule. For an ordered
    prefix of size ``k``, the released scheduler bounds
    ``sum(entropy[:k]) - max(entropy[:k])``. Since the prefix is sorted, this
    is the cumulative entropy of the first ``k - 1`` positions and guarantees
    at least one accepted position when any are eligible. A fixed-horizon
    caller is responsible for a clean terminal readout.
    """

    if entropies.ndim != 2 or eligible_mask.shape != entropies.shape:
        raise ValueError("entropies and eligible mask must be [batch, cells]")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("eligible mask must be boolean")
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("entropy budget must be finite and positive")

    entropy = entropies.to(torch.float32)
    if not bool(torch.isfinite(entropy[eligible_mask]).all()):
        raise ValueError("eligible entropies must be finite")
    if bool((entropy[eligible_mask] < 0).any()):
        raise ValueError("eligible entropies must be nonnegative")

    order = torch.argsort(
        entropy.masked_fill(~eligible_mask, torch.inf),
        dim=1,
        stable=True,
    )
    ordered_eligible = eligible_mask.gather(1, order)
    ordered_entropy = entropy.masked_fill(~eligible_mask, 0.0).gather(1, order)
    previous_cumulative_entropy = ordered_entropy.cumsum(dim=1) - ordered_entropy
    selected_in_order = ordered_eligible & (previous_cumulative_entropy <= budget)
    commit_mask = torch.zeros_like(eligible_mask)
    commit_mask.scatter_(1, order, selected_in_order)
    return commit_mask


def x_prediction_flow_step(
    current_state: torch.Tensor,
    predicted_state: torch.Tensor,
    mask_state: torch.Tensor,
    progress: torch.Tensor,
    confidence: torch.Tensor,
    *,
    minimum_step_fraction: float = 1.0 / 256.0,
    reedit_margin: float = 0.1,
    hard_commit: bool = True,
    terminal: bool = False,
    step_fraction_override: torch.Tensor | None = None,
    interpolation: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Advance a persistent token-wise x-prediction flow state.

    The fixed policy maps confidence to a log-scale fraction of remaining
    distance, exactly spanning ``[minimum_step_fraction, 1]``.  It is a
    label-free mechanism/control for a later learned Beta policy, not itself
    the paper's RL controller.  A confidence drop below accumulated progress
    triggers the paper's mask-anchored re-edit, and one highest-confidence
    unfinished position per row is hard-committed as an informative anchor.
    """

    if interpolation not in {"linear", "spherical"}:
        raise ValueError("x-flow interpolation must be linear or spherical")
    if current_state.ndim != 3 or predicted_state.shape != current_state.shape:
        raise ValueError("x-flow states must have shape [batch, cells, hidden]")
    if mask_state.shape != current_state.shape:
        raise ValueError("x-flow mask state must match the current state")
    if progress.shape != current_state.shape[:2]:
        raise ValueError("x-flow progress must have shape [batch, cells]")
    if confidence.shape != progress.shape:
        raise ValueError("x-flow confidence must match progress")
    if not math.isfinite(minimum_step_fraction) or not (0.0 < minimum_step_fraction <= 1.0):
        raise ValueError("x-flow minimum step fraction must be in (0, 1]")
    if not math.isfinite(reedit_margin) or reedit_margin < 0:
        raise ValueError("x-flow re-edit margin must be finite and nonnegative")

    confidence_f32 = confidence.to(torch.float32)
    progress_f32 = progress.to(torch.float32)
    if not bool(torch.isfinite(confidence_f32).all()) or bool(((confidence_f32 < 0) | (confidence_f32 > 1)).any()):
        raise ValueError("x-flow confidence must be finite and in [0, 1]")
    if not bool(torch.isfinite(progress_f32).all()) or bool(((progress_f32 < 0) | (progress_f32 > 1)).any()):
        raise ValueError("x-flow progress must be finite and in [0, 1]")

    if terminal:
        committed = torch.ones_like(progress_f32, dtype=torch.bool)
        return (
            predicted_state,
            torch.ones_like(progress_f32),
            {
                "step_fraction": torch.ones_like(progress_f32),
                "reedited": torch.zeros_like(committed),
                "hard_committed": committed,
                "spherical_interpolation": torch.full_like(
                    committed,
                    interpolation == "spherical",
                ),
            },
        )

    # a=min**(1-confidence) is linear in log(a), matching the paper's
    # orders-of-magnitude action geometry while remaining deterministic.
    if step_fraction_override is None:
        step_fraction = torch.pow(
            torch.as_tensor(
                minimum_step_fraction,
                device=confidence.device,
                dtype=torch.float32,
            ),
            1.0 - confidence_f32,
        )
    else:
        if step_fraction_override.shape != confidence.shape:
            raise ValueError("x-flow step override must match confidence")
        step_fraction = step_fraction_override.detach().to(torch.float32)
        if not bool(torch.isfinite(step_fraction).all()) or bool(
            ((step_fraction < minimum_step_fraction) | (step_fraction > 1)).any()
        ):
            raise ValueError("x-flow step override must be finite and in [minimum, 1]")
    next_progress = progress_f32 + step_fraction * (1.0 - progress_f32)

    def interpolate(start: torch.Tensor, end: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
        if interpolation == "linear":
            return start + fraction.unsqueeze(-1).to(start.dtype) * (end - start)

        # S-SM-inspired geometry control: SLERP embedding direction while
        # preserving the current state's native radius. Exact hard commits and
        # the terminal readout still use the raw predicted embedding. This is
        # intentionally narrower than the paper's top-k Frechet-mean soft mask
        # and isolates LERP versus spherical geometry in DRM's existing
        # persistent x-prediction-flow state.
        start_f32 = start.to(torch.float32)
        end_f32 = end.to(torch.float32)
        fraction_f32 = fraction.to(torch.float32).unsqueeze(-1)
        linear = torch.lerp(start_f32, end_f32, fraction_f32)
        start_norm = start_f32.norm(dim=-1, keepdim=True)
        end_norm = end_f32.norm(dim=-1, keepdim=True)
        valid = (start_norm > 1e-8) & (end_norm > 1e-8)
        start_unit = start_f32 / start_norm.clamp_min(1e-8)
        end_unit = end_f32 / end_norm.clamp_min(1e-8)
        cosine = (start_unit * end_unit).sum(dim=-1, keepdim=True).clamp(
            -1.0 + 1e-7,
            1.0 - 1e-7,
        )
        angle = torch.acos(cosine)
        sine = torch.sin(angle)
        spherical_direction = (
            torch.sin((1.0 - fraction_f32) * angle) / sine.clamp_min(1e-7)
        ) * start_unit + (
            torch.sin(fraction_f32 * angle) / sine.clamp_min(1e-7)
        ) * end_unit
        chord = torch.lerp(start_unit, end_unit, fraction_f32)
        chord_direction = chord / chord.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        near_collinear = sine.abs() < 1e-4
        direction = torch.where(
            near_collinear,
            chord_direction,
            spherical_direction,
        )
        spherical = direction * start_norm
        spherical = torch.where(cosine < -0.9999, linear, spherical)
        spherical = torch.where(valid, spherical, linear)
        spherical = torch.where(fraction_f32 <= 0, start_f32, spherical)
        return spherical.to(start.dtype)

    next_state = interpolate(current_state, predicted_state, step_fraction)

    reedited = confidence_f32 - progress_f32 < -reedit_margin
    if bool(reedited.any()):
        reset_state = interpolate(mask_state, predicted_state, confidence_f32)
        next_state = torch.where(reedited.unsqueeze(-1), reset_state, next_state)
        next_progress = torch.where(reedited, confidence_f32, next_progress)

    hard_committed = torch.zeros_like(reedited)
    if hard_commit:
        unfinished = next_progress < 0.99
        rows = torch.where(unfinished.any(dim=1))[0]
        if rows.numel():
            selected = confidence_f32.masked_fill(~unfinished, -torch.inf).argmax(dim=1)
            hard_committed[rows, selected[rows]] = True
            next_progress = torch.where(
                hard_committed,
                torch.ones_like(next_progress),
                next_progress,
            )
            next_state = torch.where(
                hard_committed.unsqueeze(-1),
                predicted_state,
                next_state,
            )
    return (
        next_state,
        next_progress,
        {
            "step_fraction": step_fraction,
            "reedited": reedited,
            "hard_committed": hard_committed,
            "spherical_interpolation": torch.full_like(
                hard_committed,
                interpolation == "spherical",
            ),
        },
    )


def xflow_policy_features(
    logits: torch.Tensor,
    progress: torch.Tensor,
    global_progress: float | torch.Tensor,
    *,
    mask_token_id: int,
) -> torch.Tensor:
    """Build the paper's eight confidence/progress policy features."""

    if logits.ndim != 3 or progress.shape != logits.shape[:2]:
        raise ValueError("x-flow policy logits/progress must be [batch, cells, ...]")
    if not 0 <= mask_token_id < logits.shape[-1]:
        raise ValueError("x-flow policy MASK id is out of vocabulary")
    if logits.shape[-1] < 5:
        raise ValueError("x-flow top-four features require four clean tokens")
    clean_logits = logits.detach().to(torch.float32).clone()
    clean_logits[..., mask_token_id] = -torch.inf
    probabilities = torch.softmax(clean_logits, dim=-1)
    top4 = probabilities.topk(k=4, dim=-1, largest=True, sorted=True).values
    normalized_top4 = top4 / top4.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    entropy = -(normalized_top4 * normalized_top4.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True) / math.log(4.0)
    margin = (top4[..., 0] - top4[..., 1]).unsqueeze(-1)
    global_tensor = torch.as_tensor(
        global_progress,
        device=logits.device,
        dtype=torch.float32,
    )
    if global_tensor.ndim == 0:
        global_tensor = global_tensor.expand_as(progress)
    elif global_tensor.shape == (logits.shape[0],):
        global_tensor = global_tensor.unsqueeze(1).expand_as(progress)
    elif global_tensor.shape != progress.shape:
        raise ValueError("x-flow global progress must be scalar, [batch], or [batch,cells]")
    features = torch.cat(
        (
            top4,
            entropy,
            margin,
            progress.to(torch.float32).unsqueeze(-1),
            global_tensor.unsqueeze(-1),
        ),
        dim=-1,
    )
    if not bool(torch.isfinite(features).all()):
        raise ValueError("x-flow policy features must be finite")
    return features


def xflow_logscale_step_fraction(
    latent_action: torch.Tensor,
    *,
    minimum_step_fraction: float = 1.0 / 256.0,
    maximum_step_fraction: float = 1.0,
) -> torch.Tensor:
    """Map a Beta action in [0,1] to the paper's log-scale step range."""

    if not (
        math.isfinite(minimum_step_fraction)
        and math.isfinite(maximum_step_fraction)
        and 0 < minimum_step_fraction <= maximum_step_fraction <= 1
    ):
        raise ValueError("x-flow step range must satisfy 0 < min <= max <= 1")
    if not bool(torch.isfinite(latent_action).all()) or bool(((latent_action < 0) | (latent_action > 1)).any()):
        raise ValueError("x-flow latent action must be finite and in [0,1]")
    log_min = math.log2(minimum_step_fraction)
    log_max = math.log2(maximum_step_fraction)
    return torch.exp2(log_min + latent_action * (log_max - log_min))


class XFlowStepPolicy(nn.Module):
    """Compact per-token Beta policy for x-prediction-flow step sizes."""

    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 128,
        *,
        minimum_concentration: float = 2.0,
        maximum_concentration: float = 20.0,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("x-flow policy dimensions must be positive")
        if not (
            math.isfinite(minimum_concentration)
            and math.isfinite(maximum_concentration)
            and 0 < minimum_concentration < maximum_concentration
        ):
            raise ValueError("x-flow concentration bounds must be positive and ordered")
        self.minimum_concentration = float(minimum_concentration)
        self.maximum_concentration = float(maximum_concentration)
        self.backbone = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.concentration_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.concentration_head.weight)
        nn.init.zeros_(self.concentration_head.bias)

    def forward(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or features.shape[-1] != 8:
            raise ValueError("x-flow policy features must be [batch, cells, 8]")
        hidden = self.backbone(features.to(torch.float32))
        mean = 0.05 + 0.90 * torch.sigmoid(self.mean_head(hidden).squeeze(-1))
        concentration = self.minimum_concentration + (
            self.maximum_concentration - self.minimum_concentration
        ) * torch.sigmoid(self.concentration_head(hidden).squeeze(-1))
        alpha = mean * concentration
        beta = (1.0 - mean) * concentration
        return alpha, beta, mean, concentration


def xflow_token_group_advantages(
    task_rewards: torch.Tensor,
    final_progress: torch.Tensor,
    valid_cells: torch.Tensor,
    *,
    group_size: int,
    completion_weight: float,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute token-wise group-relative task plus completion advantages."""

    if task_rewards.ndim != 1 or final_progress.shape != valid_cells.shape:
        raise ValueError("x-flow rewards/progress must be [batch] and [batch,cells]")
    if final_progress.shape[0] != task_rewards.shape[0] or valid_cells.dtype != torch.bool:
        raise ValueError("x-flow reward batch and boolean valid mask must align")
    if group_size <= 1 or task_rewards.numel() % group_size:
        raise ValueError("x-flow rollout batch must divide into sibling groups")
    if not math.isfinite(completion_weight) or completion_weight < 0:
        raise ValueError("x-flow completion weight must be finite and nonnegative")
    rewards = task_rewards[:, None] + completion_weight * final_progress
    grouped = rewards.reshape(-1, group_size, rewards.shape[1])
    grouped_valid = valid_cells.reshape(-1, group_size, valid_cells.shape[1])
    if not torch.equal(grouped_valid, grouped_valid[:, :1].expand_as(grouped_valid)):
        raise ValueError("x-flow sibling rollouts must share valid-cell geometry")
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, correction=0, keepdim=True)
    advantages = torch.where(
        std > epsilon,
        centered / std.clamp_min(epsilon),
        torch.zeros_like(centered),
    ).reshape_as(final_progress)
    advantages = advantages * valid_cells.to(advantages.dtype)
    active = (std.squeeze(1) > epsilon) & grouped_valid[:, 0]
    return advantages, active


def xflow_clipped_policy_loss(
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    valid_cells: torch.Tensor,
    *,
    clip_epsilon: float = 0.2,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Token-trajectory GRPO/PPO surrogate across all x-flow boundaries."""

    if current_log_probs.ndim != 3 or old_log_probs.shape != current_log_probs.shape:
        raise ValueError("x-flow action log probabilities must be [steps,batch,cells]")
    if advantages.shape != current_log_probs.shape[1:] or valid_cells.shape != advantages.shape:
        raise ValueError("x-flow advantages/valid mask must be [batch,cells]")
    if valid_cells.dtype != torch.bool:
        raise ValueError("x-flow valid mask must be boolean")
    if not math.isfinite(clip_epsilon) or clip_epsilon <= 0:
        raise ValueError("x-flow clip epsilon must be finite and positive")
    old = old_log_probs.detach()
    ratio = torch.exp((current_log_probs - old).sum(dim=0).clamp(min=-20.0, max=20.0))
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    surrogate = torch.minimum(ratio * advantages, clipped * advantages)
    denominator = valid_cells.sum().clamp_min(1)
    loss = -(surrogate * valid_cells).sum() / denominator
    return loss, {
        "xflow_policy_ratio": ratio[valid_cells].mean().detach(),
        "xflow_policy_clip_fraction": ((ratio != clipped)[valid_cells].to(torch.float32).mean().detach()),
        "xflow_policy_active_fraction": ((advantages != 0)[valid_cells].to(torch.float32).mean().detach()),
    }


def x_prediction_alignment_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    embedding_weight: torch.Tensor,
    *,
    ignore_label_id: int = IGNORE_LABEL_ID,
    excluded_token_ids: tuple[int, ...] = (),
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Align the expected predicted embedding with each clean target state."""

    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("x-prediction logits/labels must be [batch, cells, vocab]")
    if embedding_weight.ndim != 2 or embedding_weight.shape[0] != logits.shape[-1]:
        raise ValueError("x-prediction embedding table must match the vocabulary")
    if logits.device != labels.device or logits.device != embedding_weight.device:
        raise ValueError("x-prediction alignment tensors must share one device")
    valid = labels != int(ignore_label_id)
    if not bool(valid.any()):
        zero = logits.to(torch.float32).sum() * 0.0
        return zero, {
            "x_prediction_alignment_mse": zero.detach(),
            "x_prediction_alignment_valid_fraction": valid.float().mean(),
        }
    clean_logits = logits.to(torch.float32).clone()
    for token_id in excluded_token_ids:
        if not 0 <= int(token_id) < logits.shape[-1]:
            raise ValueError("excluded x-prediction token is out of vocabulary")
        clean_logits[..., int(token_id)] = -torch.inf
    if bool(torch.isneginf(clean_logits).all(dim=-1).any()):
        raise ValueError("x-prediction alignment excluded the whole vocabulary")
    probabilities = torch.softmax(clean_logits, dim=-1)
    expected = probabilities.to(embedding_weight.dtype).matmul(embedding_weight)
    safe_labels = labels.masked_fill(~valid, 0).to(torch.long)
    target = embedding_weight.index_select(0, safe_labels.reshape(-1)).reshape_as(expected)
    per_cell = (expected.to(torch.float32) - target.to(torch.float32)).square().mean(dim=-1)
    per_row = (per_cell * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    active_rows = valid.any(dim=1)
    loss = per_row[active_rows].mean()
    return loss, {
        "x_prediction_alignment_mse": loss.detach(),
        "x_prediction_alignment_valid_fraction": valid.float().mean(),
    }


def load_xflow_step_policy_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[XFlowStepPolicy, Dict[str, object]]:
    """Load a standalone frozen-DRM x-flow scheduler checkpoint."""

    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("x-flow policy checkpoint must contain a dictionary")
    required = {
        "policy_state_dict",
        "policy_config",
        "source_checkpoint_sha256",
        "feature_schema",
        "policy_semantics",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"x-flow policy checkpoint is missing {sorted(missing)}")
    policy_config = payload["policy_config"]
    if not isinstance(policy_config, dict):
        raise ValueError("x-flow policy config must be a dictionary")
    policy = XFlowStepPolicy(
        input_dim=int(policy_config.get("input_dim", 8)),
        hidden_dim=int(policy_config.get("hidden_dim", 128)),
        minimum_concentration=float(policy_config.get("minimum_concentration", 2.0)),
        maximum_concentration=float(policy_config.get("maximum_concentration", 20.0)),
    )
    policy.load_state_dict(payload["policy_state_dict"], strict=True)
    policy.eval().requires_grad_(False)
    return policy, payload


class PathStateCritic(nn.Module):
    """Small disposable value model for retained DRM denoising boundaries."""

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("critic dimensions must be positive")
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # A zero initial baseline makes the first update reduce exactly to
        # terminal-reward credit propagated by GAE rather than injecting a
        # random value prior into the pretrained policy.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim < 2:
            raise ValueError("critic features must include a feature dimension")
        return self.network(features.to(torch.float32)).squeeze(-1)


class PrismQualityHead(nn.Module):
    """Scalar per-cell PRISM quality head over frozen DRM final states."""

    def __init__(self, hidden_size: int):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("PRISM quality hidden size must be positive")
        self.hidden_size = int(hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Linear(hidden_size, 1)
        # A neutral initial score (sigmoid(0)=0.5) avoids an arbitrary
        # correctness prior before the first BCE update.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError("PRISM quality states must have shape [batch,cells,hidden_size]")
        return self.projection(self.norm(hidden_states.to(torch.float32))).squeeze(-1)


def sample_remedi_arc_corruption(
    clean_tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mask_token_id: int,
    timesteps: torch.Tensor | None = None,
    replacement_scale: float = 0.1,
    color_token_start: int = 2,
    color_token_end: int | None = None,
    generator: torch.Generator | None = None,
) -> RemediCorruption:
    """Draw the paper's mask-plus-wrong-token SFT state for ARC grids.

    RemeDi uses ``rho_mask=t`` and
    ``rho_incorrect=4*r*t*(1-t)`` among positions that remain visible.  ARC
    colors occupy a small contiguous vocabulary, so the replacement draw is
    made uniformly from the other colors and is guaranteed to differ from the
    clean token.  Padding and ignored cells never participate.
    """

    if clean_tokens.ndim != 2 or valid_mask.shape != clean_tokens.shape:
        raise ValueError("RemeDi tokens and valid mask must be [batch,cells]")
    if valid_mask.dtype != torch.bool:
        raise ValueError("RemeDi valid mask must be boolean")
    if not math.isfinite(replacement_scale) or replacement_scale < 0:
        raise ValueError("RemeDi replacement scale must be finite and nonnegative")
    color_token_end = int(mask_token_id) if color_token_end is None else int(color_token_end)
    color_count = color_token_end - int(color_token_start)
    if color_count < 2:
        raise ValueError("RemeDi corruption requires at least two color tokens")
    valid_tokens = clean_tokens[valid_mask]
    if bool(((valid_tokens < color_token_start) | (valid_tokens >= color_token_end)).any()):
        raise ValueError("RemeDi valid cells must contain only ARC color tokens")

    batch_size = clean_tokens.shape[0]
    if timesteps is None:
        timesteps = torch.rand(
            batch_size,
            device=clean_tokens.device,
            dtype=torch.float32,
            generator=generator,
        )
    else:
        timesteps = timesteps.to(device=clean_tokens.device, dtype=torch.float32)
    if timesteps.shape != (batch_size,):
        raise ValueError("RemeDi timesteps must have shape [batch]")
    if not bool(torch.isfinite(timesteps).all()) or bool(((timesteps < 0) | (timesteps > 1)).any()):
        raise ValueError("RemeDi timesteps must be finite and lie in [0,1]")

    mask_probability = timesteps.unsqueeze(1)
    mask_cells = valid_mask & (
        torch.rand(
            clean_tokens.shape,
            device=clean_tokens.device,
            dtype=torch.float32,
            generator=generator,
        )
        < mask_probability
    )
    incorrect_probability = (
        (4.0 * replacement_scale * timesteps * (1.0 - timesteps)).clamp(min=0.0, max=1.0).unsqueeze(1)
    )
    incorrect_cells = (
        valid_mask
        & ~mask_cells
        & (
            torch.rand(
                clean_tokens.shape,
                device=clean_tokens.device,
                dtype=torch.float32,
                generator=generator,
            )
            < incorrect_probability
        )
    )

    # Sample an index from [0, C-1) and skip over the clean color.  This is
    # branch-free and proves every selected replacement is actually wrong.
    clean_color = clean_tokens.to(torch.long) - int(color_token_start)
    alternative = torch.randint(
        color_count - 1,
        clean_tokens.shape,
        device=clean_tokens.device,
        generator=generator,
    )
    alternative = alternative + (alternative >= clean_color).to(torch.long)
    alternative = alternative + int(color_token_start)
    noisy_tokens = torch.where(incorrect_cells, alternative, clean_tokens)
    noisy_tokens = torch.where(
        mask_cells,
        torch.full_like(noisy_tokens, int(mask_token_id)),
        noisy_tokens,
    )
    clean_cells = valid_mask & ~mask_cells & ~incorrect_cells
    return RemediCorruption(
        noisy_tokens=noisy_tokens,
        mask_cells=mask_cells,
        incorrect_cells=incorrect_cells,
        clean_cells=clean_cells,
        timesteps=timesteps,
    )


def sample_backplay_arc_states(
    clean_tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mask_token_id: int,
    step_size: float,
    later_timesteps: torch.Tensor | None = None,
    forward_intervals: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> BackplayArcStates:
    """Sample the nested states used by BackPlay look-back correction.

    BackPlay first draws a later, richer state at time ``t`` and then a more
    corrupted state at ``t+t'``, where ``t'`` is at least one decoding step.
    A shared uniform mask draw gives the exact absorbing-diffusion coupling:
    every cell masked at ``t`` remains masked at ``t+t'`` and the newly masked
    cells are precisely the possible artifact-insertion locations.
    """

    if clean_tokens.ndim != 2 or valid_mask.shape != clean_tokens.shape:
        raise ValueError("BackPlay tokens and valid mask must be [batch,cells]")
    if valid_mask.dtype != torch.bool:
        raise ValueError("BackPlay valid mask must be boolean")
    if not math.isfinite(step_size) or not 0 < step_size <= 1:
        raise ValueError("BackPlay step size must lie in (0,1]")
    batch_size = clean_tokens.shape[0]
    device = clean_tokens.device
    if later_timesteps is None:
        later_timesteps = torch.rand(
            batch_size,
            device=device,
            dtype=torch.float32,
            generator=generator,
        ) * (1.0 - step_size)
    else:
        later_timesteps = later_timesteps.to(device=device, dtype=torch.float32)
    if later_timesteps.shape != (batch_size,):
        raise ValueError("BackPlay later timesteps must have shape [batch]")
    if not bool(torch.isfinite(later_timesteps).all()) or bool(
        ((later_timesteps < 0) | (later_timesteps > 1.0 - step_size)).any()
    ):
        raise ValueError("BackPlay later timesteps exceed the valid interval")

    maximum_interval = 1.0 - later_timesteps
    if forward_intervals is None:
        forward_intervals = step_size + torch.rand(
            batch_size,
            device=device,
            dtype=torch.float32,
            generator=generator,
        ) * (maximum_interval - step_size)
    else:
        forward_intervals = forward_intervals.to(
            device=device, dtype=torch.float32
        )
    if forward_intervals.shape != (batch_size,):
        raise ValueError("BackPlay forward intervals must have shape [batch]")
    if (
        not bool(torch.isfinite(forward_intervals).all())
        or bool((forward_intervals < step_size).any())
        or bool((forward_intervals > maximum_interval).any())
    ):
        raise ValueError("BackPlay forward intervals must lie in [step,1-t]")
    more_timesteps = later_timesteps + forward_intervals

    uniforms = torch.rand(
        clean_tokens.shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    later_mask = valid_mask & (uniforms < later_timesteps.unsqueeze(1))
    more_mask = valid_mask & (uniforms < more_timesteps.unsqueeze(1))
    mask_tokens = torch.full_like(clean_tokens, int(mask_token_id))
    later_tokens = torch.where(later_mask, mask_tokens, clean_tokens)
    more_tokens = torch.where(more_mask, mask_tokens, clean_tokens)
    return BackplayArcStates(
        later_tokens=later_tokens,
        more_corrupted_tokens=more_tokens,
        newly_masked_cells=more_mask & ~later_mask,
        later_timesteps=later_timesteps,
        more_corrupted_timesteps=more_timesteps,
    )


def inject_backplay_arc_artifacts(
    states: BackplayArcStates,
    proposal_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mask_token_id: int,
    step_size: float,
    token_temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> BackplayArcArtifacts:
    """Insert high-confidence frozen-model artifacts into BackPlay states.

    For each row, at most ``ceil(valid_cells * step_size)`` newly masked
    positions are chosen by proposal confidence, exactly matching the paper's
    top-k LBC construction while replacing padded sequence length by the true
    ARC output-cell count. Artifact values are categorical samples from the
    frozen proposal distribution rather than argmax labels.
    """

    if proposal_logits.ndim != 3:
        raise ValueError("BackPlay proposal logits must be [batch,cells,vocab]")
    if (
        states.later_tokens.shape != proposal_logits.shape[:2]
        or states.more_corrupted_tokens.shape != proposal_logits.shape[:2]
        or states.newly_masked_cells.shape != proposal_logits.shape[:2]
        or valid_mask.shape != proposal_logits.shape[:2]
    ):
        raise ValueError("BackPlay states, logits, and valid mask must align")
    if valid_mask.dtype != torch.bool:
        raise ValueError("BackPlay valid mask must be boolean")
    if not math.isfinite(step_size) or not 0 < step_size <= 1:
        raise ValueError("BackPlay step size must lie in (0,1]")
    if bool((states.newly_masked_cells & ~valid_mask).any()):
        raise ValueError("BackPlay insertion candidates must be valid cells")
    if bool(
        (
            (states.later_tokens == mask_token_id)
            & (states.more_corrupted_tokens != mask_token_id)
            & valid_mask
        ).any()
    ):
        raise ValueError("BackPlay more-corrupted state must preserve masks")

    probabilities = _policy_log_probs(
        proposal_logits,
        mask_token_id=mask_token_id,
        temperature=token_temperature,
    ).exp()
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    sampled_tokens = torch.multinomial(
        flat,
        num_samples=1,
        replacement=True,
        generator=generator,
    ).reshape_as(states.later_tokens)
    confidence = probabilities.amax(dim=-1)
    selected = torch.zeros_like(valid_mask)
    for row in range(valid_mask.shape[0]):
        candidates = torch.nonzero(
            states.newly_masked_cells[row], as_tuple=False
        ).flatten()
        count = min(
            math.ceil(int(valid_mask[row].sum()) * step_size),
            int(candidates.numel()),
        )
        if count:
            ranked = confidence[row, candidates].topk(count, largest=True).indices
            selected[row, candidates[ranked]] = True
    training_tokens = torch.where(
        selected, sampled_tokens, states.later_tokens
    )
    return BackplayArcArtifacts(
        training_tokens=training_tokens,
        selected_cells=selected,
        sampled_tokens=sampled_tokens,
        proposal_confidence=confidence,
    )


def remedi_confidence_targets(
    token_logits: torch.Tensor,
    noisy_tokens: torch.Tensor,
    clean_tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    mask_token_id: int,
    token_temperature: float = 1.0,
) -> RemediConfidenceTargets:
    """Construct RemeDi's dense UPS labels without leaking gradients.

    Clean visible cells receive one, deliberately incorrect visible cells
    receive zero, and masked cells receive the stopped probability assigned by
    the DRM token policy to the ground-truth color.  This is Eq. 4 / Algorithm
    1 of RemeDi, specialized to valid ARC output cells.
    """

    if token_logits.ndim != 3:
        raise ValueError("RemeDi token logits must be [batch,cells,vocabulary]")
    if not (noisy_tokens.shape == clean_tokens.shape == valid_mask.shape == token_logits.shape[:2]):
        raise ValueError("RemeDi tokens, valid mask, and logits must align")
    if valid_mask.dtype != torch.bool:
        raise ValueError("RemeDi valid mask must be boolean")
    if bool((valid_mask & ((clean_tokens < 0) | (clean_tokens >= token_logits.shape[-1]))).any()):
        raise ValueError("RemeDi clean target is outside the token vocabulary")

    mask_cells = valid_mask & noisy_tokens.eq(mask_token_id)
    clean_cells = valid_mask & noisy_tokens.eq(clean_tokens)
    incorrect_cells = valid_mask & ~mask_cells & ~clean_cells
    safe_clean = clean_tokens.clamp(min=0, max=token_logits.shape[-1] - 1)
    ground_truth_probability = (
        _policy_log_probs(
            token_logits,
            mask_token_id=mask_token_id,
            temperature=token_temperature,
        )
        .gather(-1, safe_clean.unsqueeze(-1))
        .squeeze(-1)
        .exp()
        .detach()
    )
    targets = torch.zeros_like(ground_truth_probability)
    targets = torch.where(clean_cells, torch.ones_like(targets), targets)
    targets = torch.where(mask_cells, ground_truth_probability, targets)
    targets = torch.where(valid_mask, targets, torch.zeros_like(targets)).detach()
    return RemediConfidenceTargets(
        targets=targets,
        clean_cells=clean_cells,
        incorrect_cells=incorrect_cells,
        mask_cells=mask_cells,
        ground_truth_probability=ground_truth_probability,
    )


def remedi_confidence_bce_loss(
    confidence_logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean UPS BCE over valid ARC output cells only."""

    if confidence_logits.shape != targets.shape or valid_mask.shape != targets.shape:
        raise ValueError("RemeDi confidence logits, targets, and mask must align")
    if valid_mask.dtype != torch.bool:
        raise ValueError("RemeDi confidence valid mask must be boolean")
    if not bool(valid_mask.any()):
        raise ValueError("RemeDi confidence loss requires at least one valid cell")
    if not bool(torch.isfinite(targets[valid_mask]).all()) or bool(
        ((targets[valid_mask] < 0) | (targets[valid_mask] > 1)).any()
    ):
        raise ValueError("RemeDi confidence targets must be finite probabilities")
    return F.binary_cross_entropy_with_logits(
        confidence_logits[valid_mask].to(torch.float32),
        targets[valid_mask].to(torch.float32),
    )


def load_prism_quality_head_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[PrismQualityHead, Dict[str, object]]:
    """Load a standalone frozen-DRM PRISM scalar-quality checkpoint."""

    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("PRISM quality checkpoint must contain a dictionary")
    required = {
        "quality_head_state_dict",
        "quality_head_config",
        "source_checkpoint_sha256",
        "quality_target",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"PRISM quality checkpoint is missing {sorted(missing)}")
    head_config = payload["quality_head_config"]
    if not isinstance(head_config, dict):
        raise ValueError("PRISM quality head config must be a dictionary")
    head = PrismQualityHead(hidden_size=int(head_config["hidden_size"]))
    head.load_state_dict(payload["quality_head_state_dict"], strict=True)
    head.eval().requires_grad_(False)
    return head, payload


class TerminalEnergyHead(nn.Module):
    """Disposable prompt/completion energy model for Gibbs alignment.

    Lower energy denotes a better sampled completion.  Zero initialization of
    the final projection makes the initial Gibbs weights exactly uniform, so a
    newly attached head cannot inject a random preference into the policy.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("energy dimensions must be positive")
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim < 2:
            raise ValueError("energy features must include a feature dimension")
        return self.network(features.to(torch.float32)).squeeze(-1)


class RevocableSchedulerHead(nn.Module):
    """Small label-free spatial policy for DRM remasking decisions.

    The underlying DRM is treated as a frozen environment.  Zero-initializing
    the final projection makes the initial eligible-cell policy uniform, which
    supplies an exact random-remasking baseline before policy learning.
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 128,
        *,
        num_heads: int = 2,
        num_layers: int = 1,
        feedforward_dim: int = 512,
        prior_feature_index: int | None = None,
        prior_logit_scale: float = 1.0,
        prior_transform: str = "logit",
        feature_mode: str = "summary",
        latent_hidden_dim: int | None = None,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or feedforward_dim <= 0:
            raise ValueError("scheduler dimensions must be positive")
        if num_heads <= 0 or num_layers <= 0 or hidden_dim % num_heads:
            raise ValueError("scheduler heads/layers must be positive and divide hidden size")
        if prior_feature_index is not None and not 0 <= prior_feature_index < input_dim:
            raise ValueError("scheduler prior feature index is outside its inputs")
        if not math.isfinite(prior_logit_scale) or prior_logit_scale < 0:
            raise ValueError("scheduler prior logit scale must be finite and nonnegative")
        if prior_transform not in {"logit", "identity"}:
            raise ValueError("scheduler prior transform must be logit or identity")
        if feature_mode not in {"summary", "remedi_prior", "latent_upm"}:
            raise ValueError("scheduler feature mode is unsupported")
        if feature_mode == "latent_upm":
            if latent_hidden_dim is None or latent_hidden_dim <= 0:
                raise ValueError("latent scheduler requires its frozen hidden width")
            if input_dim != latent_hidden_dim + 4:
                raise ValueError("latent scheduler input must be hidden state plus mask/time/coordinates")
            if prior_feature_index is not None:
                raise ValueError("latent scheduler cannot also declare a scalar prior")
        elif latent_hidden_dim is not None:
            raise ValueError("only a latent scheduler may declare a frozen hidden width")
        self.input_dim = int(input_dim)
        self.prior_feature_index = prior_feature_index
        self.prior_logit_scale = float(prior_logit_scale)
        self.prior_transform = prior_transform
        self.feature_mode = feature_mode
        self.latent_hidden_dim = latent_hidden_dim
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.position_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.position_head.weight)
        nn.init.zeros_(self.position_head.bias)

    def forward(
        self,
        features: torch.Tensor,
        eligible_mask: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError("scheduler features must have shape [batch, cells, dim]")
        if eligible_mask.shape != features.shape[:2] or eligible_mask.dtype != torch.bool:
            raise ValueError("scheduler eligible mask must be boolean [batch, cells]")
        if not bool(eligible_mask.any(dim=1).all()):
            raise ValueError("every scheduler row must contain an eligible cell")
        hidden = self.input_projection(self.input_norm(features.to(torch.float32)))
        hidden = self.encoder(hidden)
        scores = self.position_head(self.output_norm(hidden)).squeeze(-1)
        if self.prior_feature_index is not None:
            probability = features[..., self.prior_feature_index].to(torch.float32)
            if not bool(torch.isfinite(probability).all()) or bool(((probability < 0) | (probability > 1)).any()):
                raise ValueError("scheduler prior feature must contain finite probabilities")
            if self.prior_transform == "identity":
                prior = probability
            else:
                epsilon = torch.finfo(probability.dtype).eps
                prior = torch.logit(probability.clamp(epsilon, 1 - epsilon))
            scores = scores + self.prior_logit_scale * prior
        return scores.masked_fill(~eligible_mask, -torch.inf)


def load_revocable_scheduler_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[RevocableSchedulerHead, dict]:
    """Load a fail-closed standalone scheduler artifact."""

    checkpoint_path = Path(path)
    payload = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported revocable scheduler checkpoint schema")
    legacy_schema = [
        "top_token_confidence",
        "token_entropy",
        "current_mask_bit",
        "normalized_time",
        "row_coordinate",
        "column_coordinate",
    ]
    remedi_schema = legacy_schema + ["remedi_confidence_probability"]
    latent_schema = [
        "frozen_final_decode_hidden",
        "current_mask_bit",
        "normalized_time",
        "row_coordinate",
        "column_coordinate",
    ]
    feature_schema = payload.get("feature_schema")
    if feature_schema not in (legacy_schema, remedi_schema, latent_schema):
        raise ValueError("scheduler checkpoint feature schema is not canonical")
    policy_semantics = payload.get("policy_semantics")
    if feature_schema == remedi_schema:
        expected_semantics = "revocable_eligible_ordered_prefix_with_remedi_prior_v1"
    elif feature_schema == latent_schema:
        expected_semantics = "revocable_latent_upm_ordered_prefix_v1"
    elif policy_semantics == "revocable_confidence_reference_ordered_prefix_v1":
        expected_semantics = "revocable_confidence_reference_ordered_prefix_v1"
    else:
        expected_semantics = "revocable_eligible_ordered_prefix_v1"
    if policy_semantics != expected_semantics:
        raise ValueError("scheduler checkpoint policy semantics are unsupported")
    source_sha256 = payload.get("source_checkpoint_sha256")
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_sha256)
    ):
        raise ValueError("scheduler checkpoint lacks a canonical source SHA-256")
    config = payload.get("scheduler_config")
    state_dict = payload.get("scheduler_state_dict")
    if not isinstance(config, dict) or not isinstance(state_dict, dict):
        raise ValueError("scheduler checkpoint lacks config or state dict")
    required = {
        "input_dim",
        "hidden_dim",
        "num_heads",
        "num_layers",
        "feedforward_dim",
    }
    remedi_required = required | {"prior_feature_index", "prior_logit_scale"}
    confidence_required = remedi_required | {"prior_transform"}
    latent_required = required | {"feature_mode", "latent_hidden_dim"}
    if set(config) not in (
        required,
        remedi_required,
        confidence_required,
        latent_required,
    ):
        raise ValueError("scheduler checkpoint config fields are not canonical")
    if feature_schema == legacy_schema:
        if policy_semantics == "revocable_confidence_reference_ordered_prefix_v1":
            if set(config) != confidence_required:
                raise ValueError("confidence-reference scheduler lacks prior configuration")
            if int(config["prior_feature_index"]) != 0:
                raise ValueError("confidence reference must use top confidence")
            if config["prior_transform"] != "identity":
                raise ValueError("confidence reference must use identity scores")
        elif set(config) != required:
            raise ValueError("legacy scheduler checkpoint cannot declare a prior")
    if feature_schema == remedi_schema:
        if set(config) != remedi_required:
            raise ValueError("RemeDi scheduler checkpoint lacks prior configuration")
        if int(config["input_dim"]) != len(remedi_schema):
            raise ValueError("RemeDi scheduler input width does not match its schema")
        if int(config["prior_feature_index"]) != len(remedi_schema) - 1:
            raise ValueError("RemeDi scheduler prior must use its confidence feature")
        quality_sha = payload.get("quality_head_checkpoint_sha256")
        if (
            not isinstance(quality_sha, str)
            or len(quality_sha) != 64
            or any(character not in "0123456789abcdef" for character in quality_sha)
        ):
            raise ValueError("RemeDi scheduler lacks a canonical quality-head SHA-256")
    if feature_schema == latent_schema:
        if set(config) != latent_required:
            raise ValueError("latent scheduler checkpoint lacks hidden-state metadata")
        if config["feature_mode"] != "latent_upm":
            raise ValueError("latent scheduler feature mode is not canonical")
        hidden_dim = int(config["latent_hidden_dim"])
        if hidden_dim <= 0 or int(config["input_dim"]) != hidden_dim + 4:
            raise ValueError("latent scheduler hidden/input widths are inconsistent")
    head = RevocableSchedulerHead(
        input_dim=int(config["input_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_heads=int(config["num_heads"]),
        num_layers=int(config["num_layers"]),
        feedforward_dim=int(config["feedforward_dim"]),
        prior_feature_index=(int(config["prior_feature_index"]) if "prior_feature_index" in config else None),
        prior_logit_scale=float(config.get("prior_logit_scale", 1.0)),
        prior_transform=str(config.get("prior_transform", "logit")),
        feature_mode=str(
            config.get("feature_mode", ("remedi_prior" if feature_schema == remedi_schema else "summary"))
        ),
        latent_hidden_dim=(int(config["latent_hidden_dim"]) if "latent_hidden_dim" in config else None),
    )
    head.load_state_dict(state_dict, strict=True)
    head.eval()
    for parameter in head.parameters():
        parameter.requires_grad_(False)
    return head, payload


class TrajectoryFlowNormalizer(nn.Module):
    """Prompt-conditioned ``log Z(x)`` head for trajectory flow balancing."""

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("flow-normalizer dimensions must be positive")
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # At initialization the policy and frozen reference are identical.
        # Starting at log Z=0 therefore makes the residual exactly the
        # negative centered reward tilt, without a random prompt-specific bias.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, prompt_features: torch.Tensor) -> torch.Tensor:
        if prompt_features.ndim != 2:
            raise ValueError("prompt features must have shape [batch, hidden]")
        return self.network(prompt_features.to(torch.float32)).squeeze(-1)


def group_centered_rewards(
    rewards: torch.Tensor,
    *,
    group_size: int,
) -> torch.Tensor:
    """Center terminal rewards independently within contiguous rollout groups."""
    if rewards.ndim != 1 or group_size <= 1:
        raise ValueError("rewards must be one-dimensional and group size > 1")
    if rewards.numel() % group_size:
        raise ValueError("reward count must be divisible by group size")
    grouped = rewards.reshape(-1, group_size)
    return (grouped - grouped.mean(dim=1, keepdim=True)).reshape_as(rewards)


def self_conditioned_kl_credit_weights(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    active_actions: torch.Tensor,
    *,
    legal_tokens: torch.Tensor | None = None,
    threshold_quantile: float = 0.75,
    minimum_threshold: float = 1e-4,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return stopped SC-GRPO forward-KL action weights.

    This implements only the unambiguous partial-solve weighting core from
    SC-GRPO: ``D / (D + max(p75(D_active), 1e-4))``. Constructing the
    privileged self-conditioned teacher and routing solve-pattern groups are
    deliberately caller responsibilities.
    """

    if (
        teacher_logits.ndim != 3
        or teacher_logits.shape != student_logits.shape
        or active_actions.shape != teacher_logits.shape[:2]
        or active_actions.dtype != torch.bool
    ):
        raise ValueError(
            "teacher/student logits must match [batch,actions,vocab] and active_actions"
        )
    if not math.isfinite(threshold_quantile) or not 0 <= threshold_quantile <= 1:
        raise ValueError("SC-GRPO threshold quantile must be in [0, 1]")
    if not math.isfinite(minimum_threshold) or minimum_threshold <= 0:
        raise ValueError("SC-GRPO minimum threshold must be finite and positive")
    if not bool(active_actions.any()):
        raise ValueError("SC-GRPO weighting requires at least one active action")
    if legal_tokens is None:
        legal = torch.ones_like(teacher_logits, dtype=torch.bool)
    elif legal_tokens.ndim == 1 and legal_tokens.shape[0] == teacher_logits.shape[-1]:
        legal = legal_tokens.to(device=teacher_logits.device, dtype=torch.bool).reshape(
            1, 1, -1
        ).expand_as(teacher_logits)
    elif legal_tokens.shape == teacher_logits.shape and legal_tokens.dtype == torch.bool:
        legal = legal_tokens.to(device=teacher_logits.device)
    else:
        raise ValueError("legal_tokens must be [vocab] or boolean logits-shaped")
    if not bool(legal.any(dim=-1).all()):
        raise ValueError("every SC-GRPO action must have a legal token")

    teacher = teacher_logits.detach().to(torch.float32).masked_fill(~legal, -torch.inf)
    student = student_logits.detach().to(torch.float32).masked_fill(~legal, -torch.inf)
    teacher_log_prob = torch.log_softmax(teacher, dim=-1)
    student_log_prob = torch.log_softmax(student, dim=-1)
    teacher_prob = teacher_log_prob.exp()
    log_ratio = torch.where(
        legal,
        teacher_log_prob - student_log_prob,
        torch.zeros_like(teacher_log_prob),
    )
    divergences = (teacher_prob * log_ratio).sum(dim=-1).clamp_min(0.0)
    if not bool(torch.isfinite(divergences[active_actions]).all()):
        raise ValueError("SC-GRPO active KL divergences must be finite")
    active_kl = divergences[active_actions]
    percentile = torch.quantile(active_kl, float(threshold_quantile))
    threshold = percentile.clamp_min(float(minimum_threshold))
    weights = torch.where(
        active_actions,
        divergences / (divergences + threshold),
        torch.zeros_like(divergences),
    ).detach()
    active_weights = weights[active_actions]
    effective_actions = active_weights.sum().square() / active_weights.square().sum().clamp_min(
        torch.finfo(active_weights.dtype).tiny
    )
    return weights, {
        "sc_grpo_kl_mean": active_kl.mean().detach(),
        "sc_grpo_kl_percentile": percentile.detach(),
        "sc_grpo_kl_threshold": threshold.detach(),
        "sc_grpo_weight_mean": active_weights.mean().detach(),
        "sc_grpo_weight_above_half_fraction": (
            active_weights > 0.5
        ).to(torch.float32).mean().detach(),
        "sc_grpo_weight_ess_fraction": (
            effective_actions / active_weights.numel()
        ).detach(),
    }


def strict_pairwise_energy_ranking_loss(
    energies: torch.Tensor,
    rewards: torch.Tensor,
    *,
    group_size: int,
    beta: float = 1.0,
    minimum_reward_gap: float = 1e-6,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Bradley--Terry loss over every strict within-prompt reward pair.

    For a preferred sample ``i`` and rejected sample ``j``, the model learns
    ``E_i < E_j``. Reward ties contribute neither a pair nor a gradient.
    """

    if energies.ndim != 1 or rewards.shape != energies.shape:
        raise ValueError("energies and rewards must be matching vectors")
    if group_size <= 1 or energies.numel() % group_size:
        raise ValueError("energy rows must contain complete groups")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("energy ranking beta must be finite and positive")
    if not math.isfinite(minimum_reward_gap) or minimum_reward_gap < 0:
        raise ValueError("minimum reward gap must be finite and nonnegative")

    grouped_energy = energies.to(torch.float32).reshape(-1, group_size)
    grouped_reward = rewards.to(torch.float32).reshape(-1, group_size)
    reward_gap = grouped_reward.unsqueeze(2) - grouped_reward.unsqueeze(1)
    preferred = reward_gap > minimum_reward_gap
    energy_margin = (grouped_energy.unsqueeze(1) - grouped_energy.unsqueeze(2)) / beta
    pair_losses = -F.logsigmoid(energy_margin)
    pair_count = preferred.sum()
    if bool(pair_count):
        loss = pair_losses.masked_select(preferred).mean()
        ranking_accuracy = (energy_margin.detach().masked_select(preferred) > 0).to(torch.float32).mean()
        mean_margin = energy_margin.detach().masked_select(preferred).mean()
    else:
        loss = energies.sum() * 0
        ranking_accuracy = energies.detach().new_zeros((), dtype=torch.float32)
        mean_margin = energies.detach().new_zeros((), dtype=torch.float32)
    return loss, {
        "energy_pair_count": pair_count.detach().to(torch.float32),
        "energy_ranking_accuracy": ranking_accuracy,
        "energy_preference_margin": mean_margin,
    }


def clipped_self_normalized_energy_weights(
    energies: torch.Tensor,
    *,
    group_size: int,
    temperature: float,
    clip_factor: float,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Convert terminal energies to clipped self-normalized Gibbs weights."""

    if energies.ndim != 1:
        raise ValueError("energies must be one-dimensional")
    if group_size <= 1 or energies.numel() % group_size:
        raise ValueError("energy rows must contain complete groups")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("energy temperature must be finite and positive")
    if not math.isfinite(clip_factor) or clip_factor <= 0:
        raise ValueError("energy clip factor must be finite and positive")

    grouped = energies.to(torch.float32).reshape(-1, group_size)
    raw = torch.softmax(-grouped / temperature, dim=1)
    cap = min(float(clip_factor) / float(group_size), 1.0)
    clipped = raw.clamp_max(cap)
    weights = clipped / clipped.sum(dim=1, keepdim=True).clamp_min(torch.finfo(clipped.dtype).tiny)
    ess = weights.square().sum(dim=1).reciprocal()
    entropy = -(weights * weights.clamp_min(torch.finfo(weights.dtype).tiny).log()).sum(dim=1)
    return weights.reshape_as(energies), {
        "energy_weight_ess": ess.detach().mean(),
        "energy_weight_entropy_fraction": (entropy.detach().mean() / math.log(group_size)),
        "energy_weight_max": weights.detach().amax(dim=1).mean(),
        "energy_weight_clipped_fraction": (raw.detach() > cap).to(torch.float32).mean(),
    }


def weighted_masked_diffusion_alignment_loss(
    policy_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    group_size: int,
    kl_coefficient: float,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """DGA weighted masked-token reconstruction with a local KL trust region."""

    if policy_log_probs.shape != reference_log_probs.shape:
        raise ValueError("policy and reference log probabilities must match")
    if policy_log_probs.ndim != 3:
        raise ValueError("log probabilities must have shape [batch, sequence, vocab]")
    if target_tokens.shape != policy_log_probs.shape[:2]:
        raise ValueError("target tokens must match log-probability rows")
    if active_mask.shape != target_tokens.shape or active_mask.dtype != torch.bool:
        raise ValueError("active mask must be a boolean target-shaped tensor")
    if sample_weights.shape != (target_tokens.shape[0],):
        raise ValueError("sample weights must have shape [batch]")
    if group_size <= 1 or target_tokens.shape[0] % group_size:
        raise ValueError("alignment rows must contain complete groups")
    if not math.isfinite(kl_coefficient) or kl_coefficient < 0:
        raise ValueError("KL coefficient must be finite and nonnegative")

    grouped_weights = sample_weights.to(torch.float32).reshape(-1, group_size)
    if not torch.allclose(
        grouped_weights.sum(dim=1),
        torch.ones(grouped_weights.shape[0], device=grouped_weights.device),
        atol=1e-5,
        rtol=1e-5,
    ):
        raise ValueError("sample weights must sum to one within each group")

    chosen = policy_log_probs.gather(-1, target_tokens.long().unsqueeze(-1)).squeeze(-1)
    token_nll = torch.where(active_mask, -chosen, torch.zeros_like(chosen))
    active_count = active_mask.sum(dim=1).clamp_min(1).to(torch.float32)
    nll = token_nll.to(torch.float32).sum(dim=1) / active_count

    finite = torch.isfinite(policy_log_probs) & torch.isfinite(reference_log_probs)
    policy_probability = torch.where(
        finite,
        policy_log_probs.to(torch.float32).exp(),
        torch.zeros_like(policy_log_probs, dtype=torch.float32),
    )
    log_ratio = torch.where(
        finite,
        policy_log_probs.to(torch.float32) - reference_log_probs.to(torch.float32),
        torch.zeros_like(policy_log_probs, dtype=torch.float32),
    )
    token_kl = (policy_probability * log_ratio).sum(dim=-1)
    masked_kl = torch.where(active_mask, token_kl, torch.zeros_like(token_kl)).sum(dim=1) / active_count

    per_sample = nll + float(kl_coefficient) * masked_kl
    group_count = target_tokens.shape[0] // group_size
    loss = (sample_weights.to(per_sample.dtype) * per_sample).sum() / group_count
    return loss, {
        "dga_weighted_diffusion_nll": (sample_weights.to(nll.dtype) * nll).sum().detach() / group_count,
        "dga_weighted_masked_kl": (sample_weights.to(masked_kl.dtype) * masked_kl).sum().detach() / group_count,
        "dga_active_fraction": active_mask.to(torch.float32).mean().detach(),
    }


def categorical_temporal_consistency_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    noisier_mask: torch.Tensor,
    cleaner_mask: torch.Tensor,
    valid_cell_mask: torch.Tensor,
    valid_token_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Cross-timestep posterior consistency for nested categorical masks.

    This is a DRM adaptation inspired by TD learning for diffusion models, not
    the paper's exact Gaussian posterior-mean-drift objective.  The student
    predicts from a noisier output state and a stop-gradient teacher predicts
    from a cleaner state built with the same underlying mask uniforms.  Only
    cells masked in *both* states contribute, preventing the teacher from
    copying a token newly revealed in the cleaner state.  The supervised
    denoising objective remains necessary and prevents a constant-posterior
    solution.
    """

    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("student and teacher logits must match [batch, cells, vocab]")
    cell_shape = student_logits.shape[:2]
    for name, mask in (
        ("noisier", noisier_mask),
        ("cleaner", cleaner_mask),
        ("valid cell", valid_cell_mask),
    ):
        if mask.shape != cell_shape or mask.dtype != torch.bool:
            raise ValueError(f"{name} mask must be boolean [batch, cells]")
    if valid_token_mask.shape != (student_logits.shape[-1],):
        raise ValueError("valid token mask must have shape [vocab]")
    if valid_token_mask.dtype != torch.bool or not bool(valid_token_mask.any()):
        raise ValueError("valid token mask must be boolean and nonempty")
    if bool((cleaner_mask & ~noisier_mask).any()):
        raise ValueError("cleaner mask must be a subset of the noisier mask")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temporal consistency temperature must be finite and positive")

    invalid_tokens = ~valid_token_mask.to(student_logits.device)
    student_log_probs = F.log_softmax(
        student_logits.to(torch.float32).masked_fill(invalid_tokens.view(1, 1, -1), -torch.inf) / temperature,
        dim=-1,
    )
    teacher_log_probs = F.log_softmax(
        teacher_logits.detach().to(torch.float32).masked_fill(invalid_tokens.view(1, 1, -1), -torch.inf) / temperature,
        dim=-1,
    )
    teacher_probs = teacher_log_probs.exp()
    finite = torch.isfinite(teacher_log_probs) & torch.isfinite(student_log_probs)
    token_kl = torch.where(
        finite,
        teacher_probs * (teacher_log_probs - student_log_probs),
        torch.zeros_like(teacher_probs),
    ).sum(dim=-1)

    active = noisier_mask & cleaner_mask & valid_cell_mask
    active_count = active.sum(dim=1)
    active_rows = active_count > 0
    per_row = torch.where(active, token_kl, torch.zeros_like(token_kl)).sum(dim=1)
    per_row = per_row / active_count.clamp_min(1).to(per_row.dtype)
    if bool(active_rows.any()):
        loss = per_row[active_rows].mean() * (temperature * temperature)
        entropy = -(
            teacher_probs
            * torch.where(
                torch.isfinite(teacher_log_probs),
                teacher_log_probs,
                torch.zeros_like(teacher_log_probs),
            )
        ).sum(dim=-1)
        teacher_entropy = entropy[active].mean()
    else:
        loss = student_logits.sum() * 0
        teacher_entropy = student_logits.new_zeros((), dtype=torch.float32)
    return loss, {
        "temporal_consistency_kl": loss.detach(),
        "temporal_consistency_active_cell_fraction": active.to(torch.float32).mean().detach(),
        "temporal_consistency_active_row_fraction": active_rows.to(torch.float32).mean().detach(),
        "temporal_consistency_teacher_entropy": teacher_entropy.detach(),
    }


def signed_advantage_masked_diffusion_loss(
    policy_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    reference_kl_coefficient: float,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Categorical GROW analogue on forward-masked sampled completions.

    The signed, zero-mean advantage weights the ordinary categorical
    denoising NLL. A same-state frozen-reference KL prevents negative weights
    from driving the objective without bound. Labels only define the sampled
    completion action; they are not the hidden ARC query target.
    """

    if policy_log_probs.shape != reference_log_probs.shape:
        raise ValueError("policy and reference log probabilities must match")
    if policy_log_probs.ndim != 3:
        raise ValueError("log probabilities must have shape [batch, sequence, vocab]")
    if target_tokens.shape != policy_log_probs.shape[:2]:
        raise ValueError("target tokens must match log-probability rows")
    if active_mask.shape != target_tokens.shape or active_mask.dtype != torch.bool:
        raise ValueError("active mask must be a boolean target-shaped tensor")
    if advantages.shape != (target_tokens.shape[0],):
        raise ValueError("advantages must have shape [batch]")
    if not math.isfinite(reference_kl_coefficient) or reference_kl_coefficient < 0:
        raise ValueError("reference KL coefficient must be finite and nonnegative")

    chosen = policy_log_probs.gather(-1, target_tokens.long().unsqueeze(-1)).squeeze(-1)
    token_nll = torch.where(active_mask, -chosen, torch.zeros_like(chosen))
    active_count = active_mask.sum(dim=1).clamp_min(1).to(torch.float32)
    nll = token_nll.to(torch.float32).sum(dim=1) / active_count

    finite = torch.isfinite(policy_log_probs) & torch.isfinite(reference_log_probs)
    policy_probability = torch.where(
        finite,
        policy_log_probs.to(torch.float32).exp(),
        torch.zeros_like(policy_log_probs, dtype=torch.float32),
    )
    log_ratio = torch.where(
        finite,
        policy_log_probs.to(torch.float32) - reference_log_probs.to(torch.float32),
        torch.zeros_like(policy_log_probs, dtype=torch.float32),
    )
    token_kl = (policy_probability * log_ratio).sum(dim=-1)
    masked_kl = torch.where(active_mask, token_kl, torch.zeros_like(token_kl)).sum(dim=1) / active_count

    active_rows = active_mask.any(dim=1)
    if active_rows.any():
        signed_loss = (advantages.detach().to(nll.dtype)[active_rows] * nll[active_rows]).mean()
        reference_kl = masked_kl[active_rows].mean()
    else:
        signed_loss = policy_log_probs.sum() * 0
        reference_kl = policy_log_probs.sum() * 0
    loss = signed_loss + float(reference_kl_coefficient) * reference_kl
    return loss, {
        "grow_signed_diffusion_loss": signed_loss.detach(),
        "grow_reference_kl": reference_kl.detach(),
        "grow_active_fraction": active_rows.to(torch.float32).mean().detach(),
        "grow_advantage_mean": (
            advantages[active_rows].to(torch.float32).mean().detach()
            if active_rows.any()
            else advantages.new_zeros((), dtype=torch.float32)
        ),
        "grow_advantage_abs_mean": (
            advantages[active_rows].to(torch.float32).abs().mean().detach()
            if active_rows.any()
            else advantages.new_zeros((), dtype=torch.float32)
        ),
    }


def discrete_tilt_matching_loss(
    policy_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    rewards: torch.Tensor,
    *,
    group_size: int,
    tilt_increment: float,
    max_log_weight: float = 5.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Variance-controlled categorical Discrete Tilt Matching objective.

    This is the ``c=1`` target from DTM, evaluated on forward-masked sampled
    completions.  Expanding its weighted cross entropy gives

    ``KL(pi_a || pi_theta) + (exp(h * r) - 1) * NLL(x_1)``.

    Rewards are centered within each rollout group before exponentiation.
    That subtracts a prompt-specific constant and therefore leaves the
    reward-tilted conditional target unchanged while improving numerical
    conditioning.  ``pi_a`` must be a stop-gradient snapshot of the policy
    that generated the rollouts.
    """

    if policy_log_probs.shape != reference_log_probs.shape:
        raise ValueError("policy and reference log probabilities must match")
    if policy_log_probs.ndim != 3:
        raise ValueError("log probabilities must have shape [batch, sequence, vocab]")
    if target_tokens.shape != policy_log_probs.shape[:2]:
        raise ValueError("target tokens must match log-probability rows")
    if active_mask.shape != target_tokens.shape or active_mask.dtype != torch.bool:
        raise ValueError("active mask must be a boolean target-shaped tensor")
    if rewards.shape != (target_tokens.shape[0],):
        raise ValueError("rewards must have shape [batch]")
    if group_size <= 1 or rewards.numel() % group_size:
        raise ValueError("rewards must contain complete multi-sample groups")
    if not math.isfinite(tilt_increment) or tilt_increment < 0:
        raise ValueError("tilt increment must be finite and nonnegative")
    if not math.isfinite(max_log_weight) or max_log_weight <= 0:
        raise ValueError("maximum log weight must be finite and positive")

    reference = reference_log_probs.detach().to(torch.float32)
    policy = policy_log_probs.to(torch.float32)
    finite = torch.isfinite(reference) & torch.isfinite(policy)
    reference_probability = torch.where(
        finite,
        reference.exp(),
        torch.zeros_like(reference),
    )
    safe_reference = torch.where(finite, reference, torch.zeros_like(reference))
    safe_policy = torch.where(finite, policy, torch.zeros_like(policy))
    # KL(reference || policy): the fixed reference supplies the expectation.
    # Older telemetry called this ``dtm_reverse_kl``; retain that key as a
    # compatibility alias while reporting the mathematically correct name.
    forward_token_kl = (
        reference_probability * (safe_reference - safe_policy)
    ).sum(dim=-1)

    chosen = policy.gather(-1, target_tokens.long().unsqueeze(-1)).squeeze(-1)
    target_nll = torch.where(active_mask, -chosen, torch.zeros_like(chosen))
    active_count = active_mask.sum(dim=1).clamp_min(1).to(torch.float32)
    target_nll = target_nll.sum(dim=1) / active_count
    forward_kl = (
        torch.where(
            active_mask,
            forward_token_kl,
            torch.zeros_like(forward_token_kl),
        ).sum(dim=1)
        / active_count
    )

    centered_reward = group_centered_rewards(
        rewards.detach().to(torch.float32),
        group_size=group_size,
    )
    log_weight = (float(tilt_increment) * centered_reward).clamp(
        min=-float(max_log_weight),
        max=float(max_log_weight),
    )
    weight = log_weight.exp()
    tilt_delta = torch.expm1(log_weight)
    active_rows = active_mask.any(dim=1)
    if bool(active_rows.any()):
        anchor = forward_kl[active_rows].mean()
        reward_term = (tilt_delta[active_rows] * target_nll[active_rows]).mean()
        loss = anchor + reward_term
    else:
        differentiable_zero = safe_policy.sum() * 0
        loss = differentiable_zero
        anchor = differentiable_zero
        reward_term = differentiable_zero
    return loss, {
        "dtm_forward_kl": anchor.detach(),
        # Compatibility alias for already materialized launchers/artifacts.
        "dtm_reverse_kl": anchor.detach(),
        "dtm_reward_tilt_term": reward_term.detach(),
        "dtm_active_fraction": active_rows.to(torch.float32).mean().detach(),
        "dtm_weight_mean": weight.mean().detach(),
        "dtm_weight_std": weight.std(correction=0).detach(),
        "dtm_log_weight_abs_mean": log_weight.abs().mean().detach(),
        "dtm_centered_reward_std": centered_reward.std(correction=0).detach(),
    }


def tree_bottom_up_advantages(
    leaf_rewards: torch.Tensor,
    *,
    branching_factor: int,
    depth: int,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Assign causal sibling credit to every edge of a balanced rollout tree.

    Each internal node value is the mean reward of its descendant leaves.  An
    edge advantage is the child value minus the mean value of its siblings.
    Expanding edge advantages back to leaves yields one row per tree depth; the
    rows telescope exactly to leaf reward minus the prompt-tree mean.
    """

    if leaf_rewards.ndim != 1:
        raise ValueError("leaf_rewards must be one-dimensional")
    if branching_factor <= 1 or depth <= 0:
        raise ValueError("tree branching factor must exceed one and depth be positive")
    leaves_per_prompt = branching_factor**depth
    if leaf_rewards.numel() % leaves_per_prompt:
        raise ValueError("leaf reward count must contain complete balanced trees")

    trees = leaf_rewards.to(torch.float32).reshape(-1, leaves_per_prompt)
    expanded_advantages: list[torch.Tensor] = []
    node_value_rows: list[torch.Tensor] = []
    node_advantage_rows: list[torch.Tensor] = []
    for level in range(1, depth + 1):
        node_count = branching_factor**level
        descendant_count = branching_factor ** (depth - level)
        node_values = trees.reshape(trees.shape[0], node_count, descendant_count).mean(dim=2)
        sibling_values = node_values.reshape(trees.shape[0], -1, branching_factor)
        node_advantages = (sibling_values - sibling_values.mean(dim=2, keepdim=True)).reshape(
            trees.shape[0], node_count
        )
        node_advantage_rows.append(node_advantages.detach())
        expanded_advantages.append(node_advantages.repeat_interleave(descendant_count, dim=1))
        node_value_rows.append(node_values.detach())

    stacked = torch.stack(expanded_advantages, dim=0)
    centered_leaf_rewards = trees - trees.mean(dim=1, keepdim=True)
    if not torch.allclose(stacked.sum(dim=0), centered_leaf_rewards, atol=1e-5, rtol=1e-5):
        raise RuntimeError("tree advantages failed their telescoping invariant")
    return stacked.reshape(depth, -1).detach(), {
        "tree_centered_leaf_reward": centered_leaf_rewards.detach().reshape(-1),
        "tree_node_values": node_value_rows,
        "tree_node_advantages": node_advantage_rows,
        "tree_depth": torch.tensor(depth),
        "tree_branching_factor": torch.tensor(branching_factor),
    }


def tree_descendant_means(
    leaf_values: torch.Tensor,
    *,
    branching_factor: int,
    depth: int,
) -> list[torch.Tensor]:
    """Reduce leaf coefficients to the stochastic edge at every tree depth."""

    if leaf_values.ndim != 1:
        raise ValueError("leaf_values must be one-dimensional")
    if branching_factor <= 1 or depth <= 0:
        raise ValueError("tree branching factor must exceed one and depth be positive")
    leaves_per_prompt = branching_factor**depth
    if leaf_values.numel() % leaves_per_prompt:
        raise ValueError("leaf value count must contain complete balanced trees")
    trees = leaf_values.reshape(-1, leaves_per_prompt)
    rows: list[torch.Tensor] = []
    for level in range(1, depth + 1):
        node_count = branching_factor**level
        descendant_count = branching_factor ** (depth - level)
        rows.append(trees.reshape(trees.shape[0], node_count, descendant_count).mean(dim=2).reshape(-1))
    return rows


def self_reset_boundary_scores(
    top_confidence: torch.Tensor,
    normalized_entropy: torch.Tensor,
    changed_mask: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    exclude_endpoints: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a label-free, self-localized reset boundary per rollout.

    This is an SRPO-inspired DRM adapter, not the paper's language-model
    self-critique. A boundary is considered more improvable when the frozen
    model is uncertain there, confidence has regressed since the preceding
    boundary, and many eligible cells were revised. The returned reset index
    can drive shared-prefix suffix rollouts while query labels remain absent.
    """

    expected = top_confidence.shape
    if top_confidence.ndim != 3 or normalized_entropy.shape != expected:
        raise ValueError("self-reset statistics must have shape [boundary,batch,cell]")
    if changed_mask.shape != expected or eligible_mask.shape != expected:
        raise ValueError("self-reset masks must match boundary statistics")
    if changed_mask.dtype != torch.bool or eligible_mask.dtype != torch.bool:
        raise ValueError("self-reset changed and eligible masks must be boolean")
    if not bool(torch.isfinite(top_confidence).all()) or not bool(
        torch.isfinite(normalized_entropy).all()
    ):
        raise ValueError("self-reset confidence and entropy must be finite")
    if bool(((top_confidence < 0) | (top_confidence > 1)).any()) or bool(
        ((normalized_entropy < 0) | (normalized_entropy > 1)).any()
    ):
        raise ValueError("self-reset confidence and entropy must lie in [0,1]")
    boundaries = expected[0]
    if exclude_endpoints and boundaries < 3:
        raise ValueError("endpoint exclusion requires at least three boundaries")

    eligible_count = eligible_mask.sum(dim=-1).clamp_min(1).to(torch.float32)
    confidence = torch.where(
        eligible_mask, top_confidence.to(torch.float32), 0
    ).sum(dim=-1) / eligible_count
    entropy = torch.where(
        eligible_mask, normalized_entropy.to(torch.float32), 0
    ).sum(dim=-1) / eligible_count
    revision = (changed_mask & eligible_mask).sum(dim=-1).to(
        torch.float32
    ) / eligible_count
    confidence_regression = torch.zeros_like(confidence)
    confidence_regression[1:] = (confidence[:-1] - confidence[1:]).clamp_min(0)
    scores = entropy + confidence_regression + revision
    valid = eligible_mask.any(dim=-1)
    if exclude_endpoints:
        valid = valid.clone()
        valid[0] = False
        valid[-1] = False
    if bool((~valid.any(dim=0)).any()):
        raise ValueError("every rollout must have an eligible self-reset boundary")
    scores = scores.masked_fill(~valid, -torch.inf)
    return scores.argmax(dim=0), scores


def tree_positive_advantage_distillation_loss(
    parent_log_probs: torch.Tensor,
    child_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    child_advantages: torch.Tensor,
    *,
    temperature: float,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Distill positively advantaged sibling actions into their shared parent.

    This is the categorical DRM analogue of d-TreeRPO's time-scheduled
    self-distillation target.  Siblings are grouped explicitly in the second
    dimension.  Positive local advantages define a softmax distribution over
    children; at each active cell, probability mass from children proposing
    the same token is combined and renormalized before computing
    ``KL(q_sibling || pi_theta(. | parent))``.  Cells with no positively
    advantaged active proposal contribute no loss.
    """

    if parent_log_probs.ndim != 3:
        raise ValueError("parent_log_probs must have shape [parents,cells,vocab]")
    if child_tokens.ndim != 3:
        raise ValueError("child_tokens must have shape [parents,siblings,cells]")
    parents, siblings, cells = child_tokens.shape
    if parent_log_probs.shape[:2] != (parents, cells):
        raise ValueError("parent policy rows must align with child groups and cells")
    if active_mask.shape != child_tokens.shape or active_mask.dtype != torch.bool:
        raise ValueError("active_mask must be a boolean child-token-shaped tensor")
    if child_advantages.shape != (parents, siblings):
        raise ValueError("child_advantages must have shape [parents,siblings]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("distillation temperature must be finite and positive")
    vocab = parent_log_probs.shape[-1]
    if bool((child_tokens < 0).any()) or bool((child_tokens >= vocab).any()):
        raise ValueError("child token id is outside the parent vocabulary")

    advantages = torch.nan_to_num(
        child_advantages.detach().to(torch.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    positive = advantages > 0
    has_positive = positive.any(dim=1)
    masked_scores = (advantages / float(temperature)).masked_fill(~positive, -torch.inf)
    safe_scores = torch.where(has_positive.unsqueeze(1), masked_scores, torch.zeros_like(masked_scores))
    sibling_weights = torch.softmax(safe_scores, dim=1)
    sibling_weights = torch.where(
        positive & has_positive.unsqueeze(1),
        sibling_weights,
        torch.zeros_like(sibling_weights),
    )

    # [P,K,L] -> [P,L,K], then scatter sibling mass into the token vocabulary.
    token_indices = child_tokens.permute(0, 2, 1)
    active_by_cell = active_mask.permute(0, 2, 1)
    source_mass = sibling_weights.unsqueeze(1) * active_by_cell.to(sibling_weights.dtype)
    target_mass = parent_log_probs.new_zeros((parents, cells, vocab))
    target_mass.scatter_add_(2, token_indices, source_mass.to(target_mass.dtype))
    normalizer = target_mass.sum(dim=-1, keepdim=True)
    active_cells = normalizer.squeeze(-1) > 0
    target_probs = target_mass / normalizer.clamp_min(torch.finfo(target_mass.dtype).tiny)
    target_log_probs = torch.where(
        target_probs > 0,
        target_probs.clamp_min(torch.finfo(target_probs.dtype).tiny).log(),
        torch.zeros_like(target_probs),
    )
    finite_parent = torch.where(
        torch.isfinite(parent_log_probs),
        parent_log_probs,
        torch.zeros_like(parent_log_probs),
    )
    token_kl = torch.where(
        target_probs > 0,
        target_probs * (target_log_probs - finite_parent),
        torch.zeros_like(target_probs),
    ).sum(dim=-1)
    if bool(active_cells.any()):
        loss = token_kl[active_cells].mean()
        target_entropy = -(target_probs * target_log_probs).sum(dim=-1)[active_cells].mean()
        support = (target_probs > 0).to(torch.float32).sum(dim=-1)[active_cells].mean()
    else:
        loss = parent_log_probs.sum() * 0
        target_entropy = loss.detach()
        support = loss.detach()
    return loss, {
        "tree_distill_kl": loss.detach(),
        "tree_distill_active_cell_fraction": active_cells.to(torch.float32).mean().detach(),
        "tree_distill_positive_child_fraction": positive.to(torch.float32).mean().detach(),
        "tree_distill_target_entropy": target_entropy.detach(),
        "tree_distill_target_support": support.detach(),
    }


def softmax_trajectory_matching_advantages(
    rewards: torch.Tensor,
    path_log_probs: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    path_log_prob_scale: float = 1.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Build detached Softmax-TB advantages within each prompt group.

    ``q = softmax(beta * reward)`` is the desired Boltzmann mass and
    ``p = softmax(scale * path_log_prob)`` is the policy mass assigned to the
    same sampled trajectories.  The log-ratio ``log(q / p)`` gives positive
    credit to reward-supported trajectories that the current policy
    under-covers, unlike ordinary centered reward.

    ``path_log_prob_scale`` makes the paper's fixed per-dimension scaling
    explicit.  It must be fixed before looking at held-out query rewards; the
    default preserves exact discrete joint log-probability mass.
    """

    if rewards.ndim != 1 or path_log_probs.shape != rewards.shape:
        raise ValueError("rewards and path_log_probs must be matching vectors")
    if group_size <= 1 or rewards.numel() % group_size:
        raise ValueError("trajectory batch must contain complete groups of size > 1")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("Softmax-TB beta must be finite and positive")
    if not math.isfinite(path_log_prob_scale) or path_log_prob_scale <= 0:
        raise ValueError("path_log_prob_scale must be finite and positive")

    grouped_rewards = rewards.to(torch.float32).reshape(-1, group_size)
    grouped_scores = path_log_probs.to(torch.float32).reshape(-1, group_size) * path_log_prob_scale
    target_log_mass = F.log_softmax(beta * grouped_rewards, dim=1)
    policy_log_mass = F.log_softmax(grouped_scores, dim=1)
    advantages = target_log_mass - policy_log_mass
    target_mass = target_log_mass.exp()
    policy_mass = policy_log_mass.exp()
    forward_kl = (target_mass * advantages).sum(dim=1)
    return advantages.detach().reshape_as(rewards), {
        "tmpo_target_mass": target_mass.detach().reshape_as(rewards),
        "tmpo_policy_mass": policy_mass.detach().reshape_as(rewards),
        "tmpo_forward_kl": forward_kl.detach(),
        "tmpo_advantage": advantages.detach().reshape_as(rewards),
    }


def on_policy_trajectory_matching_loss(
    current_path_log_probs: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """Apply a one-epoch Softmax-TB score-function update.

    This is the on-policy specialization of the trajectory-ratio objective:
    at collection time the importance ratio is one, so its derivative is the
    derivative of the current path log-probability.  Multi-epoch reuse requires
    explicit behavior ratios, clipping, and a separately justified discrete
    RatioNorm; this helper intentionally does not approximate those pieces.
    """

    if current_path_log_probs.ndim != 1 or advantages.shape != current_path_log_probs.shape:
        raise ValueError("current path scores and advantages must be matching vectors")
    return -(advantages.detach() * current_path_log_probs).mean()


def antithetic_completion_masks(
    eligible: torch.Tensor,
    *,
    samples: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw complementary masked-completion subsets for TraFL scoring."""
    if eligible.ndim != 2 or eligible.dtype != torch.bool:
        raise ValueError("eligible completion cells must be a boolean matrix")
    if samples <= 0 or samples % 2:
        raise ValueError("TraFL mask samples must be a positive even number")
    batch_size, sequence_length = eligible.shape
    counts = eligible.sum(dim=1)
    masks: list[torch.Tensor] = []
    for _ in range(samples // 2):
        priorities = torch.rand(
            batch_size,
            sequence_length,
            device=eligible.device,
            generator=generator,
        )
        priorities = priorities.masked_fill(~eligible, 2.0)
        order = priorities.argsort(dim=1)
        ranks = order.argsort(dim=1)
        fractions = torch.rand(
            batch_size,
            device=eligible.device,
            generator=generator,
        )
        maximum = (counts - 1).clamp_min(1)
        subset_sizes = 1 + torch.floor(fractions * maximum).to(torch.long)
        subset_sizes = torch.where(counts > 0, subset_sizes, torch.zeros_like(counts))
        first = eligible & (ranks < subset_sizes.unsqueeze(1))
        complement = eligible & ~first
        # A one-cell completion has no nonempty proper complement. Reuse its
        # single cell so both members of the antithetic pair remain defined.
        complement = torch.where(counts.eq(1).unsqueeze(1), first, complement)
        masks.extend((first, complement))
    return torch.stack(masks, dim=0)


def trajectory_flow_balance_loss(
    current_log_score: torch.Tensor,
    reference_log_score: torch.Tensor,
    rewards: torch.Tensor,
    log_normalizer: torch.Tensor,
    *,
    group_size: int,
    beta: float,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Reference-anchored TraFL residual over normalized completion scores."""
    expected = current_log_score.shape
    if any(
        value.shape != expected
        for value in (
            reference_log_score,
            rewards,
            log_normalizer,
        )
    ):
        raise ValueError("TraFL scores, rewards, and log normalizer must align")
    if current_log_score.ndim != 1:
        raise ValueError("TraFL inputs must be one-dimensional")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("TraFL beta must be finite and positive")
    centered = group_centered_rewards(rewards, group_size=group_size)
    score_delta = current_log_score - reference_log_score
    residual = score_delta - beta * centered + log_normalizer
    loss = residual.square().mean()
    return loss, {
        "trafl_residual": residual.detach(),
        "trafl_score_delta": score_delta.detach(),
        "trafl_centered_reward": centered.detach(),
        "trafl_log_z": log_normalizer.detach(),
    }


def relative_score_policy_loss(
    current_log_score: torch.Tensor,
    reference_log_score: torch.Tensor,
    advantages: torch.Tensor,
    *,
    group_size: int,
    feedback_scale: float,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """RSPO update toward a finite reward-implied relative-score target.

    The group center and feedback residual are detached exactly as in RSPO, so
    differentiation follows one current-score path with coefficient
    ``advantage - feedback_scale * centered_relative_score``.
    """
    if (
        current_log_score.ndim != 1
        or reference_log_score.shape != current_log_score.shape
        or advantages.shape != current_log_score.shape
    ):
        raise ValueError("RSPO scores and advantages must be matching vectors")
    if group_size <= 1 or current_log_score.numel() % group_size:
        raise ValueError("RSPO batch must contain complete groups of size > 1")
    if not math.isfinite(feedback_scale) or feedback_scale <= 0:
        raise ValueError("RSPO feedback scale must be finite and positive")

    relative = current_log_score - reference_log_score.detach()
    grouped = relative.reshape(-1, group_size)
    center = grouped.mean(dim=1, keepdim=True).detach()
    centered = (grouped - center).reshape_as(relative)
    feedback = advantages.detach() - feedback_scale * centered.detach()
    loss = -(feedback * centered).mean()
    return loss, {
        "rspo_relative_score": relative.detach(),
        "rspo_centered_score": centered.detach(),
        "rspo_feedback": feedback.detach(),
        "rspo_score_variance": centered.detach().square().mean(),
    }


def path_state_features(
    decode_latent: torch.Tensor,
    proposal_log_probs: torch.Tensor,
    state_tokens: torch.Tensor,
    outer_timestep: torch.Tensor,
    mask_fraction: torch.Tensor,
    *,
    mask_token_id: int,
    puzzle_prefix_length: int,
) -> torch.Tensor:
    """Build label-free critic features from one DRM policy boundary.

    The feature vector combines a detached pooled recurrent state with clocks,
    confidence, entropy, and committed-token stability. It deliberately never
    reads ARC target labels or verifier rewards.
    """
    if decode_latent.ndim != 3:
        raise ValueError("decode_latent must have shape [batch, tokens, hidden]")
    if proposal_log_probs.ndim != 3:
        raise ValueError("proposal_log_probs must have shape [batch, sequence, vocabulary]")
    if state_tokens.shape != proposal_log_probs.shape[:2]:
        raise ValueError("state_tokens must match proposal batch and sequence")
    batch_size = decode_latent.shape[0]
    if outer_timestep.shape != (batch_size,) or mask_fraction.shape != (batch_size,):
        raise ValueError("boundary clocks must have shape [batch]")
    if not 0 <= mask_token_id < proposal_log_probs.shape[-1]:
        raise ValueError("mask_token_id is outside the proposal vocabulary")
    if not 0 <= puzzle_prefix_length < decode_latent.shape[1]:
        raise ValueError("puzzle prefix leaves no recurrent grid tokens")

    grid_latent = decode_latent[:, puzzle_prefix_length:].to(torch.float32)
    pooled = grid_latent.mean(dim=1)
    latent_rms = grid_latent.square().mean(dim=(1, 2)).sqrt()
    pooled = F.layer_norm(pooled, (pooled.shape[-1],))

    finite = torch.isfinite(proposal_log_probs)
    safe_log_probs = torch.where(
        finite,
        proposal_log_probs.to(torch.float32),
        torch.zeros_like(proposal_log_probs),
    )
    probabilities = torch.where(finite, safe_log_probs.exp(), torch.zeros_like(safe_log_probs))
    confidence = probabilities.amax(dim=-1)
    entropy = -(probabilities * safe_log_probs).sum(dim=-1)
    legal_count = finite.sum(dim=-1).clamp_min(2).to(torch.float32)
    entropy = entropy / legal_count.log()

    committed = state_tokens != mask_token_id
    committed_count = committed.sum(dim=1).clamp_min(1).to(torch.float32)
    state_probability = probabilities.gather(
        -1,
        state_tokens.clamp(0, proposal_log_probs.shape[-1] - 1).unsqueeze(-1),
    ).squeeze(-1)
    stability = (state_probability * committed.to(state_probability.dtype)).sum(dim=1) / committed_count
    agreement = ((probabilities.argmax(dim=-1) == state_tokens) & committed).sum(dim=1).to(
        torch.float32
    ) / committed_count

    scalars = torch.stack(
        (
            outer_timestep.to(torch.float32),
            mask_fraction.to(torch.float32),
            confidence.mean(dim=1),
            confidence.std(dim=1, correction=0),
            entropy.mean(dim=1),
            entropy.std(dim=1, correction=0),
            stability,
            agreement,
            latent_rms,
        ),
        dim=-1,
    )
    return torch.cat((pooled, scalars), dim=-1).detach()


def path_state_feature_pool_bank(
    decode_latent: torch.Tensor,
    proposal_log_probs: torch.Tensor,
    state_tokens: torch.Tensor,
    outer_timestep: torch.Tensor,
    mask_fraction: torch.Tensor,
    *,
    mask_token_id: int,
    puzzle_prefix_length: int,
) -> dict[str, torch.Tensor]:
    """Build matched label-free latent pools for critic calibration.

    ``path_state_features`` remains the deployed mean-pool contract.  This
    diagnostic bank changes only how the recurrent grid states are pooled;
    every arm receives the identical nine scalar clocks/confidence features.
    Zero-mass weighted pools deterministically fall back to the mean pool.
    """

    mean_features = path_state_features(
        decode_latent,
        proposal_log_probs,
        state_tokens,
        outer_timestep,
        mask_fraction,
        mask_token_id=mask_token_id,
        puzzle_prefix_length=puzzle_prefix_length,
    )
    hidden_size = int(decode_latent.shape[-1])
    grid_latent = decode_latent[:, puzzle_prefix_length:].to(torch.float32)
    if grid_latent.shape[1] != state_tokens.shape[1]:
        raise ValueError("recurrent grid and proposal positions must align")

    finite = torch.isfinite(proposal_log_probs)
    safe_log_probs = torch.where(
        finite,
        proposal_log_probs.to(torch.float32),
        torch.zeros_like(proposal_log_probs),
    )
    probabilities = torch.where(finite, safe_log_probs.exp(), torch.zeros_like(safe_log_probs))
    confidence = probabilities.amax(dim=-1)
    entropy = -(probabilities * safe_log_probs).sum(dim=-1)
    legal_count = finite.sum(dim=-1).clamp_min(2).to(torch.float32)
    entropy = entropy / legal_count.log()
    committed = state_tokens != mask_token_id
    state_probability = probabilities.gather(
        -1,
        state_tokens.clamp(0, proposal_log_probs.shape[-1] - 1).unsqueeze(-1),
    ).squeeze(-1)
    instability = torch.where(
        committed,
        1.0 - state_probability,
        1.0 - confidence,
    ).clamp_min(0)

    def pool(weights: torch.Tensor) -> torch.Tensor:
        weights = weights.to(torch.float32).clamp_min(0)
        mass = weights.sum(dim=1, keepdim=True)
        normalized = weights / mass.clamp_min(torch.finfo(torch.float32).tiny)
        fallback = torch.full_like(normalized, 1.0 / normalized.shape[1])
        normalized = torch.where(mass > 0, normalized, fallback)
        pooled = (grid_latent * normalized.unsqueeze(-1)).sum(dim=1)
        return torch.nn.functional.layer_norm(pooled, (hidden_size,))

    scalars = mean_features[..., hidden_size:]
    pools = {
        "mean": mean_features[..., :hidden_size],
        "uncertainty": pool(entropy),
        "unresolved": pool((~committed).to(torch.float32)),
        "instability": pool(instability),
        "confidence": pool(confidence),
    }
    return {
        name: torch.cat((pooled, scalars), dim=-1).detach()
        for name, pooled in pools.items()
    }


def critic_gae_advantages(
    values: torch.Tensor,
    terminal_rewards: torch.Tensor,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> torch.Tensor:
    """Propagate terminal verifier reward across retained boundaries with GAE."""
    if values.ndim != 2 or terminal_rewards.shape != values.shape[1:]:
        raise ValueError("values must be [boundaries, batch] and rewards [batch]")
    if values.shape[0] == 0:
        raise ValueError("at least one critic boundary is required")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")

    next_values = torch.cat((values[1:], torch.zeros_like(values[-1:])), dim=0)
    rewards = torch.zeros_like(values)
    rewards[-1] = terminal_rewards.to(values.dtype)
    deltas = rewards + gamma * next_values - values
    advantages = torch.empty_like(deltas)
    running = torch.zeros_like(terminal_rewards, dtype=values.dtype)
    for boundary_index in range(values.shape[0] - 1, -1, -1):
        running = deltas[boundary_index] + gamma * gae_lambda * running
        advantages[boundary_index] = running
    return advantages


def monte_carlo_pass_k_advantages(
    pass_k_values: torch.Tensor,
    terminal_exact: torch.Tensor,
    *,
    terminal_correction_coef: float = 1.0,
) -> torch.Tensor:
    """Boundary credit from adjacent Pass@K values and an exact outcome.

    The final retained boundary is used as the terminal value proxy because a
    DRM action spans the interval to the next retained state.  Earlier actions
    receive the adjacent value difference; every action also receives the
    paper's terminal calibration residual.  Values and labels are expected to
    be detached by the caller before policy replay.
    """

    if pass_k_values.ndim != 2 or terminal_exact.shape != pass_k_values.shape[1:]:
        raise ValueError("Pass@K values must be [boundaries,batch] and labels [batch]")
    if pass_k_values.shape[0] == 0:
        raise ValueError("at least one Pass@K boundary is required")
    if not math.isfinite(terminal_correction_coef) or terminal_correction_coef < 0:
        raise ValueError("terminal correction coefficient must be finite and nonnegative")
    if not bool(torch.isfinite(pass_k_values).all()) or bool(((pass_k_values < 0) | (pass_k_values > 1)).any()):
        raise ValueError("Pass@K values must be finite probabilities")
    if not bool(torch.isfinite(terminal_exact).all()) or bool(((terminal_exact != 0) & (terminal_exact != 1)).any()):
        raise ValueError("terminal Pass@K labels must be finite and binary")

    next_values = torch.cat((pass_k_values[1:], pass_k_values[-1:]), dim=0)
    local_progress = next_values - pass_k_values
    terminal_residual = terminal_exact.to(pass_k_values.dtype) - pass_k_values[-1]
    return local_progress + terminal_correction_coef * terminal_residual.unsqueeze(0)


def pass_k_monte_carlo_calibration_loss(
    pass_k_logits: torch.Tensor,
    terminal_exact: torch.Tensor,
    *,
    target_k: int,
    brier_coef: float = 1.0,
    prompt_anchor_coef: float = 1.0,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Calibrate a direct Pass@K head from one binary outcome per trajectory.

    The head parameterizes ``q_k`` directly.  Following SR-PPO, it is mapped
    back to the implied single-continuation probability
    ``q_1 = 1 - (1 - q_k) ** (1 / k)`` before BCE plus Brier supervision.
    The earliest retained DRM boundary supplies the prompt-anchor analogue.
    """

    if pass_k_logits.ndim != 2 or terminal_exact.shape != pass_k_logits.shape[1:]:
        raise ValueError("Pass@K logits must be [boundaries,batch] and labels [batch]")
    if pass_k_logits.shape[0] == 0 or target_k <= 0:
        raise ValueError("Pass@K calibration requires boundaries and positive K")
    if (
        not math.isfinite(brier_coef)
        or brier_coef < 0
        or not math.isfinite(prompt_anchor_coef)
        or prompt_anchor_coef < 0
        or not math.isfinite(epsilon)
        or not 0 < epsilon < 0.5
    ):
        raise ValueError("Pass@K calibration coefficients are invalid")
    if not bool(torch.isfinite(terminal_exact).all()) or bool(((terminal_exact != 0) & (terminal_exact != 1)).any()):
        raise ValueError("terminal Pass@K labels must be finite and binary")

    q_k = pass_k_logits.to(torch.float32).sigmoid().clamp(epsilon, 1.0 - epsilon)
    q_1 = -torch.expm1(torch.log1p(-q_k) / float(target_k))
    q_1 = q_1.clamp(epsilon, 1.0 - epsilon)
    targets = terminal_exact.to(q_1.dtype).unsqueeze(0).expand_as(q_1)
    bce = F.binary_cross_entropy(q_1, targets, reduction="none")
    brier = (q_1 - targets).square()
    per_state = bce + brier_coef * brier
    loss = per_state.mean() + prompt_anchor_coef * per_state[0].mean()
    return loss, {
        "pass_k_probability": q_k.detach(),
        "induced_pass_one_probability": q_1.detach(),
        "pass_k_bce": bce.detach(),
        "pass_k_brier": brier.detach(),
    }


def normalize_terminal_gae_scale(
    advantages: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Remove terminal-only GAE decay before group/view normalization.

    With a zero critic and terminal-only rewards, boundary ``t`` receives
    ``(gamma * lambda) ** distance`` times the terminal reward. Ordinary GRPO
    standardization cancels this positive scale, but generalized-view shaping
    includes a nonlinear consistency term and therefore does not. Dividing by
    the known decay makes the neutral critic exactly reproduce the baseline
    generalized advantage while retaining learned value residuals.
    """
    if advantages.ndim != 2 or advantages.shape[0] == 0:
        raise ValueError("advantages must have shape [boundaries, batch]")
    decay = float(gamma) * float(gae_lambda)
    if advantages.shape[0] > 1 and not 0 < decay <= 1:
        raise ValueError("multi-boundary terminal GAE normalization requires gamma * lambda in (0, 1]")
    exponents = torch.arange(
        advantages.shape[0] - 1,
        -1,
        -1,
        device=advantages.device,
        dtype=advantages.dtype,
    )
    scales = torch.pow(
        advantages.new_tensor(decay if advantages.shape[0] > 1 else 1.0),
        exponents,
    )
    return advantages / scales.unsqueeze(1)


def blend_terminal_and_critic_policy_loss(
    terminal_loss: torch.Tensor,
    critic_loss: torch.Tensor,
    *,
    coefficient: float,
) -> torch.Tensor:
    """Interpolate path credit without changing total policy-loss scale."""
    if terminal_loss.shape != critic_loss.shape:
        raise ValueError("terminal and critic policy losses must match")
    if not 0 <= coefficient <= 1:
        raise ValueError("critic blend coefficient must be in [0, 1]")
    return (1.0 - coefficient) * terminal_loss + coefficient * critic_loss


def core_logits(core_outputs: tuple) -> torch.Tensor:
    """Extract logits without depending on optional core diagnostics outputs."""
    if len(core_outputs) < 2 or not isinstance(core_outputs[1], torch.Tensor):
        raise TypeError("recursive core outputs must contain logits at index 1")
    return core_outputs[1]


def gspo_clipped_surrogate(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_low: float,
    clip_high: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the asymmetric sequence-level GSPO surrogate.

    ``new_log_prob`` and ``old_log_prob`` are already length-normalized action
    log-probabilities.  This is important for DRM: token proposals and the
    Plackett--Luce position action have very different action counts, so their
    ratios must be formed and clipped separately.
    """
    if new_log_prob.shape != old_log_prob.shape or advantages.shape != new_log_prob.shape:
        raise ValueError("log probabilities and advantages must have identical shapes")
    if not 0 <= clip_low < 1 or clip_high < 0:
        raise ValueError("GSPO lower clipping width must be in [0, 1); upper must be nonnegative")

    # Clamping the log-ratio is only a numerical guard.  The much tighter
    # policy constraint is applied below in ratio space.
    ratio = torch.exp((new_log_prob - old_log_prob).clamp(min=-20.0, max=20.0))
    clipped_ratio = ratio.clamp(min=1.0 - clip_low, max=1.0 + clip_high)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    clipped = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).detach()
    return surrogate, ratio, clipped


def truncated_importance_surrogate(
    new_log_prob: torch.Tensor,
    behavior_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    *,
    maximum_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a noisy-sampler/clean-learner truncated-IS surrogate.

    Unlike PPO/GSPO, this correction has no lower trust-region clip.  It
    corrects actions sampled by a distinct behavior policy and only truncates
    the high-variance upper tail, matching the role of TIS in PSN-GRPO.  DRM
    passes its existing length-normalized token and position action scores
    separately, so this is PSN-inspired rather than a claim of exact
    language-model sequence importance sampling.
    """

    if (
        new_log_prob.shape != behavior_log_prob.shape
        or advantages.shape != new_log_prob.shape
    ):
        raise ValueError("importance scores and advantages must have identical shapes")
    if not math.isfinite(maximum_ratio) or maximum_ratio <= 1:
        raise ValueError("maximum importance ratio must be finite and exceed one")
    ratio = torch.exp(
        (new_log_prob - behavior_log_prob.detach()).clamp(min=-20.0, max=20.0)
    )
    truncated = ratio.clamp(max=maximum_ratio)
    return truncated * advantages, ratio, (ratio > maximum_ratio).detach()


def holder_clipped_surrogate(
    new_action_log_probs: torch.Tensor,
    old_action_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    p: float,
    clip_low: float,
    clip_high: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
]:
    """Aggregate per-action importance ratios with the Holder power mean.

    The result is one PPO surrogate per rollout row.  ``p=0`` is evaluated by
    its geometric-mean limit and therefore exactly recovers DRM's existing
    length-normalized GSPO token ratio.  Nonzero ``p`` is meaningful only when
    a frozen rollout is replayed after at least one optimizer update; on the
    first on-policy epoch every ratio and every exponent give uniform action
    weights.
    """

    if (
        new_action_log_probs.ndim != 2
        or old_action_log_probs.shape != new_action_log_probs.shape
    ):
        raise ValueError(
            "current and behavior action log probabilities must have matching "
            "[batch, actions] shapes"
        )
    if (
        advantages.ndim != 1
        or advantages.shape[0] != new_action_log_probs.shape[0]
    ):
        raise ValueError("advantages must match the action-log-probability batch")
    if new_action_log_probs.shape[1] == 0:
        raise ValueError("Holder aggregation requires at least one action")
    if not math.isfinite(p):
        raise ValueError("Holder exponent must be finite")
    if not 0 <= clip_low < 1 or not math.isfinite(clip_high) or clip_high < 0:
        raise ValueError(
            "Holder lower clipping width must be in [0, 1); upper must be "
            "finite and nonnegative"
        )

    # Compute in float32 even when rollout context is retained in float16.
    # This keeps negative exponents and large-but-finite replay ratios stable.
    log_ratios = new_action_log_probs.to(torch.float32) - (
        old_action_log_probs.detach().to(torch.float32)
    )
    action_count = log_ratios.shape[1]
    if abs(p) < 1e-6:
        log_ratio = log_ratios.mean(dim=1)
    else:
        log_ratio = (
            torch.logsumexp(log_ratios * p, dim=1) - math.log(action_count)
        ) / p
    ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
    clipped_ratio = ratio.clamp(min=1.0 - clip_low, max=1.0 + clip_high)
    typed_advantages = advantages.to(device=ratio.device, dtype=ratio.dtype)
    surrogate = torch.minimum(
        ratio * typed_advantages,
        clipped_ratio * typed_advantages,
    )
    clipped = (
        (ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)
    ).detach()

    with torch.no_grad():
        weights = torch.softmax(log_ratios * p, dim=1)
        weight_entropy = -(weights * weights.clamp_min(1e-30).log()).sum(dim=1)
        weight_ess_fraction = 1.0 / (
            action_count * weights.square().sum(dim=1).clamp_min(1e-30)
        )
        diagnostics = {
            "holder_p": ratio.new_tensor(float(p)),
            "holder_action_count": ratio.new_tensor(float(action_count)),
            "holder_cell_log_ratio_std": log_ratios.std(
                dim=1, correction=0
            ).mean(),
            "holder_weight_entropy": weight_entropy.mean(),
            "holder_weight_ess_fraction": weight_ess_fraction.mean(),
            "holder_weight_max": weights.amax(dim=1).mean(),
        }
    return surrogate, ratio, clipped, diagnostics


def pmpo_clip_aware_ess_surrogate(
    new_action_log_probs: torch.Tensor,
    old_action_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    log_clip: float,
    ess_clip_threshold: float = 0.1,
    p_min: float = 0.01,
    p_max: float = 0.99,
    bisection_steps: int = 10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clip-aware ESS-matched PMPO surrogate from arXiv:2601.22521.

    The power exponent is solved independently for every rollout row.  Its
    selection is detached from autograd, while the sign-corrected one-sided
    log clipping and final power mean retain the policy gradient.  This is
    distinct from APMPO, whose exponent is conditioned on batch reward.
    """

    if (
        new_action_log_probs.ndim != 2
        or old_action_log_probs.shape != new_action_log_probs.shape
    ):
        raise ValueError(
            "PMPO action log probabilities must have matching [batch, actions] shapes"
        )
    if advantages.shape != (new_action_log_probs.shape[0],):
        raise ValueError("PMPO advantages must match the rollout batch")
    if new_action_log_probs.shape[1] == 0:
        raise ValueError("PMPO requires at least one action")
    if not math.isfinite(log_clip) or log_clip <= 0:
        raise ValueError("PMPO log clip must be finite and positive")
    if not math.isfinite(ess_clip_threshold) or ess_clip_threshold < 0:
        raise ValueError("PMPO ESS clip threshold must be finite and nonnegative")
    if (
        not math.isfinite(p_min)
        or not math.isfinite(p_max)
        or not 0 < p_min < p_max <= 4
    ):
        raise ValueError("PMPO exponent bounds must satisfy 0 < min < max <= 4")
    if bisection_steps <= 0:
        raise ValueError("PMPO bisection steps must be positive")

    log_ratios = new_action_log_probs.to(torch.float32) - (
        old_action_log_probs.detach().to(torch.float32)
    )
    typed_advantages = advantages.to(device=log_ratios.device, dtype=log_ratios.dtype)
    signs = typed_advantages.sign().unsqueeze(1)
    signed_log_ratios = signs * log_ratios
    clipped_signed = signed_log_ratios.clamp(min=-log_clip, max=log_clip)
    clipped_log_ratios = signs * torch.maximum(signed_log_ratios, clipped_signed)
    active_rows = typed_advantages != 0
    action_clipped = (
        (clipped_log_ratios != log_ratios) & active_rows.unsqueeze(1)
    ).detach()

    with torch.no_grad():
        rows, action_count = log_ratios.shape
        clip_fraction = (
            log_ratios.detach().abs() > ess_clip_threshold
        ).to(torch.float32).mean(dim=1)
        inverse_count = 1.0 / action_count
        target_ess = inverse_count + clip_fraction * (1.0 - inverse_count)

        detached_clipped = clipped_log_ratios.detach()
        lower = detached_clipped.new_full((rows,), p_min)
        upper = detached_clipped.new_full((rows,), p_max)
        for _ in range(bisection_steps):
            midpoint = (lower + upper) * 0.5
            weights = torch.softmax(midpoint.unsqueeze(1) * detached_clipped, dim=1)
            ess = 1.0 / (
                action_count * weights.square().sum(dim=1).clamp_min(1e-30)
            )
            # Normalized ESS decreases monotonically as positive p rises.
            choose_higher_p = ess > target_ess
            lower = torch.where(choose_higher_p, midpoint, lower)
            upper = torch.where(choose_higher_p, upper, midpoint)
        exponents = ((lower + upper) * 0.5).detach()

    log_effective_ratio = (
        torch.logsumexp(exponents.unsqueeze(1) * clipped_log_ratios, dim=1)
        - math.log(log_ratios.shape[1])
    ) / exponents
    effective_ratio = torch.exp(log_effective_ratio.clamp(min=-20.0, max=20.0))
    surrogate = effective_ratio * typed_advantages

    with torch.no_grad():
        weights = torch.softmax(
            exponents.unsqueeze(1) * clipped_log_ratios.detach(), dim=1
        )
        achieved_ess = 1.0 / (
            log_ratios.shape[1]
            * weights.square().sum(dim=1).clamp_min(1e-30)
        )
        def active_mean(values: torch.Tensor) -> torch.Tensor:
            if bool(active_rows.any()):
                return values[active_rows].to(torch.float32).mean()
            return values.new_zeros((), dtype=torch.float32)

        row_action_clipped = action_clipped.to(torch.float32).mean(dim=1)
        tolerance = max((p_max - p_min) / (2 ** bisection_steps), 1e-6)
        at_lower_bound = exponents <= p_min + tolerance
        at_upper_bound = exponents >= p_max - tolerance
        diagnostics = {
            "pmpo_p_mean": exponents.mean(),
            "pmpo_p_min": exponents.min(),
            "pmpo_p_max": exponents.max(),
            "pmpo_clip_fraction": clip_fraction.mean(),
            "pmpo_target_ess_fraction": target_ess.mean(),
            "pmpo_achieved_ess_fraction": achieved_ess.mean(),
            "pmpo_ess_absolute_error": (achieved_ess - target_ess).abs().mean(),
            "pmpo_active_row_fraction": active_rows.to(torch.float32).mean(),
            "pmpo_active_p_mean": active_mean(exponents),
            "pmpo_active_clip_fraction": active_mean(clip_fraction),
            "pmpo_active_target_ess_fraction": active_mean(target_ess),
            "pmpo_active_achieved_ess_fraction": active_mean(achieved_ess),
            "pmpo_active_lower_bound_fraction": active_mean(at_lower_bound),
            "pmpo_active_upper_bound_fraction": active_mean(at_upper_bound),
            "pmpo_action_clipped_fraction": active_mean(row_action_clipped),
            "pmpo_weight_max": weights.amax(dim=1).mean(),
            "pmpo_ratio": effective_ratio.mean().detach(),
        }
    return surrogate, diagnostics


def apmpo_feedback_schedule(
    rewards: torch.Tensor,
    *,
    gamma: float = 0.8,
    delta: float = 1e-6,
    clip_min: float,
    clip_max: float,
) -> tuple[float, float, dict[str, torch.Tensor]]:
    """Compute APMPO's batch-feedback exponent and adaptive upper clip.

    The paper assumes rewards in ``[0, 1]``.  For DRM the intended source is
    evaluator-faithful decoded exact reward, never the wider shaped reward.
    This helper is estimator infrastructure only; ordinary HolderPO and GSPO
    paths do not call it.
    """

    if rewards.ndim != 1 or rewards.numel() == 0:
        raise ValueError("APMPO rewards must be a nonempty vector")
    if not bool(torch.isfinite(rewards).all()) or bool(
        ((rewards < 0) | (rewards > 1)).any()
    ):
        raise ValueError("APMPO rewards must be finite and in [0, 1]")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("APMPO gamma must be finite and nonnegative")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("APMPO delta must be finite and positive")
    if (
        not math.isfinite(clip_min)
        or not math.isfinite(clip_max)
        or clip_min < 0
        or clip_max < clip_min
    ):
        raise ValueError("APMPO adaptive clip bounds must be finite and ordered")

    typed = rewards.to(torch.float32)
    mean = typed.mean()
    std = typed.std(correction=0)
    feedback_stability = mean / (std + delta)
    exponent = torch.exp(-gamma * mean)
    upper_clip = clip_min + (clip_max - clip_min) * torch.tanh(
        feedback_stability
    )
    return float(exponent), float(upper_clip), {
        "apmpo_reward_mean": mean.detach(),
        "apmpo_reward_std": std.detach(),
        "apmpo_feedback_stability": feedback_stability.detach(),
        "apmpo_p": exponent.detach(),
        "apmpo_clip_high": upper_clip.detach(),
    }


def apmpo_clipped_power_surrogate(
    new_action_log_probs: torch.Tensor,
    old_action_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    p: float,
    clip_low: float,
    clip_high: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the paper-faithful per-row APMPO objective from Eq. 7--9.

    Unlike :func:`holder_clipped_surrogate`, APMPO clips every action ratio
    after multiplying by the row advantage, takes the absolute magnitude,
    aggregates those magnitudes with a power mean, and restores the advantage
    sign.  Keeping this separate prevents a reward-adaptive Holder schedule
    from being mislabeled as APMPO.
    """

    if (
        new_action_log_probs.ndim != 2
        or old_action_log_probs.shape != new_action_log_probs.shape
    ):
        raise ValueError(
            "APMPO action log probabilities must have matching [batch, actions] shapes"
        )
    if advantages.ndim != 1 or advantages.shape[0] != new_action_log_probs.shape[0]:
        raise ValueError("APMPO advantages must match the rollout batch")
    if new_action_log_probs.shape[1] == 0:
        raise ValueError("APMPO requires at least one action")
    if not math.isfinite(p) or p <= 0:
        raise ValueError("APMPO exponent must be finite and positive")
    if not 0 <= clip_low < 1 or not math.isfinite(clip_high) or clip_high < 0:
        raise ValueError("APMPO clipping widths are invalid")

    log_ratios = new_action_log_probs.to(torch.float32) - (
        old_action_log_probs.detach().to(torch.float32)
    )
    ratios = torch.exp(log_ratios.clamp(min=-20.0, max=20.0))
    clipped_ratios = ratios.clamp(min=1.0 - clip_low, max=1.0 + clip_high)
    typed_advantages = advantages.to(device=ratios.device, dtype=ratios.dtype)
    expanded_advantages = typed_advantages.unsqueeze(1)
    clipped_policy_term = torch.minimum(
        ratios * expanded_advantages,
        clipped_ratios * expanded_advantages,
    )
    magnitude = clipped_policy_term.abs()
    objective = magnitude.pow(p).mean(dim=1).pow(1.0 / p) * typed_advantages.sign()
    clipped = (ratios != clipped_ratios).detach()
    return objective, {
        "apmpo_p": ratios.new_tensor(float(p)),
        "apmpo_ratio": ratios.mean().detach(),
        "apmpo_ratio_std": ratios.std(correction=0).detach(),
        "apmpo_action_clipped_fraction": clipped.to(torch.float32).mean(),
        "apmpo_objective_abs": objective.abs().mean().detach(),
    }


def group_pairwise_dpo_loss(
    current_log_scores: torch.Tensor,
    reference_log_scores: torch.Tensor,
    rewards: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    minimum_reward_gap: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Preference loss over every strictly ordered pair in each rollout group.

    The reference score is the exact behavior-policy likelihood retained when
    the on-policy trajectories were sampled.  This makes the first update a
    moving-reference DPO step without a second frozen DRM in memory.  Scores
    may combine normalized token and remasking-position log probabilities.
    """
    if (
        current_log_scores.ndim != 1
        or reference_log_scores.shape != current_log_scores.shape
        or rewards.shape != current_log_scores.shape
    ):
        raise ValueError("DPO scores and rewards must be matching vectors")
    if group_size <= 1 or current_log_scores.numel() % group_size:
        raise ValueError("DPO batch must contain complete groups of size > 1")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("DPO beta must be finite and positive")
    if not math.isfinite(minimum_reward_gap) or minimum_reward_gap < 0:
        raise ValueError("minimum DPO reward gap must be finite and nonnegative")

    current = current_log_scores.reshape(-1, group_size)
    reference = reference_log_scores.reshape(-1, group_size).detach()
    grouped_rewards = rewards.reshape(-1, group_size).detach()
    log_ratio = current - reference

    reward_gap = grouped_rewards.unsqueeze(2) - grouped_rewards.unsqueeze(1)
    preferred = reward_gap > minimum_reward_gap
    pair_margin = log_ratio.unsqueeze(2) - log_ratio.unsqueeze(1)
    scaled_margin = beta * pair_margin

    if preferred.any():
        loss = F.softplus(-scaled_margin[preferred]).mean()
        selected_margin = pair_margin[preferred]
        selected_reward_gap = reward_gap[preferred]
    else:
        loss = current_log_scores.sum() * 0
        selected_margin = current_log_scores.new_zeros((0,))
        selected_reward_gap = rewards.new_zeros((0,))

    active_groups = preferred.any(dim=(1, 2))
    return loss, {
        "dpo_pair_margin": selected_margin.detach(),
        "dpo_reward_gap": selected_reward_gap.detach(),
        "dpo_pair_count": preferred.sum().detach(),
        "dpo_active_groups": active_groups.detach(),
    }


def sample_dtrpo_pair_transition(
    eligible_masks: torch.Tensor,
    *,
    diffusion_steps: int,
    generator: torch.Generator,
) -> DTRPOPairTransition:
    """Sample a shared-time random-k transition for each preference pair.

    ``eligible_masks`` is ``[pairs, 2, cells]`` with preferred responses in
    slot zero and rejected responses in slot one.  Both responses receive the
    same uniformly sampled reverse-step index, as required by dTRPO's paired
    estimator, but draw independent random position orders.  This implements
    the paper's random-k scheduler control without consulting model confidence
    or target correctness.

    Each response must have at least ``diffusion_steps`` eligible positions so
    every possible sampled transition contains an action.  This fail-closed
    contract avoids silently conditioning away zero-action steps and thereby
    changing the state-reduction estimator.
    """
    if eligible_masks.ndim != 3 or eligible_masks.shape[1] != 2:
        raise ValueError("dTRPO eligible masks must be [pairs,2,cells]")
    if eligible_masks.dtype != torch.bool:
        raise ValueError("dTRPO eligible masks must be boolean")
    if (
        not isinstance(diffusion_steps, int)
        or isinstance(diffusion_steps, bool)
        or diffusion_steps <= 0
    ):
        raise ValueError("dTRPO diffusion steps must be a positive integer")
    counts = eligible_masks.sum(dim=2)
    if bool((counts < diffusion_steps).any()):
        raise ValueError(
            "dTRPO random-k transitions require at least one action per step"
        )

    pair_count, _, cell_count = eligible_masks.shape
    step_index = torch.randint(
        diffusion_steps,
        (pair_count,),
        generator=generator,
        device=eligible_masks.device,
    )
    random_keys = torch.rand(
        eligible_masks.shape,
        generator=generator,
        device=eligible_masks.device,
    ).masked_fill(~eligible_masks, 2.0)
    order = random_keys.argsort(dim=2)
    ranks = torch.empty_like(order)
    rank_values = torch.arange(cell_count, device=eligible_masks.device).view(
        1, 1, cell_count
    )
    ranks.scatter_(2, order, rank_values.expand_as(order))

    shared_step = step_index[:, None]
    before_count = torch.div(
        counts * shared_step,
        diffusion_steps,
        rounding_mode="floor",
    )
    after_count = torch.div(
        counts * (shared_step + 1),
        diffusion_steps,
        rounding_mode="floor",
    )
    visible_before = eligible_masks & (ranks < before_count.unsqueeze(2))
    newly_unmasked = (
        eligible_masks
        & (ranks >= before_count.unsqueeze(2))
        & (ranks < after_count.unsqueeze(2))
    )
    if not bool(newly_unmasked.any(dim=2).all()):
        raise RuntimeError("dTRPO random-k construction produced an empty action")
    return DTRPOPairTransition(
        visible_before=visible_before,
        newly_unmasked=newly_unmasked,
        step_index=step_index,
        state_reduction_scale=diffusion_steps,
    )


def trajectory_reduced_dpo_loss(
    chosen_current_log_probs: torch.Tensor,
    chosen_reference_log_probs: torch.Tensor,
    rejected_current_log_probs: torch.Tensor,
    rejected_reference_log_probs: torch.Tensor,
    chosen_newly_unmasked: torch.Tensor,
    rejected_newly_unmasked: torch.Tensor,
    *,
    beta: float,
    diffusion_steps: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One-transition dTRPO preference loss for a single diffusion block.

    The same uniformly sampled reverse step must be used for both members of
    each preference pair before calling this function.  Only coordinates
    newly unmasked by that transition enter the current/reference ratio.  The
    sampled transition score is multiplied by ``diffusion_steps``, producing
    the unbiased state-reduction estimator of the complete blockwise sum.

    This primitive deliberately does not sample boundaries or construct
    preference pairs.  Keeping those responsibilities outside the loss makes
    it possible to audit that support-only preferred/rejected grids share the
    exact step and that held-out query labels never enter training.
    """
    tensors = (
        chosen_current_log_probs,
        chosen_reference_log_probs,
        rejected_current_log_probs,
        rejected_reference_log_probs,
        chosen_newly_unmasked,
        rejected_newly_unmasked,
    )
    if chosen_current_log_probs.ndim != 2 or any(
        tensor.shape != chosen_current_log_probs.shape for tensor in tensors[1:]
    ):
        raise ValueError("dTRPO scores and action masks must be matching matrices")
    if any(not torch.is_floating_point(tensor) for tensor in tensors[:4]):
        raise ValueError("dTRPO log probabilities must be floating point")
    if (
        chosen_newly_unmasked.dtype != torch.bool
        or rejected_newly_unmasked.dtype != torch.bool
    ):
        raise ValueError("dTRPO newly-unmasked action masks must be boolean")
    if any(
        tensor.device != chosen_current_log_probs.device for tensor in tensors[1:]
    ):
        raise ValueError("dTRPO scores and action masks must share a device")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("dTRPO beta must be finite and positive")
    if (
        not isinstance(diffusion_steps, int)
        or isinstance(diffusion_steps, bool)
        or diffusion_steps <= 0
    ):
        raise ValueError("dTRPO diffusion steps must be a positive integer")
    if not bool(chosen_newly_unmasked.any(dim=1).all()) or not bool(
        rejected_newly_unmasked.any(dim=1).all()
    ):
        raise ValueError("dTRPO sampled transitions must unmask at least one cell")
    for name, values, mask in (
        ("chosen current", chosen_current_log_probs, chosen_newly_unmasked),
        ("chosen reference", chosen_reference_log_probs, chosen_newly_unmasked),
        ("rejected current", rejected_current_log_probs, rejected_newly_unmasked),
        ("rejected reference", rejected_reference_log_probs, rejected_newly_unmasked),
    ):
        if not torch.isfinite(values[mask]).all():
            raise ValueError(f"dTRPO {name} log probabilities must be finite on actions")

    scale = float(diffusion_steps)
    chosen_log_ratio = (
        chosen_current_log_probs - chosen_reference_log_probs.detach()
    )
    rejected_log_ratio = (
        rejected_current_log_probs - rejected_reference_log_probs.detach()
    )
    chosen_score = scale * torch.where(
        chosen_newly_unmasked,
        chosen_log_ratio,
        torch.zeros_like(chosen_log_ratio),
    ).sum(dim=1)
    rejected_score = scale * torch.where(
        rejected_newly_unmasked,
        rejected_log_ratio,
        torch.zeros_like(rejected_log_ratio),
    ).sum(dim=1)
    margin = beta * (chosen_score - rejected_score)
    loss = F.softplus(-margin).mean()
    return loss, {
        "dtrpo_margin": margin.detach(),
        "dtrpo_chosen_score": chosen_score.detach(),
        "dtrpo_rejected_score": rejected_score.detach(),
        "dtrpo_chosen_action_count": chosen_newly_unmasked.sum(dim=1).detach(),
        "dtrpo_rejected_action_count": rejected_newly_unmasked.sum(dim=1).detach(),
        "dtrpo_state_reduction_scale": margin.new_full(
            (margin.shape[0],), scale
        ).detach(),
    }


def discrete_diffusion_dpo_loss(
    chosen_current_log_probs: torch.Tensor,
    chosen_reference_log_probs: torch.Tensor,
    rejected_current_log_probs: torch.Tensor,
    rejected_reference_log_probs: torch.Tensor,
    chosen_masked_positions: torch.Tensor,
    rejected_masked_positions: torch.Tensor,
    clean_fraction: torch.Tensor,
    *,
    beta: float,
    remasking_rate: float = 0.0,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """D2-DPO loss for forward-masked preferred/rejected clean grids.

    This implements equations 25--26 of *Preference-Based Alignment of
    Discrete Diffusion Models* (arXiv:2503.08295).  Inputs are log
    probabilities of the corresponding clean token under the current and
    frozen reference denoisers.  ``clean_fraction`` is the paper's ``t``:
    zero is the all-MASK endpoint and one is the clean endpoint.  With a
    common fixed remasking rate ``eta``, reverse remasking terms cancel from
    the policy/reference ratio and only multiply the reconstruction score by
    ``1 + eta * t``.

    Inputs may be ``[batch, cells]`` for one forward-corruption sample or
    ``[samples, batch, cells]`` for the multi-time estimator in VRPO
    (arXiv:2505.19223).  In the latter case, scores are averaged across
    samples *before* applying the nonlinear DPO loss.  A fixed Monte Carlo
    budget should use one corruption draw at each of several independently
    sampled timesteps, and the same draw is structurally shared by the
    current and reference scores because each response has only one mask
    argument here.  This is VRPO's optimal-allocation and common-randomness
    coupling, without changing the underlying D2-DPO score.

    This is intentionally separate from :func:`group_pairwise_dpo_loss`.
    That objective compares executed token-plus-position trajectories with
    their behavior policy; this objective independently forward-masks final
    grids and uses a frozen denoiser reference.  Callers must choose valid-cell
    masks without consulting held-out query targets.
    """
    tensors = (
        chosen_current_log_probs,
        chosen_reference_log_probs,
        rejected_current_log_probs,
        rejected_reference_log_probs,
        chosen_masked_positions,
        rejected_masked_positions,
    )
    if chosen_current_log_probs.ndim not in {2, 3} or any(
        tensor.shape != chosen_current_log_probs.shape for tensor in tensors[1:]
    ):
        raise ValueError(
            "D2-DPO log probabilities and masks must be matching matrices "
            "or sample batches"
        )
    if (
        chosen_masked_positions.dtype != torch.bool
        or rejected_masked_positions.dtype != torch.bool
    ):
        raise ValueError("D2-DPO masked-position tensors must be boolean")
    if any(not torch.is_floating_point(tensor) for tensor in tensors[:4]):
        raise ValueError("D2-DPO log probabilities must be floating point")
    if any(tensor.device != chosen_current_log_probs.device for tensor in tensors[1:]):
        raise ValueError("D2-DPO log probabilities and masks must share a device")
    has_samples = chosen_current_log_probs.ndim == 3
    batch_size = chosen_current_log_probs.shape[-2]
    sample_count = chosen_current_log_probs.shape[0] if has_samples else 1
    expected_clean_shape = (
        (sample_count, batch_size) if has_samples else (batch_size,)
    )
    if clean_fraction.shape != expected_clean_shape:
        raise ValueError(
            "D2-DPO clean fractions must contain one value per pair and sample"
        )
    if not torch.is_floating_point(clean_fraction):
        raise ValueError("D2-DPO clean fractions must be floating point")
    if clean_fraction.device != chosen_current_log_probs.device:
        raise ValueError("D2-DPO clean fractions must share the log-probability device")
    if not torch.isfinite(clean_fraction).all() or not (
        (clean_fraction >= 0).all() and (clean_fraction < 1).all()
    ):
        raise ValueError("D2-DPO clean fractions must be finite and lie in [0, 1)")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("D2-DPO beta must be finite and positive")
    if not math.isfinite(remasking_rate) or remasking_rate < 0:
        raise ValueError("D2-DPO remasking rate must be finite and nonnegative")
    if sample_weights is None:
        weights = torch.full(
            (sample_count,),
            1.0 / float(sample_count),
            device=chosen_current_log_probs.device,
            dtype=torch.float32,
        )
    else:
        if not has_samples:
            raise ValueError("D2-DPO sample weights require sampled score batches")
        if sample_weights.shape != (sample_count,):
            raise ValueError("D2-DPO sample weights must contain one value per sample")
        if sample_weights.device != chosen_current_log_probs.device:
            raise ValueError("D2-DPO sample weights must share the score device")
        if not torch.is_floating_point(sample_weights):
            raise ValueError("D2-DPO sample weights must be floating point")
        if not torch.isfinite(sample_weights).all() or bool(
            (sample_weights < 0).any()
        ):
            raise ValueError("D2-DPO sample weights must be finite and nonnegative")
        if not torch.isclose(
            sample_weights.sum(),
            sample_weights.new_tensor(1.0),
            atol=1e-6,
            rtol=1e-6,
        ):
            raise ValueError("D2-DPO sample weights must sum to one")
        weights = sample_weights.to(torch.float32)

    for name, values, mask in (
        ("chosen current", chosen_current_log_probs, chosen_masked_positions),
        ("chosen reference", chosen_reference_log_probs, chosen_masked_positions),
        ("rejected current", rejected_current_log_probs, rejected_masked_positions),
        ("rejected reference", rejected_reference_log_probs, rejected_masked_positions),
    ):
        if not torch.isfinite(values[mask]).all():
            raise ValueError(f"D2-DPO {name} log probabilities must be finite on masked positions")

    chosen_log_ratio = chosen_current_log_probs - chosen_reference_log_probs.detach()
    rejected_log_ratio = rejected_current_log_probs - rejected_reference_log_probs.detach()
    if not has_samples:
        chosen_log_ratio = chosen_log_ratio.unsqueeze(0)
        rejected_log_ratio = rejected_log_ratio.unsqueeze(0)
        chosen_masked_positions = chosen_masked_positions.unsqueeze(0)
        rejected_masked_positions = rejected_masked_positions.unsqueeze(0)
        clean_fraction = clean_fraction.unsqueeze(0)
    time_weight = (1.0 + remasking_rate * clean_fraction) / (1.0 - clean_fraction)
    chosen_score_samples = time_weight * (
        torch.where(
            chosen_masked_positions,
            chosen_log_ratio,
            torch.zeros_like(chosen_log_ratio),
        )
    ).sum(dim=2)
    rejected_score_samples = time_weight * (
        torch.where(
            rejected_masked_positions,
            rejected_log_ratio,
            torch.zeros_like(rejected_log_ratio),
        )
    ).sum(dim=2)
    chosen_score = (weights[:, None] * chosen_score_samples).sum(dim=0)
    rejected_score = (weights[:, None] * rejected_score_samples).sum(dim=0)
    margin = beta * (chosen_score - rejected_score)
    loss = F.softplus(-margin).mean()
    active_pairs = chosen_masked_positions.any(dim=(0, 2)) | rejected_masked_positions.any(
        dim=(0, 2)
    )
    chosen_masked_count_samples = chosen_masked_positions.sum(dim=2)
    rejected_masked_count_samples = rejected_masked_positions.sum(dim=2)
    return loss, {
        "d2_dpo_margin": margin.detach(),
        "d2_dpo_chosen_score": chosen_score.detach(),
        "d2_dpo_rejected_score": rejected_score.detach(),
        "d2_dpo_time_weight": (
            time_weight if has_samples else time_weight.squeeze(0)
        ).detach(),
        "d2_dpo_chosen_masked_count": (
            weights[:, None] * chosen_masked_count_samples
        ).sum(dim=0).detach(),
        "d2_dpo_rejected_masked_count": (
            weights[:, None] * rejected_masked_count_samples
        ).sum(dim=0).detach(),
        "d2_dpo_score_sample_variance": (
            chosen_score_samples - rejected_score_samples
        ).var(dim=0, correction=0).detach(),
        "d2_dpo_sample_count": margin.new_full(
            (batch_size,), float(sample_count)
        ).detach(),
        "d2_dpo_active_pairs": active_pairs.detach(),
    }


def centralized_sequence_score_from_log_probs(
    log_probs: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    detach_center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a length-normalized token-logit-centralized clean-grid score.

    ``log_probs`` may contain ``-inf`` for illegal actions such as the mask
    token. Only finite vocabulary entries define the per-position center. The
    score is averaged over active output positions so its scale is independent
    of ARC grid area. Detaching the center follows the released GDSD-TLC code
    and prevents the unobserved logit tail from dominating the regression.
    """
    if log_probs.ndim != 3:
        raise ValueError("log_probs must have shape [batch, positions, vocabulary]")
    if target_tokens.shape != log_probs.shape[:-1]:
        raise ValueError("target tokens must match log-probability positions")
    if active_mask.shape != target_tokens.shape or active_mask.dtype != torch.bool:
        raise ValueError("active mask must be boolean and match target tokens")

    finite = torch.isfinite(log_probs)
    legal_count = finite.sum(dim=-1)
    if (legal_count == 0).any():
        raise ValueError("every position must have at least one legal token")
    finite_values = torch.where(finite, log_probs, torch.zeros_like(log_probs))
    center = finite_values.sum(dim=-1) / legal_count.to(log_probs.dtype)
    if detach_center:
        center = center.detach()
    selected = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(selected[active_mask]).all():
        raise ValueError("an active target token is illegal under the policy")
    centered = selected - center
    active_count = active_mask.sum(dim=-1)
    score = torch.where(active_mask, centered, torch.zeros_like(centered)).sum(dim=-1) / active_count.clamp_min(1).to(
        centered.dtype
    )
    active_rows = active_count > 0
    return torch.where(active_rows, score, torch.zeros_like(score)), active_rows


def completion_action_log_prob_from_log_probs(
    log_probs: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Length-normalized log probability of a clean completion action.

    Unlike the centralized GDSD score, this is the ordinary categorical log
    probability used by final-clean-sample GRPO. Only cells corrupted by the
    sampled forward process are part of the action score.
    """

    if log_probs.ndim != 3:
        raise ValueError("log_probs must have shape [batch, positions, vocabulary]")
    if target_tokens.shape != log_probs.shape[:-1]:
        raise ValueError("target tokens must match log-probability positions")
    if active_mask.shape != target_tokens.shape or active_mask.dtype != torch.bool:
        raise ValueError("active mask must be boolean and match target tokens")
    selected = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(selected[active_mask]).all():
        raise ValueError("an active target token is illegal under the policy")
    active_count = active_mask.sum(dim=-1)
    score = torch.where(active_mask, selected, torch.zeros_like(selected)).sum(dim=-1) / active_count.clamp_min(1).to(
        selected.dtype
    )
    active_rows = active_count > 0
    return torch.where(active_rows, score, torch.zeros_like(score)), active_rows


def rldf_clipped_completion_log_prob_from_log_probs(
    log_probs: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    current_action_mask: torch.Tensor,
    *,
    probability_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Score a final clean completion with RLDF token filtering.

    RLDF replays the sampled clean state from an intermediate denoising state
    and removes target tokens that the behavior/current policy assigns very
    low probability. The released implementation always retains positions
    decoded at the sampled timestep as a fallback, even when they fall below
    the threshold. ``current_action_mask`` provides that set for DRM.

    Both masks must already exclude padding and invalid ARC cells. Returned
    scores are length-normalized independently per rollout row.
    """

    if log_probs.ndim != 3:
        raise ValueError("log_probs must have shape [batch, positions, vocabulary]")
    if target_tokens.shape != log_probs.shape[:-1]:
        raise ValueError("target tokens must match log-probability positions")
    for name, mask in (
        ("active", active_mask),
        ("current action", current_action_mask),
    ):
        if mask.shape != target_tokens.shape or mask.dtype != torch.bool:
            raise ValueError(f"{name} mask must be boolean and match target tokens")
    if not math.isfinite(probability_threshold) or not 0 < probability_threshold < 1:
        raise ValueError("RLDF probability threshold must lie strictly between zero and one")
    if bool((current_action_mask & ~active_mask).any()):
        raise ValueError("RLDF current actions must be a subset of the active clean action")

    selected = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(selected[active_mask]).all():
        raise ValueError("an active target token is illegal under the policy")
    retained_by_probability = active_mask & (
        selected.detach() >= math.log(probability_threshold)
    )
    effective_mask = retained_by_probability | current_action_mask
    active_count = active_mask.sum(dim=-1)
    needs_emergency_fallback = (effective_mask.sum(dim=-1) == 0) & (
        active_count > 0
    )
    if bool(needs_emergency_fallback.any()):
        best_active = selected.detach().masked_fill(~active_mask, float("-inf")).argmax(
            dim=-1
        )
        fallback_rows = torch.nonzero(
            needs_emergency_fallback, as_tuple=False
        ).flatten()
        effective_mask[fallback_rows, best_active[fallback_rows]] = True
    effective_count = effective_mask.sum(dim=-1)
    active_rows = effective_count > 0
    score = torch.where(
        effective_mask,
        selected,
        torch.zeros_like(selected),
    ).sum(dim=-1) / effective_count.clamp_min(1).to(selected.dtype)
    active_denominator = active_count.clamp_min(1).to(torch.float32)
    return (
        torch.where(active_rows, score, torch.zeros_like(score)),
        active_rows,
        {
            "rldf_active_token_fraction": (
                effective_count.to(torch.float32) / active_denominator
            ),
            "rldf_probability_retained_fraction": (
                retained_by_probability.sum(dim=-1).to(torch.float32)
                / active_denominator
            ),
            "rldf_current_action_fallback_fraction": (
                (current_action_mask & ~retained_by_probability)
                .sum(dim=-1)
                .to(torch.float32)
                / active_denominator
            ),
            "rldf_emergency_fallback_fraction": (
                needs_emergency_fallback.to(torch.float32)
            ),
        },
    )


def sandwiched_policy_gradient_loss(
    selected_log_probs: torch.Tensor,
    corruption_masks: torch.Tensor,
    eligible_mask: torch.Tensor,
    advantages: torch.Tensor,
    mask_probabilities: torch.Tensor,
    time_weights: torch.Tensor,
    *,
    eubo_beta: float,
    mixture_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """SPG lower/upper-bound objective for categorical masked diffusion.

    Positive advantages use the ordinary Monte Carlo diffusion ELBO score.
    Negative advantages use the SPG evidence upper bound (EUBO), mixed with
    the ELBO for stability. ``mask_probabilities`` supplies the exact forward
    Bernoulli corruption probability for each sampled time and rollout row;
    this replaces the empirical mask fraction used by the released language
    implementation and is available directly from DRM's masking scheduler.

    Args:
        selected_log_probs: Target-token log probabilities with shape
            ``[mask samples, batch, cells]``.
        corruption_masks: Boolean masks with the same leading shape.
        eligible_mask: Boolean non-padding completion support ``[batch, cells]``.
        advantages: Detached group-relative advantages ``[batch]``.
        mask_probabilities: Forward corruption probabilities
            ``[mask samples, batch]``.
        time_weights: Normalized discrete schedule increments approximating
            ``q'(t)`` with shape ``[mask samples, batch]``.
    """

    if selected_log_probs.ndim != 3:
        raise ValueError("SPG selected log probabilities must be [samples, batch, cells]")
    if corruption_masks.shape != selected_log_probs.shape:
        raise ValueError("SPG corruption masks must match selected log probabilities")
    if corruption_masks.dtype != torch.bool:
        raise ValueError("SPG corruption masks must be boolean")
    if eligible_mask.shape != selected_log_probs.shape[1:]:
        raise ValueError("SPG eligible mask must be [batch, cells]")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("SPG eligible mask must be boolean")
    if advantages.shape != selected_log_probs.shape[1:2]:
        raise ValueError("SPG advantages must be a batch vector")
    if mask_probabilities.shape != selected_log_probs.shape[:2]:
        raise ValueError("SPG mask probabilities must be [samples, batch]")
    if time_weights.shape != selected_log_probs.shape[:2]:
        raise ValueError("SPG time weights must be [samples, batch]")
    if not math.isfinite(eubo_beta) or eubo_beta <= 0:
        raise ValueError("SPG EUBO beta must be finite and positive")
    if not math.isfinite(mixture_weight) or not 0 <= mixture_weight <= 1:
        raise ValueError("SPG mixture weight must be finite and in [0, 1]")
    if not bool(torch.isfinite(mask_probabilities).all()):
        raise ValueError("SPG mask probabilities must be finite")
    if bool(((mask_probabilities < 0) | (mask_probabilities > 1)).any()):
        raise ValueError("SPG mask probabilities must be in [0, 1]")
    if not bool(torch.isfinite(time_weights).all()) or bool((time_weights < 0).any()):
        raise ValueError("SPG time weights must be finite and nonnegative")

    active_masks = corruption_masks & eligible_mask.unsqueeze(0)
    if not bool(torch.isfinite(selected_log_probs[active_masks]).all()):
        raise ValueError("SPG active target-token log probabilities must be finite")

    # ELBO: mean target log probability over corrupted cells, then over the
    # sampled forward times that contain at least one active cell.
    sample_counts = active_masks.sum(dim=2)
    active_samples = sample_counts > 0
    sample_scores = torch.where(active_masks, selected_log_probs, torch.zeros_like(selected_log_probs)).sum(
        dim=2
    ) / sample_counts.clamp_min(1).to(selected_log_probs.dtype)
    active_time_weights = time_weights * active_samples.to(time_weights.dtype)
    elbo_scores = (sample_scores * active_time_weights).sum(dim=0) / active_time_weights.sum(dim=0).clamp_min(
        torch.finfo(selected_log_probs.dtype).tiny
    )

    # EUBO: tokenwise log of the Monte Carlo mean of p(x_i | z_t)^beta.
    # I(mask_i)/q_t is the exact Bernoulli-mask importance correction. A zero
    # probability time contributes nothing because it cannot mask a token.
    safe_probability = mask_probabilities.clamp_min(torch.finfo(selected_log_probs.dtype).tiny)
    log_terms = (
        eubo_beta * selected_log_probs
        - safe_probability.log().unsqueeze(2)
        + time_weights.clamp_min(torch.finfo(selected_log_probs.dtype).tiny).log().unsqueeze(2)
    )
    log_terms = torch.where(
        active_masks,
        log_terms,
        torch.full_like(log_terms, -torch.inf),
    )
    token_covered = active_masks.any(dim=0) & eligible_mask
    token_log_moment = torch.logsumexp(log_terms, dim=0) - math.log(selected_log_probs.shape[0])
    token_eubo = token_log_moment / eubo_beta
    eubo_scores = torch.where(token_covered, token_eubo, torch.zeros_like(token_eubo)).sum(dim=1) / token_covered.sum(
        dim=1
    ).clamp_min(1).to(selected_log_probs.dtype)
    negative_scores = mixture_weight * eubo_scores + (1.0 - mixture_weight) * elbo_scores
    selected_scores = torch.where(advantages > 0, elbo_scores, negative_scores)
    active_rows = (active_time_weights.sum(dim=0) > 0) & token_covered.any(dim=1)
    if active_rows.any():
        loss = -(advantages.detach()[active_rows] * selected_scores[active_rows]).mean()
    else:
        loss = selected_log_probs.sum() * 0
    return loss, {
        "spg_elbo_score": elbo_scores.detach(),
        "spg_eubo_score": eubo_scores.detach(),
        "spg_negative_score": negative_scores.detach(),
        "spg_selected_score": selected_scores.detach(),
        "spg_active_rows": active_rows.detach(),
        "spg_token_coverage": (
            token_covered.sum(dim=1).to(torch.float32) / eligible_mask.sum(dim=1).clamp_min(1).to(torch.float32)
        ).detach(),
    }


def gdsd_tlc_regression_loss(
    current_scores: torch.Tensor,
    old_scores: torch.Tensor,
    advantages: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    psi: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reward-guided TLC denoiser regression on normalized sequence scores."""
    if (
        current_scores.shape != old_scores.shape
        or advantages.shape != current_scores.shape
        or active_rows.shape != current_scores.shape
    ):
        raise ValueError("GDSD scores, advantages, and activity must match")
    if active_rows.dtype != torch.bool:
        raise ValueError("GDSD active rows must be boolean")
    if not math.isfinite(psi) or psi <= 0:
        raise ValueError("GDSD psi must be finite and positive")
    delta = current_scores - old_scores.detach()
    target = psi * advantages.detach()
    residual = delta - target
    if active_rows.any():
        loss = residual[active_rows].square().mean()
    else:
        loss = current_scores.sum() * 0
    return loss, {
        "gdsd_score_delta": delta.detach(),
        "gdsd_target": target.detach(),
        "gdsd_residual": residual.detach(),
        "gdsd_active": active_rows.detach(),
    }


def greedy_boundary_completion(
    proposal_log_probs: torch.Tensor,
    state_tokens: torch.Tensor,
    *,
    mask_token_id: int,
) -> torch.Tensor:
    """Greedily fill only the cells masked in a retained denoising state."""
    if proposal_log_probs.ndim != 3:
        raise ValueError("proposal log probabilities must be [batch, positions, vocabulary]")
    if state_tokens.shape != proposal_log_probs.shape[:-1]:
        raise ValueError("state tokens must match proposal positions")
    if not 0 <= mask_token_id < proposal_log_probs.shape[-1]:
        raise ValueError("mask token is outside the proposal vocabulary")
    greedy = proposal_log_probs.argmax(dim=-1)
    return torch.where(state_tokens == mask_token_id, greedy, state_tokens)


def sampled_boundary_completion(
    sampled_tokens: torch.Tensor,
    state_tokens: torch.Tensor,
    *,
    mask_token_id: int,
) -> torch.Tensor:
    """Fill a retained state with its authentic sampled one-step proposal.

    Committed cells belong to the historical state and must not be overwritten
    by the proposal.  Masked cells receive the token sampled by the behavior
    policy before the rollout's remasking operation.
    """
    if sampled_tokens.shape != state_tokens.shape:
        raise ValueError("sampled tokens must match retained state tokens")
    if sampled_tokens.ndim != 2:
        raise ValueError("sampled and retained state tokens must be [batch, positions]")
    return torch.where(
        state_tokens == mask_token_id,
        sampled_tokens,
        state_tokens,
    )


def sample_fixed_state_branch_completions(
    proposal_log_probs: torch.Tensor,
    state_tokens: torch.Tensor,
    *,
    mask_token_id: int,
    branches: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample DiSPO-style one-step completions from a fixed masked state.

    Already committed values are part of the state and are copied unchanged.
    Only positions that still contain ``mask_token_id`` are sampled from the
    cached behavior-policy distribution. Returned completions have shape
    ``[batch, branches, sequence]`` and the action mask has shape
    ``[batch, sequence]``.
    """

    if proposal_log_probs.ndim != 3:
        raise ValueError("proposal log probabilities must be [batch, positions, vocabulary]")
    if state_tokens.shape != proposal_log_probs.shape[:-1]:
        raise ValueError("state tokens must match proposal positions")
    if not 0 <= mask_token_id < proposal_log_probs.shape[-1]:
        raise ValueError("mask token is outside the proposal vocabulary")
    if branches <= 1:
        raise ValueError("fixed-state branching requires at least two branches")

    action_mask = state_tokens == mask_token_id
    probabilities = proposal_log_probs.to(torch.float32).exp()
    masked_probabilities = probabilities[action_mask]
    if masked_probabilities.numel() and (
        not torch.isfinite(masked_probabilities).all() or (masked_probabilities.sum(dim=-1) <= 0).any()
    ):
        raise ValueError("masked positions must have finite positive token mass")

    completions = state_tokens.unsqueeze(1).expand(-1, branches, -1).clone()
    if action_mask.any():
        sampled = torch.multinomial(
            masked_probabilities,
            num_samples=branches,
            replacement=True,
            generator=generator,
        ).transpose(0, 1)
        for branch_index in range(branches):
            completions[:, branch_index][action_mask] = sampled[branch_index]
    return completions, action_mask


def fixed_state_branch_advantages(
    rewards: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Center rewards independently within every fixed-state branch group."""

    if rewards.ndim != 2 or rewards.shape[1] <= 1:
        raise ValueError("fixed-state rewards must be [states, branches > 1]")
    rewards = rewards.to(torch.float32)
    advantages = rewards - rewards.mean(dim=1, keepdim=True)
    active = rewards.amax(dim=1) != rewards.amin(dim=1)
    return advantages, active


def fixed_state_action_log_probs_from_log_probs(
    proposal_log_probs: torch.Tensor,
    branch_completions: torch.Tensor,
    state_tokens: torch.Tensor,
    *,
    mask_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score only newly filled values for DiSPO-style fixed-state actions."""

    if proposal_log_probs.ndim != 3:
        raise ValueError("proposal log probabilities must be [batch, positions, vocabulary]")
    if state_tokens.shape != proposal_log_probs.shape[:-1]:
        raise ValueError("state tokens must match proposal positions")
    if (
        branch_completions.ndim != 3
        or branch_completions.shape[0] != state_tokens.shape[0]
        or branch_completions.shape[2] != state_tokens.shape[1]
        or branch_completions.shape[1] <= 1
    ):
        raise ValueError("branch completions must be [batch, branches > 1, positions]")
    if not 0 <= mask_token_id < proposal_log_probs.shape[-1]:
        raise ValueError("mask token is outside the proposal vocabulary")
    action_mask = state_tokens == mask_token_id
    if not torch.equal(
        branch_completions.masked_select(~action_mask.unsqueeze(1)),
        state_tokens.unsqueeze(1).expand_as(branch_completions).masked_select(~action_mask.unsqueeze(1)),
    ):
        raise ValueError("fixed-state actions may not change committed tokens")

    expanded = proposal_log_probs.unsqueeze(1).expand(-1, branch_completions.shape[1], -1, -1)
    sampled = expanded.gather(-1, branch_completions.unsqueeze(-1)).squeeze(-1)
    scores = (sampled * action_mask.unsqueeze(1).to(sampled.dtype)).sum(dim=-1)
    return scores, action_mask.sum(dim=-1)


def fixed_state_action_log_probs(
    logits: torch.Tensor,
    branch_completions: torch.Tensor,
    state_tokens: torch.Tensor,
    *,
    mask_token_id: int,
    token_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompute DiSPO fixed-state action scores from current policy logits."""

    return fixed_state_action_log_probs_from_log_probs(
        _policy_log_probs(
            logits,
            mask_token_id=mask_token_id,
            temperature=token_temperature,
        ),
        branch_completions,
        state_tokens,
        mask_token_id=mask_token_id,
    )


def stepwise_effective_rewards(
    terminal_rewards: torch.Tensor,
    greedy_boundary_rewards: torch.Tensor,
    *,
    coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build EGSPO-SA's terminal-plus-stepwise reward coefficients."""
    if terminal_rewards.ndim != 1 or greedy_boundary_rewards.ndim != 2:
        raise ValueError("terminal rewards must be [batch] and greedy rewards [steps, batch]")
    if greedy_boundary_rewards.shape[1] != terminal_rewards.shape[0]:
        raise ValueError("greedy rewards must share the terminal batch dimension")
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("stepwise advantage coefficient must be finite and nonnegative")
    delta = terminal_rewards.unsqueeze(0) - greedy_boundary_rewards
    return terminal_rewards.unsqueeze(0) + coefficient * delta, delta


def turning_point_stepwise_rewards(
    terminal_rewards: torch.Tensor,
    greedy_boundary_rewards: torch.Tensor,
    *,
    coefficient: float,
    include_initial_aligned: bool = False,
    enable_turning_points: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build bounded TP-GRPO-inspired retained-boundary rewards.

    Boundaries are ordered from earlier/noisier to later/cleaner states. Local
    rewards are adjacent deterministic one-shot completion differences, with
    terminal minus the final completion closing the sequence. A later boundary
    is a turning point when the preceding local change opposes the overall
    retained-window trend, the current change aligns with it, and the current
    change also aligns with the remaining terminal trend. At such boundaries,
    replace the local reward with terminal minus the current completion.

    This is intentionally ``inspired`` rather than exact TP-GRPO: the cached
    DRM baseline is a one-shot greedy fill at retained boundaries, not a full
    deterministic ODE suffix at every diffusion step. A coefficient of one
    fully replaces terminal credit; zero recovers terminal reward exactly.
    """

    if terminal_rewards.ndim != 1 or greedy_boundary_rewards.ndim != 2:
        raise ValueError("terminal rewards must be [batch] and greedy rewards [steps, batch]")
    if greedy_boundary_rewards.shape[0] == 0:
        raise ValueError("turning-point credit requires at least one boundary")
    if greedy_boundary_rewards.shape[1] != terminal_rewards.shape[0]:
        raise ValueError("greedy rewards must share the terminal batch dimension")
    if not math.isfinite(coefficient) or not 0.0 <= coefficient <= 1.0:
        raise ValueError("turning-point replacement coefficient must be finite in [0, 1]")

    terminal = terminal_rewards.to(torch.float32)
    greedy = greedy_boundary_rewards.to(torch.float32)
    next_rewards = torch.cat((greedy[1:], terminal.unsqueeze(0)), dim=0)
    local_rewards = next_rewards - greedy
    aggregated_rewards = terminal.unsqueeze(0) - greedy

    overall_sign = torch.sign(terminal - greedy[0])
    local_alignment = torch.sign(local_rewards) * overall_sign.unsqueeze(0)
    remaining_alignment = torch.sign(local_rewards) * torch.sign(terminal.unsqueeze(0) - next_rewards)
    turning_points = torch.zeros_like(local_rewards, dtype=torch.bool)
    if enable_turning_points and local_rewards.shape[0] > 1:
        turning_points[1:] = (local_alignment[:-1] < 0) & (local_alignment[1:] > 0) & (remaining_alignment[1:] > 0)
    if include_initial_aligned and not enable_turning_points:
        raise ValueError("initial aligned aggregation requires turning points to be enabled")
    if include_initial_aligned:
        turning_points[0] = local_alignment[0] > 0

    process_rewards = torch.where(
        turning_points,
        aggregated_rewards,
        local_rewards,
    )
    effective_rewards = (1.0 - coefficient) * terminal.unsqueeze(0) + coefficient * process_rewards
    return (
        effective_rewards,
        local_rewards,
        aggregated_rewards,
        turning_points,
    )


def retained_latent_cosine_progress(
    pooled_boundary_latents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return OTCA-style cosine alignment and adjacent progress deltas.

    The input is a memory-bounded spatial pooling of retained DRM hidden states
    with shape ``[boundaries, batch, hidden]``. The latest retained state is a
    stopped-gradient proxy for the paper's final denoised latent. The final
    boundary has no successor, so its most recent observable delta is reused,
    matching the existing denoising-progress convention.
    """

    if pooled_boundary_latents.ndim != 3:
        raise ValueError("pooled boundary latents must have shape [boundaries, batch, hidden]")
    if pooled_boundary_latents.shape[0] == 0:
        raise ValueError("latent progress requires at least one boundary")
    if pooled_boundary_latents.shape[-1] == 0:
        raise ValueError("latent progress requires a nonempty hidden dimension")

    latents = pooled_boundary_latents.to(torch.float32)
    normalized = torch.nn.functional.normalize(latents, dim=-1, eps=1e-12)
    reference = normalized[-1:].detach()
    similarities = (normalized * reference).sum(dim=-1)
    if similarities.shape[0] == 1:
        deltas = torch.zeros_like(similarities)
    else:
        adjacent = similarities[1:] - similarities[:-1]
        deltas = torch.cat((adjacent, adjacent[-1:].clone()), dim=0)
    return similarities, deltas


def repeat_batch(batch: Dict[str, torch.Tensor], repeats: int) -> Dict[str, torch.Tensor]:
    """Repeat each prompt contiguously for group-relative rollouts."""
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    return {key: value.repeat_interleave(repeats, dim=0) for key, value in batch.items()}


def orthogonal_diverse_diffusion_logits(
    logits: torch.Tensor,
    current_tokens: torch.Tensor,
    *,
    group_size: int,
    mask_token_id: int,
    alpha: float,
    quality_scale: float = 1.0,
    protected_token_ids: tuple[int, ...] = (0, 1),
    feature_mode: str = "vocab_max",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply frozen-policy ODD independently inside contiguous rollout groups.

    This is the logit-only Orthogonal Diverse Diffusion intervention adapted
    to DRM's group-relative rollout layout. The model graph is detached:
    gradients are taken only with respect to a float32 copy of logits at cells
    that are still masked. Existing committed tokens enter the max-pooled
    feature as one-hot vectors, while PAD, EOS, and MASK logits are protected.

    This helper does not by itself make ODD on-policy for GRPO replay. It is
    intended for frozen zero-update diagnostics or for an explicitly corrected
    noisy-sampler/clean-learner objective. ``alpha=0`` is an exact value and RNG
    control and does not construct an autograd graph.
    """

    if logits.ndim != 3:
        raise ValueError("ODD logits must have shape [batch,cells,vocab]")
    if current_tokens.shape != logits.shape[:2]:
        raise ValueError("ODD current tokens must match the logit batch and cells")
    if group_size <= 1 or logits.shape[0] % group_size:
        raise ValueError("ODD requires complete contiguous groups of size > 1")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("ODD alpha must be finite and nonnegative")
    if not math.isfinite(quality_scale) or quality_scale < 0:
        raise ValueError("ODD quality scale must be finite and nonnegative")
    if feature_mode not in {"vocab_max", "spatial_flat"}:
        raise ValueError("ODD feature mode must be vocab_max or spatial_flat")
    if not 0 <= mask_token_id < logits.shape[-1]:
        raise ValueError("ODD mask token is outside the vocabulary")
    protected = tuple(dict.fromkeys((*protected_token_ids, mask_token_id)))
    if any(token < 0 or token >= logits.shape[-1] for token in protected):
        raise ValueError("ODD protected token is outside the vocabulary")

    zero = torch.zeros((), device=logits.device, dtype=torch.float32)
    if alpha == 0 or quality_scale == 0:
        return logits, {
            "mean_update_norm": zero,
            "maximum_update_norm": zero,
            "active_row_fraction": zero,
        }

    batch_size, _cells, vocab_size = logits.shape
    prompt_count = batch_size // group_size
    masked = current_tokens.eq(mask_token_id)
    with torch.enable_grad():
        active_logits = logits.detach().to(torch.float32).clone().requires_grad_(True)
        # MASK is a latent diffusion state, not a legal policy action. Exclude
        # it from the feature distribution exactly as ``sample_actions`` does;
        # otherwise an unsampleable high MASK logit can dominate ODD quality
        # and alter legal-token gradients through the softmax normalizer.
        clean_logits = active_logits.clone()
        clean_logits[..., mask_token_id] = -torch.inf
        probabilities = torch.softmax(clean_logits, dim=-1)
        feature_probabilities = torch.where(
            masked.unsqueeze(-1),
            probabilities,
            torch.nn.functional.one_hot(
                current_tokens.clamp(0, vocab_size - 1),
                num_classes=vocab_size,
            ).to(probabilities.dtype),
        )
        if feature_mode == "vocab_max":
            raw_features = feature_probabilities.amax(dim=1)
        else:
            # GRPO members in one contiguous group share the same complete
            # augmentation frame. Retaining cell identity therefore gives an
            # ARC-specific structural feature without cross-view leakage.
            raw_features = feature_probabilities.flatten(start_dim=1)
        features = torch.nn.functional.normalize(
            raw_features,
            p=2,
            dim=-1,
            eps=1e-12,
        ).reshape(prompt_count, group_size, raw_features.shape[-1])
        masked_confidence = probabilities.amax(dim=-1) * masked.to(
            probabilities.dtype
        )
        quality = (
            masked_confidence.sum(dim=1)
            / masked.sum(dim=1).clamp_min(1).to(probabilities.dtype)
        ).reshape(prompt_count, group_size)

        losses: list[torch.Tensor] = []
        for prompt_index in range(prompt_count):
            basis: list[torch.Tensor] = []
            for member_index in range(group_size):
                vector = features[prompt_index, member_index]
                with torch.no_grad():
                    residual = vector.detach().clone()
                    for direction in basis:
                        residual = residual - torch.dot(residual, direction) * direction
                    residual_norm = torch.linalg.vector_norm(residual)
                    target = (
                        residual / residual_norm
                        if float(residual_norm) > 1e-6
                        else None
                    )
                if basis and target is not None:
                    losses.append(
                        -torch.dot(vector, target)
                        * (quality_scale * quality[prompt_index, member_index])
                    )
                if target is not None:
                    basis.append(target)

        if not losses:
            return logits, {
                "mean_update_norm": zero,
                "maximum_update_norm": zero,
                "active_row_fraction": zero,
            }
        gradient = torch.autograd.grad(torch.stack(losses).sum(), active_logits)[0]

    with torch.no_grad():
        gradient = gradient.masked_fill(~masked.unsqueeze(-1), 0.0)
        gradient[..., list(protected)] = 0.0
        token_norms = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
        row_maximum = token_norms.amax(dim=1, keepdim=True).clamp_min(1e-8)
        normalized_gradient = gradient / row_maximum
        update = alpha * normalized_gradient
        adjusted = logits.to(torch.float32) - update
        update_norms = torch.linalg.vector_norm(update, dim=-1)
        active_rows = update_norms.amax(dim=1) > 0
    return adjusted.to(logits.dtype), {
        "mean_update_norm": update_norms.mean(),
        "maximum_update_norm": update_norms.max(),
        "active_row_fraction": active_rows.to(torch.float32).mean(),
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
        raise ValueError(f"mask_token_id={mask_token_id} is outside vocab size {vocab_size}")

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


def policy_log_probs(
    logits: torch.Tensor,
    *,
    mask_token_id: int,
    temperature: float,
) -> torch.Tensor:
    """Public legal-token log probabilities for auxiliary RL objectives."""

    return _policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=temperature,
    )


def latent_loop_action_log_prob(
    intermediate_logits: torch.Tensor,
    final_logits: torch.Tensor,
    sampled_tokens: torch.Tensor,
    position_order: torch.Tensor,
    *,
    keep_count: int,
    mask_token_id: int,
    temperature: float,
    weighting: str = "uniform",
    progressive_alpha: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Score one sampled DRM action across its inner recurrence trajectory.

    This is the grid/loop analogue of RLTT: the action is still sampled from
    the final recurrence output, but its outcome advantage trains every
    intermediate latent-thought distribution through the shared LM head.
    The final distribution is included as the last loop, and nonnegative loop
    weights sum to one so this can replace the ordinary token log-probability
    without changing its nominal scale.
    """

    if intermediate_logits.ndim != 4:
        raise ValueError(
            "intermediate loop logits must have shape [batch, loops, cells, vocab]"
        )
    if final_logits.ndim != 3:
        raise ValueError("final loop logits must have shape [batch, cells, vocab]")
    if intermediate_logits.shape[0] != final_logits.shape[0] or (
        intermediate_logits.shape[2:] != final_logits.shape[1:]
    ):
        raise ValueError("intermediate and final loop logits must align")
    if sampled_tokens.shape != final_logits.shape[:-1]:
        raise ValueError("sampled tokens must align with loop logits")
    if position_order.shape != sampled_tokens.shape:
        raise ValueError("position order must align with sampled tokens")
    if not 0 <= keep_count <= sampled_tokens.shape[1]:
        raise ValueError("latent-loop keep count is out of range")
    if weighting not in {"uniform", "progressive"}:
        raise ValueError("latent-loop weighting must be uniform or progressive")
    if not math.isfinite(progressive_alpha) or progressive_alpha < 0:
        raise ValueError("latent-loop progressive alpha must be finite and nonnegative")

    loop_logits = torch.cat(
        [intermediate_logits, final_logits.unsqueeze(1)], dim=1
    )
    loop_log_probs = _policy_log_probs(
        loop_logits,
        mask_token_id=mask_token_id,
        temperature=temperature,
    )
    chosen = loop_log_probs.gather(
        -1,
        sampled_tokens[:, None, :, None]
        .expand(-1, loop_logits.shape[1], -1, 1),
    ).squeeze(-1)
    if keep_count == 0:
        per_loop = chosen.new_zeros(chosen.shape[:2])
    elif keep_count == sampled_tokens.shape[1]:
        per_loop = chosen.mean(dim=-1)
    else:
        selected = position_order[:, None, :keep_count].expand(
            -1, loop_logits.shape[1], -1
        )
        per_loop = chosen.gather(2, selected).mean(dim=-1)

    if weighting == "uniform":
        weights = torch.ones(
            loop_logits.shape[1], device=loop_logits.device, dtype=torch.float32
        )
    else:
        weights = torch.arange(
            1,
            loop_logits.shape[1] + 1,
            device=loop_logits.device,
            dtype=torch.float32,
        ).pow(float(progressive_alpha))
    weights = weights / weights.sum()
    weighted = (per_loop.to(torch.float32) * weights.unsqueeze(0)).sum(dim=1)
    return weighted, {
        "latent_loop_log_prob_by_loop": per_loop.detach(),
        "latent_loop_weights": weights.detach(),
        "latent_loop_count": weights.new_tensor(float(weights.numel())),
        "latent_loop_terminal_weight": weights[-1].detach(),
    }


def low_probability_regularization_loss(
    policy_log_probabilities: torch.Tensor,
    sampled_tokens: torch.Tensor,
    selected_actions: torch.Tensor,
    advantages: torch.Tensor,
    *,
    percentile: float = 0.01,
    min_p_ratio: float = 0.02,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Selective forward-KL support preservation from Lp-Reg.

    The stopped proxy removes tokens below ``min_p_ratio * max_probability``
    at each cell and renormalizes the remaining legal vocabulary.  Among
    selected actions, a batch-wide sampled-probability percentile defines the
    low-probability tail; the negative-advantage condition is intersected only
    *after* that threshold is computed.  This ordering is important: the
    paper's ``delta_B_rho`` is not a percentile within negative samples.  The
    penalty is normalized over all selected actions, matching the paper's
    token-mean objective rather than inflating the rare active tail.

    ``policy_log_probabilities`` must already exclude illegal actions with
    ``-inf`` (DRM's MASK token).  The proxy is derived from the current policy
    but detached before the forward KL, as in the released pseudocode.
    """

    if policy_log_probabilities.ndim != 3:
        raise ValueError("Lp-Reg policy log probabilities must be [batch,cells,vocab]")
    if sampled_tokens.shape != policy_log_probabilities.shape[:2]:
        raise ValueError("Lp-Reg sampled tokens must match batch and cells")
    if selected_actions.shape != sampled_tokens.shape or selected_actions.dtype != torch.bool:
        raise ValueError("Lp-Reg selected actions must be a boolean [batch,cells] mask")
    if advantages.shape != (sampled_tokens.shape[0],):
        raise ValueError("Lp-Reg advantages must have shape [batch]")
    if not math.isfinite(percentile) or not 0.0 < percentile <= 1.0:
        raise ValueError("Lp-Reg percentile must be finite and in (0,1]")
    if not math.isfinite(min_p_ratio) or not 0.0 < min_p_ratio < 1.0:
        raise ValueError("Lp-Reg min-p ratio must be finite and in (0,1)")
    if sampled_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("Lp-Reg sampled tokens must be integer token ids")
    vocab_size = policy_log_probabilities.shape[-1]
    if bool(((sampled_tokens < 0) | (sampled_tokens >= vocab_size)).any()):
        raise ValueError("Lp-Reg sampled token lies outside the vocabulary")

    log_probs = policy_log_probabilities.to(torch.float32)
    finite = torch.isfinite(log_probs)
    if bool(torch.isnan(log_probs).any()) or bool(torch.isposinf(log_probs).any()):
        raise ValueError("Lp-Reg policy log probabilities contain NaN or +inf")
    probabilities = torch.where(finite, log_probs.exp(), torch.zeros_like(log_probs))
    mass = probabilities.sum(dim=-1)
    if bool((mass <= 0).any()) or not bool(torch.isfinite(mass).all()):
        raise ValueError("Lp-Reg requires positive finite legal probability mass")

    selected_count = int(selected_actions.sum())
    negative_selected = selected_actions & (advantages.detach()[:, None] < 0)
    negative_count = int(negative_selected.sum())

    with torch.no_grad():
        detached_probabilities = probabilities.detach()
        min_p_threshold = (
            detached_probabilities.amax(dim=-1, keepdim=True) * float(min_p_ratio)
        )
        # Equation (4) retains tokens strictly above the min-p threshold.
        proxy_support = detached_probabilities > min_p_threshold
        proxy_unnormalized = detached_probabilities * proxy_support
        proxy_mass = proxy_unnormalized.sum(dim=-1, keepdim=True)
        proxy_probabilities = proxy_unnormalized / proxy_mass.clamp_min(
            torch.finfo(torch.float32).tiny
        )
        sampled_probabilities = detached_probabilities.gather(
            -1, sampled_tokens.unsqueeze(-1)
        ).squeeze(-1)
        sampled_proxy_probabilities = proxy_probabilities.gather(
            -1, sampled_tokens.unsqueeze(-1)
        ).squeeze(-1)

        tail_actions = torch.zeros_like(selected_actions)
        tail_probability_threshold = probabilities.new_zeros(())
        if selected_count > 0:
            selected_probabilities = sampled_probabilities[selected_actions]
            tail_probability_threshold = torch.quantile(
                selected_probabilities,
                float(percentile),
                interpolation="linear",
            )
            # Equation (6) uses a strict comparison with the dynamic batch
            # percentile.  Ties at the threshold therefore remain inactive.
            tail_actions = selected_actions & (
                sampled_probabilities < tail_probability_threshold
            )

        active = (
            tail_actions
            & (sampled_proxy_probabilities > 0)
            & negative_selected
        )

    safe_policy_log_probs = torch.where(finite, log_probs, torch.zeros_like(log_probs))
    proxy_positive = proxy_probabilities > 0
    proxy_log_probs = torch.where(
        proxy_positive,
        proxy_probabilities.clamp_min(torch.finfo(torch.float32).tiny).log(),
        torch.zeros_like(proxy_probabilities),
    )
    forward_kl = torch.where(
        proxy_positive,
        proxy_probabilities * (proxy_log_probs - safe_policy_log_probs),
        torch.zeros_like(proxy_probabilities),
    ).sum(dim=-1)
    denominator = max(selected_count, 1)
    loss = (forward_kl * active.to(forward_kl.dtype)).sum() / denominator

    legal_count = finite.sum(dim=-1).clamp_min(1)
    tail_count = int(tail_actions.sum())
    active_count = int(active.sum())
    noise_filtered_tail = tail_actions & (sampled_proxy_probabilities <= 0)
    zero = loss.detach().new_zeros(())
    metrics = {
        "lp_reg_loss": loss.detach(),
        "lp_reg_negative_action_fraction": loss.detach().new_tensor(
            negative_count / denominator
        ),
        "lp_reg_tail_action_fraction": loss.detach().new_tensor(
            tail_count / denominator
        ),
        "lp_reg_active_action_fraction": loss.detach().new_tensor(
            active_count / denominator
        ),
        "lp_reg_active_negative_fraction": loss.detach().new_tensor(
            active_count / max(negative_count, 1)
        ),
        "lp_reg_noise_filtered_tail_fraction": loss.detach().new_tensor(
            int(noise_filtered_tail.sum()) / max(tail_count, 1)
        ),
        "lp_reg_proxy_support_fraction": (
            proxy_support.sum(dim=-1).to(torch.float32) / legal_count.to(torch.float32)
        ).mean(),
        "lp_reg_proxy_removed_mass": (1.0 - proxy_mass.squeeze(-1)).mean(),
        "lp_reg_tail_probability_threshold": tail_probability_threshold,
        "lp_reg_active_kl": forward_kl[active].mean().detach() if active_count else zero,
    }
    return loss, metrics


@torch.no_grad()
def taco_tail_credit_diagnostics(
    policy_log_probabilities: torch.Tensor,
    sampled_tokens: torch.Tensor,
    selected_actions: torch.Tensor,
    advantages: torch.Tensor,
    *,
    alpha: float = 0.01,
    suppression: float = 0.9,
) -> dict[str, torch.Tensor]:
    """Measure TACO positive-credit contamination without changing gradients."""

    if policy_log_probabilities.ndim != 3:
        raise ValueError("TACO policy log probabilities must be [batch,cells,vocab]")
    if sampled_tokens.shape != policy_log_probabilities.shape[:2]:
        raise ValueError("TACO sampled tokens must match batch and cells")
    if selected_actions.shape != sampled_tokens.shape or selected_actions.dtype != torch.bool:
        raise ValueError("TACO selected actions must be a boolean [batch,cells] mask")
    if advantages.shape != (sampled_tokens.shape[0],):
        raise ValueError("TACO advantages must have shape [batch]")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("TACO alpha must be finite and in (0,1)")
    if not math.isfinite(suppression) or not 0.0 < suppression < 1.0:
        raise ValueError("TACO suppression must be finite and in (0,1)")
    if sampled_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("TACO sampled tokens must be integer token ids")
    vocab_size = policy_log_probabilities.shape[-1]
    if bool(((sampled_tokens < 0) | (sampled_tokens >= vocab_size)).any()):
        raise ValueError("TACO sampled token lies outside the vocabulary")

    log_probs = policy_log_probabilities.detach().to(torch.float32)
    finite = torch.isfinite(log_probs)
    if bool(torch.isnan(log_probs).any()) or bool(torch.isposinf(log_probs).any()):
        raise ValueError("TACO policy log probabilities contain NaN or +inf")
    probabilities = torch.where(finite, log_probs.exp(), torch.zeros_like(log_probs))
    mass = probabilities.sum(dim=-1)
    if bool((mass <= 0).any()) or not bool(torch.isfinite(mass).all()):
        raise ValueError("TACO requires positive finite legal probability mass")
    entropy = -torch.where(
        finite,
        probabilities * log_probs,
        torch.zeros_like(probabilities),
    ).sum(dim=-1)
    sampled_probabilities = probabilities.gather(
        -1, sampled_tokens.unsqueeze(-1)
    ).squeeze(-1)
    if bool((selected_actions & (sampled_probabilities <= 0)).any()):
        raise ValueError("TACO selected action has zero policy probability")

    positive_advantages = advantages.detach().to(log_probs.device).clamp_min(0)
    positive_selected = selected_actions & (positive_advantages[:, None] > 0)
    risk = (
        -sampled_probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()
        - entropy
        + math.log(float(alpha))
    )
    risky_positive = positive_selected & (risk > 0)
    risky_weight = 1.0 - float(suppression) * (1.0 - torch.exp(-risk.clamp_min(0)))
    weights = torch.where(risky_positive, risky_weight, torch.ones_like(risk))

    selected_count = int(selected_actions.sum())
    positive_count = int(positive_selected.sum())
    risky_count = int(risky_positive.sum())
    positive_mass_per_action = positive_advantages[:, None] * selected_actions
    positive_mass = positive_mass_per_action.sum()
    risky_mass = (positive_mass_per_action * risky_positive).sum()
    zero = entropy.new_zeros(())
    one = entropy.new_ones(())

    def selected_mean(values: torch.Tensor, mask: torch.Tensor, default: torch.Tensor) -> torch.Tensor:
        return values[mask].mean() if bool(mask.any()) else default

    return {
        "taco_positive_action_fraction": entropy.new_tensor(
            positive_count / max(selected_count, 1)
        ),
        "taco_risky_selected_action_fraction": entropy.new_tensor(
            risky_count / max(selected_count, 1)
        ),
        "taco_risky_positive_action_fraction": entropy.new_tensor(
            risky_count / max(positive_count, 1)
        ),
        "taco_positive_advantage_mass_risky_fraction": (
            risky_mass / positive_mass.clamp_min(torch.finfo(torch.float32).tiny)
            if float(positive_mass) > 0
            else zero
        ),
        "taco_positive_weight_mean": selected_mean(weights, positive_selected, one),
        "taco_risky_weight_mean": selected_mean(weights, risky_positive, one),
        "taco_minimum_weight": weights[risky_positive].min() if risky_count else one,
        "taco_positive_sample_probability_mean": selected_mean(
            sampled_probabilities, positive_selected, zero
        ),
        "taco_risky_sample_probability_mean": selected_mean(
            sampled_probabilities, risky_positive, zero
        ),
        "taco_positive_entropy_mean": selected_mean(entropy, positive_selected, zero),
        "taco_risky_entropy_mean": selected_mean(entropy, risky_positive, zero),
    }


def taco_calibrated_token_policy_loss(
    policy_log_probabilities: torch.Tensor,
    sampled_tokens: torch.Tensor,
    selected_actions: torch.Tensor,
    advantages: torch.Tensor,
    *,
    alpha: float = 0.01,
    suppression: float = 0.9,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply TACO calibration to the token part of broadcast REINFORCE.

    The diagnostic routine performs the complete fail-closed input audit and
    reports the proposed weights.  This objective then reconstructs those
    detached paper weights and applies them only to positive trajectory
    advantages.  Negative advantages and the separately sampled DRM position
    action remain unchanged.
    """

    metrics = taco_tail_credit_diagnostics(
        policy_log_probabilities,
        sampled_tokens,
        selected_actions,
        advantages,
        alpha=alpha,
        suppression=suppression,
    )
    log_probs = policy_log_probabilities.to(torch.float32)
    finite = torch.isfinite(log_probs)
    probabilities = torch.where(finite, log_probs.exp(), torch.zeros_like(log_probs))
    detached_log_probs = log_probs.detach()
    detached_probabilities = probabilities.detach()
    entropy = -torch.where(
        finite,
        detached_probabilities * detached_log_probs,
        torch.zeros_like(detached_probabilities),
    ).sum(dim=-1)
    sampled_probabilities = detached_probabilities.gather(
        -1, sampled_tokens.unsqueeze(-1)
    ).squeeze(-1)
    risk = (
        -sampled_probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()
        - entropy
        + math.log(float(alpha))
    )
    risky_positive = (
        selected_actions
        & (advantages.detach().to(log_probs.device)[:, None] > 0)
        & (risk > 0)
    )
    risky_weight = 1.0 - float(suppression) * (
        1.0 - torch.exp(-risk.clamp_min(0))
    )
    weights = torch.where(risky_positive, risky_weight, torch.ones_like(risk))
    sampled_log_probs = log_probs.gather(
        -1, sampled_tokens.unsqueeze(-1)
    ).squeeze(-1)
    safe_selected_log_probs = torch.where(
        selected_actions,
        sampled_log_probs,
        torch.zeros_like(sampled_log_probs),
    )
    calibrated_advantages = (
        advantages.detach().to(log_probs.device, dtype=log_probs.dtype)[:, None]
        * weights
    )
    denominator = max(int(selected_actions.sum()), 1)
    loss = -(
        calibrated_advantages
        * safe_selected_log_probs
        * selected_actions.to(log_probs.dtype)
    ).sum() / denominator
    return loss, {**metrics, "taco_policy_loss": loss.detach()}


def revocable_scheduler_features(
    logits: torch.Tensor,
    state_tokens: torch.Tensor,
    *,
    mask_token_id: int,
    step_fraction: float | torch.Tensor,
    token_temperature: float = 1.0,
    grid_size: int = 30,
    quality_probabilities: torch.Tensor | None = None,
    hidden_states: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build label-free per-cell features from a frozen DRM boundary.

    The summary form uses top-token confidence, token entropy, current mask
    state, normalized time, and row/column position.  The latent-UPM form
    replaces confidence/entropy with the frozen final cell hidden state.  The
    result is detached deliberately: scheduler optimization must not update
    the DRM that produced either logits or hidden states.
    """

    if logits.ndim != 3 or state_tokens.shape != logits.shape[:2]:
        raise ValueError("scheduler logits/state must be [batch, cells, vocab]")
    if grid_size <= 0 or state_tokens.shape[1] != grid_size * grid_size:
        raise ValueError("scheduler cells must form the requested square grid")
    log_probs = _policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=token_temperature,
    )
    probabilities = log_probs.exp()
    confidence = probabilities.amax(dim=-1)
    finite_log_probs = torch.where(torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs))
    entropy = -(probabilities * finite_log_probs).sum(dim=-1)
    masked = state_tokens.eq(mask_token_id).to(torch.float32)

    time = torch.as_tensor(
        step_fraction,
        device=logits.device,
        dtype=torch.float32,
    )
    if time.ndim == 0:
        time = time.expand(logits.shape[0])
    if time.shape != (logits.shape[0],):
        raise ValueError("scheduler step fraction must be scalar or [batch]")
    if not bool(torch.isfinite(time).all()) or bool(((time < 0) | (time > 1)).any()):
        raise ValueError("scheduler step fraction must be finite and in [0, 1]")
    time = time.unsqueeze(1).expand_as(confidence)

    coordinate = torch.linspace(
        -1.0,
        1.0,
        grid_size,
        device=logits.device,
        dtype=torch.float32,
    )
    rows = coordinate.repeat_interleave(grid_size).expand_as(confidence)
    columns = coordinate.repeat(grid_size).expand_as(confidence)
    if hidden_states is None:
        features = torch.stack(
            (confidence, entropy, masked, time, rows, columns),
            dim=-1,
        )
    else:
        if quality_probabilities is not None:
            raise ValueError("latent scheduler features cannot add a scalar prior")
        if hidden_states.ndim != 3 or hidden_states.shape[:2] != logits.shape[:2]:
            raise ValueError("scheduler hidden states must have shape [batch, cells, hidden]")
        hidden = hidden_states.to(device=logits.device, dtype=torch.float32)
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("scheduler hidden states must be finite")
        features = torch.cat(
            (
                hidden,
                masked.unsqueeze(-1),
                time.unsqueeze(-1),
                rows.unsqueeze(-1),
                columns.unsqueeze(-1),
            ),
            dim=-1,
        )
    if quality_probabilities is not None:
        quality = quality_probabilities.to(device=logits.device, dtype=torch.float32)
        if quality.shape != confidence.shape:
            raise ValueError("scheduler quality probabilities must match cells")
        if not bool(torch.isfinite(quality).all()) or bool(((quality < 0) | (quality > 1)).any()):
            raise ValueError("scheduler quality probabilities must be finite and in [0,1]")
        features = torch.cat((features, quality.unsqueeze(-1)), dim=-1)
    return features.detach()


def centralized_sequence_score(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    mask_token_id: int,
    temperature: float,
    detach_center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a TLC clean-grid score directly from DRM policy logits."""
    return centralized_sequence_score_from_log_probs(
        _policy_log_probs(
            logits,
            mask_token_id=mask_token_id,
            temperature=temperature,
        ),
        target_tokens,
        active_mask,
        detach_center=detach_center,
    )


def completion_action_log_prob(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    mask_token_id: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a final clean sample under a forward-corrupted DRM state."""

    return completion_action_log_prob_from_log_probs(
        _policy_log_probs(
            logits,
            mask_token_id=mask_token_id,
            temperature=temperature,
        ),
        target_tokens,
        active_mask,
    )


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
        return torch.zeros(scores.shape[0], device=scores.device, dtype=scores.dtype)

    ordered_scores = scores.gather(1, order)
    log_denominators = torch.flip(
        torch.logcumsumexp(torch.flip(ordered_scores, dims=(1,)), dim=1),
        dims=(1,),
    )
    selected_log_probs = ordered_scores[:, :keep_count] - log_denominators[:, :keep_count]
    return selected_log_probs.mean(dim=1)


def scheduler_position_log_prob(
    scores: torch.Tensor,
    position_order: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    keep_count: int | torch.Tensor,
    normalize_by_keep_count: bool = True,
) -> torch.Tensor:
    """Ordered-prefix log likelihood over eligible scheduler cells only.

    The historical scheduler PPO uses the mean selected-cell log probability
    so boundaries with different quotas have comparable scale. Set
    ``normalize_by_keep_count=False`` when an actual trajectory probability is
    required, such as the confidence-reference UPO regularizer.
    """

    if scores.ndim != 2 or position_order.shape != scores.shape:
        raise ValueError("scheduler scores/order must be [batch, cells]")
    if eligible_mask.shape != scores.shape or eligible_mask.dtype != torch.bool:
        raise ValueError("scheduler eligible mask must be boolean [batch, cells]")
    if position_order.dtype != torch.long:
        raise ValueError("scheduler position order must contain integer indices")
    expected = torch.arange(scores.shape[1], device=scores.device).expand_as(position_order)
    if not torch.equal(position_order.sort(dim=1).values, expected):
        raise ValueError("scheduler position order must be a permutation")
    eligible_counts = eligible_mask.sum(dim=1)
    keep_counts = torch.as_tensor(
        keep_count,
        device=scores.device,
        dtype=torch.long,
    )
    if keep_counts.ndim == 0:
        keep_counts = keep_counts.expand(scores.shape[0])
    if keep_counts.shape != (scores.shape[0],):
        raise ValueError("scheduler keep count must be scalar or [batch]")
    if bool((keep_counts < 0).any()) or bool((eligible_counts < keep_counts).any()):
        raise ValueError("scheduler keep count exceeds eligible cells")
    ranks = torch.arange(scores.shape[1], device=scores.device).unsqueeze(0)
    selected = ranks < keep_counts.unsqueeze(1)
    if not bool((eligible_mask.gather(1, position_order) | ~selected).all()):
        raise ValueError("scheduler selected an ineligible cell")
    rows: list[torch.Tensor] = []
    for row_index in range(scores.shape[0]):
        count = int(keep_counts[row_index])
        eligible_count = int(eligible_counts[row_index])
        # A null action and retaining the complete eligible set are
        # deterministic transitions. Marginalize the unused latent ordering.
        if count == 0 or count == eligible_count:
            rows.append(torch.zeros((), device=scores.device, dtype=torch.float32))
            continue
        row_order = position_order[row_index]
        ordered_eligible = eligible_mask[row_index].gather(0, row_order)
        ordered_scores = scores[row_index].to(torch.float32).gather(0, row_order[ordered_eligible])
        log_denominators = torch.flip(
            torch.logcumsumexp(torch.flip(ordered_scores, dims=(0,)), dim=0),
            dims=(0,),
        )
        selected_log_probs = ordered_scores[:count] - log_denominators[:count]
        rows.append(selected_log_probs.mean() if normalize_by_keep_count else selected_log_probs.sum())
    return torch.stack(rows)


def monotonic_fixed_cardinality_commit_mask(
    logits: torch.Tensor,
    still_masked: torch.Tensor,
    commit_count: int | torch.Tensor,
    *,
    mask_token_id: int,
    score_rule: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a deterministic prefix among still-masked cells.

    This is the position rule needed by a DUEL-compatible DRM control: cells
    already revealed are ineligible forever, and ties use stable raster order.
    Returned label-free scores contain ``-inf`` at ineligible cells.
    """

    if logits.ndim != 3:
        raise ValueError("monotonic unmasking logits must be [batch,cells,vocab]")
    if still_masked.shape != logits.shape[:2] or still_masked.dtype != torch.bool:
        raise ValueError("monotonic unmasking mask must be boolean [batch,cells]")
    if not 0 <= int(mask_token_id) < logits.shape[-1]:
        raise ValueError("monotonic unmasking MASK token is outside the vocabulary")
    if logits.shape[-1] < 2:
        raise ValueError("monotonic unmasking requires at least two token classes")
    if score_rule not in {"confidence", "margin"}:
        raise ValueError("monotonic unmasking score must be confidence or margin")

    counts = torch.as_tensor(commit_count, device=logits.device, dtype=torch.long)
    if counts.ndim == 0:
        counts = counts.expand(logits.shape[0])
    if counts.shape != (logits.shape[0],):
        raise ValueError("monotonic unmasking commit count must be scalar or [batch]")
    eligible_counts = still_masked.sum(dim=1)
    if bool((counts < 0).any()) or bool((counts > eligible_counts).any()):
        raise ValueError("monotonic unmasking commit count exceeds eligible cells")

    clean_logits = logits.to(torch.float32).clone()
    clean_logits[..., mask_token_id] = -torch.inf
    probabilities = torch.softmax(clean_logits, dim=-1)
    top2 = torch.topk(probabilities, k=2, dim=-1, largest=True, sorted=True).values
    scores = top2[..., 0] if score_rule == "confidence" else top2[..., 0] - top2[..., 1]
    scores = scores.masked_fill(~still_masked, -torch.inf)
    commit = torch.zeros_like(still_masked)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)
    for row in range(logits.shape[0]):
        count = int(counts[row])
        if count:
            commit[row, order[row, :count]] = True
    return commit, scores


@torch.no_grad()
def sample_scheduler_actions(
    scores: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    keep_count: int | torch.Tensor,
    generator: torch.Generator | None = None,
) -> SchedulerActions:
    """Draw a Plackett--Luce prefix from a standalone remasking policy."""

    if scores.ndim != 2 or eligible_mask.shape != scores.shape:
        raise ValueError("scheduler scores/mask must be [batch, cells]")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("scheduler eligible mask must be boolean")
    keep_counts = torch.as_tensor(
        keep_count,
        device=scores.device,
        dtype=torch.long,
    )
    if keep_counts.ndim == 0:
        keep_counts = keep_counts.expand(scores.shape[0])
    if keep_counts.shape != (scores.shape[0],):
        raise ValueError("scheduler keep count must be scalar or [batch]")
    if bool((keep_counts < 0).any()) or bool((eligible_mask.sum(dim=1) < keep_counts).any()):
        raise ValueError("scheduler keep count exceeds eligible cells")
    masked_scores = scores.to(torch.float32).masked_fill(~eligible_mask, -torch.inf)
    uniform = torch.rand(
        masked_scores.shape,
        device=masked_scores.device,
        dtype=masked_scores.dtype,
        generator=generator,
    ).clamp_(min=torch.finfo(masked_scores.dtype).tiny, max=1 - 1e-7)
    gumbels = -torch.log(-torch.log(uniform))
    position_order = torch.argsort(
        masked_scores + gumbels,
        dim=1,
        descending=True,
    )
    position_log_prob = scheduler_position_log_prob(
        scores,
        position_order,
        eligible_mask,
        keep_count=keep_counts,
    )
    return SchedulerActions(
        position_order=position_order,
        keep_count=keep_counts,
        position_log_prob=position_log_prob,
    )


def nonempty_bernoulli_scheduler_log_prob(
    logits: torch.Tensor,
    commit_mask: torch.Tensor,
    eligible_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact log probability of independent commits conditioned on nonempty.

    dUltra (arXiv:2512.21446) samples an independent Bernoulli decision for
    every masked position, which makes the number of cells committed at a
    boundary adaptive.  A literal sampler can select the empty subset and
    stall an inference loop.  This ARC-safe distribution instead conditions
    the same product Bernoulli law on selecting at least one eligible cell.
    The normalization is exact, so policy gradients account for the safety
    condition rather than treating a forced fallback as if it were sampled.
    """

    if logits.ndim != 2:
        raise ValueError("Bernoulli scheduler logits must have shape [batch,cells]")
    if commit_mask.shape != logits.shape or eligible_mask.shape != logits.shape:
        raise ValueError("Bernoulli scheduler masks must match the logits")
    if commit_mask.dtype != torch.bool or eligible_mask.dtype != torch.bool:
        raise ValueError("Bernoulli scheduler masks must be boolean")
    if logits.device != commit_mask.device or logits.device != eligible_mask.device:
        raise ValueError("Bernoulli scheduler tensors must share a device")
    if not bool(eligible_mask.any(dim=1).all()):
        raise ValueError("every Bernoulli scheduler row needs an eligible cell")
    if bool((commit_mask & ~eligible_mask).any()):
        raise ValueError("Bernoulli scheduler cannot commit an ineligible cell")
    if not bool(commit_mask.any(dim=1).all()):
        raise ValueError("Bernoulli scheduler actions must be nonempty")
    if not bool(torch.isfinite(logits[eligible_mask]).all()):
        raise ValueError("Bernoulli scheduler logits must be finite when eligible")

    selected_terms = F.logsigmoid(logits)
    rejected_terms = F.logsigmoid(-logits)
    product_log_prob = torch.where(
        eligible_mask,
        torch.where(commit_mask, selected_terms, rejected_terms),
        torch.zeros_like(logits),
    ).sum(dim=1)
    # Sum the mutually exclusive events "cell i is the first selection" in
    # log space. Unlike log(1-exp(log P(empty))), this remains finite even when
    # every sigmoid probability underflows at an extremely negative logit.
    before_rejection = torch.cat(
        [
            torch.zeros_like(rejected_terms[:, :1]),
            torch.cumsum(
                torch.where(
                    eligible_mask,
                    rejected_terms,
                    torch.zeros_like(rejected_terms),
                ),
                dim=1,
            )[:, :-1],
        ],
        dim=1,
    )
    first_selected_log_mass = torch.where(
        eligible_mask,
        selected_terms + before_rejection,
        torch.full_like(logits, -torch.inf),
    )
    log_nonempty_probability = torch.logsumexp(first_selected_log_mass, dim=1)
    return product_log_prob - log_nonempty_probability


def sample_nonempty_bernoulli_scheduler_actions(
    logits: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> BernoulliSchedulerActions:
    """Sample the exact product-Bernoulli law conditioned on nonempty.

    The first selected eligible cell is drawn from its analytic conditional
    distribution. Cells before it are rejected, it is selected, and later
    cells retain independent Bernoulli draws. This avoids unbounded rejection
    sampling even when every commit probability is very small.
    """

    if logits.ndim != 2 or eligible_mask.shape != logits.shape:
        raise ValueError("Bernoulli scheduler inputs must be [batch,cells]")
    if eligible_mask.dtype != torch.bool:
        raise ValueError("Bernoulli scheduler eligibility must be boolean")
    if logits.device != eligible_mask.device:
        raise ValueError("Bernoulli scheduler inputs must share a device")
    if not bool(eligible_mask.any(dim=1).all()):
        raise ValueError("every Bernoulli scheduler row needs an eligible cell")
    if not bool(torch.isfinite(logits[eligible_mask]).all()):
        raise ValueError("Bernoulli scheduler logits must be finite when eligible")

    probabilities = torch.where(
        eligible_mask,
        torch.sigmoid(logits),
        torch.zeros_like(logits),
    )
    selected_log_probabilities = F.logsigmoid(logits)
    rejected_log_probabilities = torch.where(
        eligible_mask,
        F.logsigmoid(-logits),
        torch.zeros_like(logits),
    )
    before_log_rejection = torch.cat(
        [
            torch.zeros_like(logits[:, :1]),
            torch.cumsum(rejected_log_probabilities, dim=1)[:, :-1],
        ],
        dim=1,
    )
    first_selected_logits = torch.where(
        eligible_mask,
        selected_log_probabilities + before_log_rejection,
        torch.full_like(logits, -torch.inf),
    )
    anchor = torch.multinomial(
        torch.softmax(first_selected_logits, dim=1),
        num_samples=1,
        replacement=True,
        generator=generator,
    ).squeeze(1)

    uniform = torch.rand(
        probabilities.shape,
        device=probabilities.device,
        dtype=probabilities.dtype,
        generator=generator,
    )
    commit_mask = eligible_mask & (uniform < probabilities)
    position = torch.arange(
        logits.shape[1], device=logits.device
    ).unsqueeze(0)
    commit_mask &= position > anchor.unsqueeze(1)
    commit_mask.scatter_(1, anchor.unsqueeze(1), True)
    log_prob = nonempty_bernoulli_scheduler_log_prob(
        logits,
        commit_mask,
        eligible_mask,
    )
    return BernoulliSchedulerActions(
        commit_mask=commit_mask,
        log_prob=log_prob,
        keep_count=commit_mask.sum(dim=1),
    )


def latent_action_log_probs_from_log_probs(
    proposal_log_probs: torch.Tensor,
    *,
    tokens: torch.Tensor,
    position_order: torch.Tensor,
    keep_count: int,
    position_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact log-probability components for an augmented DRM action.

    For a partial StepMerge action, position selection depends on the sampled
    proposal likelihood at *every* position.  The augmented latent action must
    therefore contain all sampled token proposals plus the retained ordered
    Plackett--Luce prefix.  This gives an exact, tractable score-function path
    without pretending that the selected-token mean used by normalized GRPO
    is a joint trajectory probability.

    When ``keep_count == 0`` the transition is a deterministic null action, so
    unused proposals and ordering are marginalized and all components are
    zero.  When every position is kept, ordering is unused and marginalized,
    leaving the sum of token-proposal log-probabilities.
    """

    if proposal_log_probs.ndim != 3:
        raise ValueError("proposal_log_probs must have shape [batch, positions, vocabulary]")
    if tokens.shape != proposal_log_probs.shape[:-1]:
        raise ValueError("tokens must match proposal batch and positions")
    if position_order.shape != tokens.shape:
        raise ValueError("position_order must have the same shape as tokens")
    if position_temperature <= 0:
        raise ValueError("position temperature must be positive")
    num_positions = tokens.shape[1]
    if not 0 <= keep_count <= num_positions:
        raise ValueError("keep_count is outside the position range")

    zeros = torch.zeros(
        tokens.shape[0],
        device=proposal_log_probs.device,
        dtype=proposal_log_probs.dtype,
    )
    if keep_count == 0:
        return zeros, zeros, zeros

    sampled_log_probs = proposal_log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    proposal_sum = sampled_log_probs.sum(dim=1)
    if keep_count == num_positions:
        return proposal_sum, proposal_sum, zeros

    position_mean = plackett_luce_log_prob(
        sampled_log_probs / position_temperature,
        position_order,
        keep_count,
    )
    position_sum = position_mean * keep_count
    return proposal_sum + position_sum, proposal_sum, position_sum


def latent_action_log_probs(
    logits: torch.Tensor,
    *,
    tokens: torch.Tensor,
    position_order: torch.Tensor,
    keep_count: int,
    mask_token_id: int,
    token_temperature: float,
    position_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute exact augmented-action scores directly from policy logits."""

    return latent_action_log_probs_from_log_probs(
        _policy_log_probs(
            logits,
            mask_token_id=mask_token_id,
            temperature=token_temperature,
        ),
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        position_temperature=position_temperature,
    )


def sum_latent_action_trajectory_log_probs(
    boundary_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Sum exact augmented-action scores over a complete sampled trajectory.

    Keeping this reduction explicit prevents a normalized per-boundary GRPO
    surrogate from being mislabeled as a joint trajectory likelihood. Every
    stochastic boundary must be present in the leading dimension; null actions
    are represented by an exact zero rather than by an omitted row.
    """

    if boundary_log_probs.ndim != 2:
        raise ValueError("boundary log probabilities must be [boundaries, batch]")
    if boundary_log_probs.shape[0] == 0 or boundary_log_probs.shape[1] == 0:
        raise ValueError("a trajectory needs at least one boundary and one row")
    if not bool(torch.isfinite(boundary_log_probs).all()):
        raise ValueError("boundary log probabilities must be finite")
    return boundary_log_probs.sum(dim=0)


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
    token_log_prob, position_log_prob, token_entropy, _ = action_log_probs_with_tokens(
        logits,
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        mask_token_id=mask_token_id,
        token_temperature=token_temperature,
        position_temperature=position_temperature,
    )
    return token_log_prob, position_log_prob, token_entropy


def action_log_probs_with_tokens(
    logits: torch.Tensor,
    *,
    tokens: torch.Tensor,
    position_order: torch.Tensor,
    keep_count: int,
    mask_token_id: int,
    token_temperature: float,
    position_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return trajectory summaries plus each sampled cell's log-probability.

    The per-cell values enable dense terminal correctness credit without
    changing sampling or the existing scalar mask-aware GRPO objective.
    """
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

    finite_log_probs = torch.where(torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs))
    probabilities = torch.where(torch.isfinite(log_probs), log_probs.exp(), torch.zeros_like(log_probs))
    token_entropy = -(probabilities * finite_log_probs).sum(dim=-1).mean(dim=1)
    return token_log_prob, position_log_prob, token_entropy, sampled_log_probs


def globally_normalized_token_policy_loss(
    selected_token_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    total_action_count: int,
) -> torch.Tensor:
    """Average an on-policy score-function loss over token actions globally.

    Ordinary DRM REINFORCE first averages the committed token log-probabilities
    inside each denoising boundary and then gives every recorded boundary equal
    weight.  DiPO/DAPO instead normalize their token-level surrogate by the
    total number of generated token actions.  This helper implements only that
    normalization choice; DRM's separately sampled position action remains a
    distinct policy term.

    ``total_action_count`` is deliberately supplied by the caller so multiple
    boundaries can contribute to one shared denominator without retaining all
    replay logits in accelerator memory.
    """
    if selected_token_log_probs.ndim != 2:
        raise ValueError(
            "selected token log-probabilities must have shape [batch, actions]"
        )
    if advantages.ndim != 1:
        raise ValueError("advantages must have shape [batch]")
    if selected_token_log_probs.shape[0] != advantages.shape[0]:
        raise ValueError("selected token log-probabilities and advantages disagree")
    if total_action_count <= 0:
        raise ValueError("total action count must be positive")
    if selected_token_log_probs.numel() > total_action_count:
        raise ValueError(
            "boundary action count cannot exceed the shared total action count"
        )
    return -(
        selected_token_log_probs
        * advantages.to(
            device=selected_token_log_probs.device,
            dtype=selected_token_log_probs.dtype,
        ).unsqueeze(1)
    ).sum() / total_action_count


def masked_selected_action_policy_loss(
    sampled_token_log_probs: torch.Tensor,
    position_order: torch.Tensor,
    *,
    keep_count: int,
    advantages: torch.Tensor,
    credit_mask: torch.Tensor,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Apply stopped trajectory credit only to selected allowed actions.

    This is the replay primitive needed by hinted masked-output curricula:
    revealed context and padding have ``credit_mask=False`` and therefore
    contribute neither loss nor normalization mass. Position-policy credit is
    intentionally absent because a revealed cell is not a sampled decision.
    """

    if sampled_token_log_probs.ndim != 2:
        raise ValueError("sampled token log-probabilities must be [batch, cells]")
    if position_order.shape != sampled_token_log_probs.shape:
        raise ValueError("position order must match sampled token log-probabilities")
    if credit_mask.shape != sampled_token_log_probs.shape or credit_mask.dtype != torch.bool:
        raise ValueError("credit mask must be boolean and action-aligned")
    if advantages.shape != (sampled_token_log_probs.shape[0],):
        raise ValueError("advantages must have shape [batch]")
    if not 0 <= keep_count <= sampled_token_log_probs.shape[1]:
        raise ValueError("keep count is outside the action sequence")
    if keep_count == 0:
        zero = sampled_token_log_probs.sum() * 0
        return zero, {
            "masked_policy_active_action_count": zero.detach(),
            "masked_policy_active_row_fraction": zero.detach(),
        }
    selected = position_order[:, :keep_count]
    selected_log_probs = sampled_token_log_probs.gather(1, selected)
    selected_credit = credit_mask.gather(1, selected)
    coefficients = advantages.detach().to(
        device=selected_log_probs.device,
        dtype=selected_log_probs.dtype,
    ).unsqueeze(1)
    active_count = selected_credit.sum()
    if bool(active_count):
        loss = -(
            selected_log_probs * coefficients
        )[selected_credit].mean()
    else:
        loss = sampled_token_log_probs.sum() * 0
    return loss, {
        "masked_policy_active_action_count": active_count.to(torch.float32).detach(),
        "masked_policy_active_row_fraction": selected_credit.any(dim=1)
        .to(torch.float32)
        .mean()
        .detach(),
    }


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
    latent_log_prob, latent_token_log_prob, latent_position_log_prob = latent_action_log_probs_from_log_probs(
        log_probs,
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        position_temperature=position_temperature,
    )
    return PolicyActions(
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        token_log_prob=token_log_prob,
        position_log_prob=position_log_prob,
        token_entropy=token_entropy,
        token_log_probs_by_value=log_probs,
        latent_action_log_prob=latent_log_prob,
        latent_token_proposal_log_prob=latent_token_log_prob,
        latent_position_prefix_log_prob=latent_position_log_prob,
    )


@torch.no_grad()
def sample_raster_actions(
    logits: torch.Tensor,
    *,
    keep_count: int,
    mask_token_id: int,
    token_temperature: float,
    generator: torch.Generator | None = None,
) -> PolicyActions:
    """Sample token values under a deterministic row-major position scaffold.

    This is the grid analogue of JustGRPO's autoregressive exploration order:
    the model still proposes tokens in parallel, but the schedule commits a
    fixed raster prefix rather than sampling a Plackett--Luce position action.
    The position likelihood is therefore exactly zero. Uncommitted proposals
    are marginalized and do not enter the exact latent-action likelihood.
    """

    if logits.ndim != 3:
        raise ValueError("raster-action logits must have shape [batch,cells,vocab]")
    num_positions = logits.shape[1]
    if not 0 <= keep_count <= num_positions:
        raise ValueError("keep_count is outside the raster position range")
    log_probs = _policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=token_temperature,
    )
    probabilities = log_probs.exp()
    tokens = torch.multinomial(
        probabilities.reshape(-1, probabilities.shape[-1]),
        num_samples=1,
        replacement=True,
        generator=generator,
    ).reshape(*logits.shape[:-1])
    sampled_log_probs = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    position_order = torch.arange(num_positions, device=logits.device, dtype=torch.long).expand(logits.shape[0], -1)
    zeros = sampled_log_probs.new_zeros(logits.shape[0])
    if keep_count:
        selected = sampled_log_probs[:, :keep_count]
        token_log_prob = selected.mean(dim=1)
        latent_token_log_prob = selected.sum(dim=1)
    else:
        token_log_prob = zeros
        latent_token_log_prob = zeros
    finite_log_probs = torch.where(torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs))
    token_entropy = (
        -(torch.where(torch.isfinite(log_probs), probabilities, torch.zeros_like(probabilities)) * finite_log_probs)
        .sum(dim=-1)
        .mean(dim=1)
    )
    return PolicyActions(
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        token_log_prob=token_log_prob,
        position_log_prob=zeros,
        token_entropy=token_entropy,
        token_log_probs_by_value=log_probs,
        latent_action_log_prob=latent_token_log_prob,
        latent_token_proposal_log_prob=latent_token_log_prob,
        latent_position_prefix_log_prob=zeros,
    )


@torch.no_grad()
def greedy_actions(
    logits: torch.Tensor,
    *,
    keep_count: int,
    mask_token_id: int,
    token_temperature: float,
    position_temperature: float,
) -> PolicyActions:
    """Construct a deterministic token/position action without RNG draws."""

    log_probs = _policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=token_temperature,
    )
    tokens = log_probs.argmax(dim=-1)
    sampled_log_probs = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    position_order = torch.argsort(
        sampled_log_probs / position_temperature,
        dim=1,
        descending=True,
        stable=True,
    )
    token_log_prob, position_log_prob, token_entropy = action_log_probs(
        logits,
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        mask_token_id=mask_token_id,
        token_temperature=token_temperature,
        position_temperature=position_temperature,
    )
    latent_log_prob, latent_token_log_prob, latent_position_log_prob = latent_action_log_probs_from_log_probs(
        log_probs,
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        position_temperature=position_temperature,
    )
    return PolicyActions(
        tokens=tokens,
        position_order=position_order,
        keep_count=keep_count,
        token_log_prob=token_log_prob,
        position_log_prob=position_log_prob,
        token_entropy=token_entropy,
        token_log_probs_by_value=log_probs,
        latent_action_log_prob=latent_log_prob,
        latent_token_proposal_log_prob=latent_token_log_prob,
        latent_position_prefix_log_prob=latent_position_log_prob,
    )


def apply_position_action(
    tokens: torch.Tensor,
    position_order: torch.Tensor,
    *,
    keep_count: int | torch.Tensor,
    mask_token_id: int,
) -> torch.Tensor:
    """Commit the selected positions and remask every other position."""
    if tokens.shape != position_order.shape:
        raise ValueError("tokens and position_order must have identical shapes")
    keep_counts = torch.as_tensor(
        keep_count,
        device=tokens.device,
        dtype=torch.long,
    )
    if keep_counts.ndim == 0:
        keep_counts = keep_counts.expand(tokens.shape[0])
    if keep_counts.shape != (tokens.shape[0],):
        raise ValueError("keep_count must be scalar or [batch]")
    if bool((keep_counts < 0).any()) or bool((keep_counts > tokens.shape[1]).any()):
        raise ValueError("keep_count is outside the position range")
    if bool((keep_counts == tokens.shape[1]).all()):
        return tokens.clone()

    output = torch.full_like(tokens, mask_token_id)
    ranks = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
    selected = ranks < keep_counts.unsqueeze(1)
    ordered_tokens = tokens.gather(1, position_order)
    selected_tokens = torch.where(
        selected,
        ordered_tokens,
        torch.full_like(ordered_tokens, mask_token_id),
    )
    output.scatter_(1, position_order, selected_tokens)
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
    exact_mode: str = "decoded",
    decoded_exact_bonus_weight: float = 0.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Score ARC canvases using the same rectangle decoder as evaluation.

    ``decoded`` anchors the evaluator's EOS/PAD crop at the augmented target
    origin.  This is exactly ``evaluators.arc._crop`` for ordinary top-left
    evaluation examples and its translation-equivariant analogue for online
    training views.  ``strict`` additionally forbids otherwise ignored color
    emissions outside the decoded board and is retained only as a diagnostic.
    """
    if exact_mode not in {"decoded", "strict", "content_only"}:
        raise ValueError(
            "ARC exact mode must be decoded, strict, or content_only"
        )
    if not math.isfinite(decoded_exact_bonus_weight) or decoded_exact_bonus_weight < 0:
        raise ValueError("decoded exact bonus weight must be finite and nonnegative")
    if predictions.shape != labels.shape or predictions.ndim != 2:
        raise ValueError("predictions and labels must have shape [batch, sequence]")
    if predictions.shape[1] != grid_size * grid_size:
        raise ValueError("sequence length does not match grid_size squared")

    valid_examples = (labels != IGNORE_LABEL_ID).any(dim=1)
    safe_labels = torch.where(labels == IGNORE_LABEL_ID, 0, labels)
    content_exact = (
        (predictions == safe_labels) | (labels == IGNORE_LABEL_ID)
    ).all(dim=1) & valid_examples

    pred_canvas = predictions.reshape(-1, grid_size, grid_size)
    label_canvas = safe_labels.reshape(-1, grid_size, grid_size)
    pred_cells = (pred_canvas >= 2) & (pred_canvas <= 11)
    label_cells = (label_canvas >= 2) & (label_canvas <= 11)

    batch_size = predictions.shape[0]
    # Locate the translated target origin and shape without crossing the
    # Python/scalar boundary. ARC output labels occupy one dense rectangle.
    row_coordinates = torch.arange(
        grid_size, device=predictions.device, dtype=torch.long
    ).reshape(1, grid_size, 1)
    column_coordinates = torch.arange(
        grid_size, device=predictions.device, dtype=torch.long
    ).reshape(1, 1, grid_size)
    minimum_row = row_coordinates.expand_as(label_cells).masked_fill(
        ~label_cells, grid_size
    ).amin(dim=(1, 2))
    minimum_column = column_coordinates.expand_as(label_cells).masked_fill(
        ~label_cells, grid_size
    ).amin(dim=(1, 2))
    maximum_row = row_coordinates.expand_as(label_cells).masked_fill(
        ~label_cells, -1
    ).amax(dim=(1, 2))
    maximum_column = column_coordinates.expand_as(label_cells).masked_fill(
        ~label_cells, -1
    ).amax(dim=(1, 2))
    target_height = maximum_row - minimum_row + 1
    target_width = maximum_column - minimum_column + 1
    target_region = (
        (row_coordinates >= minimum_row.reshape(-1, 1, 1))
        & (row_coordinates <= maximum_row.reshape(-1, 1, 1))
        & (column_coordinates >= minimum_column.reshape(-1, 1, 1))
        & (column_coordinates <= maximum_column.reshape(-1, 1, 1))
        & valid_examples.reshape(-1, 1, 1)
    )
    target_area = target_region.sum(dim=(1, 2)).clamp_min(1)
    region_equal = pred_canvas == label_canvas
    cell_accuracy = (
        (region_equal & target_region).sum(dim=(1, 2)).to(torch.float32)
        / target_area.to(torch.float32)
    )
    invalid_fraction = (
        (pred_cells & ~target_region).sum(dim=(1, 2)).to(torch.float32)
        / target_area.to(torch.float32)
    ).clamp(max=1.0)
    region_exact = (region_equal | ~target_region).all(dim=(1, 2)) & valid_examples

    # Translate each prediction's known augmented-output origin to (0, 0),
    # padding anything beyond the latent canvas with false. For every row, the
    # leading run of color tokens is its admissible width; the cumulative
    # minimum across rows is exactly the evaluator's shrinking width limit.
    relative_rows = torch.arange(
        grid_size, device=predictions.device, dtype=torch.long
    ).reshape(1, grid_size, 1)
    relative_columns = torch.arange(
        grid_size, device=predictions.device, dtype=torch.long
    ).reshape(1, 1, grid_size)
    absolute_rows = minimum_row.reshape(-1, 1, 1) + relative_rows
    absolute_columns = minimum_column.reshape(-1, 1, 1) + relative_columns
    inside_canvas = (absolute_rows < grid_size) & (absolute_columns < grid_size)
    batch_coordinates = torch.arange(
        batch_size, device=predictions.device, dtype=torch.long
    ).reshape(-1, 1, 1)
    shifted_color_cells = pred_cells[
        batch_coordinates,
        absolute_rows.clamp(min=0, max=grid_size - 1),
        absolute_columns.clamp(min=0, max=grid_size - 1),
    ] & inside_canvas
    leading_width = shifted_color_cells.to(torch.long).cumprod(dim=2).sum(dim=2)
    admissible_width = leading_width.cummin(dim=1).values
    heights = torch.arange(
        1, grid_size + 1, device=predictions.device, dtype=torch.long
    ).reshape(1, -1)
    areas = admissible_width * heights
    best_height_index = areas.argmax(dim=1)
    decoded_height = best_height_index + 1
    decoded_width = admissible_width.gather(
        1, best_height_index.reshape(-1, 1)
    ).squeeze(1)
    shape_match = (
        valid_examples
        & (decoded_height == target_height)
        & (decoded_width == target_width)
    )
    dimensions = shape_match.to(torch.float32)
    decoded_exact = shape_match & region_exact

    strict_exact = decoded_exact & invalid_fraction.eq(0)
    exact = {
        "decoded": decoded_exact,
        "strict": strict_exact,
        "content_only": content_exact,
    }[exact_mode]

    reward = (
        exact_weight * exact.to(torch.float32)
        + decoded_exact_bonus_weight * decoded_exact.to(torch.float32)
        + dimension_weight * dimensions
        + cell_weight * cell_accuracy
        - invalid_weight * invalid_fraction
    )
    reward = torch.where(valid_examples, reward, torch.zeros_like(reward))
    return reward, {
        "exact": exact.to(torch.float32),
        "content_exact_without_shape": content_exact.to(torch.float32),
        "decoded_exact": decoded_exact.to(torch.float32),
        "decoded_exact_bonus": (
            decoded_exact_bonus_weight * decoded_exact.to(torch.float32)
        ),
        "strict_exact": strict_exact.to(torch.float32),
        "dimensions": dimensions,
        "cell_accuracy": cell_accuracy,
        "invalid_fraction": invalid_fraction,
    }


def arc_candidate_consensus_utility(
    predictions: torch.Tensor,
    *,
    group_size: int,
    grid_size: int = 30,
    minimum_color_token: int = 2,
    maximum_color_token: int = 11,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Label-free, padding-safe consensus utility for ARC candidate groups.

    Each prediction is cropped to the bounding box of its emitted color
    tokens, removing the arbitrary translation and the shared 30x30 padding.
    Same-shape siblings receive ``0.5 + 0.5 * cell_agreement``; different
    shapes, blank predictions, and self-pairs receive zero.  The per-candidate
    utility is the mean over its real siblings.  This is suitable for a
    C-GRPO feasibility diagnostic, not yet a licensed training reward: ARC
    backgrounds can still dominate cell agreement inside the predicted box.
    """

    if not isinstance(grid_size, int) or isinstance(grid_size, bool) or grid_size <= 0:
        raise ValueError("grid_size must be a positive integer")
    if predictions.ndim != 2 or predictions.shape[1] != grid_size * grid_size:
        raise ValueError("predictions must have shape [batch, grid_size squared]")
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 1:
        raise ValueError("consensus group_size must be an integer greater than one")
    if predictions.shape[0] % group_size:
        raise ValueError("consensus candidates must form complete groups")
    if minimum_color_token < 0 or maximum_color_token < minimum_color_token:
        raise ValueError("color-token range is invalid")
    if bool(
        ((predictions < 0) | (predictions > maximum_color_token)).any()
    ):
        raise ValueError("predictions contain tokens outside the ARC canvas range")

    canvases = predictions.detach().reshape(-1, grid_size, grid_size)
    utilities = torch.zeros(
        canvases.shape[0], dtype=torch.float32, device=canvases.device
    )
    candidate_has_exact_sibling = torch.zeros_like(utilities)
    candidate_exact_sibling_count = torch.zeros_like(utilities)
    ordered_pair_shape_match: list[torch.Tensor] = []
    ordered_pair_cell_agreement: list[torch.Tensor] = []
    ordered_pair_exact: list[torch.Tensor] = []

    for group_start in range(0, canvases.shape[0], group_size):
        crops: list[torch.Tensor | None] = []
        for canvas in canvases[group_start : group_start + group_size]:
            colored = (canvas >= minimum_color_token) & (
                canvas <= maximum_color_token
            )
            positions = torch.nonzero(colored, as_tuple=False)
            if positions.numel() == 0:
                crops.append(None)
                continue
            lower = positions.amin(dim=0)
            upper = positions.amax(dim=0) + 1
            crops.append(
                canvas[
                    int(lower[0].item()) : int(upper[0].item()),
                    int(lower[1].item()) : int(upper[1].item()),
                ]
            )

        for local_i, crop_i in enumerate(crops):
            sibling_utility = []
            exact_sibling = False
            exact_sibling_count = 0
            for local_j, crop_j in enumerate(crops):
                if local_i == local_j:
                    continue
                shape_match = (
                    crop_i is not None
                    and crop_j is not None
                    and crop_i.shape == crop_j.shape
                )
                shape_value = utilities.new_tensor(float(shape_match))
                ordered_pair_shape_match.append(shape_value)
                if shape_match:
                    assert crop_i is not None and crop_j is not None
                    agreement = (crop_i == crop_j).to(torch.float32).mean()
                    exact = bool(torch.equal(crop_i, crop_j))
                    pair_utility = 0.5 + 0.5 * agreement
                    exact_sibling = exact_sibling or exact
                    exact_sibling_count += int(exact)
                else:
                    agreement = utilities.new_zeros(())
                    exact = False
                    pair_utility = utilities.new_zeros(())
                ordered_pair_cell_agreement.append(agreement)
                ordered_pair_exact.append(utilities.new_tensor(float(exact)))
                sibling_utility.append(pair_utility)
            row = group_start + local_i
            utilities[row] = torch.stack(sibling_utility).mean()
            candidate_has_exact_sibling[row] = float(exact_sibling)
            candidate_exact_sibling_count[row] = float(exact_sibling_count)

    return utilities, {
        "consensus_utility": utilities.detach(),
        "consensus_candidate_exact_sibling": candidate_has_exact_sibling.detach(),
        "consensus_candidate_exact_sibling_count": (
            candidate_exact_sibling_count.detach()
        ),
        "consensus_pair_shape_match": torch.stack(ordered_pair_shape_match).detach(),
        "consensus_pair_cell_agreement": torch.stack(
            ordered_pair_cell_agreement
        ).detach(),
        "consensus_pair_exact": torch.stack(ordered_pair_exact).detach(),
    }


def retained_cell_correctness_reward(
    retained_tokens: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask_token_id: int,
    invalid_weight: float = 0.25,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Score the cells selected by a revocable remasking action.

    This is a support-only training reward for a label-free scheduler head.  A
    cell contributes only after the scheduler retains it; still-masked cells
    are excluded.  Correct retained values receive positive credit, while
    selections outside the target canvas receive an explicit penalty.  The
    denominator is the number of retained cells so differently sized ARC
    outputs remain comparable.
    """

    if retained_tokens.shape != labels.shape or retained_tokens.ndim != 2:
        raise ValueError("retained tokens and labels must be matching matrices")
    if not isinstance(mask_token_id, int) or mask_token_id < 0:
        raise ValueError("mask token id must be a nonnegative integer")
    if not math.isfinite(invalid_weight) or invalid_weight < 0:
        raise ValueError("invalid retained-cell weight must be finite and nonnegative")

    retained = retained_tokens.ne(mask_token_id)
    valid = labels.ne(IGNORE_LABEL_ID)
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))
    correct = retained & valid & retained_tokens.eq(safe_labels)
    invalid = retained & ~valid
    retained_count = retained.sum(dim=1)
    denominator = retained_count.clamp_min(1).to(torch.float32)
    correct_fraction = correct.sum(dim=1).to(torch.float32) / denominator
    invalid_fraction = invalid.sum(dim=1).to(torch.float32) / denominator
    reward = correct_fraction - float(invalid_weight) * invalid_fraction
    active = retained_count.gt(0)
    reward = torch.where(active, reward, torch.zeros_like(reward))
    return reward, {
        "correct_fraction": correct_fraction,
        "invalid_fraction": invalid_fraction,
        "retained_count": retained_count.to(torch.float32),
        "active": active.to(torch.float32),
    }


def self_aware_scheduler_reward(
    logits: torch.Tensor,
    labels: torch.Tensor,
    position_order: torch.Tensor,
    *,
    keep_count: int | torch.Tensor,
    mask_token_id: int,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Score a scheduler action with the frozen denoiser's target likelihood.

    This is the block/revocable DRM analogue of Self-Aware Scheduling's dense
    path reward.  The scheduler chooses an ordered retained prefix, then the
    frozen solver supplies the log probability of the support target at those
    selected cells.  ARC's ignored canvas exterior is represented by token
    zero for this score: selecting a nonzero proposal outside the target
    canvas should not become an unpenalized scheduler action.

    The returned reward is the mean selected-cell log probability at one
    boundary.  Callers may sum it over the fixed denoising horizon to construct
    a trajectory return before group-relative normalization.  Empty actions
    receive zero and are reported inactive.
    """

    if logits.ndim != 3:
        raise ValueError("self-aware scheduler logits must be [batch, cells, vocab]")
    if labels.shape != logits.shape[:2] or position_order.shape != labels.shape:
        raise ValueError("self-aware scheduler labels/order must match logits")
    if position_order.dtype != torch.long:
        raise ValueError("self-aware scheduler order must contain integer indices")
    expected = torch.arange(
        labels.shape[1], device=position_order.device
    ).expand_as(position_order)
    if not torch.equal(position_order.sort(dim=1).values, expected):
        raise ValueError("self-aware scheduler order must be a permutation")

    keep_counts = torch.as_tensor(
        keep_count,
        device=logits.device,
        dtype=torch.long,
    )
    if keep_counts.ndim == 0:
        keep_counts = keep_counts.expand(logits.shape[0])
    if keep_counts.shape != (logits.shape[0],):
        raise ValueError("self-aware scheduler keep count must be scalar or [batch]")
    if bool((keep_counts < 0).any()) or bool((keep_counts > logits.shape[1]).any()):
        raise ValueError("self-aware scheduler keep count is outside the cell range")

    safe_labels = torch.where(labels == IGNORE_LABEL_ID, 0, labels)
    if bool((safe_labels < 0).any()) or bool((safe_labels >= logits.shape[-1]).any()):
        raise ValueError("self-aware scheduler labels are outside the vocabulary")
    log_probs = policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=1.0,
    )
    target_log_probs = log_probs.gather(
        -1, safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    ordered_target_log_probs = target_log_probs.gather(1, position_order)
    selected = torch.arange(
        logits.shape[1], device=logits.device
    ).unsqueeze(0) < keep_counts.unsqueeze(1)
    selected_count = selected.sum(dim=1)
    reward = torch.where(
        selected_count.gt(0),
        (ordered_target_log_probs * selected).sum(dim=1)
        / selected_count.clamp_min(1).to(torch.float32),
        torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32),
    )
    selected_target_accuracy = torch.where(
        selected_count.gt(0),
        (
            log_probs.argmax(dim=-1)
            .eq(safe_labels)
            .gather(1, position_order)
            & selected
        ).sum(dim=1).to(torch.float32)
        / selected_count.clamp_min(1).to(torch.float32),
        torch.zeros_like(reward),
    )
    return reward, {
        "mean_target_log_prob": reward,
        "selected_target_accuracy": selected_target_accuracy,
        "selected_count": selected_count.to(torch.float32),
        "active": selected_count.gt(0).to(torch.float32),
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


def denoising_process_reward_advantages(
    outcome_advantages: torch.Tensor,
    base_exact: torch.Tensor,
    suffix_exact: torch.Tensor,
    *,
    group_size: int,
    coefficient: float = 1.0,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Up-weight positive GRPO advantages with cached-suffix DPR.

    This is the ARC/DRM form of Xie et al.'s denoising process reward.  The
    standard rollout group estimates success from the fully masked initial
    state. Fresh continuations from one cached intermediate state estimate
    later-state success. Their difference is added only where the binary exact
    outcome has positive mean-centered advantage. This remains the paper's
    correctness gate even when ``outcome_advantages`` is DRM's stronger shaped
    ARC advantage, preventing a wrong but high-cell-accuracy rollout from
    receiving process credit.
    """

    if outcome_advantages.ndim != 1 or base_exact.shape != outcome_advantages.shape:
        raise ValueError("outcome advantages and base exactness must be aligned vectors")
    if suffix_exact.ndim != 2 or suffix_exact.shape[0] != base_exact.shape[0]:
        raise ValueError("suffix exactness must have shape [rollouts, branches]")
    if group_size <= 1 or base_exact.numel() % group_size:
        raise ValueError("DPR rollouts must form complete nontrivial groups")
    if suffix_exact.shape[1] <= 1:
        raise ValueError("DPR requires multiple suffix branches")
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("DPR coefficient must be finite and nonnegative")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("DPR epsilon must be finite and positive")

    advantages = outcome_advantages.to(torch.float32)
    exact = base_exact.to(torch.float32)
    suffix = suffix_exact.to(torch.float32)
    if not bool(torch.isfinite(advantages).all()):
        raise ValueError("outcome advantages must be finite")
    if bool(((exact < 0) | (exact > 1)).any()) or bool(
        ((suffix < 0) | (suffix > 1)).any()
    ):
        raise ValueError("DPR exactness values must be in [0, 1]")

    baseline = exact.reshape(-1, group_size).mean(dim=1, keepdim=True)
    baseline = baseline.expand(-1, group_size).reshape_as(exact)
    process_success = suffix.mean(dim=1)
    process_reward = process_success - baseline
    exact_outcome_advantage = exact - baseline
    positive_outcome = exact_outcome_advantage > 0
    gated_process_reward = torch.where(
        positive_outcome,
        coefficient * process_reward,
        torch.zeros_like(process_reward),
    )
    total_advantage = advantages + gated_process_reward
    active_groups = (
        total_advantage.reshape(-1, group_size).std(dim=1, correction=0)
        > epsilon
    )
    return total_advantage, active_groups, {
        "dpr_baseline_success": baseline,
        "dpr_process_success": process_success,
        "dpr_process_reward": process_reward,
        "dpr_exact_outcome_advantage": exact_outcome_advantage,
        "dpr_gated_process_reward": gated_process_reward,
        "dpr_positive_outcome": positive_outcome.to(torch.float32),
        "dpr_total_advantage": total_advantage,
        "dpr_active_group": active_groups.to(torch.float32),
    }


def grouped_credit_coefficient_rank_metrics(
    coefficients: torch.Tensor,
    valid_actions: torch.Tensor,
    *,
    group_size: int,
    epsilon: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Measure within-group action-credit diversity without backpropagation.

    Rows are trajectories and columns are aligned actions. Nonzero rows are
    L2-normalized first, so the spectrum measures differences in *where*
    credit is assigned rather than reward magnitude. This is coefficient rank,
    not the parameter-gradient rank measured by GRPO rank-collapse work.
    """

    if coefficients.ndim != 2 or valid_actions.shape != coefficients.shape:
        raise ValueError("credit coefficients and valid actions must be [N, A]")
    if valid_actions.dtype != torch.bool:
        raise ValueError("credit valid-action mask must be boolean")
    if group_size <= 1 or coefficients.shape[0] % group_size:
        raise ValueError("credit rows must contain complete groups of size > 1")
    if coefficients.shape[1] == 0:
        raise ValueError("credit coefficient matrix must contain an action")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("credit rank epsilon must be finite and positive")

    values = coefficients.detach().to(device="cpu", dtype=torch.float32)
    valid = valid_actions.detach().to(device="cpu")
    if bool((valid & ~torch.isfinite(values)).any()):
        raise ValueError("valid credit coefficients must be finite")
    values = torch.where(valid, values, torch.zeros_like(values))
    row_norm = values.square().sum(dim=1, keepdim=True).sqrt()
    values = torch.where(
        row_norm > epsilon,
        values / row_norm.clamp_min(epsilon),
        torch.zeros_like(values),
    )
    groups = values.reshape(-1, group_size, values.shape[1])

    effective_ranks = []
    stable_ranks = []
    outside_top2 = []
    nonzero_groups = []
    for matrix in groups:
        singular = torch.linalg.svdvals(matrix)
        energy = singular.square()
        energy_sum = energy.sum()
        nonzero = energy_sum > epsilon
        nonzero_groups.append(nonzero.to(torch.float32))
        if bool(nonzero):
            probability = singular / singular.sum().clamp_min(epsilon)
            entropy = -(
                probability
                * torch.where(
                    probability > 0,
                    probability.clamp_min(epsilon).log(),
                    torch.zeros_like(probability),
                )
            ).sum()
            effective_ranks.append(entropy.exp())
            stable_ranks.append(energy_sum / energy[0].clamp_min(epsilon))
            outside_top2.append(
                energy[2:].sum() / energy_sum.clamp_min(epsilon)
            )
        else:
            zero = energy_sum.new_zeros(())
            effective_ranks.append(zero)
            stable_ranks.append(zero)
            outside_top2.append(zero)

    active = (values != 0) & valid
    return {
        "effective_rank": torch.stack(effective_ranks).mean(),
        "stable_rank": torch.stack(stable_ranks).mean(),
        "energy_outside_top2": torch.stack(outside_top2).mean(),
        "active_action_fraction": (
            active.sum().to(torch.float32)
            / valid.sum().clamp_min(1).to(torch.float32)
        ),
        "nonzero_group_fraction": torch.stack(nonzero_groups).mean(),
        "valid_action_fraction": valid.to(torch.float32).mean(),
    }


def decoupled_group_reward_advantages(
    reward_components: torch.Tensor,
    *,
    group_size: int,
    component_weights: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """LightningRL per-reward normalization followed by batch normalization.

    Each reward channel is independently standardized within a prompt's
    rollout group. The standardized channels are summed, then standardized a
    second time across the complete rollout batch, matching LightningRL Eqs.
    5--7. Constant channels contribute zero instead of numerical noise.
    """

    if reward_components.ndim != 2:
        raise ValueError("reward components must have shape [rollouts, components]")
    if group_size <= 1 or reward_components.shape[0] % group_size:
        raise ValueError("reward rows must be divisible into nontrivial groups")
    if reward_components.shape[1] == 0:
        raise ValueError("at least one reward component is required")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("decoupled reward epsilon must be finite and positive")

    rewards = reward_components.to(torch.float32)
    if not bool(torch.isfinite(rewards).all()):
        raise ValueError("reward components must be finite")
    if component_weights is None:
        weights = torch.ones(
            rewards.shape[1], device=rewards.device, dtype=torch.float32
        )
    else:
        if component_weights.shape != (rewards.shape[1],):
            raise ValueError("component weights must match the reward channels")
        weights = component_weights.to(device=rewards.device, dtype=torch.float32)
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError("component weights must be finite and nonnegative")

    grouped = rewards.reshape(-1, group_size, rewards.shape[1])
    means = grouped.mean(dim=1, keepdim=True)
    stds = grouped.std(dim=1, correction=0, keepdim=True)
    active_components = stds > float(epsilon)
    normalized = torch.where(
        active_components,
        (grouped - means) / stds.clamp_min(float(epsilon)),
        torch.zeros_like(grouped),
    )
    composite = (normalized * weights.view(1, 1, -1)).sum(dim=-1).reshape(-1)
    batch_mean = composite.mean()
    batch_std = composite.std(correction=0)
    advantages = torch.where(
        batch_std > float(epsilon),
        (composite - batch_mean) / batch_std.clamp_min(float(epsilon)),
        torch.zeros_like(composite),
    )
    active_groups = active_components.squeeze(1).any(dim=-1)
    return advantages, active_groups, {
        "lightning_component_mean": means.squeeze(1).detach(),
        "lightning_component_std": stds.squeeze(1).detach(),
        "lightning_component_active": active_components.squeeze(1).detach(),
        "lightning_composite_pre_global": composite.detach(),
        "lightning_composite_batch_mean": batch_mean.detach(),
        "lightning_composite_batch_std": batch_std.detach(),
    }


def correct_trajectory_token_nll(
    selected_token_log_probs: torch.Tensor,
    selected_valid: torch.Tensor,
    correct_trajectories: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense self-imitation NLL over actions from verifier-correct rollouts."""

    if selected_token_log_probs.ndim != 2:
        raise ValueError("selected token log probabilities must be [batch, actions]")
    if selected_valid.shape != selected_token_log_probs.shape:
        raise ValueError("selected validity must match selected token log probabilities")
    if selected_valid.dtype != torch.bool:
        raise ValueError("selected validity must be boolean")
    if correct_trajectories.shape != (selected_token_log_probs.shape[0],):
        raise ValueError("correct trajectory mask must have shape [batch]")
    if correct_trajectories.dtype != torch.bool:
        raise ValueError("correct trajectory mask must be boolean")
    if not bool(torch.isfinite(selected_token_log_probs).all()):
        raise ValueError("selected token log probabilities must be finite")

    anchored = selected_valid & correct_trajectories.unsqueeze(1)
    action_count = anchored.sum()
    if bool(action_count > 0):
        loss = -selected_token_log_probs[anchored].mean()
    else:
        loss = selected_token_log_probs.sum() * 0.0
    return loss, action_count


def wd1_weighted_log_likelihood_loss(
    sequence_scores: torch.Tensor,
    rewards: torch.Tensor,
    *,
    group_size: int,
    temperature: float = 1.0,
    normalization: str = "global",
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Ratio-free wd1 positive guidance plus negative-sample unlearning.

    Rewards are centered within each rollout group. The paper and released
    implementation normalize the positive and negative exponential weights
    over the complete rollout batch (``global``). ``group`` retains the same
    objective but normalizes separately per ARC puzzle, preventing unrelated
    tasks from competing for a fixed weight budget.
    """

    if sequence_scores.ndim != 1 or rewards.shape != sequence_scores.shape:
        raise ValueError("wd1 sequence scores and rewards must be matching vectors")
    if group_size <= 1 or sequence_scores.numel() % group_size:
        raise ValueError("wd1 rows must be divisible into rollout groups")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("wd1 temperature must be finite and positive")
    if normalization not in {"global", "group"}:
        raise ValueError(f"unknown wd1 weight normalization: {normalization}")
    if not bool(torch.isfinite(sequence_scores).all()) or not bool(torch.isfinite(rewards).all()):
        raise ValueError("wd1 scores and rewards must be finite")

    grouped_rewards = rewards.reshape(-1, group_size)
    advantages = grouped_rewards - grouped_rewards.mean(dim=1, keepdim=True)
    scaled = float(temperature) * advantages
    if normalization == "global":
        positive_weights = torch.softmax(scaled.reshape(-1), dim=0)
        negative_weights = torch.softmax(-scaled.reshape(-1), dim=0)
        loss = ((negative_weights - positive_weights) * sequence_scores).sum()
    else:
        positive_grouped = torch.softmax(scaled, dim=1)
        negative_grouped = torch.softmax(-scaled, dim=1)
        grouped_scores = sequence_scores.reshape_as(grouped_rewards)
        loss = ((negative_grouped - positive_grouped) * grouped_scores).sum(dim=1).mean()
        positive_weights = positive_grouped.reshape(-1)
        negative_weights = negative_grouped.reshape(-1)
    return loss, {
        "wd1_advantages": advantages.reshape(-1).detach(),
        "wd1_positive_weights": positive_weights.detach(),
        "wd1_negative_weights": negative_weights.detach(),
        "wd1_weight_difference": (positive_weights - negative_weights).detach(),
    }


def gempo_weighted_log_likelihood_loss(
    sequence_scores: torch.Tensor,
    rewards: torch.Tensor,
    *,
    group_size: int,
    temperature: float = 1.0,
    negative_floor: float = 0.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """GeMPO linear signed-measure matching over each rollout group.

    For every ARC prompt, solve the empirical normalizer ``nu`` such that
    ``sum(max((reward - nu) / temperature, negative_floor)) == 1``.
    A zero floor is GeMPO-Linear; a negative floor actively repels the policy
    from low-reward completions while retaining unit signed mass.
    """

    if sequence_scores.ndim != 1 or rewards.shape != sequence_scores.shape:
        raise ValueError("GeMPO sequence scores and rewards must be matching vectors")
    if group_size <= 1 or sequence_scores.numel() % group_size:
        raise ValueError("GeMPO rows must be divisible into rollout groups")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("GeMPO temperature must be finite and positive")
    if not math.isfinite(negative_floor) or negative_floor > 0:
        raise ValueError("GeMPO negative floor must be finite and nonpositive")
    if not bool(torch.isfinite(sequence_scores).all()) or not bool(torch.isfinite(rewards).all()):
        raise ValueError("GeMPO scores and rewards must be finite")

    grouped_rewards = rewards.detach().to(torch.float32).reshape(-1, group_size)
    # Bisection is cheap at ARC group sizes and handles both the nonnegative
    # simplex projection and signed lower-floor variants without active-set
    # edge cases. The brackets strictly contain the unit-mass solution.
    span = float(temperature) * (2.0 + group_size * abs(float(negative_floor)))
    low = grouped_rewards.min(dim=1, keepdim=True).values - span
    high = (
        grouped_rewards.max(dim=1, keepdim=True).values
        - float(temperature) * float(negative_floor)
        + float(temperature)
    )
    for _ in range(64):
        midpoint = (low + high) * 0.5
        weights = torch.clamp(
            (grouped_rewards - midpoint) / float(temperature),
            min=float(negative_floor),
        )
        too_much_mass = weights.sum(dim=1, keepdim=True) > 1.0
        low = torch.where(too_much_mass, midpoint, low)
        high = torch.where(too_much_mass, high, midpoint)
    normalizer = (low + high) * 0.5
    weights = torch.clamp(
        (grouped_rewards - normalizer) / float(temperature),
        min=float(negative_floor),
    )
    if not bool(torch.allclose(
        weights.sum(dim=1), torch.ones(weights.shape[0], device=weights.device),
        atol=2e-5, rtol=2e-5,
    )):
        raise RuntimeError("GeMPO signed group weights failed unit-mass normalization")
    grouped_scores = sequence_scores.reshape_as(grouped_rewards)
    loss = -(weights.to(grouped_scores.dtype) * grouped_scores).sum(dim=1).mean()
    return loss, {
        "gempo_weights": weights.detach(),
        "gempo_normalizer": normalizer.detach(),
        "gempo_negative_mass": (-weights.clamp_max(0)).sum(dim=1).detach(),
        "gempo_positive_mass": weights.clamp_min(0).sum(dim=1).detach(),
        "gempo_negative_fraction": weights.lt(0).to(torch.float32).mean(dim=1).detach(),
    }


def transform_augmented_group_advantages(
    rewards: torch.Tensor,
    *,
    prompt_count: int,
    augmentation_views: int,
    group_size: int,
    normalization: str = "group_std",
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Pool equivalent transformed prompts into one TA-GRPO reward group.

    Rows are ordered by prompt, transformed view, and rollout candidate. In
    contrast to :func:`generalized_view_advantages`, this estimator never
    couples arbitrary candidate indices across independently sampled views.
    Every one of the ``augmentation_views * group_size`` samples instead uses
    the same pooled reward baseline, matching TA-GRPO's joint-normalization
    Equation (3). This helper does not implement Equation (4)'s likelihood
    anchoring to the untransformed prompt; the DRM caller replays each action
    in its generated symmetry frame.

    ``group_std`` is the paper's ordinary GRPO normalization. ``center_only``
    removes the per-prompt standard-deviation division (Dr. GRPO); for fixed
    group size it is proportional to the REINFORCE leave-one-out estimator.
    """

    expected = prompt_count * augmentation_views * group_size
    if rewards.ndim != 1 or rewards.numel() != expected:
        raise ValueError(f"expected {expected} flat rewards, found {rewards.shape}")
    if prompt_count <= 0 or augmentation_views <= 1 or group_size <= 1:
        raise ValueError("TA-GRPO requires positive prompts and views/group > 1")
    if normalization not in {"group_std", "center_only"}:
        raise ValueError(f"unknown TA-GRPO normalization: {normalization}")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("TA-GRPO epsilon must be finite and positive")

    samples_per_prompt = augmentation_views * group_size
    pooled = rewards.reshape(prompt_count, samples_per_prompt)
    mean = pooled.mean(dim=1, keepdim=True)
    centered = pooled - mean
    std = pooled.std(dim=1, correction=0, keepdim=True)
    active = std.squeeze(1) > epsilon
    if normalization == "group_std":
        advantages = torch.where(
            std > epsilon,
            centered / std.clamp_min(epsilon),
            torch.zeros_like(centered),
        )
    else:
        advantages = torch.where(active[:, None], centered, torch.zeros_like(centered))
    zero_gradient_view_groups = (
        rewards.reshape(prompt_count, augmentation_views, group_size).std(dim=2, correction=0).le(epsilon)
    )
    return (
        advantages.reshape_as(rewards),
        active,
        {
            "ta_group_mean_reward": mean.squeeze(1).detach(),
            "ta_group_reward_std": std.squeeze(1).detach(),
            "ta_active_prompt": active.to(torch.float32).detach(),
            "ta_zero_gradient_view_fraction": (zero_gradient_view_groups.to(torch.float32).mean().detach()),
        },
    )


def espo_sequence_elbo_scores(
    selected_log_probs: torch.Tensor,
    corruption_masks: torch.Tensor,
    eligible_mask: torch.Tensor,
    mask_probabilities: torch.Tensor,
    sample_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate one length-normalized sequence ELBO score per completion.

    The tensors use ``[MC,batch,cells]`` except ``eligible_mask``
    (``[batch,cells]``), mask probabilities (``[MC,batch]``), and normalized
    Monte Carlo weights (``[MC]``). Each corrupted token contributes
    ``log p(x_i | z_t) / q_t``; summing over cells and dividing by the clean
    sequence length gives ESPO's per-token-normalized sequence likelihood
    proxy before averaging over forward corruptions.
    """

    if selected_log_probs.shape != corruption_masks.shape:
        raise ValueError("ESPO log probabilities and corruption masks must align")
    if selected_log_probs.ndim != 3 or corruption_masks.dtype != torch.bool:
        raise ValueError("ESPO samples must have shape [MC,batch,cells]")
    if eligible_mask.shape != selected_log_probs.shape[1:] or eligible_mask.dtype != torch.bool:
        raise ValueError("ESPO eligible mask must be boolean [batch,cells]")
    if mask_probabilities.shape != selected_log_probs.shape[:2]:
        raise ValueError("ESPO mask probabilities must have shape [MC,batch]")
    if sample_weights.shape != (selected_log_probs.shape[0],):
        raise ValueError("ESPO sample weights must have shape [MC]")
    if not bool(torch.isfinite(selected_log_probs[corruption_masks]).all()):
        raise ValueError("ESPO selected target log probabilities must be finite")
    if not bool(torch.isfinite(mask_probabilities).all()) or bool(
        (mask_probabilities < 0).any() | (mask_probabilities > 1).any()
    ):
        raise ValueError("ESPO mask probabilities must be finite and in [0,1]")
    if not bool(torch.isfinite(sample_weights).all()) or bool((sample_weights < 0).any()):
        raise ValueError("ESPO sample weights must be finite and nonnegative")
    if not torch.isclose(sample_weights.sum(), sample_weights.new_tensor(1.0), atol=1e-5):
        raise ValueError("ESPO sample weights must sum to one")
    invalid_positive = corruption_masks & (mask_probabilities[..., None] <= 0)
    if bool(invalid_positive.any()):
        raise ValueError("ESPO cannot importance-weight a mask drawn at q=0")

    safe_probability = mask_probabilities.clamp_min(torch.finfo(selected_log_probs.dtype).tiny)
    weighted_tokens = torch.where(
        corruption_masks,
        selected_log_probs / safe_probability[..., None],
        torch.zeros_like(selected_log_probs),
    )
    lengths = eligible_mask.sum(dim=1).clamp_min(1).to(selected_log_probs.dtype)
    mc_scores = weighted_tokens.sum(dim=2) / lengths[None, :]
    scores = (sample_weights[:, None] * mc_scores).sum(dim=0)
    active = eligible_mask.any(dim=1) & corruption_masks.any(dim=(0, 2))
    return torch.where(active, scores, torch.zeros_like(scores)), active


def espo_clipped_sequence_loss(
    current_scores: torch.Tensor,
    behavior_scores: torch.Tensor,
    reference_scores: torch.Tensor,
    advantages: torch.Tensor,
    active: torch.Tensor,
    *,
    group_size: int,
    clip_low: float,
    clip_high: float,
    kl_coefficient: float,
    surrogate_mode: str = "conditional_grpo",
    stable_log_clip: float = 5.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """ESPO or StableDRL sequence surrogate with a nonnegative k2 anchor.

    ``conditional_grpo`` preserves ESPO's PPO-style signed min surrogate.
    ``stable_drl`` implements StableDRL's score-function form: estimated log
    ratios are unconditionally clipped, normalized within each prompt group,
    detached, and used as convex-combination coefficients on the ELBO score
    directions.  Detaching is essential: Equation 4 specifies a weighted
    policy-gradient direction, not the gradient of the normalizer itself.
    """

    if not (
        current_scores.ndim == 1
        and behavior_scores.shape == current_scores.shape
        and reference_scores.shape == current_scores.shape
        and advantages.shape == current_scores.shape
        and active.shape == current_scores.shape
        and active.dtype == torch.bool
    ):
        raise ValueError("ESPO scores, advantages, and activity must be vectors")
    if not 0 <= clip_low < 1 or clip_high < 0:
        raise ValueError("ESPO clipping widths are invalid")
    if not math.isfinite(kl_coefficient) or kl_coefficient < 0:
        raise ValueError("ESPO KL coefficient must be finite and nonnegative")
    if group_size <= 0 or current_scores.numel() % group_size:
        raise ValueError("ESPO group size must evenly divide the rollout rows")
    if surrogate_mode not in {"conditional_grpo", "stable_drl"}:
        raise ValueError(f"unknown ESPO surrogate mode: {surrogate_mode}")
    if not math.isfinite(stable_log_clip) or stable_log_clip <= 0:
        raise ValueError("StableDRL log clip must be finite and positive")

    log_ratio = current_scores - behavior_scores.detach()
    ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
    clipped_ratio = ratio.clamp(min=1.0 - clip_low, max=1.0 + clip_high)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    stable_log_ratio = log_ratio.clamp(
        min=-float(stable_log_clip), max=float(stable_log_clip)
    )
    stable_unnormalized = torch.where(
        active,
        stable_log_ratio.exp(),
        torch.zeros_like(stable_log_ratio),
    ).reshape(-1, group_size)
    stable_denominator = stable_unnormalized.sum(dim=1, keepdim=True)
    stable_weights = torch.where(
        stable_denominator > 0,
        stable_unnormalized
        / stable_denominator.clamp_min(torch.finfo(ratio.dtype).tiny),
        torch.zeros_like(stable_unnormalized),
    ).reshape_as(ratio)
    reference_delta = current_scores - reference_scores.detach()
    k2 = 0.5 * reference_delta.square()
    if active.any():
        if surrogate_mode == "stable_drl":
            per_row_objective = (
                stable_weights.detach()
                * advantages.detach()
                * current_scores
            ).reshape(-1, group_size)
            active_groups = active.reshape(-1, group_size).any(dim=1)
            objective = per_row_objective.sum(dim=1)[active_groups].mean()
        else:
            objective = surrogate[active].mean()
        mean_k2 = k2[active].mean()
        loss = -objective + float(kl_coefficient) * mean_k2
    else:
        objective = current_scores.sum() * 0
        mean_k2 = current_scores.sum() * 0
        loss = current_scores.sum() * 0
    outside_clip = (
        (ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)
    ) & active
    clipped = (
        ((ratio < 1.0 - clip_low) & (advantages < 0))
        | ((ratio > 1.0 + clip_high) & (advantages > 0))
    ) & active
    # Ordinary PPO's min surrogate only applies the clipped branch when the
    # ratio movement would improve the signed objective. StableDRL identifies
    # the complementary out-of-range cases as a useful failure diagnostic:
    # they are outside the trust interval but bypass conditional clipping.
    clip_bypass = outside_clip & ~clipped
    return loss, {
        "espo_ratio": ratio.detach(),
        "espo_log_ratio": log_ratio.detach(),
        "espo_outside_clip": outside_clip.detach(),
        "espo_clipped": clipped.detach(),
        "espo_clip_bypass": clip_bypass.detach(),
        "espo_stable_weight": stable_weights.detach(),
        "espo_stable_log_ratio": stable_log_ratio.detach(),
        "espo_k2": k2.detach(),
        "espo_objective": objective.detach(),
        "espo_active": active.detach(),
    }


def pass_at_k_grpo_advantages(
    binary_rewards: torch.Tensor,
    *,
    group_size: int,
    target_k: int,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Direct Pass@K GRPO advantages for binary verifier rewards.

    Each ordinary binary GRPO advantage is multiplied by the leave-one-out
    probability that the other ``K-1`` draws all fail. This is the asymmetric
    GRPO_K estimator: a rare correct rollout retains more weight than a
    redundant correct rollout, and wrong rollouts receive weight only while
    their siblings leave room for Pass@K improvement. ``K=1`` exactly recovers
    ordinary binary GRPO.
    """

    if binary_rewards.ndim != 1 or binary_rewards.numel() % group_size:
        raise ValueError("Pass@K rewards must be flat and divide into groups")
    if group_size <= 1:
        raise ValueError("Pass@K group size must exceed one")
    if not 1 <= target_k <= group_size:
        raise ValueError("Pass@K target must be in [1, group size]")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Pass@K epsilon must be finite and positive")
    if not bool(torch.isfinite(binary_rewards).all()) or bool(((binary_rewards != 0) & (binary_rewards != 1)).any()):
        raise ValueError("Pass@K requires finite binary verifier rewards")

    grouped = binary_rewards.reshape(-1, group_size).to(torch.float32)
    successes = grouped.to(torch.bool)
    wrong = ~successes
    wrong_count = wrong.sum(dim=1)
    wrong_others = wrong_count[:, None] - wrong.to(torch.long)

    fail_denominator = math.comb(group_size - 1, target_k - 1)
    fail_lookup = grouped.new_tensor(
        [
            (math.comb(count, target_k - 1) / fail_denominator if count >= target_k - 1 else 0.0)
            for count in range(group_size)
        ]
    )
    fail_weights = fail_lookup[wrong_others]
    vanilla, vanilla_active = group_relative_advantages(
        grouped.reshape(-1),
        group_size=group_size,
        epsilon=epsilon,
    )
    shaped = vanilla.reshape_as(grouped) * fail_weights
    active = vanilla_active & (shaped.abs().sum(dim=1) > epsilon)

    pass_denominator = math.comb(group_size, target_k)
    pass_lookup = grouped.new_tensor(
        [
            1.0 - (math.comb(count, target_k) / pass_denominator if count >= target_k else 0.0)
            for count in range(group_size + 1)
        ]
    )
    pass_estimate = pass_lookup[wrong_count]
    return (
        shaped.reshape_as(binary_rewards),
        active,
        {
            "pkpo_pass_at_k_estimate": pass_estimate.detach(),
            "pkpo_fail_weight": fail_weights.detach(),
            "pkpo_advantage_abs": shaped.abs().detach(),
            "pkpo_correct_fail_weight": torch.where(successes, fail_weights, torch.zeros_like(fail_weights)).detach(),
            "pkpo_wrong_fail_weight": torch.where(wrong, fail_weights, torch.zeros_like(fail_weights)).detach(),
        },
    )


def binary_sign_advantages(
    binary_rewards: torch.Tensor,
    *,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Fixed-baseline advantages for exact binary verifier rewards.

    Ordinary group-mean centering has no gradient on all-fail and all-pass
    groups.  The fixed reward baseline at 0.5 instead maps a failure to -1 and
    a success to +1, so every sampled trajectory contributes policy-gradient
    credit.  This is the binary Sign estimator described by the gradient-
    starvation analysis of GRPO; unlike group-relative normalization it is
    intentionally not centered within each sampled group.
    """

    if binary_rewards.ndim != 1 or binary_rewards.numel() % group_size:
        raise ValueError("binary Sign rewards must be flat and divide into groups")
    if group_size <= 1:
        raise ValueError("binary Sign group size must exceed one")
    if not bool(torch.isfinite(binary_rewards).all()) or bool(((binary_rewards != 0) & (binary_rewards != 1)).any()):
        raise ValueError("binary Sign requires finite binary verifier rewards")

    grouped = binary_rewards.reshape(-1, group_size).to(torch.float32)
    advantages = grouped.mul(2.0).sub(1.0)
    success_count = grouped.sum(dim=1)
    all_fail = success_count == 0
    all_pass = success_count == group_size
    mixed = ~(all_fail | all_pass)
    active = torch.ones(grouped.shape[0], dtype=torch.bool, device=grouped.device)
    return (
        advantages.reshape_as(binary_rewards),
        active,
        {
            "sign_advantage_abs": advantages.abs().detach(),
            "sign_all_fail_group_fraction": all_fail.to(torch.float32).detach(),
            "sign_all_pass_group_fraction": all_pass.to(torch.float32).detach(),
            "sign_mixed_group_fraction": mixed.to(torch.float32).detach(),
        },
    )


def rl_zvp_token_advantages(
    binary_rewards: torch.Tensor,
    token_entropies: torch.Tensor,
    valid_actions: torch.Tensor,
    response_max_entropy: torch.Tensor,
    *,
    group_size: int,
    alpha: float = 1.0,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Entropy-guided token credit for zero-variance exact-reward groups.

    This is the DRM action-space form of RL-ZVP Equation 5.  Exact all-pass
    groups receive ``alpha * H`` token advantages.  Exact all-fail groups
    receive ``-alpha * (H_max - H)``, so confident sampled actions are
    suppressed more strongly while high-entropy decisions retain room to
    explore.  Mixed groups are deliberately zero here and continue to use the
    ordinary exact-GRPO trajectory advantage.

    ``response_max_entropy`` is computed across every valid token action in
    the retained denoising trajectory, not independently per boundary.  The
    action validity mask excludes padded canvas cells from both the maximum
    and the policy loss.
    """

    if binary_rewards.ndim != 1 or binary_rewards.numel() % group_size:
        raise ValueError("RL-ZVP rewards must be flat and divide into groups")
    if group_size <= 1:
        raise ValueError("RL-ZVP group size must exceed one")
    if token_entropies.ndim != 2 or token_entropies.shape[0] != binary_rewards.numel():
        raise ValueError("RL-ZVP token entropies must have shape [rollout, action]")
    if valid_actions.shape != token_entropies.shape or valid_actions.dtype != torch.bool:
        raise ValueError("RL-ZVP valid-action mask must be boolean and entropy-aligned")
    if response_max_entropy.shape != binary_rewards.shape:
        raise ValueError("RL-ZVP response maxima must have one value per rollout")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("RL-ZVP alpha must be finite and positive")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("RL-ZVP epsilon must be finite and positive")
    if not bool(torch.isfinite(binary_rewards).all()) or bool(
        ((binary_rewards != 0) & (binary_rewards != 1)).any()
    ):
        raise ValueError("RL-ZVP requires finite binary verifier rewards")
    if bool((valid_actions & ~torch.isfinite(token_entropies)).any()):
        raise ValueError("valid RL-ZVP token entropies must be finite")
    if not bool(torch.isfinite(response_max_entropy).all()):
        raise ValueError("RL-ZVP response entropy maxima must be finite")
    if bool((response_max_entropy < -epsilon).any()):
        raise ValueError("RL-ZVP response entropy maxima must be nonnegative")
    if bool((valid_actions & (token_entropies < -epsilon)).any()):
        raise ValueError("RL-ZVP token entropies must be nonnegative")
    if bool(
        (
            valid_actions
            & (token_entropies > response_max_entropy.unsqueeze(1) + epsilon)
        ).any()
    ):
        raise ValueError("RL-ZVP response maximum is below a valid token entropy")

    grouped = binary_rewards.reshape(-1, group_size).to(torch.float32)
    success_count = grouped.sum(dim=1)
    all_fail_group = success_count == 0
    all_pass_group = success_count == group_size
    mixed_group = ~(all_fail_group | all_pass_group)
    all_fail = all_fail_group.repeat_interleave(group_size)
    all_pass = all_pass_group.repeat_interleave(group_size)

    entropy = token_entropies.to(torch.float32)
    maximum = response_max_entropy.to(torch.float32).unsqueeze(1)
    advantages = torch.zeros_like(entropy)
    advantages = torch.where(all_pass.unsqueeze(1), float(alpha) * entropy, advantages)
    advantages = torch.where(
        all_fail.unsqueeze(1),
        -float(alpha) * (maximum - entropy).clamp_min(0.0),
        advantages,
    )
    advantages = torch.where(valid_actions, advantages, torch.zeros_like(advantages))
    active_actions = valid_actions & (advantages.abs() > epsilon)
    active_groups = (
        active_actions.reshape(-1, group_size, active_actions.shape[1])
        .any(dim=(1, 2))
    )
    return (
        advantages,
        active_groups,
        {
            "rl_zvp_all_fail_group_fraction": all_fail_group.to(torch.float32).detach(),
            "rl_zvp_all_pass_group_fraction": all_pass_group.to(torch.float32).detach(),
            "rl_zvp_mixed_group_fraction": mixed_group.to(torch.float32).detach(),
            "rl_zvp_active_action_fraction": active_actions.to(torch.float32).detach(),
            "rl_zvp_token_advantage_abs": advantages.abs().detach(),
        },
    )


def token_exact_group_advantages(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    group_size: int,
    minimum_candidate_cell_accuracy: float = 0.0,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Normalize exact terminal correctness independently for every ARC cell.

    Each contiguous rollout group supplies up to one correctness bit per valid
    target cell and candidate. Cells on which every rollout agrees carry zero
    policy-gradient credit. Padding is always excluded. With augmented views,
    callers retain contiguous prompt/view/candidate ordering, so credit is
    normalized within each transformed view rather than incorrectly aligning
    coordinates across rotations or translations.
    """
    if predictions.shape != labels.shape or predictions.ndim != 2:
        raise ValueError("predictions and labels must have shape [batch, sequence]")
    if group_size <= 1 or predictions.shape[0] % group_size:
        raise ValueError("batch size must be divisible by group_size > 1")
    if (
        not math.isfinite(minimum_candidate_cell_accuracy)
        or not 0.0 <= minimum_candidate_cell_accuracy <= 1.0
    ):
        raise ValueError("minimum candidate cell accuracy must be in [0, 1]")

    valid = labels != IGNORE_LABEL_ID
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))
    correct = ((predictions == safe_labels) & valid).to(torch.float32)
    grouped = correct.reshape(-1, group_size, correct.shape[1])
    grouped_valid = valid.reshape(-1, group_size, valid.shape[1])
    # Labels are repeated across candidates. Fail closed if a malformed group
    # would otherwise compare different target cells.
    if not torch.equal(grouped_valid, grouped_valid[:, :1].expand_as(grouped_valid)):
        raise ValueError("valid target-cell masks differ within a rollout group")

    centered = grouped - grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, correction=0, keepdim=True)
    candidate_cell_accuracy = grouped.sum(dim=2) / grouped_valid.sum(
        dim=2
    ).clamp_min(1)
    eligible_candidates = (
        candidate_cell_accuracy >= minimum_candidate_cell_accuracy
    )
    advantages = torch.where(
        (std > epsilon)
        & grouped_valid
        & eligible_candidates[:, :, None],
        centered / std.clamp_min(epsilon),
        torch.zeros_like(centered),
    )
    active_cells = advantages.abs().gt(epsilon).any(dim=1) & grouped_valid[:, 0]
    valid_cells = grouped_valid[:, 0].sum().clamp_min(1)
    content = valid & labels.ge(2) & labels.le(11)
    eos = valid & labels.eq(1)
    grouped_content = content.reshape(-1, group_size, content.shape[1])[:, 0]
    grouped_eos = eos.reshape(-1, group_size, eos.shape[1])[:, 0]
    return (
        advantages.reshape_as(correct),
        active_cells,
        {
            "token_exact_correct_fraction": (correct.sum() / valid.sum().clamp_min(1)),
            "token_exact_active_cell_fraction": (active_cells.sum().to(torch.float32) / valid_cells),
            "token_exact_color_correct_fraction": (
                (correct * content.to(correct.dtype)).sum()
                / content.sum().clamp_min(1)
            ),
            "token_exact_eos_correct_fraction": (
                (correct * eos.to(correct.dtype)).sum()
                / eos.sum().clamp_min(1)
            ),
            "token_exact_active_color_fraction": (
                (active_cells & grouped_content).sum().to(torch.float32)
                / grouped_content.sum().clamp_min(1)
            ),
            "token_exact_active_eos_fraction": (
                (active_cells & grouped_eos).sum().to(torch.float32)
                / grouped_eos.sum().clamp_min(1)
            ),
            "token_exact_eos_action_fraction": (
                eos.sum().to(torch.float32) / valid.sum().clamp_min(1)
            ),
            "token_exact_eligible_candidate_fraction": (
                eligible_candidates.to(torch.float32).mean()
            ),
        },
    )


def discriminative_token_credit_weights(
    hidden_states: torch.Tensor,
    chosen_token_probabilities: torch.Tensor,
    advantages: torch.Tensor,
    valid_tokens: torch.Tensor,
    *,
    refinement_steps: int = 1,
    coefficient_minimum: float = 0.8,
    coefficient_maximum: float = 1.2,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Estimate self-normalized DelTA token coefficients from frozen rollouts.

    ``(1 - p(y)) * h`` is the paper's output-row token-gradient proxy. The
    positive and negative advantage sides are summarized by advantage-weighted
    centroids, refined with side-specific soft assignments, and mapped to a
    bounded coefficient range. Returned coefficients are detached and have
    mean one over valid tokens, so applying them does not change the global
    token-loss scale.

    A rollout batch with no positive or no negative advantage has no
    discriminative centroid contrast. Such a batch returns the exact uniform
    valid-token control rather than inventing a direction from a zero
    centroid. This is especially important for sparse exact ARC rewards.
    """

    if hidden_states.ndim != 3:
        raise ValueError("DelTA hidden states must have shape [batch, token, hidden]")
    if chosen_token_probabilities.shape != hidden_states.shape[:2]:
        raise ValueError("DelTA chosen-token probabilities must match hidden states")
    if valid_tokens.shape != hidden_states.shape[:2] or valid_tokens.dtype != torch.bool:
        raise ValueError("DelTA valid-token mask must be boolean [batch, token]")
    if advantages.shape != (hidden_states.shape[0],):
        raise ValueError("DelTA advantages must have shape [batch]")
    if refinement_steps < 0:
        raise ValueError("DelTA refinement steps must be nonnegative")
    if not (
        math.isfinite(coefficient_minimum)
        and math.isfinite(coefficient_maximum)
        and 0 < coefficient_minimum <= coefficient_maximum
    ):
        raise ValueError("DelTA coefficient bounds must be finite, positive, and ordered")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("DelTA epsilon must be finite and positive")

    hidden = hidden_states.detach().to(torch.float32)
    probability = chosen_token_probabilities.detach().to(torch.float32)
    advantage = advantages.detach().to(torch.float32)
    valid = valid_tokens.detach()
    if not bool(torch.isfinite(hidden[valid]).all()):
        raise ValueError("valid DelTA hidden states must be finite")
    if not bool(torch.isfinite(probability[valid]).all()) or bool(
        ((probability[valid] < 0) | (probability[valid] > 1)).any()
    ):
        raise ValueError("valid DelTA chosen-token probabilities must lie in [0, 1]")
    if not bool(torch.isfinite(advantage).all()):
        raise ValueError("DelTA advantages must be finite")

    positive = valid & (advantage > 0).unsqueeze(1)
    negative = valid & (advantage < 0).unsqueeze(1)
    output = torch.zeros_like(probability, dtype=torch.float32)
    if not bool(positive.any()) or not bool(negative.any()):
        output[valid] = 1.0
        return output.detach(), {
            "delta_degenerate_side": torch.ones((), device=output.device),
            "delta_positive_token_count": positive.sum().detach(),
            "delta_negative_token_count": negative.sum().detach(),
            "delta_raw_assignment_mean": output.new_tensor(0.5),
            "delta_coefficient_min": output[valid].min().detach() if bool(valid.any()) else output.new_zeros(()),
            "delta_coefficient_max": output[valid].max().detach() if bool(valid.any()) else output.new_zeros(()),
        }

    proxy = (1.0 - probability).unsqueeze(-1) * hidden
    positive_mass = advantage.clamp_min(0).unsqueeze(1) * positive
    negative_mass = (-advantage).clamp_min(0).unsqueeze(1) * negative

    def centroid(weights: torch.Tensor) -> torch.Tensor:
        denominator = weights.sum().clamp_min(epsilon)
        return (weights.unsqueeze(-1) * proxy).sum(dim=(0, 1)) / denominator

    positive_centroid = centroid(positive_mass)
    negative_centroid = centroid(negative_mass)

    def margins(
        positive_reference: torch.Tensor,
        negative_reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distance_positive = (
            proxy - positive_reference.view(1, 1, -1)
        ).square().sum(dim=-1)
        distance_negative = (
            proxy - negative_reference.view(1, 1, -1)
        ).square().sum(dim=-1)
        return distance_negative - distance_positive, distance_positive - distance_negative

    def side_temperature(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        selected = values[mask]
        variance = selected.var(correction=0)
        return variance.clamp_min(epsilon).sqrt()

    positive_margin, negative_margin = margins(
        positive_centroid, negative_centroid
    )
    positive_temperature = side_temperature(positive_margin, positive)
    negative_temperature = side_temperature(negative_margin, negative)
    for _ in range(refinement_steps):
        assignment = torch.zeros_like(probability, dtype=torch.float32)
        assignment[positive] = torch.sigmoid(
            positive_margin[positive] / positive_temperature
        )
        assignment[negative] = torch.sigmoid(
            negative_margin[negative] / negative_temperature
        )
        positive_centroid = centroid(positive_mass * assignment)
        negative_centroid = centroid(negative_mass * assignment)
        # Temperatures are lagged exactly as in DelTA: the margins used for
        # this assignment provide the cached temperatures for the next pass.
        positive_temperature = side_temperature(positive_margin, positive)
        negative_temperature = side_temperature(negative_margin, negative)
        positive_margin, negative_margin = margins(
            positive_centroid, negative_centroid
        )

    raw_assignment = torch.zeros_like(probability, dtype=torch.float32)
    raw_assignment[positive] = torch.sigmoid(
        positive_margin[positive] / positive_temperature
    )
    raw_assignment[negative] = torch.sigmoid(
        negative_margin[negative] / negative_temperature
    )
    nonzero_advantage = positive | negative
    raw_coefficient = torch.full_like(
        probability, coefficient_minimum, dtype=torch.float32
    )
    raw_coefficient[nonzero_advantage] = coefficient_minimum + (
        coefficient_maximum - coefficient_minimum
    ) * raw_assignment[nonzero_advantage]
    normalizer = valid.sum().to(torch.float32) / raw_coefficient[valid].sum().clamp_min(
        epsilon
    )
    output[valid] = raw_coefficient[valid] * normalizer
    return output.detach(), {
        "delta_degenerate_side": output.new_zeros(()),
        "delta_positive_token_count": positive.sum().detach(),
        "delta_negative_token_count": negative.sum().detach(),
        "delta_raw_assignment_mean": raw_assignment[nonzero_advantage].mean().detach(),
        "delta_coefficient_min": output[valid].min().detach(),
        "delta_coefficient_max": output[valid].max().detach(),
        "delta_positive_temperature": positive_temperature.detach(),
        "delta_negative_temperature": negative_temperature.detach(),
    }


def credit_conserving_boundary_cell_coefficients(
    boundary_credits: torch.Tensor,
    allocation_scores: torch.Tensor,
    valid_cells: torch.Tensor,
    *,
    temperature: float = 1.0,
    concentration: float = 1.0,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Allocate fixed denoising-boundary credit among sampled cell actions.

    This is the conservation interface from FACTOR adapted to DRM's hierarchy:
    a boundary-level estimator decides *how much* credit a denoising boundary
    receives, while a stopped score decides *where* that credit lands among
    its valid cell actions.  Allocation multipliers have mean one within each
    nonempty boundary, so the mean cell coefficient exactly recovers the
    original boundary credit regardless of cell count or score concentration.

    ``concentration=0`` is the exact uniform control.  Returned coefficients
    are detached; a score model cannot change the boundary credit's magnitude
    or sign through this interface.
    """
    if boundary_credits.ndim != 2:
        raise ValueError("boundary credits must have shape [batch, boundary]")
    if allocation_scores.ndim != 3:
        raise ValueError(
            "allocation scores must have shape [batch, boundary, cell]"
        )
    if allocation_scores.shape[:2] != boundary_credits.shape:
        raise ValueError("allocation scores must align with boundary credits")
    if valid_cells.shape != allocation_scores.shape or valid_cells.dtype != torch.bool:
        raise ValueError("valid cells must be a boolean allocation-score mask")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("allocation temperature must be finite and positive")
    if not math.isfinite(concentration) or not 0 <= concentration <= 1:
        raise ValueError("allocation concentration must be in [0, 1]")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("allocation epsilon must be finite and positive")

    credit = boundary_credits.detach().to(torch.float32)
    scores = allocation_scores.detach().to(torch.float32)
    valid = valid_cells.detach()
    if not bool(torch.isfinite(credit).all()):
        raise ValueError("boundary credits must be finite")
    if not bool(torch.isfinite(scores[valid]).all()):
        raise ValueError("valid allocation scores must be finite")

    count = valid.sum(dim=-1)
    has_valid = count > 0
    if bool(((credit.abs() > epsilon) & ~has_valid).any()):
        raise ValueError("nonzero boundary credit requires at least one valid cell")

    logits = (scores / temperature).masked_fill(~valid, -torch.inf)
    logits = torch.where(has_valid.unsqueeze(-1), logits, torch.zeros_like(logits))
    focused = torch.softmax(logits, dim=-1) * valid
    focused = focused / focused.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    uniform = valid.to(torch.float32) / count.clamp_min(1).unsqueeze(-1)
    allocation = (1.0 - concentration) * uniform + concentration * focused
    multiplier = allocation * count.unsqueeze(-1)
    coefficients = credit.unsqueeze(-1) * multiplier
    coefficients = torch.where(valid, coefficients, torch.zeros_like(coefficients))

    recovered = coefficients.sum(dim=-1) / count.clamp_min(1)
    mean_error = torch.where(has_valid, (recovered - credit).abs(), torch.zeros_like(credit))
    active_boundary = has_valid & (credit.abs() > epsilon)
    active = valid & active_boundary.unsqueeze(-1)
    sign_flip = active & ((coefficients * credit.unsqueeze(-1)) < 0)
    ess = allocation.square().sum(dim=-1).clamp_min(epsilon).reciprocal()
    ess_fraction = torch.where(
        has_valid,
        ess / count.clamp_min(1),
        torch.zeros_like(ess),
    )
    entropy = -(allocation.clamp_min(epsilon).log() * allocation).sum(dim=-1)
    normalized_entropy = torch.where(
        count > 1,
        entropy / count.to(torch.float32).log().clamp_min(epsilon),
        has_valid.to(torch.float32),
    )
    return coefficients.detach(), {
        "factor_boundary_credit_mean_error": mean_error[has_valid].mean().detach()
        if bool(has_valid.any())
        else coefficients.new_zeros(()),
        "factor_sign_flip_fraction": sign_flip.sum().to(torch.float32).div(
            active.sum().clamp_min(1)
        ).detach(),
        "factor_allocation_ess_fraction": ess_fraction[active_boundary].mean().detach()
        if bool(active_boundary.any())
        else coefficients.new_zeros(()),
        "factor_allocation_normalized_entropy": normalized_entropy[active_boundary].mean().detach()
        if bool(active_boundary.any())
        else coefficients.new_zeros(()),
        "factor_active_boundary_fraction": active_boundary.to(torch.float32).mean().detach(),
        "factor_valid_boundary_fraction": has_valid.to(torch.float32).mean().detach(),
    }


def distribution_guided_token_credit_weights(
    policy_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    valid_tokens: torch.Tensor,
    *,
    temperature: float = 0.5,
    entropy_exponent: float = 1.0,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return detached DGPO-style Hellinger/entropy token weights.

    The autoregressive DGPO paper redistributes one trajectory advantage over
    tokens according to ``Hellinger(policy, reference) * entropy**kappa``.
    This helper implements the categorical tensor contract needed for a DRM
    adaptation: each row is one sampled denoising trajectory and ``token`` is
    one retained grid action. Valid weights have mean one independently in
    every row, preserving the scalar GRPO credit mass. Invalid/padded actions
    receive weight zero.

    The guidance calculation is stopped. It changes how the ordinary sampled-
    action policy gradient is shared, but cannot optimize Hellinger distance
    directly or leak an additional reference-model gradient.
    """

    if policy_logits.ndim != 3:
        raise ValueError("DGPO policy logits must have shape [batch, token, vocab]")
    if reference_logits.shape != policy_logits.shape:
        raise ValueError("DGPO policy and reference logits must have identical shape")
    if valid_tokens.shape != policy_logits.shape[:2] or valid_tokens.dtype != torch.bool:
        raise ValueError("DGPO valid-token mask must be boolean [batch, token]")
    if policy_logits.shape[-1] < 2:
        raise ValueError("DGPO requires at least two categorical outcomes")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("DGPO reallocation temperature must be finite and positive")
    if not math.isfinite(entropy_exponent) or entropy_exponent < 0:
        raise ValueError("DGPO entropy exponent must be finite and nonnegative")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("DGPO epsilon must be finite and positive")
    if bool((valid_tokens.sum(dim=1) == 0).any()):
        raise ValueError("every DGPO trajectory must contain a valid token action")

    policy_logits = policy_logits.detach().to(torch.float32)
    reference_logits = reference_logits.detach().to(torch.float32)
    valid = valid_tokens.detach()
    if not bool(torch.isfinite(policy_logits[valid]).all()):
        raise ValueError("valid DGPO policy logits must be finite")
    if not bool(torch.isfinite(reference_logits[valid]).all()):
        raise ValueError("valid DGPO reference logits must be finite")

    policy = torch.softmax(policy_logits, dim=-1)
    reference = torch.softmax(reference_logits, dim=-1)
    # The squared-root difference is algebraically identical to
    # ``1 - sum(sqrt(p*q))`` but returns an exact numeric zero for identical
    # distributions instead of a small softmax summation residue.
    hellinger_squared = (
        0.5 * (policy.sqrt() - reference.sqrt()).square().sum(dim=-1)
    ).clamp(0.0, 1.0)
    normalized_entropy = (
        -(policy * policy.clamp_min(epsilon).log()).sum(dim=-1)
        / math.log(policy.shape[-1])
    ).clamp(0.0, 1.0)
    scores = hellinger_squared * normalized_entropy.pow(entropy_exponent)

    masked_scores = scores.masked_fill(~valid, -torch.inf)
    probabilities = torch.softmax(masked_scores / temperature, dim=1)
    counts = valid.sum(dim=1, keepdim=True).to(torch.float32)
    weights = (probabilities * counts).masked_fill(~valid, 0.0).detach()
    valid_weights = weights[valid]
    effective_fraction = (
        weights.sum(dim=1).square()
        / (weights.square().sum(dim=1).clamp_min(epsilon) * counts.squeeze(1))
    ).mean()
    return weights, {
        "dgpo_hellinger_squared_mean": hellinger_squared[valid].mean().detach(),
        "dgpo_normalized_entropy_mean": normalized_entropy[valid].mean().detach(),
        "dgpo_score_mean": scores[valid].mean().detach(),
        "dgpo_weight_min": valid_weights.min().detach(),
        "dgpo_weight_max": valid_weights.max().detach(),
        "dgpo_weight_std": valid_weights.std(correction=0).detach(),
        "dgpo_effective_token_fraction": effective_fraction.detach(),
    }


def hindsight_aware_token_advantages(
    token_entropies: torch.Tensor,
    advantages: torch.Tensor,
    valid_tokens: torch.Tensor,
    *,
    group_size: int,
    alpha: float = 0.2,
    capacity_bound: float = 2.0,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Shape scalar verifier advantages with signed entropy capacity.

    This is the categorical DRM tensor contract for HAPO-style hindsight
    credit. Entropy is standardized over every valid retained-token action in
    one prompt's rollout group. The standardized entropy is clipped to
    ``[-abs(A) / capacity_bound, abs(A) / capacity_bound]`` and then added in
    the direction of the scalar verifier advantage. Consequently, uncertain
    actions receive a larger-magnitude update and low-entropy actions a smaller
    one, without changing the sign of a nonzero advantage for the supported
    ``alpha`` and ``capacity_bound`` range.

    Inputs and outputs are detached rollout statistics. Invalid/padded actions
    receive zero. A group with effectively constant valid entropy falls back
    exactly to the ordinary broadcast scalar advantage.
    """

    if token_entropies.ndim != 2:
        raise ValueError("HAPO token entropies must have shape [batch, token]")
    if advantages.ndim != 1 or advantages.shape[0] != token_entropies.shape[0]:
        raise ValueError("HAPO advantages must have shape [batch]")
    if valid_tokens.shape != token_entropies.shape or valid_tokens.dtype != torch.bool:
        raise ValueError("HAPO valid-token mask must be boolean [batch, token]")
    if not isinstance(group_size, int) or group_size <= 1:
        raise ValueError("HAPO group_size must be an integer greater than one")
    if token_entropies.shape[0] % group_size != 0:
        raise ValueError("HAPO batch size must be divisible by group_size")
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("HAPO alpha must be finite and in (0, 1]")
    if not math.isfinite(capacity_bound) or capacity_bound <= 1.0:
        raise ValueError("HAPO capacity_bound must be finite and greater than one")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("HAPO epsilon must be finite and positive")
    if bool((valid_tokens.sum(dim=1) == 0).any()):
        raise ValueError("every HAPO trajectory must contain a valid token action")

    entropy = token_entropies.detach().to(torch.float32)
    base_advantage = advantages.detach().to(torch.float32)
    valid = valid_tokens.detach()
    if not bool(torch.isfinite(entropy[valid]).all()):
        raise ValueError("valid HAPO token entropies must be finite")
    if not bool(torch.isfinite(base_advantage).all()):
        raise ValueError("HAPO advantages must be finite")

    batch_size, token_count = entropy.shape
    group_count = batch_size // group_size
    grouped_entropy = entropy.reshape(group_count, group_size, token_count)
    grouped_valid = valid.reshape(group_count, group_size, token_count)
    valid_count = grouped_valid.sum(dim=(1, 2)).to(torch.float32)
    group_mean = (
        grouped_entropy.masked_fill(~grouped_valid, 0.0).sum(dim=(1, 2))
        / valid_count
    )
    centered = grouped_entropy - group_mean[:, None, None]
    group_variance = (
        centered.square().masked_fill(~grouped_valid, 0.0).sum(dim=(1, 2))
        / valid_count
    )
    group_std = group_variance.sqrt()
    degenerate = group_std <= epsilon
    safe_std = torch.where(degenerate, torch.ones_like(group_std), group_std)
    standardized = centered / safe_std[:, None, None]
    standardized = torch.where(
        degenerate[:, None, None], torch.zeros_like(standardized), standardized
    ).reshape_as(entropy)
    standardized = standardized.masked_fill(~valid, 0.0)

    expanded_advantage = base_advantage[:, None].expand_as(entropy)
    limit = base_advantage.abs()[:, None] / capacity_bound
    capacity = torch.maximum(torch.minimum(standardized, limit), -limit)
    shaped = expanded_advantage + alpha * base_advantage.sign()[:, None] * capacity
    shaped = shaped.masked_fill(~valid, 0.0).detach()
    capacity = capacity.masked_fill(~valid, 0.0).detach()

    valid_base = expanded_advantage[valid]
    valid_shaped = shaped[valid]
    valid_capacity = capacity[valid]
    valid_standardized = standardized[valid]
    high_entropy = valid_standardized > 0.0
    positive_high = high_entropy & (valid_base > 0.0)
    negative_high = high_entropy & (valid_base < 0.0)

    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if bool(mask.any()):
            return values[mask].mean()
        return values.new_zeros(())

    magnitude_change = valid_shaped.abs() - valid_base.abs()
    sign_violation = (
        (valid_base != 0.0)
        & (valid_shaped.sign() != valid_base.sign())
    ).sum()
    return shaped, {
        "hapo_capacity_mean": valid_capacity.mean(),
        "hapo_capacity_std": valid_capacity.std(correction=0),
        "hapo_standardized_entropy_mean": valid_standardized.mean(),
        "hapo_standardized_entropy_std": valid_standardized.std(correction=0),
        "hapo_base_abs_advantage_mean": valid_base.abs().mean().detach(),
        "hapo_shaped_abs_advantage_mean": valid_shaped.abs().mean(),
        "hapo_positive_high_entropy_amplification": _masked_mean(
            magnitude_change, positive_high
        ),
        "hapo_negative_high_entropy_amplification": _masked_mean(
            magnitude_change, negative_high
        ),
        "hapo_sign_violation_count": sign_violation.detach(),
        "hapo_degenerate_group_fraction": degenerate.to(torch.float32).mean().detach(),
    }


def guidance_contrastive_token_credit_weights(
    positive_logits: torch.Tensor,
    negative_logits: torch.Tensor,
    valid_tokens: torch.Tensor,
    *,
    preserve_mean: bool = True,
    top_fraction: float = 0.40,
    target_mass: float = 0.80,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Histogram-normalize conditional-vs-negative KL for GCPO token credit.

    The official GCPO histogram transform ranks the lowest token at ``1/N``
    and the highest at one, raises percentiles to a power chosen so the top
    ``top_fraction`` receives ``target_mass`` of the asymptotic weight, and
    renormalizes valid weights to mean one.  DRM can cheaply calculate the
    exact categorical forward KL because its vocabulary is tiny; this replaces
    GCPO's sampled-token k3 KL estimate but preserves its histogram credit
    transform. Partial ties receive their average rank so canvas order cannot
    create spurious credit. Rows with no contrast fall back to the exact
    uniform control instead of silently deleting their policy gradient.

    ``preserve_mean=False`` returns the raw powered percentiles for diagnostic
    inspection. The preregistered training comparison keeps it enabled.
    """

    if positive_logits.ndim != 3:
        raise ValueError("GCPO positive logits must have shape [batch, token, vocab]")
    if negative_logits.shape != positive_logits.shape:
        raise ValueError("GCPO positive and negative logits must have identical shape")
    if valid_tokens.shape != positive_logits.shape[:2] or valid_tokens.dtype != torch.bool:
        raise ValueError("GCPO valid-token mask must be boolean [batch, token]")
    if positive_logits.shape[-1] < 2:
        raise ValueError("GCPO requires at least two categorical outcomes")
    if not isinstance(preserve_mean, bool):
        raise ValueError("GCPO preserve_mean must be boolean")
    if (
        not math.isfinite(top_fraction)
        or not 0 < top_fraction < 1
        or not math.isfinite(target_mass)
        or not top_fraction <= target_mass < 1
    ):
        raise ValueError(
            "GCPO histogram fractions must satisfy 0 < top_fraction <= "
            "target_mass < 1"
        )
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("GCPO epsilon must be finite and positive")
    if bool((valid_tokens.sum(dim=1) == 0).any()):
        raise ValueError("every GCPO trajectory must contain a valid token action")

    positive_logits = positive_logits.detach().to(torch.float32)
    negative_logits = negative_logits.detach().to(torch.float32)
    valid = valid_tokens.detach()
    if not bool(torch.isfinite(positive_logits[valid]).all()):
        raise ValueError("valid GCPO positive logits must be finite")
    if not bool(torch.isfinite(negative_logits[valid]).all()):
        raise ValueError("valid GCPO negative logits must be finite")

    positive_log_probs = torch.log_softmax(positive_logits, dim=-1)
    negative_log_probs = torch.log_softmax(negative_logits, dim=-1)
    positive_probs = positive_log_probs.exp()
    kl = (
        positive_probs * (positive_log_probs - negative_log_probs)
    ).sum(dim=-1).clamp_min(0.0)

    weights = torch.zeros_like(kl)
    degenerate_rows = torch.zeros(
        kl.shape[0], device=kl.device, dtype=torch.bool
    )
    histogram_power = (
        math.log1p(-target_mass) / math.log1p(-top_fraction) - 1.0
    )
    for row in range(kl.shape[0]):
        selected = kl[row, valid[row]]
        if selected.numel() == 1 or bool(
            (selected.max() - selected.min()) <= epsilon
        ):
            percentile = torch.ones_like(selected)
            degenerate_rows[row] = True
        else:
            order = torch.argsort(selected, stable=True)
            sorted_values = selected.index_select(0, order)
            sorted_ranks = torch.empty_like(sorted_values)
            start = 0
            while start < sorted_values.numel():
                end = start + 1
                while end < sorted_values.numel() and bool(
                    (sorted_values[end] - sorted_values[start]).abs() <= epsilon
                ):
                    end += 1
                # One-indexed average rank for positions [start, end).
                sorted_ranks[start:end] = 0.5 * (start + 1 + end)
                start = end
            ranks = torch.empty_like(sorted_ranks)
            ranks[order] = sorted_ranks
            percentile = ranks / float(selected.numel())
            percentile = percentile.pow(histogram_power)
        if preserve_mean:
            percentile = percentile / percentile.mean().clamp_min(epsilon)
        weights[row, valid[row]] = percentile

    valid_weights = weights[valid]
    counts = valid.sum(dim=1).to(torch.float32)
    effective_fraction = (
        weights.sum(dim=1).square()
        / (weights.square().sum(dim=1).clamp_min(epsilon) * counts)
    ).mean()
    return weights.detach(), {
        "gcpo_kl_mean": kl[valid].mean().detach(),
        "gcpo_kl_max": kl[valid].max().detach(),
        "gcpo_weight_min": valid_weights.min().detach(),
        "gcpo_weight_max": valid_weights.max().detach(),
        "gcpo_weight_mean": valid_weights.mean().detach(),
        "gcpo_weight_std": valid_weights.std(correction=0).detach(),
        "gcpo_histogram_power": torch.tensor(
            histogram_power, device=kl.device, dtype=torch.float32
        ),
        "gcpo_top_fraction": torch.tensor(
            top_fraction, device=kl.device, dtype=torch.float32
        ),
        "gcpo_target_mass": torch.tensor(
            target_mass, device=kl.device, dtype=torch.float32
        ),
        "gcpo_effective_token_fraction": effective_fraction.detach(),
        "gcpo_degenerate_row_fraction": (
            degenerate_rows.to(torch.float32).mean().detach()
        ),
    }


def cyclic_support_output_negative_condition(
    batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Break ARC support pairings while preserving every support grid.

    Each row's active support outputs are cyclically shifted across its support
    inputs. The returned dictionary is shallow-copied and only
    ``support_labels`` is cloned, so the positive batch remains untouched.
    Rows with fewer than two demonstrations fail closed because they cannot
    support this matched GCPO intervention.
    """

    missing = [
        name for name in ("support_inputs", "support_labels", "support_mask")
        if name not in batch
    ]
    if missing:
        raise KeyError(
            "GCPO support contrast requires: " + ", ".join(missing)
        )
    support_inputs = batch["support_inputs"]
    support_labels = batch["support_labels"]
    support_mask = batch["support_mask"]
    if support_inputs.ndim != 3 or support_labels.shape != support_inputs.shape:
        raise ValueError(
            "GCPO support inputs and labels must be matching [batch,support,token] tensors"
        )
    if support_mask.shape != support_inputs.shape[:2]:
        raise ValueError("GCPO support mask must have shape [batch,support]")
    active = support_mask.to(torch.bool)
    counts = active.sum(dim=1)
    if bool((counts < 2).any()):
        raise ValueError(
            "GCPO cyclic support contrast requires at least two active supports per row"
        )

    negative = dict(batch)
    negative_labels = support_labels.clone()
    for row in range(support_labels.shape[0]):
        positions = torch.nonzero(active[row], as_tuple=False).flatten()
        negative_labels[row, positions] = support_labels[
            row, positions.roll(1)
        ]
    negative["support_labels"] = negative_labels
    return negative


def linear_auxiliary_anneal_scale(
    step: int,
    total_steps: int,
    *,
    start_fraction: float = 1.0,
    end_fraction: float = 1.0,
) -> float:
    """Return a deployment-alignment scale for an auxiliary RL objective.

    The auxiliary stays fully active through ``start_fraction``, decreases
    linearly to zero at ``end_fraction``, and remains disabled thereafter.
    The default 1.0/1.0 schedule is deliberately constant so existing runs
    preserve their exact historical objective through the final update.
    """

    if step < 1 or total_steps < 1 or step > total_steps:
        raise ValueError("step must be in [1, total_steps]")
    if (
        not math.isfinite(start_fraction)
        or not math.isfinite(end_fraction)
        or not 0.0 <= start_fraction <= end_fraction <= 1.0
    ):
        raise ValueError("anneal fractions must satisfy 0 <= start <= end <= 1")

    if start_fraction == end_fraction == 1.0:
        return 1.0
    progress = step / total_steps
    if progress <= start_fraction:
        return 1.0
    if progress >= end_fraction:
        return 0.0
    return (end_fraction - progress) / (end_fraction - start_fraction)


def local_global_advantage_alignment(
    local_advantages: torch.Tensor,
    global_advantages: torch.Tensor,
    *,
    epsilon: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """Measure action-credit agreement without claiming gradient geometry.

    ``local_advantages`` contains cell-local credit for selected actions and
    ``global_advantages`` contains one whole-trajectory credit per candidate.
    The cosine is between these *advantage vectors*, not model gradients.  It
    is a cheap gate for deciding whether an expensive gradient-conflict study
    is warranted.
    """

    if local_advantages.ndim != 2 or global_advantages.ndim != 1:
        raise ValueError("local/global advantages must have shapes [B, A] and [B]")
    if local_advantages.shape[0] != global_advantages.shape[0]:
        raise ValueError("local/global advantage batches must match")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    if not bool(torch.isfinite(local_advantages).all()) or not bool(
        torch.isfinite(global_advantages).all()
    ):
        raise ValueError("local/global advantages must be finite")

    expanded_global = global_advantages[:, None].expand_as(local_advantages)
    active = (local_advantages.abs() > epsilon) & (
        expanded_global.abs() > epsilon
    )
    count = active.sum().to(torch.float32)
    zero = local_advantages.new_zeros((), dtype=torch.float32)
    if not bool(active.any()):
        return {
            "active_action_count": count,
            "sign_agreement_fraction": zero,
            "sign_conflict_fraction": zero,
            "advantage_cosine": zero,
        }

    local = local_advantages[active].to(torch.float32)
    global_ = expanded_global[active].to(torch.float32)
    products = local * global_
    cosine = products.sum() / (
        local.square().sum().sqrt() * global_.square().sum().sqrt()
    ).clamp_min(epsilon if epsilon > 0 else torch.finfo(torch.float32).tiny)
    return {
        "active_action_count": count,
        "sign_agreement_fraction": (products > 0).to(torch.float32).mean(),
        "sign_conflict_fraction": (products < 0).to(torch.float32).mean(),
        "advantage_cosine": cosine,
    }


def row_exact_view_group_advantages(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    prompt_count: int,
    augmentation_views: int,
    group_size: int,
    grid_size: int = 30,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Assign one exactness bit per canonical row across equivalent views.

    Input ordering is prompt, view, rollout candidate. The caller must restrict
    views to transformations that preserve row identity (color permutations and
    identity/left-right reflection). For each prompt and row, all ``views *
    group_size`` samples form one GRPO group. Its normalized row-exact reward is
    copied only to valid token actions in that row; invariant rows carry zero
    credit. This deliberately avoids coupling arbitrary candidate indices
    across independently sampled views.
    """
    expected = prompt_count * augmentation_views * group_size
    if predictions.shape != labels.shape or predictions.ndim != 2:
        raise ValueError("predictions and labels must have shape [batch, sequence]")
    if predictions.shape != (expected, grid_size * grid_size):
        raise ValueError(f"expected {(expected, grid_size * grid_size)}, found {predictions.shape}")
    if prompt_count <= 0 or augmentation_views <= 1 or group_size <= 1:
        raise ValueError("prompt count must be positive and views/group size > 1")

    valid = labels != IGNORE_LABEL_ID
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))
    samples_per_prompt = augmentation_views * group_size
    shaped_valid = valid.reshape(prompt_count, samples_per_prompt, grid_size, grid_size)
    reference_valid = shaped_valid[:, :1]
    if not torch.equal(shaped_valid, reference_valid.expand_as(shaped_valid)):
        raise ValueError("valid target masks differ across row-aligned views or rollouts")
    correct = (predictions == safe_labels).reshape(prompt_count, samples_per_prompt, grid_size, grid_size)
    shaped_content = (
        (labels >= 2) & (labels <= 11)
    ).reshape(prompt_count, samples_per_prompt, grid_size, grid_size)
    shaped_eos = labels.eq(1).reshape(
        prompt_count, samples_per_prompt, grid_size, grid_size
    )
    valid_rows = reference_valid[:, 0].any(dim=-1)
    content_rows = shaped_content[:, 0].any(dim=-1)
    eos_only_rows = valid_rows & ~content_rows
    row_exact = (correct | ~shaped_valid).all(dim=-1) & valid_rows[:, None, :]
    content_row_exact = (
        (correct | ~shaped_content).all(dim=-1) & content_rows[:, None, :]
    )
    row_reward = row_exact.to(torch.float32)
    centered = row_reward - row_reward.mean(dim=1, keepdim=True)
    std = row_reward.std(dim=1, correction=0, keepdim=True)
    active_rows = (std.squeeze(1) > epsilon) & valid_rows
    content_std = content_row_exact.to(torch.float32).std(
        dim=1, correction=0
    )
    content_active_rows = (content_std > epsilon) & content_rows
    row_advantages = torch.where(
        (std > epsilon) & valid_rows[:, None, :],
        centered / std.clamp_min(epsilon),
        torch.zeros_like(centered),
    )
    token_advantages = row_advantages[..., None].expand(-1, -1, -1, grid_size)
    token_advantages = torch.where(shaped_valid, token_advantages, torch.zeros_like(token_advantages))
    valid_row_samples = valid_rows.sum().clamp_min(1).to(torch.float32) * samples_per_prompt
    return (
        token_advantages.reshape_as(predictions),
        active_rows,
        {
            "row_exact_correct_fraction": row_reward.sum() / valid_row_samples,
            "row_exact_active_row_fraction": (active_rows.sum().to(torch.float32) / valid_rows.sum().clamp_min(1)),
            "row_exact_color_correct_fraction": (
                content_row_exact.sum().to(torch.float32)
                / (
                    content_rows.sum().clamp_min(1).to(torch.float32)
                    * samples_per_prompt
                )
            ),
            "row_exact_eos_correct_fraction": (
                (correct & shaped_eos).sum().to(torch.float32)
                / shaped_eos.sum().clamp_min(1)
            ),
            "row_exact_content_active_row_fraction": (
                content_active_rows.sum().to(torch.float32)
                / content_rows.sum().clamp_min(1)
            ),
            "row_exact_eos_only_row_fraction": (
                eos_only_rows.sum().to(torch.float32)
                / valid_rows.sum().clamp_min(1)
            ),
            "row_exact_active_eos_only_row_fraction": (
                (active_rows & eos_only_rows).sum().to(torch.float32)
                / eos_only_rows.sum().clamp_min(1)
            ),
        },
    )


def partial_grid_potential(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask_token_id: int,
    exact_bonus: float = 1.0,
    incorrect_weight: float = 1.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Score the cells actually committed by one denoising action.

    Unlike :func:`arc_verifier_reward`, masked cells are neither correct nor
    incorrect.  Dividing by the full target-cell count makes the potential
    comparable across boundaries with different keep counts.  The potential
    is causal for both sampled values and the Plackett-Luce position action:
    only the selected, post-action grid is scored.
    """
    if predictions.shape != labels.shape or predictions.ndim != 2:
        raise ValueError("predictions and labels must have shape [batch, sequence]")
    if exact_bonus < 0 or incorrect_weight < 0:
        raise ValueError("potential weights must be nonnegative")

    valid = labels != IGNORE_LABEL_ID
    committed = predictions != mask_token_id
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))
    correct = committed & valid & (predictions == safe_labels)
    incorrect = committed & valid & (predictions != safe_labels)
    valid_count = valid.sum(dim=1).clamp_min(1).to(torch.float32)
    correct_fraction = correct.sum(dim=1).to(torch.float32) / valid_count
    incorrect_fraction = incorrect.sum(dim=1).to(torch.float32) / valid_count
    committed_fraction = (correct_fraction + incorrect_fraction).clamp(max=1.0)
    exact = valid.any(dim=1) & (correct.sum(dim=1) == valid.sum(dim=1)) & (incorrect.sum(dim=1) == 0)
    potential = correct_fraction - incorrect_weight * incorrect_fraction + exact_bonus * exact.to(torch.float32)
    return potential, {
        "potential_correct_fraction": correct_fraction,
        "potential_incorrect_fraction": incorrect_fraction,
        "potential_committed_fraction": committed_fraction,
        "potential_exact": exact.to(torch.float32),
    }


def trajectory_potential_differences(
    committed_predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask_token_id: int,
    exact_bonus: float = 1.0,
    incorrect_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Return boundary potentials and their telescoping differences.

    ``committed_predictions`` has shape ``[boundaries, batch, sequence]``.
    The first retained boundary is compared with a zero potential; later
    differences compare adjacent retained boundaries.  Therefore summing the
    raw differences exactly recovers the final retained potential even when
    only a subset of denoising boundaries is replayed.
    """
    if committed_predictions.ndim != 3:
        raise ValueError("committed_predictions must have shape [boundaries, batch, sequence]")
    if committed_predictions.shape[0] == 0:
        raise ValueError("at least one committed boundary is required")
    if labels.shape != committed_predictions.shape[1:]:
        raise ValueError("labels must match the batch and sequence dimensions")

    potentials = []
    boundary_metrics: Dict[str, list[torch.Tensor]] = {}
    for predictions in committed_predictions:
        potential, metrics = partial_grid_potential(
            predictions,
            labels,
            mask_token_id=mask_token_id,
            exact_bonus=exact_bonus,
            incorrect_weight=incorrect_weight,
        )
        potentials.append(potential)
        for key, value in metrics.items():
            boundary_metrics.setdefault(key, []).append(value)
    stacked = torch.stack(potentials, dim=0)
    previous = torch.cat([torch.zeros_like(stacked[:1]), stacked[:-1]], dim=0)
    differences = stacked - previous
    metrics = {key: torch.stack(values, dim=0) for key, values in boundary_metrics.items()}
    metrics.update(
        {
            "trajectory_final_potential": stacked[-1],
            "trajectory_delta": differences,
            "trajectory_regression": (differences < 0).to(torch.float32),
        }
    )
    return differences, stacked, metrics


def continuous_time_group_reward_to_go(
    running_rewards: torch.Tensor,
    terminal_rewards: torch.Tensor,
    *,
    prompt_count: int,
    augmentation_views: int,
    group_size: int,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Construct Algorithm-2-style continuous-time GRPO advantages.

    Running rewards have shape ``[time, rollout]`` and are normalized jointly
    over group *and time* for every prompt/view. Terminal rewards are normalized
    separately over the rollout group. Boundary ``t`` then receives

    ``sum_{s=t}^{T-1} normalized_running[s] / T + normalized_terminal``.

    This intentionally uses the total trajectory length ``T`` rather than the
    number of remaining steps, matching the continuous-time GRPO discretization.
    Augmented views are treated as distinct transformed initial states; each
    view therefore gets its own paper-style group normalization.
    """

    if running_rewards.ndim != 2 or terminal_rewards.ndim != 1:
        raise ValueError("running rewards must be [time, rollout] and terminal rewards flat")
    if running_rewards.shape[0] == 0:
        raise ValueError("at least one running-reward timestep is required")
    expected = prompt_count * augmentation_views * group_size
    if (
        prompt_count <= 0
        or augmentation_views <= 0
        or group_size <= 1
        or running_rewards.shape[1] != expected
        or terminal_rewards.numel() != expected
    ):
        raise ValueError(
            f"expected {expected} prompt/view/group trajectories, found "
            f"{running_rewards.shape[1]} running and {terminal_rewards.numel()} terminal"
        )
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    steps = running_rewards.shape[0]
    running = running_rewards.to(torch.float32).reshape(steps, prompt_count, augmentation_views, group_size)
    running_mean = running.mean(dim=(0, 3), keepdim=True)
    running_variance = (running - running_mean).square().mean(dim=(0, 3), keepdim=True)
    running_std = running_variance.sqrt()
    normalized_running = torch.where(
        running_std > epsilon,
        (running - running_mean) / running_std.clamp_min(epsilon),
        torch.zeros_like(running),
    )

    terminal = terminal_rewards.to(torch.float32).reshape(prompt_count, augmentation_views, group_size)
    terminal_mean = terminal.mean(dim=2, keepdim=True)
    terminal_std = terminal.std(dim=2, correction=0, keepdim=True)
    normalized_terminal = torch.where(
        terminal_std > epsilon,
        (terminal - terminal_mean) / terminal_std.clamp_min(epsilon),
        torch.zeros_like(terminal),
    )

    reverse_cumulative = torch.flip(
        torch.cumsum(torch.flip(normalized_running, dims=(0,)), dim=0),
        dims=(0,),
    )
    advantages = reverse_cumulative / float(steps)
    advantages = advantages + normalized_terminal.unsqueeze(0)
    active = (running_std.squeeze(0).squeeze(-1) > epsilon) | (terminal_std.squeeze(-1) > epsilon)
    flat_advantages = advantages.reshape(steps, expected).detach()
    return (
        flat_advantages,
        active.detach(),
        {
            "continuous_time_running_reward": running_rewards.detach(),
            "continuous_time_normalized_running_reward": (normalized_running.reshape(steps, expected).detach()),
            "continuous_time_terminal_advantage": (normalized_terminal.reshape(expected).detach()),
            "continuous_time_reward_to_go": flat_advantages,
            "continuous_time_running_std": running_std.detach(),
            "continuous_time_terminal_std": terminal_std.detach(),
            "continuous_time_active_fraction": active.to(torch.float32).mean(),
        },
    )


def joint_stepwise_group_advantages(
    stepwise_gains: torch.Tensor,
    *,
    prompt_count: int,
    augmentation_views: int,
    group_size: int,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Normalize denoising gains jointly over trajectory and rollout group.

    Stepwise-Flow-GRPO preserves temporal credit magnitude by using one mean
    and standard deviation over all denoising steps and group members sharing
    an initial state. Each ARC augmentation view is a distinct transformed
    initial state, so it receives an independent time-by-group normalization.
    This differs from normalizing every retained boundary on its own, which
    forces weak late-step noise to the same scale as large early gains.
    """

    if stepwise_gains.ndim != 2 or stepwise_gains.shape[0] == 0:
        raise ValueError("stepwise gains must have shape [time, rollout]")
    expected = prompt_count * augmentation_views * group_size
    if (
        prompt_count <= 0
        or augmentation_views <= 0
        or group_size <= 1
        or stepwise_gains.shape[1] != expected
    ):
        raise ValueError(
            f"expected {expected} prompt/view/group trajectories, found "
            f"{stepwise_gains.shape[1]}"
        )
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    steps = stepwise_gains.shape[0]
    shaped = stepwise_gains.to(torch.float32).reshape(
        steps, prompt_count, augmentation_views, group_size
    )
    mean = shaped.mean(dim=(0, 3), keepdim=True)
    variance = (shaped - mean).square().mean(dim=(0, 3), keepdim=True)
    std = variance.sqrt()
    normalized = torch.where(
        std > epsilon,
        (shaped - mean) / std.clamp_min(epsilon),
        torch.zeros_like(shaped),
    )
    active = std.squeeze(0).squeeze(-1) > epsilon
    flat = normalized.reshape(steps, expected).detach()
    boundary_abs = shaped.abs().mean(dim=(1, 2, 3))
    boundary_abs_ratio = boundary_abs.max() / boundary_abs.min().clamp_min(
        epsilon
    )
    return (
        flat,
        active.detach(),
        {
            "stepwise_joint_gain": stepwise_gains.detach(),
            "stepwise_joint_advantage": flat,
            "stepwise_joint_mean": mean.detach(),
            "stepwise_joint_std": std.detach(),
            "stepwise_joint_active_fraction": active.to(torch.float32).mean(),
            "stepwise_joint_boundary_abs": boundary_abs.detach(),
            "stepwise_joint_boundary_abs_first": boundary_abs[0].detach(),
            "stepwise_joint_boundary_abs_last": boundary_abs[-1].detach(),
            "stepwise_joint_boundary_abs_ratio": boundary_abs_ratio.detach(),
            "stepwise_joint_max_abs_boundary_fraction": (
                boundary_abs.argmax().to(torch.float32)
                / float(max(steps - 1, 1))
            ).detach(),
        },
    )


def denoising_progress_weights(
    boundary_log_probs: torch.Tensor,
    boundary_state_tokens: torch.Tensor,
    final_predictions: torch.Tensor,
    *,
    mask_token_id: int,
    coefficient: float,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Modulate terminal credit by self-generated denoising progress.

    This is the boundary-level DRM analogue of DACA-GRPO's Denoising Progress
    Scores. For adjacent retained boundaries ``k`` and ``k+1``, both policies
    score the *same* final sampled tokens at positions still masked in state
    ``k+1``. Their mean log-probability difference measures how much the
    intervening denoising actions improved belief in the eventual completion.

    Deltas are standardized independently at each boundary across the rollout
    batch. The last retained boundary has no successor, so it reuses the last
    observable delta as in DPS. No labels or verifier outputs are consumed.
    ``coefficient=0`` returns unit weights exactly.
    """
    if boundary_log_probs.ndim != 4:
        raise ValueError("boundary_log_probs must have shape [boundaries, batch, sequence, vocab]")
    if boundary_state_tokens.shape != boundary_log_probs.shape[:3]:
        raise ValueError("boundary_state_tokens must match boundary/batch/sequence dimensions")
    if final_predictions.shape != boundary_log_probs.shape[1:3]:
        raise ValueError("final_predictions must have shape [batch, sequence]")
    if boundary_log_probs.shape[0] == 0:
        raise ValueError("at least one retained boundary is required")
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("coefficient must be finite and nonnegative")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    vocab_size = boundary_log_probs.shape[-1]
    if not 0 <= mask_token_id < vocab_size:
        raise ValueError("mask_token_id is outside the vocabulary")
    if final_predictions.min() < 0 or final_predictions.max() >= vocab_size:
        raise ValueError("final_predictions contains an invalid token id")

    boundary_count, batch_size, _sequence, _vocab = boundary_log_probs.shape
    if coefficient == 0 or boundary_count == 1:
        deltas = boundary_log_probs.new_zeros((boundary_count, batch_size))
        weights = boundary_log_probs.new_ones((boundary_count, batch_size))
        return (
            weights,
            deltas,
            {
                "denoising_progress_delta": deltas,
                "denoising_progress_zscore": deltas,
                "denoising_progress_weight": weights,
                "denoising_progress_active_fraction": deltas.new_zeros(()),
            },
        )

    gather_index = final_predictions.unsqueeze(0).unsqueeze(-1).expand(boundary_count, -1, -1, 1)
    final_token_log_probs = boundary_log_probs.gather(-1, gather_index).squeeze(-1)
    pair_deltas = []
    pair_active = []
    for boundary_index in range(boundary_count - 1):
        next_masked = boundary_state_tokens[boundary_index + 1] == mask_token_id
        active = next_masked.any(dim=1)
        count = next_masked.sum(dim=1).clamp_min(1).to(torch.float32)
        current_score = (final_token_log_probs[boundary_index] * next_masked.to(final_token_log_probs.dtype)).sum(
            dim=1
        ) / count
        next_score = (final_token_log_probs[boundary_index + 1] * next_masked.to(final_token_log_probs.dtype)).sum(
            dim=1
        ) / count
        pair_deltas.append(torch.where(active, next_score - current_score, 0.0))
        pair_active.append(active)

    pair_deltas_tensor = torch.stack(pair_deltas, dim=0)
    pair_active_tensor = torch.stack(pair_active, dim=0)
    # The terminal action has no later prediction from which to estimate its
    # impact. Extrapolate the most recent retained-boundary delta.
    deltas = torch.cat((pair_deltas_tensor, pair_deltas_tensor[-1:].clone()), dim=0)
    active = torch.cat((pair_active_tensor, pair_active_tensor[-1:].clone()), dim=0)

    active_f = active.to(deltas.dtype)
    count = active_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (deltas * active_f).sum(dim=1, keepdim=True) / count
    centered = (deltas - mean) * active_f
    variance = centered.square().sum(dim=1, keepdim=True) / count
    std = variance.sqrt()
    zscore = torch.where(
        active & (std > epsilon),
        centered / std.clamp_min(epsilon),
        torch.zeros_like(centered),
    )
    weights = 1.0 + coefficient * zscore
    return (
        weights,
        deltas,
        {
            "denoising_progress_delta": deltas,
            "denoising_progress_zscore": zscore,
            "denoising_progress_weight": weights,
            "denoising_progress_active_fraction": active_f.mean(),
        },
    )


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
    bundle_reward = mean_reward + minimum_weight * minimum_reward + consistency_weight * consistency
    bundle_centered = bundle_reward - bundle_reward.mean(dim=1, keepdim=True)
    bundle_std = bundle_reward.std(dim=1, correction=0, keepdim=True)
    bundle_advantage = torch.where(
        bundle_std > 1e-6,
        bundle_centered / bundle_std.clamp_min(1e-6),
        torch.zeros_like(bundle_centered),
    )
    combined = local_advantage_coef * local_advantages + generalization_coef * bundle_advantage[:, None, :]
    active = (local_std.squeeze(2) > 1e-6) | (bundle_std > 1e-6)
    return (
        combined.reshape_as(rewards),
        active,
        {
            "bundle_reward": bundle_reward,
            "mean_view_reward": mean_reward,
            "minimum_view_reward": minimum_reward,
            "view_consistency": consistency,
        },
    )


def dopsd_future_teacher_targets(
    teacher_probabilities: torch.Tensor,
    trajectory_masked: torch.Tensor,
    student_steps: torch.Tensor,
    student_masked: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average later on-policy teachers while each student cell stays masked.

    The tensors use ``[batch, step, position, vocabulary]`` and
    ``[batch, step, position]`` layouts.  Eligibility is computed from the
    recorded trajectory rather than from a monotone-commit assumption because
    DRM may remask a previously visible cell.
    """

    if teacher_probabilities.ndim != 4:
        raise ValueError("teacher probabilities must have shape [B, S, L, V]")
    batch_size, step_count, position_count, _ = teacher_probabilities.shape
    if step_count < 2:
        raise ValueError("dOPSD requires at least two trajectory steps")
    if trajectory_masked.shape != (batch_size, step_count, position_count):
        raise ValueError("trajectory mask layout does not match teacher probabilities")
    if not (teacher_probabilities.device == trajectory_masked.device == student_steps.device == student_masked.device):
        raise ValueError("dOPSD trajectory tensors must share one device")
    if trajectory_masked.dtype != torch.bool or student_masked.dtype != torch.bool:
        raise ValueError("dOPSD trajectory masks must be boolean")
    if student_steps.shape != (batch_size,):
        raise ValueError("student step indices must have shape [B]")
    if student_masked.shape != (batch_size, position_count):
        raise ValueError("student mask layout does not match teacher probabilities")
    if student_steps.dtype not in (torch.int32, torch.int64):
        raise ValueError("student step indices must be integers")
    if bool(((student_steps < 0) | (student_steps >= step_count - 1)).any()):
        raise ValueError("student steps must precede the final trajectory step")

    selected_masks = trajectory_masked.gather(
        1,
        student_steps[:, None, None].expand(-1, 1, position_count),
    ).squeeze(1)
    if not torch.equal(selected_masks, student_masked):
        raise ValueError("student mask is not the recorded mask at its selected step")

    probabilities = teacher_probabilities.detach().to(torch.float32)
    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError("teacher probabilities must be finite")
    if bool((probabilities < 0).any()):
        raise ValueError("teacher probabilities must be nonnegative")
    probability_mass = probabilities.sum(dim=-1)
    if not torch.allclose(
        probability_mass,
        torch.ones_like(probability_mass),
        atol=2e-3,
        rtol=2e-3,
    ):
        raise ValueError("teacher probabilities must sum to one")

    step_ids = torch.arange(
        step_count,
        device=student_steps.device,
    )[None, :, None]
    later_and_masked = (step_ids > student_steps[:, None, None]) & trajectory_masked
    teacher_counts = later_and_masked.sum(dim=1)
    eligible = student_masked & (teacher_counts > 0)
    targets = (probabilities * later_and_masked.to(probabilities.dtype).unsqueeze(-1)).sum(
        dim=1
    ) / teacher_counts.clamp_min(1).unsqueeze(-1)
    targets = torch.where(eligible.unsqueeze(-1), targets, 0.0)
    return targets.detach(), eligible, teacher_counts


def topd_trace_aligned_score_function_loss(
    student_log_probabilities: torch.Tensor,
    teacher_log_probabilities: torch.Tensor,
    sampled_tokens: torch.Tensor,
    accepted_actions: torch.Tensor,
    final_predictions: torch.Tensor,
    valid_cells: torch.Tensor,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """TOPD's sampled-token Reverse-KL estimator on one denoising step.

    The action trace is generated by the current student.  Only accepted token
    proposals that survive in the final response contribute, matching
    ``\tilde a_t = {(j, x_j) in a_t : x_j = s_T,j}`` in TOPD.  Each rollout
    row is normalized by its retained position count before rows are averaged;
    callers sum the resulting loss over denoising steps.

    Teacher log probabilities are always detached.  The stopped coefficient
    ``log p_teacher(x) - log p_student(x)`` therefore produces the paper's
    score-function ascent estimator when this returned loss is minimized.
    """

    if student_log_probabilities.ndim != 3:
        raise ValueError("student log probabilities must be [batch, cells, vocab]")
    if teacher_log_probabilities.shape != student_log_probabilities.shape:
        raise ValueError("teacher and student log probabilities must match")
    expected = student_log_probabilities.shape[:2]
    for name, tensor in (
        ("sampled_tokens", sampled_tokens),
        ("accepted_actions", accepted_actions),
        ("final_predictions", final_predictions),
        ("valid_cells", valid_cells),
    ):
        if tensor.shape != expected:
            raise ValueError(f"{name} must match the batch/cell dimensions")
    if sampled_tokens.dtype != torch.long or final_predictions.dtype != torch.long:
        raise ValueError("sampled and final tokens must use torch.long")
    if accepted_actions.dtype != torch.bool or valid_cells.dtype != torch.bool:
        raise ValueError("accepted actions and valid cells must be boolean")
    if not (
        student_log_probabilities.device
        == teacher_log_probabilities.device
        == sampled_tokens.device
        == accepted_actions.device
        == final_predictions.device
        == valid_cells.device
    ):
        raise ValueError("all TOPD tensors must share one device")

    vocabulary_size = student_log_probabilities.shape[-1]
    if bool((sampled_tokens < 0).any()) or bool(
        (sampled_tokens >= vocabulary_size).any()
    ):
        raise ValueError("sampled tokens are outside the vocabulary")
    if bool((final_predictions < 0).any()) or bool(
        (final_predictions >= vocabulary_size).any()
    ):
        raise ValueError("final predictions are outside the vocabulary")

    gather_index = sampled_tokens.unsqueeze(-1)
    student_sampled = student_log_probabilities.gather(-1, gather_index).squeeze(-1)
    teacher_sampled = (
        teacher_log_probabilities.detach()
        .to(torch.float32)
        .gather(-1, gather_index)
        .squeeze(-1)
    )
    student_sampled_float = student_sampled.to(torch.float32)
    trace_aligned = accepted_actions & valid_cells & sampled_tokens.eq(
        final_predictions
    )
    if bool(
        (~torch.isfinite(student_sampled_float[trace_aligned])).any()
        or (~torch.isfinite(teacher_sampled[trace_aligned])).any()
    ):
        raise ValueError("active TOPD sampled-token log probabilities must be finite")

    stopped_gap = (teacher_sampled - student_sampled_float).detach()
    active_float = trace_aligned.to(torch.float32)
    retained_counts = active_float.sum(dim=1)
    per_row_ascent = (
        student_sampled_float * stopped_gap * active_float
    ).sum(dim=1) / retained_counts.clamp_min(1.0)
    active_rows = retained_counts > 0
    # Empty step/row traces contribute zero while the outer mean remains 1/BG.
    loss = -torch.where(
        active_rows,
        per_row_ascent,
        torch.zeros_like(per_row_ascent),
    ).mean()

    accepted_valid = accepted_actions & valid_cells
    accepted_count = accepted_valid.sum().to(torch.float32)
    retained_count = trace_aligned.sum().to(torch.float32)
    if bool(trace_aligned.any()):
        active_gap = stopped_gap[trace_aligned]
        active_student = student_sampled_float[trace_aligned]
        active_teacher = teacher_sampled[trace_aligned]
        gap_mean = active_gap.mean()
        teacher_preferred = (active_gap > 0).to(torch.float32).mean()
        student_log_prob_mean = active_student.mean()
        teacher_log_prob_mean = active_teacher.mean()
        reverse_kl_sample = -active_gap.mean()
    else:
        zero = loss.detach().new_zeros(())
        gap_mean = zero
        teacher_preferred = zero
        student_log_prob_mean = zero
        teacher_log_prob_mean = zero
        reverse_kl_sample = zero
    return loss, {
        "topd_loss": loss.detach(),
        "topd_trace_retained_fraction": retained_count
        / accepted_count.clamp_min(1.0),
        "topd_trace_active_cell_fraction": active_float.mean(),
        "topd_trace_active_row_fraction": active_rows.to(torch.float32).mean(),
        "topd_retained_actions": retained_count,
        "topd_log_probability_gap": gap_mean.detach(),
        "topd_teacher_preferred_fraction": teacher_preferred.detach(),
        "topd_student_sampled_log_probability": student_log_prob_mean.detach(),
        "topd_teacher_sampled_log_probability": teacher_log_prob_mean.detach(),
        "topd_reverse_kl_mc": reverse_kl_sample.detach(),
    }


def topd_trace_aligned_reverse_kl_loss(
    student_log_probabilities: torch.Tensor,
    teacher_log_probabilities: torch.Tensor,
    sampled_tokens: torch.Tensor,
    accepted_actions: torch.Tensor,
    final_predictions: torch.Tensor,
    valid_cells: torch.Tensor,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Exact full-vocabulary TOPD reverse KL on trace-aligned positions.

    TOPD uses the sampled student action only to decide whether a state-position
    pair survived into the final response.  At each retained pair, this variant
    evaluates ``KL(p_student || p_teacher)`` over the complete finite policy
    support.  DRM's vocabulary is tiny, so this is both lower variance and
    essentially the same cost as the sampled-token estimator.
    """

    if student_log_probabilities.ndim != 3:
        raise ValueError("student log probabilities must be [batch, cells, vocab]")
    if teacher_log_probabilities.shape != student_log_probabilities.shape:
        raise ValueError("teacher and student log probabilities must match")
    expected = student_log_probabilities.shape[:2]
    for name, tensor in (
        ("sampled_tokens", sampled_tokens),
        ("accepted_actions", accepted_actions),
        ("final_predictions", final_predictions),
        ("valid_cells", valid_cells),
    ):
        if tensor.shape != expected:
            raise ValueError(f"{name} must match the batch/cell dimensions")
    if sampled_tokens.dtype != torch.long or final_predictions.dtype != torch.long:
        raise ValueError("sampled and final tokens must use torch.long")
    if accepted_actions.dtype != torch.bool or valid_cells.dtype != torch.bool:
        raise ValueError("accepted actions and valid cells must be boolean")
    if not (
        student_log_probabilities.device
        == teacher_log_probabilities.device
        == sampled_tokens.device
        == accepted_actions.device
        == final_predictions.device
        == valid_cells.device
    ):
        raise ValueError("all TOPD tensors must share one device")

    vocabulary_size = student_log_probabilities.shape[-1]
    if bool((sampled_tokens < 0).any()) or bool(
        (sampled_tokens >= vocabulary_size).any()
    ):
        raise ValueError("sampled tokens are outside the vocabulary")
    if bool((final_predictions < 0).any()) or bool(
        (final_predictions >= vocabulary_size).any()
    ):
        raise ValueError("final predictions are outside the vocabulary")

    student_log = student_log_probabilities.to(torch.float32)
    teacher_log = teacher_log_probabilities.detach().to(torch.float32)
    trace_aligned = accepted_actions & valid_cells & sampled_tokens.eq(
        final_predictions
    )
    finite_student = torch.isfinite(student_log)
    finite_teacher = torch.isfinite(teacher_log)
    active_support_mismatch = trace_aligned.unsqueeze(-1) & (
        finite_student != finite_teacher
    )
    if bool(active_support_mismatch.any()):
        raise ValueError("active TOPD teacher/student policy supports differ")
    active_nonfinite = trace_aligned.unsqueeze(-1) & finite_student & (
        ~torch.isfinite(student_log - teacher_log)
    )
    if bool(active_nonfinite.any()):
        raise ValueError("active TOPD log-probability differences must be finite")

    student_probability = torch.where(
        finite_student,
        student_log.exp(),
        torch.zeros_like(student_log),
    )
    log_ratio = torch.where(
        finite_student,
        student_log - teacher_log,
        torch.zeros_like(student_log),
    )
    per_cell_kl = (student_probability * log_ratio).sum(dim=-1)
    active_float = trace_aligned.to(torch.float32)
    retained_counts = active_float.sum(dim=1)
    per_row_loss = (per_cell_kl * active_float).sum(dim=1) / retained_counts.clamp_min(1.0)
    active_rows = retained_counts > 0
    loss = torch.where(
        active_rows,
        per_row_loss,
        torch.zeros_like(per_row_loss),
    ).mean()

    accepted_count = (accepted_actions & valid_cells).sum().to(torch.float32)
    retained_count = trace_aligned.sum().to(torch.float32)
    active_kl = per_cell_kl[trace_aligned]
    mean_kl = active_kl.mean() if active_kl.numel() else loss.detach().new_zeros(())
    return loss, {
        "topd_loss": loss.detach(),
        "topd_trace_retained_fraction": retained_count
        / accepted_count.clamp_min(1.0),
        "topd_trace_active_cell_fraction": active_float.mean(),
        "topd_trace_active_row_fraction": active_rows.to(torch.float32).mean(),
        "topd_retained_actions": retained_count,
        "topd_reverse_kl_exact": mean_kl.detach(),
    }


def dopsd_generalized_jsd_loss(
    student_logits: torch.Tensor,
    teacher_targets: torch.Tensor,
    eligible_cells: torch.Tensor,
    row_weights: torch.Tensor,
    *,
    beta: float = 0.5,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Row-weighted dOPSD loss with a detached trajectory-teacher target.

    Boolean weights preserve the original exact-verifier behavior. Floating
    weights in ``[0, 1]`` support dense, softly verified credit without changing
    the loss scale used by the binary and unverified endpoints.
    """

    if student_logits.ndim != 3:
        raise ValueError("student logits must have shape [B, L, V]")
    if teacher_targets.shape != student_logits.shape:
        raise ValueError("teacher targets must match student logits")
    if not (student_logits.device == teacher_targets.device == eligible_cells.device == row_weights.device):
        raise ValueError("dOPSD loss tensors must share one device")
    if eligible_cells.shape != student_logits.shape[:2]:
        raise ValueError("eligible-cell mask must have shape [B, L]")
    if row_weights.shape != student_logits.shape[:1]:
        raise ValueError("dOPSD row weights must have shape [B]")
    if eligible_cells.dtype != torch.bool:
        raise ValueError("dOPSD eligibility mask must be boolean")
    weights = row_weights.to(torch.float32)
    if not bool(torch.isfinite(weights).all()) or bool(
        ((weights < 0) | (weights > 1)).any()
    ):
        raise ValueError("dOPSD row weights must be finite in [0, 1]")
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("dOPSD divergence beta must be in [0, 1]")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("dOPSD epsilon must be finite and positive")

    teacher = teacher_targets.detach().to(torch.float32)
    student_log_prob = F.log_softmax(student_logits.to(torch.float32), dim=-1)
    student_prob = student_log_prob.exp()
    teacher_log = teacher.clamp_min(epsilon).log()
    if beta == 0.0:
        # dOPSD calls the beta -> 0 endpoint forward KL.  Evaluate the
        # limiting divergence directly so its gradient does not vanish with
        # the unnormalized skew-JSD scale.
        per_cell = (teacher * (teacher_log - student_log_prob)).sum(dim=-1)
    elif beta == 1.0:
        per_cell = (student_prob * (student_log_prob - teacher_log)).sum(dim=-1)
    else:
        mixture = beta * teacher + (1.0 - beta) * student_prob
        mixture_log = mixture.clamp_min(epsilon).log()
        teacher_kl = (teacher * (teacher_log - mixture_log)).sum(dim=-1)
        student_kl = (student_prob * (student_log_prob - mixture_log)).sum(dim=-1)
        per_cell = beta * teacher_kl + (1.0 - beta) * student_kl

    active_weights = weights > 0
    effective = eligible_cells & active_weights[:, None]
    per_row_count = effective.sum(dim=1)
    per_row_loss = (per_cell * effective.to(per_cell.dtype)).sum(dim=1) / per_row_count.clamp_min(1).to(per_cell.dtype)
    per_row_loss = torch.where(
        per_row_count > 0,
        per_row_loss,
        torch.zeros_like(per_row_loss),
    )
    loss = (per_row_loss * weights).mean()
    return loss, {
        # Preserve the historical key for downstream reports while also
        # exposing the endpoint-safe name and exact interpolation setting.
        "dopsd_jsd": loss.detach(),
        "dopsd_divergence": loss.detach(),
        "dopsd_divergence_beta": loss.detach().new_tensor(beta),
        "dopsd_verified_row_fraction": active_weights.float().mean(),
        "dopsd_row_weight_mean": weights.mean(),
        "dopsd_active_row_fraction": (per_row_count > 0).float().mean(),
        "dopsd_eligible_cell_fraction": effective.float().mean(),
    }


def denoising_order_confidence_diagnostics(
    teacher_probabilities: torch.Tensor,
    trajectory_masked: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_label_id: int,
) -> Dict[str, torch.Tensor]:
    """Measure whether partial denoising preferentially reveals easy cells.

    This is a label-informed diagnostic only; none of its values enter the
    optimization objective.  Comparisons use adjacent recorded states where a
    row both reveals at least one valid cell and leaves at least one valid cell
    masked.  That excludes the forced final reveal, for which there is no
    meaningful still-masked comparison.
    """

    if teacher_probabilities.ndim != 4:
        raise ValueError("teacher probabilities must have shape [B, S, L, V]")
    batch_size, step_count, position_count, vocabulary_size = teacher_probabilities.shape
    if step_count < 2:
        raise ValueError("order diagnostics require at least two states")
    if trajectory_masked.shape != (batch_size, step_count, position_count):
        raise ValueError("trajectory mask layout does not match probabilities")
    if labels.shape != (batch_size, position_count):
        raise ValueError("labels must have shape [B, L]")
    if not (teacher_probabilities.device == trajectory_masked.device == labels.device):
        raise ValueError("order diagnostic tensors must share one device")
    if trajectory_masked.dtype != torch.bool:
        raise ValueError("trajectory masks must be boolean")
    if labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("labels must be integer token ids")

    probabilities = teacher_probabilities.detach().to(torch.float32)
    if not bool(torch.isfinite(probabilities).all()) or bool((probabilities < 0).any()):
        raise ValueError("teacher probabilities must be finite and nonnegative")
    if not torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones_like(probabilities[..., 0]),
        atol=2e-3,
        rtol=2e-3,
    ):
        raise ValueError("teacher probabilities must sum to one")

    valid = (labels != int(ignore_label_id)) & (labels >= 0) & (labels < vocabulary_size)
    masked_now = trajectory_masked[:, :-1]
    masked_next = trajectory_masked[:, 1:]
    at_risk = masked_now & valid[:, None, :]
    revealed = at_risk & ~masked_next
    retained = at_risk & masked_next
    comparable = revealed.any(dim=-1) & retained.any(dim=-1)
    revealed = revealed & comparable[:, :, None]
    retained = retained & comparable[:, :, None]

    confidence = probabilities[:, :-1].amax(dim=-1)
    # gather() requires int64 indices; rollout labels are often int32.
    safe_labels = labels.clamp(min=0, max=max(vocabulary_size - 1, 0)).to(
        dtype=torch.long
    )
    gold_probability = (
        probabilities[:, :-1]
        .gather(
            -1,
            safe_labels[:, None, :, None].expand(-1, step_count - 1, -1, 1),
        )
        .squeeze(-1)
    )

    def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values * mask.to(values.dtype)).sum() / mask.sum().clamp_min(1)

    revealed_confidence = masked_mean(confidence, revealed)
    retained_confidence = masked_mean(confidence, retained)
    revealed_gold = masked_mean(gold_probability, revealed)
    retained_gold = masked_mean(gold_probability, retained)
    return {
        "ordering_comparable_transition_fraction": comparable.float().mean(),
        "ordering_revealed_cell_fraction": (
            revealed.sum().to(torch.float32) / (revealed | retained).sum().clamp_min(1).to(torch.float32)
        ),
        "ordering_revealed_confidence": revealed_confidence,
        "ordering_retained_confidence": retained_confidence,
        "ordering_confidence_gap": revealed_confidence - retained_confidence,
        "ordering_revealed_gold_probability": revealed_gold,
        "ordering_retained_gold_probability": retained_gold,
        "ordering_gold_probability_gap": revealed_gold - retained_gold,
    }
