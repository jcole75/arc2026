#!/usr/bin/env python3
"""Bounded mask-aware group-relative policy-gradient post-training for DRM."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Dict, Iterator

import numpy as np
import torch
from torch import nn
import wandb
import yaml

from models.drm_rl import (
    PathStateCritic,
    TerminalEnergyHead,
    TrajectoryFlowNormalizer,
    action_log_probs,
    action_log_probs_with_tokens,
    apmpo_clipped_power_surrogate,
    apmpo_feedback_schedule,
    antithetic_completion_masks,
    apply_position_action,
    arc_verifier_reward,
    blend_terminal_and_critic_policy_loss,
    centralized_sequence_score,
    centralized_sequence_score_from_log_probs,
    clipped_self_normalized_energy_weights,
    completion_action_log_prob,
    continuous_time_group_reward_to_go,
    core_logits,
    correct_trajectory_token_nll,
    critic_gae_advantages,
    decoupled_group_reward_advantages,
    denoising_process_reward_advantages,
    denoising_progress_weights,
    denoising_order_confidence_diagnostics,
    discrete_tilt_matching_loss,
    dopsd_future_teacher_targets,
    dopsd_generalized_jsd_loss,
    espo_clipped_sequence_loss,
    espo_sequence_elbo_scores,
    fixed_state_action_log_probs,
    fixed_state_action_log_probs_from_log_probs,
    fixed_state_branch_advantages,
    gspo_clipped_surrogate,
    truncated_importance_surrogate,
    holder_clipped_surrogate,
    group_pairwise_dpo_loss,
    group_relative_advantages,
    grouped_credit_coefficient_rank_metrics,
    globally_normalized_token_policy_loss,
    masked_selected_action_policy_loss,
    generalized_view_advantages,
    gdsd_tlc_regression_loss,
    greedy_actions,
    greedy_boundary_completion,
    group_centered_rewards,
    latent_action_log_probs,
    latent_loop_action_log_prob,
    linear_auxiliary_anneal_scale,
    local_global_advantage_alignment,
    low_probability_regularization_loss,
    taco_calibrated_token_policy_loss,
    taco_tail_credit_diagnostics,
    topd_trace_aligned_reverse_kl_loss,
    topd_trace_aligned_score_function_loss,
    normalize_terminal_gae_scale,
    monte_carlo_pass_k_advantages,
    orthogonal_diverse_diffusion_logits,
    pass_k_monte_carlo_calibration_loss,
    pmpo_clip_aware_ess_surrogate,
    repeat_batch,
    relative_score_policy_loss,
    retained_latent_cosine_progress,
    row_exact_view_group_advantages,
    sandwiched_policy_gradient_loss,
    signed_advantage_masked_diffusion_loss,
    path_state_feature_pool_bank,
    path_state_features,
    partial_grid_potential,
    pass_at_k_grpo_advantages,
    binary_sign_advantages,
    rl_zvp_token_advantages,
    rldf_clipped_completion_log_prob_from_log_probs,
    policy_log_probs,
    sample_actions,
    sample_raster_actions,
    sampled_boundary_completion,
    sample_fixed_state_branch_completions,
    self_reset_boundary_scores,
    softmax_trajectory_matching_advantages,
    stepwise_effective_rewards,
    joint_stepwise_group_advantages,
    strict_pairwise_energy_ranking_loss,
    token_exact_group_advantages,
    turning_point_stepwise_rewards,
    tree_bottom_up_advantages,
    tree_descendant_means,
    tree_positive_advantage_distillation_loss,
    transform_augmented_group_advantages,
    trajectory_potential_differences,
    trajectory_flow_balance_loss,
    weighted_masked_diffusion_alignment_loss,
    gempo_weighted_log_likelihood_loss,
    wd1_weighted_log_likelihood_loss,
)
from models.mosc_curriculum import (
    build_grouped_rollout_context,
    curriculum_region_kind,
    masked_region_rewards,
    mixed_answer_guided_hint_mask,
)
from models.losses import IGNORE_LABEL_ID
from models.ema import EMAHelper
from puzzle_dataset import augment_arc_batch
from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
from pretrain import (
    PretrainConfig,
    _attach_elastic_recurrence_controls,
    create_model,
    create_dataloader,
    init_train_state,
    save_train_state,
)


@dataclass
class BoundaryRecord:
    step_index: int
    timestep: int
    decode_latent: torch.Tensor
    scratchpad_latent: torch.Tensor
    outer_timestep: torch.Tensor
    mask_fraction: torch.Tensor
    tokens: torch.Tensor
    position_order: torch.Tensor
    keep_count: int
    selection_entropy: float | None = None
    state_tokens: torch.Tensor | None = None
    proposal_log_probs: torch.Tensor | None = None
    critic_features: torch.Tensor | None = None
    critic_feature_pool_bank: dict[str, torch.Tensor] | None = None
    behavior_latent_action_log_prob: torch.Tensor | None = None
    delta_proxy_hidden: torch.Tensor | None = None
    delta_chosen_probability: torch.Tensor | None = None
    delta_token_entropy: torch.Tensor | None = None
    teacher_log_probabilities: torch.Tensor | None = None


@dataclass
class FixedStateBoundaryRecord:
    """One independently selected cached denoising state per rollout row."""

    step_indices: torch.Tensor
    decode_latent: torch.Tensor
    scratchpad_latent: torch.Tensor
    outer_timestep: torch.Tensor
    mask_fraction: torch.Tensor
    state_tokens: torch.Tensor
    proposal_log_probs: torch.Tensor


@dataclass
class FixedStateBranchBatch:
    """Cached DiSPO-style actions and same-state verifier advantages."""

    boundary: FixedStateBoundaryRecord
    completions: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    behavior_log_probs: torch.Tensor
    active_states: torch.Tensor
    action_counts: torch.Tensor


@dataclass
class SlimReplayBatch:
    """Frozen behavior scores and forward corruptions for one SLIM update."""

    candidates: torch.Tensor
    masks: torch.Tensor
    clocks: torch.Tensor
    timesteps: torch.Tensor
    quadrature_weights: torch.Tensor
    advantages: torch.Tensor
    behavior_scores: torch.Tensor
    active_rows: torch.Tensor


@dataclass
class ESPOReplayBatch:
    """Frozen sequence scores and forward corruptions for one ESPO batch."""

    candidates: torch.Tensor
    masks: torch.Tensor
    clocks: torch.Tensor
    timesteps: torch.Tensor
    sample_weights: torch.Tensor
    mask_probabilities: torch.Tensor
    eligible_mask: torch.Tensor
    advantages: torch.Tensor
    behavior_scores: torch.Tensor
    reference_scores: torch.Tensor
    active_rows: torch.Tensor


@dataclass
class DOPSDTraceBatch:
    """One student replay state plus compact full-horizon teacher traces."""

    student_step_indices: torch.Tensor
    decode_latent: torch.Tensor
    scratchpad_latent: torch.Tensor
    outer_timestep: torch.Tensor
    mask_fraction: torch.Tensor
    state_tokens: torch.Tensor
    teacher_probabilities: torch.Tensor
    trajectory_masked: torch.Tensor


@dataclass
class RolloutResult:
    records: list[BoundaryRecord]
    predictions: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    token_exact_advantages: torch.Tensor | None
    trajectory_delta_advantages: torch.Tensor | None
    trajectory_delta_active_groups: torch.Tensor | None
    denoising_progress_weights: torch.Tensor | None
    stepwise_advantages: torch.Tensor | None
    stepwise_active_groups: torch.Tensor | None
    critic_gae_advantages: torch.Tensor | None
    critic_gae_active_groups: torch.Tensor | None
    active_groups: torch.Tensor
    reward_metrics: Dict[str, torch.Tensor]
    rollout_token_log_prob: torch.Tensor
    rollout_position_log_prob: torch.Tensor
    rollout_entropy: torch.Tensor
    row_exact_advantages: torch.Tensor | None = None
    fixed_state_branches: FixedStateBranchBatch | None = None
    continuous_time_advantages: torch.Tensor | None = None
    continuous_time_active_groups: torch.Tensor | None = None
    dopsd_trace: DOPSDTraceBatch | None = None
    policy_action_mask: torch.Tensor | None = None


def _group_exact_activity_metrics(
    exact: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, float]:
    """Separate sparse exact-reward inactivity from shaped-reward activity."""

    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if exact.ndim != 1 or exact.numel() % group_size:
        raise ValueError("exact rewards must be a flat multiple of group_size")

    grouped_correct = exact.detach().to(torch.float32).reshape(
        -1, group_size
    ) > 0.5
    any_correct = grouped_correct.any(dim=1)
    all_correct = grouped_correct.all(dim=1)
    mixed = any_correct & ~all_correct
    return {
        "exact_all_wrong_group_fraction": float((~any_correct).float().mean()),
        "exact_mixed_group_fraction": float(mixed.float().mean()),
        "exact_all_correct_group_fraction": float(all_correct.float().mean()),
        "exact_active_group_fraction": float(mixed.float().mean()),
        "exact_advantage_collapse_rate": float(
            (all_correct | ~any_correct).float().mean()
        ),
    }


def _group_shaped_activity_metrics(
    rewards: torch.Tensor,
    *,
    group_size: int,
    epsilon: float = 1e-6,
) -> dict[str, float]:
    """Report AVSPO-style local collapse for the shaped ARC reward.

    This diagnostic deliberately follows the physical rollout groups before
    any cross-view bundle credit is added.  A locally homogeneous group can
    therefore be marked collapsed even when generalized-view credit later
    makes its optimizer contribution nonzero.  Keeping both measurements
    distinguishes reward collapse from recovery by transformed siblings.
    """

    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if rewards.ndim != 1 or rewards.numel() % group_size:
        raise ValueError("rewards must be a flat multiple of group_size")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not bool(torch.isfinite(rewards).all()):
        raise ValueError("rewards must be finite")

    group_std = rewards.detach().to(torch.float32).reshape(
        -1, group_size
    ).std(dim=1, correction=0)
    collapsed = group_std <= epsilon
    return {
        "group_reward_std": float(group_std.mean()),
        "shaped_advantage_collapse_rate": float(collapsed.float().mean()),
        "shaped_active_group_fraction": float((~collapsed).float().mean()),
    }


def _gepo_group_entropy_diagnostics(
    rollout_token_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    exact: torch.Tensor,
    *,
    group_size: int,
    beta_low: float = 0.2,
    beta_high: float = 0.3,
    epsilon: float = 1e-8,
) -> dict[str, float]:
    """Measure whether GEPO-style cross-group entropy shaping is warranted.

    GEPO estimates per-token response entropy from sampled sequence negative
    log likelihood. DRM records a mean sampled-token log probability at every
    denoising boundary, so the closest zero-overhead diagnostic is the mean
    token NLL over those fixed boundaries and then over each physical rollout
    group. This deliberately excludes the separately sampled Plackett--Luce
    remasking action and does not alter advantages.

    The current-batch thresholds use GEPO's published ``beta_low=0.2`` and
    ``beta_high=0.3``. They are diagnostic only: the paper's EMA threshold
    state is not introduced unless the measured eligible advantage mass is
    large enough to justify a causal training arm.
    """

    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if rollout_token_log_prob.ndim != 2:
        raise ValueError("rollout token log probabilities must be [batch, boundary]")
    batch_size = rollout_token_log_prob.shape[0]
    if batch_size == 0 or batch_size % group_size:
        raise ValueError("rollout batch must be a nonempty multiple of group_size")
    if advantages.shape != (batch_size,) or exact.shape != (batch_size,):
        raise ValueError("advantages and exact rewards must match rollout batch")
    if not all(math.isfinite(value) and value >= 0 for value in (beta_low, beta_high)):
        raise ValueError("GEPO beta thresholds must be finite and nonnegative")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    log_prob = rollout_token_log_prob.detach().to(torch.float32)
    advantage = advantages.detach().to(torch.float32)
    exact_reward = exact.detach().to(torch.float32)
    if not bool(torch.isfinite(log_prob).all()):
        raise ValueError("rollout token log probabilities must be finite")
    if not bool(torch.isfinite(advantage).all()):
        raise ValueError("advantages must be finite")
    if not bool(torch.isfinite(exact_reward).all()):
        raise ValueError("exact rewards must be finite")

    trajectory_nll = -log_prob.mean(dim=1)
    grouped_nll = trajectory_nll.reshape(-1, group_size)
    group_entropy = grouped_nll.mean(dim=1)
    entropy_mean = group_entropy.mean()
    entropy_std = group_entropy.std(correction=0)
    low_threshold = entropy_mean - beta_low * entropy_std
    high_threshold = entropy_mean + beta_high * entropy_std
    low_groups = group_entropy < low_threshold
    high_groups = group_entropy > high_threshold

    grouped_advantage = advantage.reshape(-1, group_size)
    low_positive = low_groups[:, None] & (grouped_advantage > 0)
    high_negative = high_groups[:, None] & (grouped_advantage < 0)
    eligible = low_positive | high_negative
    total_abs_advantage = grouped_advantage.abs().sum()
    eligible_abs_advantage = grouped_advantage.abs().masked_fill(~eligible, 0).sum()

    grouped_correct = exact_reward.reshape(-1, group_size) > 0.5
    exact_mixed = grouped_correct.any(dim=1) & ~grouped_correct.all(dim=1)
    mixed_entropy = group_entropy[exact_mixed]
    mixed_eligible = eligible & exact_mixed[:, None]
    mixed_abs_advantage = grouped_advantage.abs().masked_fill(
        ~exact_mixed[:, None], 0
    ).sum()
    mixed_eligible_abs_advantage = grouped_advantage.abs().masked_fill(
        ~mixed_eligible, 0
    ).sum()

    def safe_fraction(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
        if float(denominator) <= epsilon:
            return 0.0
        return float(numerator / denominator)

    return {
        "gepo_group_entropy_mean": float(entropy_mean),
        "gepo_group_entropy_std": float(entropy_std),
        "gepo_group_entropy_min": float(group_entropy.min()),
        "gepo_group_entropy_max": float(group_entropy.max()),
        "gepo_group_entropy_cv": float(entropy_std / entropy_mean.abs().clamp_min(epsilon)),
        "gepo_low_entropy_threshold": float(low_threshold),
        "gepo_high_entropy_threshold": float(high_threshold),
        "gepo_low_entropy_group_fraction": float(low_groups.float().mean()),
        "gepo_high_entropy_group_fraction": float(high_groups.float().mean()),
        "gepo_eligible_action_fraction": float(eligible.float().mean()),
        "gepo_eligible_advantage_abs_fraction": safe_fraction(
            eligible_abs_advantage, total_abs_advantage
        ),
        "gepo_exact_mixed_group_fraction": float(exact_mixed.float().mean()),
        "gepo_exact_mixed_entropy_mean": (
            float(mixed_entropy.mean()) if mixed_entropy.numel() else 0.0
        ),
        "gepo_exact_mixed_entropy_std": (
            float(mixed_entropy.std(correction=0)) if mixed_entropy.numel() else 0.0
        ),
        "gepo_exact_mixed_eligible_advantage_abs_fraction": safe_fraction(
            mixed_eligible_abs_advantage, mixed_abs_advantage
        ),
    }


def branch_rollout_state(
    carry: ACTLoopState,
    batch: Dict[str, torch.Tensor],
    current_grid: torch.Tensor,
    puzzle_prefix: torch.Tensor,
    *,
    branching_factor: int,
) -> tuple[ACTLoopState, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Clone a shared DRM prefix into contiguous, independent child states.

    ``repeat_interleave`` keeps all descendants of a parent contiguous, which
    matches the balanced-tree reward layout used by bottom-up credit.  Every
    returned tensor owns fresh storage; mutating one child cannot corrupt its
    siblings or the shared parent prefix.
    """

    if branching_factor <= 1:
        raise ValueError("branching_factor must exceed one")
    batch_size = current_grid.shape[0]
    if puzzle_prefix.shape[0] != batch_size:
        raise ValueError("puzzle prefix and current grid batch sizes differ")

    def repeat_tensor(tensor: torch.Tensor | None, name: str) -> torch.Tensor | None:
        if tensor is None:
            return None
        if tensor.shape[0] != batch_size:
            raise ValueError(f"{name} does not match the branch batch size")
        return tensor.repeat_interleave(branching_factor, dim=0).clone()

    branched_batch = repeat_batch(batch, branching_factor)
    recurrent = carry.recurrent_state
    decode_latent = repeat_tensor(recurrent.decode_latent, "decode_latent")
    scratchpad_latent = repeat_tensor(
        recurrent.scratchpad_latent, "scratchpad_latent"
    )
    step_count = repeat_tensor(carry.step_count, "step_count")
    is_halted = repeat_tensor(carry.is_halted, "is_halted")
    assert decode_latent is not None
    assert scratchpad_latent is not None
    assert step_count is not None
    assert is_halted is not None
    branched_carry = ACTLoopState(
        recurrent_state=RecurrentState(
            decode_latent=decode_latent,
            scratchpad_latent=scratchpad_latent,
            outer_timestep=repeat_tensor(
                recurrent.outer_timestep, "outer_timestep"
            ),
            mask_fraction=repeat_tensor(
                recurrent.mask_fraction, "mask_fraction"
            ),
        ),
        step_count=step_count,
        is_halted=is_halted,
        active_batch=branched_batch,
        task_prefix=repeat_tensor(carry.task_prefix, "task_prefix"),
    )
    branched_grid = repeat_tensor(current_grid, "current_grid")
    branched_prefix = repeat_tensor(puzzle_prefix, "puzzle_prefix")
    assert branched_grid is not None
    assert branched_prefix is not None
    return branched_carry, branched_batch, branched_grid, branched_prefix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument(
        "--data-path",
        help=(
            "Override both training and test dataset paths. This is required "
            "for post-TTT task adaptation so RL samples only the evaluation "
            "suite's support-derived training split."
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--augmentation-views", type=int, default=1)
    parser.add_argument(
        "--augmentation-view-mode",
        choices=("full", "row_aligned"),
        default="full",
        help=(
            "Full D4/color/translation views, or row-preserving color plus "
            "identity/left-right reflection views for row-exact GRPO."
        ),
    )
    parser.add_argument(
        "--view-credit-mode",
        choices=("generalized", "transform_pooled"),
        default="generalized",
        help=(
            "Candidate-index-coupled generalized view credit, or faithful "
            "TA-GRPO credit pooled across every transformed-view rollout."
        ),
    )
    parser.add_argument(
        "--view-pool-normalization",
        choices=("group_std", "center_only"),
        default="group_std",
        help=(
            "TA-GRPO reward normalization: ordinary per-group standard "
            "deviation or center-only Dr. GRPO/RLOO-style credit."
        ),
    )
    parser.add_argument("--generalization-minimum-weight", type=float, default=0.5)
    parser.add_argument("--generalization-consistency-weight", type=float, default=0.25)
    parser.add_argument("--generalization-advantage-coef", type=float, default=1.0)
    parser.add_argument("--local-advantage-coef", type=float, default=1.0)
    parser.add_argument(
        "--exact-reward-mode",
        choices=("decoded", "strict", "content_only"),
        default="decoded",
        help=(
            "Evaluator-faithful decoded ARC exact reward, the stronger "
            "zero-outside-canvas diagnostic, or the historical content-only "
            "verifier retained solely for matched diagnostics."
        ),
    )
    parser.add_argument(
        "--decoded-exact-bonus-weight",
        type=float,
        default=0.0,
        help=(
            "Additional evaluator-decoded exact completion bonus on top of "
            "the selected exact reward. With exact-reward-mode=content_only, "
            "this forms a hierarchical content-plus-decoded-exact reward."
        ),
    )
    parser.add_argument(
        "--pass-at-k",
        type=int,
        default=1,
        help="Target K for direct binary Pass@K GRPO advantage reweighting.",
    )
    parser.add_argument(
        "--pass-at-k-exact-coef",
        type=float,
        default=0.0,
        help=(
            "Convex blend of direct exact-verifier Pass@K advantages with "
            "the ordinary shaped ARC terminal advantages."
        ),
    )
    parser.add_argument(
        "--binary-sign-exact-coef",
        type=float,
        default=0.0,
        help=(
            "Convex blend of fixed-baseline exact-verifier Sign advantages "
            "(wrong=-1, correct=+1) with ordinary shaped ARC advantages."
        ),
    )
    parser.add_argument(
        "--rl-zvp-exact-coef",
        type=float,
        default=0.0,
        help=(
            "Convex replacement by RL-ZVP exact credit: ordinary exact-GRPO "
            "on mixed groups and entropy-guided token credit on exact "
            "all-wrong/all-correct groups."
        ),
    )
    parser.add_argument(
        "--rl-zvp-alpha",
        type=float,
        default=1.0,
        help="Entropy-guided token-advantage scale for RL-ZVP groups.",
    )
    parser.add_argument(
        "--rldf-coef",
        type=float,
        default=0.0,
        help=(
            "Convex replacement of sampled boundary-token REINFORCE by an "
            "RLDF-inspired clipped final-clean-grid score from the same "
            "recorded recurrent state. The position-policy term is retained."
        ),
    )
    parser.add_argument(
        "--rldf-probability-threshold",
        type=float,
        default=0.2,
        help="Minimum final-target probability retained by RLDF replay.",
    )
    parser.add_argument(
        "--rldf-sampling-temperature",
        type=float,
        default=1.0,
        help=(
            "Temperature for Gumbel-top-k sampling of replay boundaries from "
            "their sampled-action surprisal."
        ),
    )
    parser.add_argument(
        "--token-objective",
        choices=(
            "reinforce",
            "gdsd_tlc",
            "udm_grpo",
            "spg",
            "espo",
            "wd1",
            "wd1_stepwise",
            "gempo",
            "slim_grpo",
            "dga",
            "pairwise_dpo",
            "trafl",
            "rspo",
            "dopsd",
            "sdrl",
            "topd",
            "grow",
            "dtm",
        ),
        default="reinforce",
        help=(
            "Use sampled-action REINFORCE, reward-guided token-logit "
            "centralized regression, final-clean-action forward-reconstruction "
            "GRPO, quadrature trace-free sequence GRPO, Diffusion-Gibbs "
            "Alignment, behavior-referenced pairwise "
            "DPO, reference-anchored trajectory flow balancing, relative-"
            "score policy optimization, or trajectory-derived on-policy "
            "self-distillation, joint reward plus sampler distillation, or "
            "signed advantage-weighted categorical denoising with a frozen-"
            "reference anchor, or variance-controlled Discrete Tilt Matching."
        ),
    )
    parser.add_argument(
        "--reinforce-token-normalization",
        choices=("boundary_mean", "global_action_mean"),
        default="boundary_mean",
        help=(
            "For one-epoch sampled-action REINFORCE, either give recorded "
            "denoising boundaries equal token weight (legacy) or normalize "
            "the token score-function term over every committed cell action "
            "across all recorded boundaries (DiPO/DAPO-style ablation)."
        ),
    )
    parser.add_argument(
        "--reinforce-action-score",
        choices=("normalized", "exact_augmented"),
        default="normalized",
        help=(
            "Use the legacy normalized retained-token plus position score, or "
            "the exact augmented action score containing every sampled token "
            "proposal and the unnormalized Plackett-Luce commit prefix."
        ),
    )
    parser.add_argument(
        "--exact-augmented-action-scale",
        type=float,
        default=1 / 900,
        help=(
            "Fixed multiplier for exact augmented-action REINFORCE; 1/900 "
            "normalizes by the maximum ARC canvas cell count."
        ),
    )
    parser.add_argument(
        "--tree-objective",
        choices=("none", "terminal", "bottom_up", "tmpo"),
        default="none",
        help=(
            "Use shared-prefix balanced-tree rollouts with ordinary terminal "
            "credit, bottom-up sibling credit, or one-epoch Softmax-TB "
            "trajectory matching."
        ),
    )
    parser.add_argument(
        "--tree-branch-indices",
        type=int,
        nargs="+",
        default=[12, 15],
        help="Zero-based DRM inference boundaries where stochastic branching occurs.",
    )
    parser.add_argument("--tree-branching-factor", type=int, default=2)
    parser.add_argument("--tmpo-beta", type=float, default=1.0)
    parser.add_argument(
        "--tree-path-log-prob-scale",
        type=float,
        default=1 / 900,
        help=(
            "Fixed scale applied to exact path log probabilities for Softmax-TB; "
            "1/900 matches per-grid-dimension normalization on ARC canvases."
        ),
    )
    parser.add_argument(
        "--tree-self-distill-lambda-max",
        type=float,
        default=0.0,
        help=(
            "Maximum d-TreeRPO positive-sibling distillation coefficient. "
            "Zero preserves the historical tree objectives exactly."
        ),
    )
    parser.add_argument("--tree-self-distill-gamma", type=float, default=2.0)
    parser.add_argument("--tree-self-distill-tau-max", type=float, default=2.0)
    parser.add_argument("--tree-self-distill-tau-beta", type=float, default=0.7)
    parser.add_argument(
        "--gdsd-psi",
        type=float,
        default=0.5,
        help=(
            "Advantage target scale for gdsd_tlc. Psi 0.5 matches the "
            "initial token-gradient scale of length-normalized REINFORCE."
        ),
    )
    parser.add_argument(
        "--dpo-beta",
        type=float,
        default=0.1,
        help="Scale for behavior-referenced pairwise trajectory DPO.",
    )
    parser.add_argument(
        "--dpo-min-reward-gap",
        type=float,
        default=1e-6,
        help="Minimum verifier-reward difference defining a preferred pair.",
    )
    parser.add_argument(
        "--trafl-beta",
        type=float,
        default=1.0,
        help="Reward-tilt sharpness for trajectory flow balancing.",
    )
    parser.add_argument("--trafl-hidden-size", type=int, default=256)
    parser.add_argument("--trafl-head-learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--trafl-mask-samples",
        type=int,
        default=4,
        help="Positive even count of antithetic completion-mask surrogates.",
    )
    parser.add_argument(
        "--rspo-feedback-scale",
        type=float,
        default=0.01,
        help="Lambda multiplying centered current-reference score feedback.",
    )
    parser.add_argument(
        "--rspo-mask-samples",
        type=int,
        default=2,
        help="Positive even count of coupled current/reference score masks.",
    )
    parser.add_argument(
        "--udm-mask-samples",
        type=int,
        default=3,
        help=(
            "Number of forward-corrupted final-completion states per UDM-GRPO "
            "rollout."
        ),
    )
    parser.add_argument(
        "--udm-timestep-region",
        choices=("very_high_noise", "high_noise", "uniform"),
        default="high_noise",
        help=(
            "Sample UDM-GRPO forward timesteps from scheduler states with mask "
            "ratio at least 0.8 (MaskGRPO's visual truncation), from the "
            "high-noise half, or from the full pretraining range."
        ),
    )
    parser.add_argument(
        "--spg-eubo-beta",
        type=float,
        default=1.5,
        help="Power parameter for SPG's negative-advantage evidence upper bound.",
    )
    parser.add_argument(
        "--spg-mixture-weight",
        type=float,
        default=0.5,
        help="Weight on the EUBO versus ELBO for SPG negative advantages.",
    )
    parser.add_argument(
        "--espo-iterations",
        type=int,
        default=2,
        help="Optimizer updates that reuse each frozen ESPO rollout batch.",
    )
    parser.add_argument(
        "--espo-mask-samples",
        type=int,
        default=2,
        help="Gauss-Legendre forward-corruption samples in each sequence ELBO.",
    )
    parser.add_argument(
        "--espo-kl-coef",
        type=float,
        default=0.01,
        help="Frozen-reference k2 coefficient for ESPO.",
    )
    parser.add_argument(
        "--espo-clip-low",
        type=float,
        default=0.2,
        help="Lower asymmetric sequence-ratio clipping width for ESPO.",
    )
    parser.add_argument(
        "--espo-clip-high",
        type=float,
        default=0.2,
        help="Upper asymmetric sequence-ratio clipping width for ESPO.",
    )
    parser.add_argument(
        "--espo-surrogate-mode",
        choices=("conditional_grpo", "stable_drl"),
        default="conditional_grpo",
        help=(
            "ESPO's conditional PPO surrogate, or StableDRL unconditional "
            "log clipping plus group-wise self-normalization."
        ),
    )
    parser.add_argument(
        "--stable-drl-log-clip",
        type=float,
        default=5.0,
        help="Symmetric log-importance-ratio clip for StableDRL.",
    )
    parser.add_argument(
        "--wd1-temperature",
        type=float,
        default=1.0,
        help="Psi multiplying centered rewards before wd1 softmax weighting.",
    )
    parser.add_argument(
        "--wd1-weight-normalization",
        choices=("global", "group"),
        default="global",
        help=(
            "Normalize wd1 positive/negative weights over the full rollout "
            "batch as released, or independently within each ARC puzzle."
        ),
    )
    parser.add_argument(
        "--wd1-mask-samples",
        type=int,
        default=1,
        help="Fresh forward-corruption likelihood samples per wd1 update.",
    )
    parser.add_argument(
        "--gempo-temperature",
        type=float,
        default=1.0,
        help="GeMPO linear-measure regularization temperature lambda.",
    )
    parser.add_argument(
        "--gempo-negative-floor",
        type=float,
        default=0.0,
        help="Nonpositive signed GeMPO weight floor; zero is GeMPO-Linear.",
    )
    parser.add_argument(
        "--slim-quadrature-nodes",
        type=int,
        default=3,
        help="Gauss-Legendre nodes for trace-free SLIM-RL policy integration.",
    )
    parser.add_argument(
        "--slim-kl-coef",
        type=float,
        default=0.01,
        help="Behavior-policy k3 coefficient for the SLIM-RL sequence ratio.",
    )
    parser.add_argument(
        "--slim-minibatch-size",
        type=int,
        default=8,
        help=(
            "Rollout rows per optimizer update after behavior scores for the "
            "entire SLIM batch have been cached."
        ),
    )
    parser.add_argument(
        "--on-policy-elbo-coef",
        type=float,
        default=0.0,
        help=(
            "DiPOD-style unweighted denoising-ELBO coefficient on the same "
            "on-policy final completions used by UDM-GRPO."
        ),
    )
    parser.add_argument(
        "--on-policy-elbo-mask-samples",
        type=int,
        default=3,
        help="Forward-corruption samples for on-policy ELBO self-distillation.",
    )
    parser.add_argument(
        "--on-policy-elbo-timestep-region",
        choices=("high_noise", "uniform", "quadrature_uniform"),
        default="high_noise",
        help=(
            "Forward timestep estimator for the DiPOD-style ELBO term. "
            "quadrature_uniform uses Gauss-Legendre nodes over the complete "
            "diffusion-time interval while retaining stochastic masks."
        ),
    )
    parser.add_argument(
        "--dopsd-coef",
        type=float,
        default=1.0,
        help="Scale for verified trajectory-derived on-policy JSD.",
    )
    parser.add_argument(
        "--dopsd-mask-threshold",
        type=float,
        default=0.5,
        help="Student states must have a masked fraction strictly above this value.",
    )
    parser.add_argument(
        "--dopsd-jsd-beta",
        type=float,
        default=0.5,
        help=(
            "Teacher mixture weight in generalized dOPSD JSD; 0 selects "
            "the paper-default forward KL and 1 selects reverse KL."
        ),
    )
    parser.add_argument(
        "--dopsd-verifier",
        choices=("exact", "cell_validity", "none"),
        default="exact",
        help=(
            "Gate trajectory self-distillation to exact support rollouts, "
            "weight rows by squared support-cell accuracy times spatial validity, "
            "or apply the unverified control to every eligible row."
        ),
    )
    parser.add_argument(
        "--topd-teacher-config",
        help=(
            "Source YAML for the frozen TOPD teacher. Required only for the "
            "topd token objective so teacher and student may use distinct but "
            "checkpoint-compatible DRM architectures."
        ),
    )
    parser.add_argument(
        "--topd-teacher-checkpoint",
        help="Frozen stronger DRM checkpoint queried on student rollout states.",
    )
    parser.add_argument(
        "--topd-coef",
        type=float,
        default=1.0,
        help="Scale for trace-aligned Reverse-KL distillation.",
    )
    parser.add_argument(
        "--topd-divergence-mode",
        choices=("sampled_token", "full_vocab"),
        default="sampled_token",
        help=(
            "Use TOPD's sampled-token score-function estimator or exact "
            "full-vocabulary reverse KL on each retained state-position pair."
        ),
    )
    parser.add_argument(
        "--rollout-inference-steps",
        type=int,
        default=None,
        help=(
            "Override the checkpoint config's denoising horizon for online "
            "rollouts without changing checkpoint-compatible parameters."
        ),
    )
    parser.add_argument("--dga-energy-hidden-size", type=int, default=256)
    parser.add_argument("--dga-energy-learning-rate", type=float, default=3e-4)
    parser.add_argument("--dga-energy-epochs", type=int, default=1)
    parser.add_argument("--dga-energy-beta", type=float, default=1.0)
    parser.add_argument("--dga-min-reward-gap", type=float, default=1e-6)
    parser.add_argument("--dga-temperature", type=float, default=1.0)
    parser.add_argument("--dga-weight-clip-factor", type=float, default=2.0)
    parser.add_argument("--dga-kl-coef", type=float, default=0.01)
    parser.add_argument(
        "--dga-weight-source",
        choices=("energy", "raw_reward"),
        default="energy",
        help="Learn terminal energies or directly Gibbs-weight verifier rewards.",
    )
    parser.add_argument(
        "--dga-mask-samples",
        type=int,
        default=3,
        help="Uniform forward-corruption draws per energy-weighted completion.",
    )
    parser.add_argument(
        "--grow-reference-kl-coef",
        type=float,
        default=0.025,
        help=(
            "Frozen-reference same-state KL stabilizing signed categorical "
            "GROW updates. This is the DRM analogue of the paper's W2 anchor."
        ),
    )
    parser.add_argument(
        "--grow-mask-samples",
        type=int,
        default=3,
        help="Uniform forward-corruption samples per signed GROW update.",
    )
    parser.add_argument(
        "--dtm-tilt-increment",
        type=float,
        default=1.0,
        help="Reward-tilt increment h applied at each phase boundary.",
    )
    parser.add_argument(
        "--dtm-phase-steps",
        type=int,
        default=100,
        help=(
            "Student updates per fixed-teacher DTM phase. The EMA student is "
            "promoted into both policy and teacher at every phase boundary."
        ),
    )
    parser.add_argument(
        "--dtm-reference-update",
        choices=("phase_boundary_ema_promotion", "frozen_source"),
        default="phase_boundary_ema_promotion",
        help=(
            "Update the categorical DTM reference by phasewise EMA promotion "
            "or keep the exact source frozen for the complete run. The latter "
            "is a coverage-preserving rehearsal control, not paper-faithful DTM."
        ),
    )
    parser.add_argument(
        "--dtm-ema-decay",
        type=float,
        default=0.95,
        help="Within-phase EMA decay used for DTM phase-boundary promotion.",
    )
    parser.add_argument(
        "--dtm-mask-samples",
        type=int,
        default=3,
        help="Uniform forward-corruption samples per categorical DTM update.",
    )
    parser.add_argument(
        "--dtm-max-log-weight",
        type=float,
        default=5.0,
        help="Symmetric numerical clip for h times group-centered reward.",
    )
    parser.add_argument(
        "--token-exact-coef",
        type=float,
        default=0.0,
        help=(
            "Coefficient for per-cell terminal exactness GRPO credit. Zero "
            "preserves the scalar trajectory objective exactly."
        ),
    )
    parser.add_argument(
        "--token-exact-min-cell-accuracy",
        type=float,
        default=0.0,
        help=(
            "Apply cell-local credit only to candidates at or above this "
            "terminal valid-cell accuracy. Zero preserves historical "
            "token-exact GRPO exactly."
        ),
    )
    parser.add_argument(
        "--token-exact-anneal-start-fraction",
        type=float,
        default=1.0,
        help=(
            "Training fraction through which token-exact credit remains fully "
            "active. The default 1.0 preserves a fixed coefficient."
        ),
    )
    parser.add_argument(
        "--token-exact-anneal-end-fraction",
        type=float,
        default=1.0,
        help=(
            "Training fraction at which token-exact credit reaches zero, "
            "leaving a scalar-only consolidation tail."
        ),
    )
    parser.add_argument(
        "--row-exact-coef",
        type=float,
        default=0.0,
        help=(
            "Coefficient for exact-row GRPO credit pooled across row-aligned "
            "augmentation views and rollout candidates."
        ),
    )
    parser.add_argument(
        "--mosc",
        action="store_true",
        help=(
            "Use the support-only masked-output subproblem curriculum and "
            "assign policy credit only to its hidden actions."
        ),
    )
    parser.add_argument(
        "--mosc-patch-cells",
        type=int,
        default=4,
        help="Connected hidden-cell count in the MOSC patch stage.",
    )
    parser.add_argument(
        "--mosc-cell-reward-weight",
        type=float,
        default=0.5,
        help="Blend weight on hidden-region cell accuracy versus region exact.",
    )
    parser.add_argument(
        "--mosc-reveal-context",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reveal non-hidden valid output actions. Disable for the matched "
            "zero-reveal control with the same region rewards/action count."
        ),
    )
    parser.add_argument(
        "--mosc-mixed-context",
        action="store_true",
        help=(
            "Mix half zero-reveal and half revealed candidates inside each "
            "region group, following AG-GRPO-style shared credit."
        ),
    )
    parser.add_argument(
        "--trajectory-delta-coef",
        type=float,
        default=0.0,
        help=(
            "Coefficient for group-relative potential differences between "
            "retained post-action denoising boundaries. Zero preserves the "
            "terminal-reward objective exactly."
        ),
    )
    parser.add_argument(
        "--continuous-time-rtg-coef",
        type=float,
        default=0.0,
        help=(
            "Convex replacement weight for Algorithm-2-style continuous-time "
            "reward-to-go credit. At one, normalize potential-difference "
            "running rewards jointly over group and time, normalize terminal "
            "reward separately, and use that boundary advantage exclusively."
        ),
    )
    parser.add_argument(
        "--trajectory-potential-exact-bonus",
        type=float,
        default=1.0,
        help="Exact-grid bonus in the partial committed-grid potential.",
    )
    parser.add_argument(
        "--trajectory-potential-incorrect-weight",
        type=float,
        default=1.0,
        help="Penalty for each incorrect committed target cell.",
    )
    parser.add_argument(
        "--denoising-progress-coef",
        type=float,
        default=0.0,
        help=(
            "DACA-style boundary credit modulation from improvement in the "
            "model's belief in its own final sampled grid. Zero preserves "
            "the terminal-reward objective exactly."
        ),
    )
    parser.add_argument(
        "--denoising-process-reward-coef",
        type=float,
        default=0.0,
        help=(
            "ACL-2026 DPR coefficient added to binary-exact-positive terminal "
            "rollouts using exact-success continuations from one random cached "
            "intermediate state. Zero preserves terminal GRPO exactly."
        ),
    )
    parser.add_argument(
        "--denoising-process-branches",
        type=int,
        default=2,
        help="Fresh cached-state suffix continuations per rollout for DPR.",
    )
    parser.add_argument(
        "--stepwise-advantage-coef",
        type=float,
        default=0.0,
        help=(
            "EGSPO-SA coefficient for terminal reward plus terminal-minus-"
            "greedy-one-shot reward at each retained boundary. Zero preserves "
            "the terminal group-relative objective exactly."
        ),
    )
    parser.add_argument(
        "--stepwise-credit-mode",
        choices=(
            "terminal_delta",
            "adjacent_one_shot",
            "joint_adjacent_one_shot",
            "turning_point_one_shot",
            "papo_one_shot",
        ),
        default="terminal_delta",
        help=(
            "Choose historical EGSPO terminal-minus-one-shot credit, a "
            "TP-GRPO-inspired adjacent-completion/turning-point replacement, "
            "Stepwise-Flow-GRPO-style joint time/group gain normalization, "
            "or PAPO terminal-plus-sampled-one-step process reward."
        ),
    )
    parser.add_argument(
        "--turning-point-include-initial-aligned",
        action="store_true",
        help=(
            "In TP-inspired mode, apply the paper's optional aligned-start "
            "aggregation rule to the earliest retained boundary."
        ),
    )
    parser.add_argument(
        "--fixed-state-step-coef",
        type=float,
        default=0.0,
        help=(
            "DiSPO-style coefficient for same-state alternative fills of "
            "currently masked positions. Zero preserves terminal GRPO exactly."
        ),
    )
    parser.add_argument(
        "--fixed-state-branches",
        type=int,
        default=2,
        help="Number of cached-logit completion branches per selected state.",
    )
    parser.add_argument(
        "--fixed-state-late-power",
        type=float,
        default=4.0,
        help="Exponent for late-biased intermediate-boundary sampling.",
    )
    parser.add_argument(
        "--critic-gae-coef",
        type=float,
        default=0.0,
        help=(
            "Coefficient for a disposable path-state critic and boundary-level "
            "GAE residual objective. Zero preserves critic-free training exactly."
        ),
    )
    parser.add_argument("--critic-hidden-size", type=int, default=256)
    parser.add_argument("--critic-learning-rate", type=float, default=3e-4)
    parser.add_argument("--critic-epochs", type=int, default=1)
    parser.add_argument("--critic-gamma", type=float, default=1.0)
    parser.add_argument("--critic-gae-lambda", type=float, default=0.95)
    parser.add_argument("--critic-polyak", type=float, default=0.995)
    parser.add_argument(
        "--critic-credit-mode",
        choices=("gae_shaped", "passk_mc_exact"),
        default="gae_shaped",
        help=(
            "TD/GAE credit on shaped terminal reward, or SR-PPO-style "
            "Monte-Carlo Pass@K progress credit calibrated on exact outcomes."
        ),
    )
    parser.add_argument("--critic-pass-k", type=int, default=4)
    parser.add_argument("--critic-brier-coef", type=float, default=1.0)
    parser.add_argument("--critic-prompt-anchor-coef", type=float, default=1.0)
    parser.add_argument("--critic-terminal-correction-coef", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument(
        "--optimizer",
        choices=("adam_atan2", "adamw", "muon"),
        help="Override the source checkpoint optimizer for this fresh RL stage.",
    )
    parser.add_argument("--sft-coef", type=float, default=0.25)
    parser.add_argument("--position-coef", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=1e-3)
    parser.add_argument(
        "--latent-loop-credit-coef",
        type=float,
        default=0.0,
        help=(
            "RLTT-style interpolation from terminal-only token credit to a "
            "weighted policy score over every differentiable inner DRM loop."
        ),
    )
    parser.add_argument(
        "--latent-loop-weighting",
        choices=("uniform", "progressive"),
        default="uniform",
    )
    parser.add_argument("--latent-loop-progressive-alpha", type=float, default=1.0)
    parser.add_argument(
        "--lp-reg-coef",
        type=float,
        default=0.0,
        help=(
            "Coefficient for Lp-Reg's selective stopped-proxy forward KL on "
            "low-probability actions from negative-advantage trajectories."
        ),
    )
    parser.add_argument(
        "--lp-reg-percentile",
        type=float,
        default=0.01,
        help="Bottom fraction of negative-trajectory token actions eligible for Lp-Reg.",
    )
    parser.add_argument(
        "--lp-reg-min-p-ratio",
        type=float,
        default=0.02,
        help="Min-p proxy filter relative to each cell's maximum token probability.",
    )
    parser.add_argument(
        "--taco-diagnostics",
        action="store_true",
        help=(
            "Log TACO positive-tail credit contamination without changing "
            "the objective or gradients."
        ),
    )
    parser.add_argument(
        "--taco-coef",
        type=float,
        default=0.0,
        help=(
            "Interpolation coefficient for TACO-calibrated positive token "
            "credit. Zero leaves the policy objective unchanged."
        ),
    )
    parser.add_argument("--taco-alpha", type=float, default=0.01)
    parser.add_argument("--taco-suppression", type=float, default=0.9)
    parser.add_argument(
        "--lightning-decoupled-rewards",
        action="store_true",
        help=(
            "Apply LightningRL per-reward normalization to exact and dense ARC "
            "verifier channels before final batch-wise normalization."
        ),
    )
    parser.add_argument(
        "--lightning-nll-coef",
        type=float,
        default=0.0,
        help="Token-level self-imitation NLL weight on verifier-exact rollouts.",
    )
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument(
        "--rollout-parameter-noise-relative-std",
        type=float,
        default=0.0,
        help=(
            "RMS-relative coherent Gaussian noise used only by the rollout "
            "behavior policy; learner replay is always clean."
        ),
    )
    parser.add_argument(
        "--rollout-parameter-noise-scope",
        choices=("all", "mlp"),
        default="mlp",
        help="Perturb all recurrent matrices or recurrent MLP matrices only.",
    )
    parser.add_argument(
        "--psn-importance-cap",
        type=float,
        default=0.0,
        help=(
            "Upper truncated-importance ratio for noisy-sampler/clean-learner "
            "replay. Zero disables PSN correction; the paper default is 10."
        ),
    )
    parser.add_argument(
        "--rollout-remasking",
        choices=("scheduled", "tau_budget"),
        default="scheduled",
        help=(
            "Scheduled DRM StepMerge, including the matched SLIM control, or "
            "monotonic SLIM-RL tau-budget commits."
        ),
    )
    parser.add_argument(
        "--rollout-position-order",
        choices=("sampled", "raster"),
        default="sampled",
        help=(
            "Sample the DRM position action, or commit a deterministic "
            "row-major prefix as a JustGRPO-inspired exploration scaffold."
        ),
    )
    parser.add_argument("--tau-threshold", type=float, default=0.9)
    parser.add_argument("--tau-budget-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--tau-progress-floor",
        action="store_true",
        help="Floor tau commits at scheduled progress, matching released SLIM-RL code.",
    )
    parser.add_argument("--gradient-boundaries", type=int, default=4)
    parser.add_argument(
        "--gradient-boundary-selection",
        choices=(
            "uniform",
            "early_half",
            "late_half",
            "random_uniform",
            "random_uniform_all",
            "stratified_uniform_all",
            "entropy_topk",
            "rldf_weighted",
            "papo_entropy_weighted",
        ),
        default="uniform",
        help=(
            "Choose fixed evenly spaced replay boundaries over the full "
            "trajectory, over its first or last half, draw a uniform "
            "subset without replacement from historical boundaries 1..T-1, "
            "draw from all actions 0..T-1, draw one action from each equal "
            "low-discrepancy stratum, or retain the highest mean token-entropy "
            "states from the on-policy trace, or sample boundaries without "
            "replacement in proportion to exp(sampled-action surprisal / "
            "RLDF temperature), or use a batch-shared PAPO approximation "
            "with weights proportional to mean masked-token entropy**alpha."
        ),
    )
    parser.add_argument(
        "--papo-entropy-alpha",
        type=float,
        default=1.0,
        help=(
            "Entropy-power exponent for batch-shared PAPO historical-state "
            "sampling; zero gives uniform weighted sampling."
        ),
    )
    parser.add_argument(
        "--policy-epochs",
        type=int,
        default=1,
        help=(
            "Optimizer updates per generated rollout batch. One preserves the "
            "original on-policy group-relative REINFORCE objective; values above "
            "one enable separately clipped token/position GSPO replay."
        ),
    )
    parser.add_argument(
        "--gspo-clip-low",
        type=float,
        default=3e-4,
        help="Lower asymmetric GSPO clipping width for policy_epochs > 1.",
    )
    parser.add_argument(
        "--gspo-clip-high",
        type=float,
        default=4e-4,
        help="Upper asymmetric GSPO clipping width for policy_epochs > 1.",
    )
    parser.add_argument(
        "--holder-p-start",
        type=float,
        default=None,
        help=(
            "Optional starting Holder exponent for per-cell importance-ratio "
            "aggregation. Requires policy_epochs > 1 and --holder-p-end."
        ),
    )
    parser.add_argument(
        "--holder-p-end",
        type=float,
        default=None,
        help=(
            "Optional final Holder exponent, linearly scheduled over rollout "
            "steps. Equal start/end values select a static exponent."
        ),
    )
    parser.add_argument(
        "--holder-p-schedule",
        choices=("linear", "two_stage"),
        default="linear",
        help=(
            "Schedule between Holder p-start and p-end. two_stage uses the "
            "starting exponent before holder-p-switch-fraction and the ending "
            "exponent afterward."
        ),
    )
    parser.add_argument(
        "--holder-p-switch-fraction",
        type=float,
        default=0.5,
        help="Rollout-batch fraction where a two-stage Holder schedule switches.",
    )
    parser.add_argument(
        "--apmpo-gamma",
        type=float,
        default=None,
        help=(
            "Enable APMPO token-action replay with p=exp(-gamma*mean decoded "
            "exact reward). Requires policy_epochs > 1 and is mutually "
            "exclusive with Holder p schedules."
        ),
    )
    parser.add_argument(
        "--apmpo-fac",
        action="store_true",
        help=(
            "Also enable APMPO feedback-adaptive upper clipping. Without this "
            "flag, only adaptive PMPO is active and gspo-clip-high stays fixed."
        ),
    )
    parser.add_argument("--apmpo-delta", type=float, default=1e-6)
    parser.add_argument("--apmpo-clip-min", type=float, default=1e-4)
    parser.add_argument("--apmpo-clip-max", type=float, default=4e-4)
    parser.add_argument(
        "--pmpo-ess-clip-threshold",
        type=float,
        default=None,
        help=(
            "Enable paper-faithful clip-aware ESS-matched PMPO and use this "
            "raw per-action log-ratio threshold to estimate saturation. The "
            "paper default is 0.1. Mutually exclusive with Holder and APMPO."
        ),
    )
    parser.add_argument(
        "--pmpo-log-clip",
        type=float,
        default=0.4,
        help="Advantage-sign-aware per-action log clip c; paper default 0.4.",
    )
    parser.add_argument("--pmpo-p-min", type=float, default=0.01)
    parser.add_argument("--pmpo-p-max", type=float, default=0.99)
    parser.add_argument("--pmpo-bisection-steps", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument(
        "--checkpoint-keep",
        type=int,
        default=4,
        help="Number of most recent resumable checkpoints to retain.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", default="ARC-2026-DRM-RL")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument(
        "--disable-compile",
        action="store_true",
        help="Disable torch.compile. Recommended for the first bounded pilot.",
    )
    return parser.parse_args()


def _load_config(args: argparse.Namespace) -> PretrainConfig:
    source_path = Path(args.source_config)
    raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    run_name = args.run_name or (
        "drm_maskaware_rl_" + time.strftime("%Y%m%d_%H%M%S")
    )
    raw.update(
        {
            "global_batch_size": args.prompt_batch_size,
            "epochs": max(int(raw.get("epochs", 1)), args.steps + 1),
            "lr": args.learning_rate,
            "lr_min_ratio": 1.0,
            "lr_warmup_steps": 0,
            "max_steps": args.steps,
            "load_checkpoint": args.load_checkpoint,
            "resume_checkpoint_state": False,
            "checkpoint_path": args.output_dir,
            "checkpoint_interval_steps": args.checkpoint_interval,
            "checkpoint_keep": args.checkpoint_keep,
            "save_optimizer_state": True,
            "run_name": run_name,
            "project_name": args.wandb_project,
            "seed": args.seed,
            "support_aux_loss": "none",
            "support_aux_weight": 0.0,
            "support_aux_views": False,
            "eval_interval": None,
            "evaluators": [],
        }
    )
    optimizer_override = getattr(args, "optimizer", None)
    if optimizer_override is not None:
        raw["optimizer"] = optimizer_override
    if args.augmentation_views > 1:
        # The explicit coupled-view builder below owns augmentation in the
        # generalized protocol; avoid silently applying an extra transform
        # before the views branch.
        raw["augment_train"] = False
    if args.data_path:
        data_path = str(Path(args.data_path).resolve())
        raw["data_paths"] = [data_path]
        raw["data_paths_test"] = [data_path]
        # A source pretraining config may describe a weighted multi-corpus
        # mixture. Once --data-path replaces that mixture with one post-
        # training corpus, the old weights are invalid.
        raw["data_sampling_weights"] = None
    if getattr(args, "psn_importance_cap", 0.0) > 0:
        # PSN owns the rollout-only perturbation lifecycle. A pretraining
        # schedule must not leak noise into the clean learner replay.
        raw.setdefault("arch", {})[
            "training_recurrent_weight_noise_relative_std"
        ] = 0.0
    rollout_inference_steps = getattr(args, "rollout_inference_steps", None)
    if rollout_inference_steps is not None:
        if rollout_inference_steps <= 1:
            raise ValueError("rollout inference steps must exceed one")
        raw.setdefault("arch", {})["diffusion_num_inference_steps"] = int(
            rollout_inference_steps
        )
    return PretrainConfig(**raw)


def _load_frozen_topd_teacher(
    args: argparse.Namespace,
    metadata,
) -> nn.Module:
    """Instantiate a checkpoint-faithful teacher without retaining optimizers."""

    if args.topd_teacher_config is None or args.topd_teacher_checkpoint is None:
        raise ValueError("TOPD teacher config and checkpoint are required")
    teacher_config_path = Path(args.topd_teacher_config)
    teacher_checkpoint_path = Path(args.topd_teacher_checkpoint)
    if not teacher_config_path.is_file():
        raise FileNotFoundError(f"TOPD teacher config is missing: {teacher_config_path}")
    if not teacher_checkpoint_path.is_file():
        raise FileNotFoundError(
            f"TOPD teacher checkpoint is missing: {teacher_checkpoint_path}"
        )
    raw = yaml.safe_load(teacher_config_path.read_text(encoding="utf-8"))
    raw.update(
        {
            "global_batch_size": args.prompt_batch_size,
            "load_checkpoint": str(teacher_checkpoint_path),
            "resume_checkpoint_state": False,
            "eval_interval": None,
            "evaluators": [],
            "support_aux_loss": "none",
            "support_aux_weight": 0.0,
            "support_aux_views": False,
        }
    )
    teacher_config = PretrainConfig(**raw)
    teacher_model, teacher_optimizers, _lrs, _payload = create_model(
        teacher_config,
        metadata,
        rank=0,
        world_size=1,
    )
    # Optimizer construction is an implementation detail of create_model;
    # TOPD's teacher is immutable and needs neither optimizer references nor
    # optimizer state.
    del teacher_optimizers
    teacher_model.eval()
    teacher_model.requires_grad_(False)
    return teacher_model


def _base_model(wrapped_model: nn.Module) -> nn.Module:
    model = wrapped_model
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod  # type: ignore[attr-defined]
    model = getattr(model, "model", model)
    if not hasattr(model, "core"):
        raise TypeError("expected an ACT loss wrapper around RecursiveReasoningModel")
    return model


def _to_device(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {key: value.cuda(non_blocking=True) for key, value in batch.items()}


_ROLLOUT_PARAMETER_NOISE_KEYS = (
    "coherent_recurrent_weight_noise_relative_std",
    "coherent_recurrent_weight_noise_seed",
    "coherent_recurrent_weight_noise_scope",
)


def _parameter_noisy_rollout_batch(
    batch: Dict[str, torch.Tensor],
    *,
    relative_std: float,
    scope: str,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Attach one batch-coherent behavior-policy perturbation without mutation."""

    if not math.isfinite(relative_std) or relative_std < 0:
        raise ValueError("rollout parameter-noise scale must be finite and nonnegative")
    if scope not in {"all", "mlp"}:
        raise ValueError("rollout parameter-noise scope must be all or mlp")
    if seed < 0:
        raise ValueError("rollout parameter-noise seed must be nonnegative")
    if "inputs" not in batch or batch["inputs"].ndim < 1:
        raise ValueError("rollout batch must contain batched inputs")
    rows = int(batch["inputs"].shape[0])
    result = dict(batch)
    result[_ROLLOUT_PARAMETER_NOISE_KEYS[0]] = torch.full(
        (rows,), relative_std, device=batch["inputs"].device, dtype=torch.float32
    )
    result[_ROLLOUT_PARAMETER_NOISE_KEYS[1]] = torch.full(
        (rows,), seed, device=batch["inputs"].device, dtype=torch.long
    )
    result[_ROLLOUT_PARAMETER_NOISE_KEYS[2]] = torch.full(
        (rows,), 0 if scope == "all" else 1,
        device=batch["inputs"].device,
        dtype=torch.long,
    )
    return result


def _clean_learner_batch(
    rollout_batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Strip behavior-only controls before any gradient-bearing replay."""

    return {
        key: value
        for key, value in rollout_batch.items()
        if key not in _ROLLOUT_PARAMETER_NOISE_KEYS
    }


def _augment_prompt_views(
    batch: Dict[str, torch.Tensor],
    *,
    views: int,
    rng: np.random.Generator,
    mode: str = "full",
) -> Dict[str, torch.Tensor]:
    """Create prompt-major task-consistent augmented views."""
    if views == 1:
        return batch
    if views < 1:
        raise ValueError("augmentation views must be positive")
    if mode not in {"full", "row_aligned"}:
        raise ValueError(f"unknown augmentation view mode: {mode}")
    rows: Dict[str, list[torch.Tensor]] = {key: [] for key in batch}
    batch_size = int(batch["inputs"].shape[0])
    for row_index in range(batch_size):
        for _ in range(views):
            transformed = {
                key: value[row_index].clone()
                for key, value in batch.items()
            }
            query_input = transformed["inputs"].numpy().astype(np.uint8, copy=False)
            query_label = transformed["labels"].numpy().copy()
            query_label[query_label == IGNORE_LABEL_ID] = 0
            inputs = [query_input]
            labels = [query_label.astype(np.uint8, copy=False)]
            support_count = 0
            if "support_mask" in transformed:
                support_count = int(transformed["support_mask"].bool().sum().item())
                for support_index in range(support_count):
                    inputs.append(
                        transformed["support_inputs"][support_index]
                        .numpy().astype(np.uint8, copy=False)
                    )
                    labels.append(
                        transformed["support_labels"][support_index]
                        .numpy().astype(np.uint8, copy=False)
                    )
            augmentation_kwargs: dict[str, object] = {
                "dihedral": True,
                "color": True,
                "translate": mode == "full",
            }
            if mode == "row_aligned":
                augmentation_kwargs["dihedral_ids"] = (0, 4)
            augmented_inputs, augmented_labels = augment_arc_batch(
                np.stack(inputs),
                np.stack(labels),
                np.zeros(len(inputs), dtype=np.int32),
                rng,
                **augmentation_kwargs,
            )
            transformed["inputs"] = torch.from_numpy(
                augmented_inputs[0].astype(np.int32)
            )
            query_augmented_labels = augmented_labels[0].astype(np.int32)
            query_augmented_labels[query_augmented_labels == 0] = IGNORE_LABEL_ID
            transformed["labels"] = torch.from_numpy(query_augmented_labels)
            if support_count:
                transformed["support_inputs"][:support_count] = torch.from_numpy(
                    augmented_inputs[1:].astype(np.int32)
                )
                transformed["support_labels"][:support_count] = torch.from_numpy(
                    augmented_labels[1:].astype(np.int32)
                )
            for key, value in transformed.items():
                rows[key].append(value)
    return {key: torch.stack(values) for key, values in rows.items()}


def _boundary_indices(num_steps: int, requested: int) -> set[int]:
    if num_steps <= 1:
        return {0}
    requested = max(1, min(requested, num_steps - 1))
    values = torch.linspace(1, num_steps - 1, requested).round().to(torch.long)
    return set(int(value) for value in values.tolist())


def _half_window_boundary_indices(
    num_steps: int,
    requested: int,
    *,
    early: bool,
) -> set[int]:
    """Select evenly spaced actions from one half of a denoising trace.

    VideoRLVR's Early-Step Focus samples a complete trajectory but restricts
    perturbation, likelihood scoring, and backpropagation to its first half.
    DRM already samples the complete rollout before replaying retained
    boundaries, so this selector isolates that credit-location hypothesis.
    ``early=False`` is the compute-matched last-half causal control. For odd
    horizons the extra action belongs to the last half, keeping the early
    window no larger than the paper's one-half budget.
    """

    if num_steps <= 1:
        return {0}
    midpoint = max(1, num_steps // 2)
    start, stop = (0, midpoint) if early else (midpoint, num_steps)
    population = stop - start
    requested = max(1, min(requested, population))
    values = torch.linspace(start, stop - 1, requested).round().to(torch.long)
    selected = set(int(value) for value in values.tolist())
    if len(selected) != requested:
        raise RuntimeError("half-window boundary selection produced duplicates")
    return selected


def _random_boundary_indices(
    num_steps: int,
    requested: int,
    *,
    generator: torch.Generator,
    include_initial: bool = False,
) -> set[int]:
    """Uniformly sample replay boundaries without replacement.

    Boundary zero is excluded by default to match the historical fixed-boundary
    protocol. ``include_initial=True`` instead samples from ``[0, num_steps)``
    for the paper-closer continuous-time estimator, whose objective averages
    every denoising action. In either case, the selected mean is unbiased for
    its declared eligible population.
    """

    if num_steps <= 1:
        return {0}
    population = num_steps if include_initial else num_steps - 1
    offset = 0 if include_initial else 1
    requested = max(1, min(requested, population))
    selected = torch.randperm(
        population,
        generator=generator,
        device="cpu",
    )[:requested]
    return set(int(value) + offset for value in selected.tolist())


def _stratified_boundary_indices(
    num_steps: int,
    requested: int,
    *,
    generator: torch.Generator,
) -> set[int]:
    """Draw one batch-shared boundary from each equal trajectory stratum.

    This is a DRM low-discrepancy analogue over the complete action population
    ``[0, num_steps)``, not the released AGRPO batch-by-sample construction.
    Requiring equal integer strata keeps every boundary's inclusion probability
    exactly ``requested / num_steps`` and makes the mean over selected
    boundaries an unbiased estimator of the full stepwise mean.  The DRM
    horizons used by the planned comparison (16/4 and 32/4) satisfy this
    contract; other combinations fail closed instead of silently using unequal
    strata with biased weights.
    """

    if num_steps <= 1:
        return {0}
    requested = max(1, min(requested, num_steps))
    if num_steps % requested:
        raise ValueError(
            "stratified boundary selection requires the inference horizon "
            "to be divisible by the replay-boundary count"
        )
    width = num_steps // requested
    offsets = torch.randint(
        width,
        (requested,),
        generator=generator,
        device="cpu",
    )
    starts = torch.arange(requested, device="cpu") * width
    return set(int(value) for value in (starts + offsets).tolist())


def _cpu_snapshot(tensor: torch.Tensor) -> torch.Tensor:
    """Detach and own a CPU copy of one rollout-boundary tensor."""
    return tensor.detach().to("cpu", non_blocking=False).clone()


def _drm_rollout_clocks(
    remasked_grid: torch.Tensor,
    *,
    timestep: int,
    num_train_timesteps: int,
    mask_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive the clocks consumed by the next DRM recurrent update."""
    if remasked_grid.ndim != 2:
        raise ValueError("remasked DRM grid must have shape [batch, sequence]")
    if num_train_timesteps <= 0:
        raise ValueError("DRM scheduler must have positive training timesteps")
    outer_timestep = torch.full(
        (remasked_grid.shape[0],),
        float(timestep) / max(num_train_timesteps - 1, 1),
        device=remasked_grid.device,
        dtype=torch.float32,
    )
    mask_fraction = (
        remasked_grid == mask_token_id
    ).to(torch.float32).mean(dim=-1)
    return outer_timestep, mask_fraction


def _snapshot_boundary(
    *,
    step_index: int,
    timestep: int,
    state: RecurrentState,
    tokens: torch.Tensor,
    position_order: torch.Tensor,
    keep_count: int,
    selection_entropy: float | None = None,
    state_tokens: torch.Tensor | None = None,
    proposal_log_probs: torch.Tensor | None = None,
    critic_features: torch.Tensor | None = None,
    critic_feature_pool_bank: dict[str, torch.Tensor] | None = None,
    behavior_latent_action_log_prob: torch.Tensor | None = None,
    delta_proxy_hidden: torch.Tensor | None = None,
    delta_chosen_probability: torch.Tensor | None = None,
    delta_token_entropy: torch.Tensor | None = None,
    teacher_log_probabilities: torch.Tensor | None = None,
) -> BoundaryRecord:
    if state.outer_timestep is None or state.mask_fraction is None:
        raise ValueError(
            "DRM policy boundaries require outer_timestep and mask_fraction"
        )
    return BoundaryRecord(
        step_index=step_index,
        timestep=timestep,
        decode_latent=_cpu_snapshot(state.decode_latent),
        scratchpad_latent=_cpu_snapshot(state.scratchpad_latent),
        outer_timestep=_cpu_snapshot(state.outer_timestep),
        mask_fraction=_cpu_snapshot(state.mask_fraction),
        tokens=_cpu_snapshot(tokens),
        position_order=_cpu_snapshot(position_order),
        keep_count=keep_count,
        selection_entropy=selection_entropy,
        state_tokens=(
            None if state_tokens is None else _cpu_snapshot(state_tokens)
        ),
        proposal_log_probs=(
            None
            if proposal_log_probs is None
            else _cpu_snapshot(proposal_log_probs)
        ),
        critic_features=(
            None if critic_features is None else _cpu_snapshot(critic_features)
        ),
        critic_feature_pool_bank=(
            None
            if critic_feature_pool_bank is None
            else {
                name: _cpu_snapshot(value)
                for name, value in critic_feature_pool_bank.items()
            }
        ),
        behavior_latent_action_log_prob=(
            None
            if behavior_latent_action_log_prob is None
            else _cpu_snapshot(behavior_latent_action_log_prob)
        ),
        delta_proxy_hidden=(
            None
            if delta_proxy_hidden is None
            else _cpu_snapshot(delta_proxy_hidden)
        ),
        delta_chosen_probability=(
            None
            if delta_chosen_probability is None
            else _cpu_snapshot(delta_chosen_probability)
        ),
        delta_token_entropy=(
            None
            if delta_token_entropy is None
            else _cpu_snapshot(delta_token_entropy)
        ),
        teacher_log_probabilities=(
            None
            if teacher_log_probabilities is None
            else _cpu_snapshot(teacher_log_probabilities)
        ),
    )


def _restore_boundary_state(
    record: BoundaryRecord,
    *,
    device: torch.device | str,
    non_blocking: bool = False,
) -> RecurrentState:
    """Reconstruct the exact recurrent input used for policy-gradient replay."""
    return RecurrentState(
        decode_latent=record.decode_latent.to(
            device=device, non_blocking=non_blocking
        ),
        scratchpad_latent=record.scratchpad_latent.to(
            device=device, non_blocking=non_blocking
        ),
        outer_timestep=record.outer_timestep.to(
            device=device, non_blocking=non_blocking
        ),
        mask_fraction=record.mask_fraction.to(
            device=device, non_blocking=non_blocking
        ),
    )


def _completion_state_forward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    candidates: torch.Tensor,
    corruption_mask: torch.Tensor,
    *,
    outer_timestep: torch.Tensor | None,
) -> tuple[RecurrentState, torch.Tensor]:
    """Run the DRM core on a forward-corrupted sampled completion."""

    base = _base_model(wrapped_model)
    if candidates.shape != corruption_mask.shape:
        raise ValueError("completion candidates and corruption masks must align")
    if candidates.ndim != 2 or corruption_mask.dtype != torch.bool:
        raise ValueError("completion candidates require a two-dimensional boolean mask")
    was_training = base.training
    base.eval()
    try:
        task_prefix = base.core.encode_task(rollout_batch)
        corrupted = candidates.masked_fill(
            corruption_mask,
            int(base.config.mask_token_id),
        )
        decode_latent = base.core._embed_labels(corrupted, task_prefix)
        batch_size = candidates.shape[0]
        mask_fraction = corruption_mask.to(torch.float32).mean(dim=1)
        if outer_timestep is None:
            outer_timestep = mask_fraction
        if outer_timestep.shape != (batch_size,):
            raise ValueError("completion outer timestep must have shape [batch]")
        state = RecurrentState(
            decode_latent=decode_latent,
            scratchpad_latent=(
                base.core.scratchpad_init.to(candidates.device)
                .expand(batch_size, decode_latent.shape[1], -1)
                .clone()
            ),
            outer_timestep=outer_timestep.to(
                device=candidates.device,
                dtype=torch.float32,
            ),
            mask_fraction=mask_fraction,
        )
        core_outputs = base.core(
            state,
            rollout_batch,
            task_prefix=task_prefix,
            state_noise_scheduler=None,
        )
        return core_outputs[0], core_logits(core_outputs)
    finally:
        base.train(was_training)


def _completion_state_score(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    candidates: torch.Tensor,
    corruption_mask: torch.Tensor,
    *,
    outer_timestep: torch.Tensor | None,
    centralized: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a clean completion from a reconstructed masked state."""

    base = _base_model(wrapped_model)
    _state, logits = _completion_state_forward(
        wrapped_model,
        rollout_batch,
        candidates,
        corruption_mask,
        outer_timestep=outer_timestep,
    )
    scorer = centralized_sequence_score if centralized else completion_action_log_prob
    return scorer(
        logits,
        candidates,
        corruption_mask,
        mask_token_id=int(base.config.mask_token_id),
        temperature=1.0,
    )


def _trafl_completion_score(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    candidates: torch.Tensor,
    corruption_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-step centralized masked-completion score used by DRM TraFL."""

    return _completion_state_score(
        wrapped_model,
        rollout_batch,
        candidates,
        corruption_mask,
        outer_timestep=None,
        centralized=True,
    )


@torch.no_grad()
def _sample_udm_forward_corruptions(
    wrapped_model: nn.Module,
    candidates: torch.Tensor,
    *,
    samples: int,
    timestep_region: str,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw pretraining-aligned masks from final sampled completions."""

    if candidates.ndim != 2:
        raise ValueError("UDM candidates must have shape [batch, sequence]")
    if samples <= 0:
        raise ValueError("UDM forward-mask samples must be positive")
    if timestep_region not in {"very_high_noise", "high_noise", "uniform"}:
        raise ValueError(f"unknown UDM timestep region: {timestep_region}")
    base = _base_model(wrapped_model)
    scheduler = base.core.masking_scheduler
    total = int(scheduler.num_train_timesteps)
    if total <= 1:
        raise ValueError("UDM forward reconstruction requires multiple timesteps")
    if timestep_region == "very_high_noise":
        all_timesteps = torch.arange(total, device=candidates.device)
        all_ratios = scheduler.get_mask_ratios(all_timesteps).to(torch.float32)
        eligible_timesteps = torch.nonzero(
            all_ratios >= 0.8,
            as_tuple=False,
        ).flatten()
        if eligible_timesteps.numel() == 0:
            raise ValueError(
                "very-high-noise UDM requires a scheduler state with mask "
                "ratio at least 0.8"
            )
        low = int(eligible_timesteps[0].item())
    else:
        low = total // 2 if timestep_region == "high_noise" else 0
    timesteps = torch.randint(
        low,
        total,
        (samples, candidates.shape[0]),
        device=candidates.device,
        generator=generator,
    )
    ratios = scheduler.get_mask_ratios(timesteps).to(torch.float32)
    noise = torch.rand(
        (samples, *candidates.shape),
        device=candidates.device,
        generator=generator,
    )
    mask_token_id = int(base.config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    masks = eligible.unsqueeze(0) & (noise < ratios.unsqueeze(-1))
    clocks = timesteps.to(torch.float32) / float(total - 1)
    return masks, clocks, timesteps


@torch.no_grad()
def _sample_on_policy_elbo_forward_corruptions(
    wrapped_model: nn.Module,
    candidates: torch.Tensor,
    *,
    samples: int,
    timestep_region: str,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample DiPOD masks with optional deterministic time quadrature.

    ``quadrature_uniform`` transfers GDPO's semi-deterministic estimator idea:
    integrate over time with Gauss-Legendre nodes and keep the conditional
    corruption mask stochastic. This changes only the auxiliary ELBO estimator,
    not UDM-GRPO's reward-weighted policy action or terminal advantages.
    """

    if timestep_region != "quadrature_uniform":
        masks, clocks, timesteps = _sample_udm_forward_corruptions(
            wrapped_model,
            candidates,
            samples=samples,
            timestep_region=timestep_region,
            generator=generator,
        )
        weights = torch.full(
            (samples,),
            1.0 / float(samples),
            device=candidates.device,
            dtype=torch.float32,
        )
        return masks, clocks, timesteps, weights

    if candidates.ndim != 2:
        raise ValueError("ELBO candidates must have shape [batch, sequence]")
    if samples <= 0:
        raise ValueError("on-policy ELBO mask samples must be positive")
    base = _base_model(wrapped_model)
    scheduler = base.core.masking_scheduler
    total = int(scheduler.num_train_timesteps)
    if total <= 1:
        raise ValueError("on-policy ELBO quadrature requires multiple timesteps")

    nodes, quadrature_weights = np.polynomial.legendre.leggauss(samples)
    unit_nodes = torch.as_tensor(
        (nodes + 1.0) / 2.0,
        device=candidates.device,
        dtype=torch.float64,
    )
    step_nodes = torch.round(unit_nodes * float(total - 1)).to(torch.long)
    step_nodes.clamp_(0, total - 1)
    timesteps = step_nodes[:, None].expand(-1, candidates.shape[0]).clone()
    ratios = scheduler.get_mask_ratios(timesteps).to(torch.float32)
    noise = torch.rand(
        (samples, *candidates.shape),
        device=candidates.device,
        generator=generator,
    )
    mask_token_id = int(base.config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    masks = eligible.unsqueeze(0) & (noise < ratios.unsqueeze(-1))
    clocks = timesteps.to(torch.float32) / float(total - 1)
    weights = torch.as_tensor(
        quadrature_weights / quadrature_weights.sum(),
        device=candidates.device,
        dtype=torch.float32,
    )
    return masks, clocks, timesteps, weights


@torch.no_grad()
def _sample_vgrpo_group_shared_uniform_corruptions(
    wrapped_model: nn.Module,
    candidates: torch.Tensor,
    *,
    group_size: int,
    samples: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw group-shared uniform clocks/noise for the V-GRPO diagnostic."""

    if candidates.ndim != 2:
        raise ValueError("V-GRPO candidates must have shape [batch, sequence]")
    if group_size < 2 or candidates.shape[0] % group_size != 0:
        raise ValueError("V-GRPO requires complete contiguous sibling groups")
    if samples <= 0:
        raise ValueError("V-GRPO mask samples must be positive")
    base = _base_model(wrapped_model)
    scheduler = base.core.masking_scheduler
    total = int(scheduler.num_train_timesteps)
    if total <= 1:
        raise ValueError("V-GRPO requires multiple training timesteps")
    groups = candidates.shape[0] // group_size
    group_timesteps = torch.randint(
        0,
        total,
        (samples, groups),
        device=candidates.device,
        generator=generator,
    )
    timesteps = group_timesteps.repeat_interleave(group_size, dim=1)
    ratios = scheduler.get_mask_ratios(timesteps).to(torch.float32)
    group_noise = torch.rand(
        (samples, groups, candidates.shape[1]),
        device=candidates.device,
        generator=generator,
    )
    noise = group_noise.repeat_interleave(group_size, dim=1)
    mask_token_id = int(base.config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    masks = eligible.unsqueeze(0) & (noise < ratios.unsqueeze(-1))
    clocks = timesteps.to(torch.float32) / float(total - 1)
    weights = torch.full(
        (samples,),
        1.0 / float(samples),
        device=candidates.device,
        dtype=torch.float32,
    )
    return masks, clocks, timesteps, weights


@torch.no_grad()
def _sample_vgrpo_group_shared_stratified_corruptions(
    wrapped_model: nn.Module,
    candidates: torch.Tensor,
    *,
    group_size: int,
    samples: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw V-GRPO-inspired shared, stratified categorical corruptions.

    Every contiguous sibling group receives one common timestep and one common
    uniform-noise field per stratum.  Candidate-specific eligibility is applied
    only afterward, so padding is never converted into likelihood mass.  This
    is a tested sampling primitive for a future zero-update variance diagnostic;
    it does not alter an existing RL objective or RNG stream.
    """

    if candidates.ndim != 2:
        raise ValueError("V-GRPO candidates must have shape [batch, sequence]")
    if group_size < 2 or candidates.shape[0] % group_size != 0:
        raise ValueError("V-GRPO requires complete contiguous sibling groups")
    if samples <= 0:
        raise ValueError("V-GRPO mask samples must be positive")
    base = _base_model(wrapped_model)
    scheduler = base.core.masking_scheduler
    total = int(scheduler.num_train_timesteps)
    if samples > total:
        raise ValueError("V-GRPO needs at most one stratum per training timestep")

    groups = candidates.shape[0] // group_size
    group_timesteps: list[torch.Tensor] = []
    for sample in range(samples):
        low = sample * total // samples
        high = (sample + 1) * total // samples
        if high <= low:
            raise ValueError("V-GRPO timestep strata must be nonempty")
        group_timesteps.append(
            torch.randint(
                low,
                high,
                (groups,),
                device=candidates.device,
                generator=generator,
            )
        )
    timesteps = torch.stack(group_timesteps).repeat_interleave(group_size, dim=1)
    ratios = scheduler.get_mask_ratios(timesteps).to(torch.float32)
    group_noise = torch.rand(
        (samples, groups, candidates.shape[1]),
        device=candidates.device,
        generator=generator,
    )
    noise = group_noise.repeat_interleave(group_size, dim=1)
    mask_token_id = int(base.config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    masks = eligible.unsqueeze(0) & (noise < ratios.unsqueeze(-1))
    clocks = timesteps.to(torch.float32) / float(max(total - 1, 1))
    weights = torch.full(
        (samples,),
        1.0 / float(samples),
        device=candidates.device,
        dtype=torch.float32,
    )
    return masks, clocks, timesteps, weights


def _udm_grpo_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    mask_samples: int,
    timestep_region: str,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Advantage-weight final clean actions on forward-corrupted states.

    With one on-policy epoch, differentiating the current final-action log
    probability is exactly the first-order GRPO update at behavior ratio one.
    """

    candidates = result.predictions.to(rollout_batch["inputs"].device)
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        wrapped_model,
        candidates,
        samples=mask_samples,
        timestep_region=timestep_region,
        generator=generator,
    )
    advantages = result.advantages.to(candidates.device).detach()
    losses: list[float] = []
    scores: list[float] = []
    active_fractions: list[float] = []
    mask_fractions: list[float] = []
    for index, corruption_mask in enumerate(masks):
        score, active = _completion_state_score(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
            centralized=False,
        )
        if active.any():
            loss = -(advantages[active] * score[active]).mean()
            mean_score = score[active].mean()
        else:
            loss = score.sum() * 0
            mean_score = score.sum() * 0
        (loss / float(mask_samples)).backward()
        losses.append(float(loss.detach()))
        scores.append(float(mean_score.detach()))
        active_fractions.append(float(active.to(torch.float32).mean()))
        eligible = candidates.ne(0) & candidates.ne(
            int(_base_model(wrapped_model).config.mask_token_id)
        )
        mask_fractions.append(
            float(
                (
                    corruption_mask.sum(dim=1).to(torch.float32)
                    / eligible.sum(dim=1).clamp_min(1).to(torch.float32)
                ).mean()
            )
        )
    return {
        "policy_loss": float(np.mean(losses)),
        "udm_grpo_loss": float(np.mean(losses)),
        "udm_final_action_log_prob": float(np.mean(scores)),
        "udm_active_fraction": float(np.mean(active_fractions)),
        "udm_mask_fraction": float(np.mean(mask_fractions)),
        "udm_scheduler_mask_ratio": float(
            _base_model(wrapped_model)
            .core.masking_scheduler.get_mask_ratios(timesteps)
            .to(torch.float32)
            .mean()
        ),
        "udm_timestep": float(timesteps.to(torch.float32).mean()),
    }


def _wd1_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    temperature: float,
    normalization: str,
    mask_samples: int,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Apply ratio-free wd1 to forward-corrupted final ARC completions."""

    if mask_samples <= 0:
        raise ValueError("wd1 mask samples must be positive")
    candidates = result.predictions.to(rollout_batch["inputs"].device)
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        wrapped_model,
        candidates,
        samples=mask_samples,
        timestep_region="uniform",
        generator=generator,
    )
    base = _base_model(wrapped_model)
    mask_token_id = int(base.config.mask_token_id)
    masks = _ensure_nonempty_completion_masks(
        masks,
        candidates,
        mask_token_id=mask_token_id,
        generator=generator,
    )
    rewards = result.rewards.to(candidates.device).detach()
    losses: list[float] = []
    scores: list[float] = []
    weight_differences: list[float] = []
    positive_entropies: list[float] = []
    for index, corruption_mask in enumerate(masks):
        score, active = _completion_state_score(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
            centralized=False,
        )
        if not bool(active.all()):
            raise RuntimeError("wd1 nonempty-mask repair left an inactive row")
        loss, diagnostics = wd1_weighted_log_likelihood_loss(
            score,
            rewards,
            group_size=group_size,
            temperature=temperature,
            normalization=normalization,
        )
        (loss / float(mask_samples)).backward()
        positive = diagnostics["wd1_positive_weights"]
        losses.append(float(loss.detach()))
        scores.append(float(score.detach().mean()))
        weight_differences.append(
            float(diagnostics["wd1_weight_difference"].abs().mean())
        )
        positive_entropies.append(
            float(-(positive * positive.clamp_min(1e-12).log()).sum())
        )
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    return {
        "policy_loss": float(np.mean(losses)),
        "wd1_loss": float(np.mean(losses)),
        "wd1_sequence_score": float(np.mean(scores)),
        "wd1_weight_difference_abs_mean": float(np.mean(weight_differences)),
        "wd1_positive_weight_entropy": float(np.mean(positive_entropies)),
        "wd1_advantage_abs_mean": float(
            (rewards.reshape(-1, group_size) - rewards.reshape(-1, group_size).mean(dim=1, keepdim=True)).abs().mean()
        ),
        "wd1_mask_fraction": float(
            (
                masks.sum(dim=2).to(torch.float32)
                / eligible.sum(dim=1).clamp_min(1).to(torch.float32).unsqueeze(0)
            ).mean()
        ),
        "wd1_timestep": float(timesteps.to(torch.float32).mean()),
        "wd1_stepwise": 0.0,
    }


def _gempo_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    population_group_size: int,
    temperature: float,
    negative_floor: float,
    mask_samples: int,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Apply signed-linear GeMPO to forward-corrupted final completions."""

    if mask_samples <= 0:
        raise ValueError("GeMPO mask samples must be positive")
    candidates = result.predictions.to(rollout_batch["inputs"].device)
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        wrapped_model,
        candidates,
        samples=mask_samples,
        timestep_region="uniform",
        generator=generator,
    )
    base = _base_model(wrapped_model)
    mask_token_id = int(base.config.mask_token_id)
    masks = _ensure_nonempty_completion_masks(
        masks,
        candidates,
        mask_token_id=mask_token_id,
        generator=generator,
    )
    rewards = result.rewards.to(candidates.device).detach()
    losses: list[float] = []
    scores: list[float] = []
    negative_mass: list[float] = []
    positive_mass: list[float] = []
    negative_fraction: list[float] = []
    normalizers: list[float] = []
    for index, corruption_mask in enumerate(masks):
        score, active = _completion_state_score(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
            centralized=False,
        )
        if not bool(active.all()):
            raise RuntimeError("GeMPO nonempty-mask repair left an inactive row")
        loss, diagnostics = gempo_weighted_log_likelihood_loss(
            score,
            rewards,
            group_size=population_group_size,
            temperature=temperature,
            negative_floor=negative_floor,
        )
        (loss / float(mask_samples)).backward()
        losses.append(float(loss.detach()))
        scores.append(float(score.detach().mean()))
        negative_mass.append(float(diagnostics["gempo_negative_mass"].mean()))
        positive_mass.append(float(diagnostics["gempo_positive_mass"].mean()))
        negative_fraction.append(float(diagnostics["gempo_negative_fraction"].mean()))
        normalizers.append(float(diagnostics["gempo_normalizer"].mean()))
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    return {
        "policy_loss": float(np.mean(losses)),
        "gempo_loss": float(np.mean(losses)),
        "gempo_sequence_score": float(np.mean(scores)),
        "gempo_negative_mass": float(np.mean(negative_mass)),
        "gempo_positive_mass": float(np.mean(positive_mass)),
        "gempo_negative_fraction": float(np.mean(negative_fraction)),
        "gempo_normalizer": float(np.mean(normalizers)),
        "gempo_mask_fraction": float(
            (
                masks.sum(dim=2).to(torch.float32)
                / eligible.sum(dim=1).clamp_min(1).to(torch.float32).unsqueeze(0)
            ).mean()
        ),
        "gempo_timestep": float(timesteps.to(torch.float32).mean()),
        "gempo_population_group_size": float(population_group_size),
    }


def _gempo_population_group_size(
    *, group_size: int, augmentation_views: int, view_credit_mode: str
) -> int:
    """Return the reward population normalized by GeMPO.

    Transform-pooled views are one symmetry-equivalent population in the
    prompt-major/view-major/candidate-major rollout layout. Other view-credit
    modes retain one GeMPO population per transformed prompt.
    """

    if group_size <= 0 or augmentation_views <= 0:
        raise ValueError("GeMPO group size and augmentation views must be positive")
    if view_credit_mode == "transform_pooled":
        return group_size * augmentation_views
    return group_size


def _wd1_stepwise_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    temperature: float,
    normalization: str,
) -> Dict[str, float]:
    """Apply wd1++ to sampled full completions at retained DRM boundaries."""

    if not result.records:
        raise RuntimeError("wd1++ requires at least one retained boundary")
    if any(record.state_tokens is None for record in result.records):
        raise RuntimeError("wd1++ boundary state tokens were not collected")
    base = _base_model(wrapped_model)
    base.train()
    device = rollout_batch["inputs"].device
    mask_token_id = int(base.config.mask_token_id)
    task_prefix = base.core.encode_task(rollout_batch)
    losses: list[float] = []
    scores: list[float] = []
    reward_means: list[float] = []
    exact_means: list[float] = []
    cell_means: list[float] = []
    active_fractions: list[float] = []
    weight_differences: list[float] = []
    for record in result.records:
        state = _restore_boundary_state(record, device=device, non_blocking=True)
        logits = core_logits(
            base.core(
                state,
                rollout_batch,
                task_prefix=task_prefix,
                state_noise_scheduler=None,
            )
        )
        candidates = record.tokens.to(device=device, non_blocking=True)
        state_tokens = record.state_tokens.to(device=device, non_blocking=True)
        active_mask = state_tokens.eq(mask_token_id) & candidates.ne(0)
        score, active = completion_action_log_prob(
            logits,
            candidates,
            active_mask,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        intermediate_rewards, verifier = arc_verifier_reward(
            candidates,
            rollout_batch["labels"],
        )
        if not bool(active.all()):
            raise RuntimeError("wd1++ selected a boundary with no masked ARC action")
        loss, diagnostics = wd1_weighted_log_likelihood_loss(
            score,
            intermediate_rewards.detach(),
            group_size=group_size,
            temperature=temperature,
            normalization=normalization,
        )
        (loss / float(len(result.records))).backward()
        losses.append(float(loss.detach()))
        scores.append(float(score.detach().mean()))
        reward_means.append(float(intermediate_rewards.mean()))
        exact_means.append(float(verifier["exact"].mean()))
        cell_means.append(float(verifier["cell_accuracy"].mean()))
        active_fractions.append(float(active.to(torch.float32).mean()))
        weight_differences.append(
            float(diagnostics["wd1_weight_difference"].abs().mean())
        )
    return {
        "policy_loss": float(np.mean(losses)),
        "wd1_loss": float(np.mean(losses)),
        "wd1_sequence_score": float(np.mean(scores)),
        "wd1_weight_difference_abs_mean": float(np.mean(weight_differences)),
        "wd1_intermediate_reward": float(np.mean(reward_means)),
        "wd1_intermediate_exact": float(np.mean(exact_means)),
        "wd1_intermediate_cell_accuracy": float(np.mean(cell_means)),
        "wd1_active_fraction": float(np.mean(active_fractions)),
        "wd1_stepwise": 1.0,
    }


def _spg_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    mask_samples: int,
    timestep_region: str,
    eubo_beta: float,
    mixture_weight: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Sandwich terminal-grid likelihood with reward-directed bounds.

    This shares UDM-GRPO's forward reconstruction states, but positive
    advantages use the diffusion ELBO while negative advantages use SPG's
    evidence upper bound mixed with the ELBO. The policy still receives one
    on-policy optimizer update and no explicit remasking-position objective.
    """

    candidates = result.predictions.to(rollout_batch["inputs"].device)
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        wrapped_model,
        candidates,
        samples=mask_samples,
        timestep_region=timestep_region,
        generator=generator,
    )
    base = _base_model(wrapped_model)
    mask_token_id = int(base.config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    # SPG couples all Monte Carlo states through a log-mean-exp EUBO. Retaining
    # every width-2048 graph at once is unnecessary: calculate its exact
    # first-order score coefficients on detached logits, then replay one state
    # at a time. _completion_state_forward is deterministic in eval mode, so
    # the replay gradient matches a monolithic graph while bounding memory.
    detached_scores: list[torch.Tensor] = []
    with torch.no_grad():
        for index, corruption_mask in enumerate(masks):
            _state, logits = _completion_state_forward(
                wrapped_model,
                rollout_batch,
                candidates,
                corruption_mask,
                outer_timestep=clocks[index],
            )
            log_probs = policy_log_probs(
                logits,
                mask_token_id=mask_token_id,
                temperature=1.0,
            )
            detached_scores.append(
                log_probs.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
            )
    selected = torch.stack(detached_scores).detach().requires_grad_(True)
    mask_probabilities = base.core.masking_scheduler.get_mask_ratios(
        timesteps
    ).to(device=selected.device, dtype=selected.dtype)
    scheduler = base.core.masking_scheduler
    all_timesteps = torch.arange(
        int(scheduler.num_train_timesteps),
        device=selected.device,
        dtype=torch.long,
    )
    all_ratios = scheduler.get_mask_ratios(all_timesteps).to(
        device=selected.device, dtype=selected.dtype
    )
    increments = torch.diff(
        torch.cat((all_ratios.new_zeros(1), all_ratios)), dim=0
    ).clamp_min(0)
    mean_increment = increments.mean().clamp_min(
        torch.finfo(selected.dtype).tiny
    )
    time_weights = increments[timesteps] / mean_increment
    loss, diagnostics = sandwiched_policy_gradient_loss(
        selected,
        masks,
        eligible,
        result.advantages.to(selected.device).detach(),
        mask_probabilities,
        time_weights,
        eubo_beta=eubo_beta,
        mixture_weight=mixture_weight,
    )
    score_gradient = torch.autograd.grad(loss, selected)[0].detach()
    loss_value = float(loss.detach())
    for index, corruption_mask in enumerate(masks):
        _state, logits = _completion_state_forward(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
        )
        replay_log_probs = policy_log_probs(
            logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        replay_selected = replay_log_probs.gather(
            -1, candidates.unsqueeze(-1)
        ).squeeze(-1)
        (replay_selected * score_gradient[index]).sum().backward()
    active = diagnostics["spg_active_rows"]

    def active_mean(name: str) -> float:
        values = diagnostics[name]
        return float(values[active].mean()) if active.any() else 0.0

    return {
        "policy_loss": loss_value,
        "spg_loss": loss_value,
        "spg_elbo_score": active_mean("spg_elbo_score"),
        "spg_eubo_score": active_mean("spg_eubo_score"),
        "spg_negative_score": active_mean("spg_negative_score"),
        "spg_selected_score": active_mean("spg_selected_score"),
        "spg_active_fraction": float(active.to(torch.float32).mean()),
        "spg_token_coverage": active_mean("spg_token_coverage"),
        "spg_mask_fraction": float(
            (
                masks.sum(dim=2).to(torch.float32)
                / eligible.sum(dim=1).clamp_min(1).to(torch.float32).unsqueeze(0)
            ).mean()
        ),
        "spg_timestep": float(timesteps.to(torch.float32).mean()),
        "spg_time_weight": float(time_weights.to(torch.float32).mean()),
    }


def _ensure_nonempty_completion_masks(
    masks: torch.Tensor,
    candidates: torch.Tensor,
    *,
    mask_token_id: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Condition forward corruptions on one active completion cell per row.

    A language response almost never draws an empty corruption at SLIM-RL's
    lowest quadrature node, but a one-cell ARC output does so frequently.  The
    sequence score is undefined when its action set is empty, so the spatial
    adaptation samples one eligible cell only for those otherwise-empty rows.
    """

    if masks.ndim != 3 or candidates.shape != masks.shape[1:]:
        raise ValueError("completion masks must be [nodes, batch, cells]")
    if masks.dtype != torch.bool:
        raise ValueError("completion masks must be boolean")
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    repaired = masks.clone()
    empty = ~repaired.any(dim=2) & eligible.any(dim=1).unsqueeze(0)
    for node, row in empty.nonzero(as_tuple=False).tolist():
        positions = torch.where(eligible[row])[0]
        selected = torch.randint(
            positions.numel(),
            (1,),
            device=positions.device,
            generator=generator,
        )
        repaired[node, row, positions[selected]] = True
    return repaired


def _index_batch_rows(
    batch: Dict[str, torch.Tensor], rows: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Select rollout rows without assuming every batch value has rank two."""

    batch_size = int(batch["inputs"].shape[0])
    selected: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if value.ndim and int(value.shape[0]) == batch_size:
            selected[key] = value.index_select(0, rows.to(value.device))
        else:
            selected[key] = value
    return selected


def _trim_padded_prompt_batch(
    batch: Dict[str, torch.Tensor], effective_batch: int
) -> Dict[str, torch.Tensor]:
    """Remove dataloader padding before rollout or online view augmentation.

    Complete-task online loaders may return fewer real rows than their nominal
    batch capacity and append blank rows in ``_collate_batch``. Those rows are
    valid for shape-stable supervised training with ignored labels, but they
    are not ARC grids and must never enter rollout augmentation or rewards.
    DRM RL currently constructs a single-rank loader, so the reported global
    effective batch is also the real leading-row count in this process.
    """

    batch_size = int(batch["inputs"].shape[0])
    effective_batch = int(effective_batch)
    if not 0 < effective_batch <= batch_size:
        raise ValueError(
            "effective prompt batch must be positive and no larger than "
            f"the collated batch ({effective_batch} vs {batch_size})"
        )
    if effective_batch == batch_size:
        return batch
    rows = torch.arange(effective_batch, device=batch["inputs"].device)
    return _index_batch_rows(batch, rows)


@torch.no_grad()
def _prepare_slim_grpo_replay(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    quadrature_nodes: int,
    clip_low: float,
    clip_high: float,
    kl_coefficient: float,
    generator: torch.Generator,
) -> SlimReplayBatch:
    """Cache all SLIM behavior scores before any optimizer update.

    The released implementation performs this inference pass over its complete
    rollout dataset, then takes multiple optimizer steps over minibatches. That
    ordering is essential: later minibatches must compare against the frozen
    pre-update behavior policy rather than their own current forward pass.
    """

    if quadrature_nodes <= 1:
        raise ValueError("SLIM-RL requires at least two quadrature nodes")
    if not math.isfinite(kl_coefficient) or kl_coefficient < 0:
        raise ValueError("SLIM-RL KL coefficient must be finite and nonnegative")
    candidates = result.predictions.to(rollout_batch["inputs"].device)
    masks, clocks, timesteps, weights = (
        _sample_on_policy_elbo_forward_corruptions(
            wrapped_model,
            candidates,
            samples=quadrature_nodes,
            timestep_region="quadrature_uniform",
            generator=generator,
        )
    )
    mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
    masks = _ensure_nonempty_completion_masks(
        masks,
        candidates,
        mask_token_id=mask_token_id,
        generator=generator,
    )
    advantages = group_centered_rewards(
        result.rewards.to(candidates.device),
        group_size=group_size,
    ).detach()
    behavior_scores: list[torch.Tensor] = []
    active_rows: list[torch.Tensor] = []
    for index, corruption_mask in enumerate(masks):
        score, active = _completion_state_score(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
            centralized=False,
        )
        behavior_scores.append(score.detach())
        active_rows.append(active.detach())
    return SlimReplayBatch(
        candidates=candidates,
        masks=masks,
        clocks=clocks,
        timesteps=timesteps,
        quadrature_weights=weights,
        advantages=advantages,
        behavior_scores=torch.stack(behavior_scores),
        active_rows=torch.stack(active_rows),
    )


def _slim_grpo_minibatch_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    replay: SlimReplayBatch,
    rows: torch.Tensor,
    *,
    clip_low: float,
    clip_high: float,
    kl_coefficient: float,
) -> Dict[str, float]:
    """Backpropagate one cached-behavior SLIM minibatch."""

    if rows.ndim != 1 or not rows.numel():
        raise ValueError("SLIM minibatch rows must be a nonempty vector")
    row_batch = _index_batch_rows(rollout_batch, rows)
    candidates = replay.candidates.index_select(0, rows)
    advantages = replay.advantages.index_select(0, rows)
    mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    losses: list[float] = []
    ratios: list[float] = []
    clipped_fractions: list[float] = []
    kl_values: list[float] = []
    active_fractions: list[float] = []
    mask_fractions: list[float] = []
    for index, full_corruption_mask in enumerate(replay.masks):
        corruption_mask = full_corruption_mask.index_select(0, rows)
        score, active = _completion_state_score(
            wrapped_model,
            row_batch,
            candidates,
            corruption_mask,
            outer_timestep=replay.clocks[index].index_select(0, rows),
            centralized=False,
        )
        behavior_score = replay.behavior_scores[index].index_select(0, rows)
        behavior_active = replay.active_rows[index].index_select(0, rows)
        if not torch.equal(active, behavior_active):
            raise RuntimeError("current and cached SLIM activity disagree")
        surrogate, ratio, clipped = gspo_clipped_surrogate(
            score,
            behavior_score,
            advantages,
            clip_low=clip_low,
            clip_high=clip_high,
        )
        log_ratio = score - behavior_score
        # Released SLIM uses exp(-Delta) - 1 + Delta for Delta=log pi-log pi_b.
        # This remains nonnegative and acquires a real trust-region effect for
        # later minibatches because pi_b is cached before any update.
        k3 = torch.exp((-log_ratio).clamp(min=-10.0, max=10.0)) - 1.0 + log_ratio
        active_float = active.to(score.dtype)
        objective = (surrogate * active_float).mean()
        kl = (k3 * active_float).mean()
        loss = replay.quadrature_weights[index] * (
            -objective + kl_coefficient * kl
        )
        loss.backward()

        losses.append(float(loss.detach()))
        if active.any():
            ratios.append(float(ratio[active].mean().detach()))
            clipped_fractions.append(
                float(clipped[active].to(torch.float32).mean())
            )
            kl_values.append(float(k3[active].mean().detach()))
        else:
            ratios.append(1.0)
            clipped_fractions.append(0.0)
            kl_values.append(0.0)
        active_fractions.append(float(active.to(torch.float32).mean()))
        mask_fractions.append(
            float(
                (
                    corruption_mask.sum(dim=1).to(torch.float32)
                    / eligible.sum(dim=1).clamp_min(1).to(torch.float32)
                ).mean()
            )
        )
    return {
        "policy_loss": float(sum(losses)),
        "slim_grpo_loss": float(sum(losses)),
        "slim_ratio": float(np.mean(ratios)),
        "slim_clipped_fraction": float(np.mean(clipped_fractions)),
        "slim_k3": float(np.mean(kl_values)),
        "slim_active_fraction": float(np.mean(active_fractions)),
        "slim_mask_fraction": float(np.mean(mask_fractions)),
        "slim_timestep": float(
            (
                replay.timesteps[:, 0].to(torch.float32)
                * replay.quadrature_weights
            ).sum()
        ),
        "slim_advantage_abs_mean": float(advantages.abs().mean()),
    }


def _slim_grpo_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    quadrature_nodes: int,
    clip_low: float,
    clip_high: float,
    kl_coefficient: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Full-batch first-order SLIM analogue retained for unit isolation."""

    replay = _prepare_slim_grpo_replay(
        wrapped_model,
        rollout_batch,
        result,
        group_size=group_size,
        quadrature_nodes=quadrature_nodes,
        clip_low=clip_low,
        clip_high=clip_high,
        kl_coefficient=kl_coefficient,
        generator=generator,
    )
    rows = torch.arange(replay.candidates.shape[0], device=replay.candidates.device)
    return _slim_grpo_minibatch_backward(
        wrapped_model,
        rollout_batch,
        replay,
        rows,
        clip_low=clip_low,
        clip_high=clip_high,
        kl_coefficient=kl_coefficient,
    )


def _slim_grpo_update(
    wrapped_model: nn.Module,
    optimizers: list[torch.optim.Optimizer],
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    quadrature_nodes: int,
    minibatch_size: int,
    clip_low: float,
    clip_high: float,
    kl_coefficient: float,
    max_grad_norm: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Run the released-code SLIM ordering with cached old scores."""

    if minibatch_size <= 0:
        raise ValueError("SLIM minibatch size must be positive")
    replay = _prepare_slim_grpo_replay(
        wrapped_model,
        rollout_batch,
        result,
        group_size=group_size,
        quadrature_nodes=quadrature_nodes,
        clip_low=clip_low,
        clip_high=clip_high,
        kl_coefficient=kl_coefficient,
        generator=generator,
    )
    row_count = int(replay.candidates.shape[0])
    totals: Dict[str, float] = {}
    grad_norms: list[float] = []
    optimizer_updates = 0
    for start in range(0, row_count, minibatch_size):
        stop = min(start + minibatch_size, row_count)
        rows = torch.arange(start, stop, device=replay.candidates.device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        metrics = _slim_grpo_minibatch_backward(
            wrapped_model,
            rollout_batch,
            replay,
            rows,
            clip_low=clip_low,
            clip_high=clip_high,
            kl_coefficient=kl_coefficient,
        )
        grad_norms.append(
            float(
                torch.nn.utils.clip_grad_norm_(
                    wrapped_model.parameters(), max_grad_norm
                )
            )
        )
        for optimizer in optimizers:
            optimizer.step()
        optimizer_updates += 1
        weight = float(stop - start) / float(row_count)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + weight * float(value)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    totals["slim_optimizer_updates"] = float(optimizer_updates)
    totals["slim_grad_norm"] = float(np.mean(grad_norms))
    totals["slim_minibatch_size"] = float(minibatch_size)
    return totals


def _espo_selected_log_probs(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    candidates: torch.Tensor,
    corruption_mask: torch.Tensor,
    *,
    outer_timestep: torch.Tensor,
) -> torch.Tensor:
    """Return target-token log probabilities for one ESPO corruption draw."""

    base = _base_model(wrapped_model)
    _state, logits = _completion_state_forward(
        wrapped_model,
        rollout_batch,
        candidates,
        corruption_mask,
        outer_timestep=outer_timestep,
    )
    log_probs = policy_log_probs(
        logits,
        mask_token_id=int(base.config.mask_token_id),
        temperature=1.0,
    )
    return log_probs.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def _prepare_espo_replay(
    wrapped_model: nn.Module,
    reference_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    mask_samples: int,
    generator: torch.Generator,
) -> ESPOReplayBatch:
    """Freeze one ESPO behavior batch before any repeated policy update."""

    if group_size <= 1:
        raise ValueError("ESPO leave-one-out advantages require group size > 1")
    if mask_samples <= 0:
        raise ValueError("ESPO forward-mask samples must be positive")
    candidates = result.predictions.to(rollout_batch["inputs"].device)
    masks, clocks, timesteps, sample_weights = (
        _sample_on_policy_elbo_forward_corruptions(
            wrapped_model,
            candidates,
            samples=mask_samples,
            timestep_region="quadrature_uniform",
            generator=generator,
        )
    )
    base = _base_model(wrapped_model)
    mask_token_id = int(base.config.mask_token_id)
    eligible_mask = candidates.ne(0) & candidates.ne(mask_token_id)
    mask_probabilities = base.core.masking_scheduler.get_mask_ratios(
        timesteps
    ).to(torch.float32)

    rewards = result.rewards.to(candidates.device).reshape(-1, group_size)
    leave_one_out = (rewards.sum(dim=1, keepdim=True) - rewards) / float(
        group_size - 1
    )
    advantages = (rewards - leave_one_out).reshape(-1).detach()

    behavior_selected = torch.stack(
        [
            _espo_selected_log_probs(
                wrapped_model,
                rollout_batch,
                candidates,
                masks[index],
                outer_timestep=clocks[index],
            )
            for index in range(mask_samples)
        ]
    )
    behavior_scores, active_rows = espo_sequence_elbo_scores(
        behavior_selected,
        masks,
        eligible_mask,
        mask_probabilities,
        sample_weights,
    )
    reference_selected = torch.stack(
        [
            _espo_selected_log_probs(
                reference_model,
                rollout_batch,
                candidates,
                masks[index],
                outer_timestep=clocks[index],
            )
            for index in range(mask_samples)
        ]
    )
    reference_scores, reference_active = espo_sequence_elbo_scores(
        reference_selected,
        masks,
        eligible_mask,
        mask_probabilities,
        sample_weights,
    )
    if not torch.equal(active_rows, reference_active):
        raise RuntimeError("ESPO behavior and reference activity disagree")
    return ESPOReplayBatch(
        candidates=candidates,
        masks=masks,
        clocks=clocks,
        timesteps=timesteps,
        sample_weights=sample_weights,
        mask_probabilities=mask_probabilities,
        eligible_mask=eligible_mask,
        advantages=advantages,
        behavior_scores=behavior_scores.detach(),
        reference_scores=reference_scores.detach(),
        active_rows=active_rows.detach(),
    )


def _espo_update(
    wrapped_model: nn.Module,
    optimizers: list[torch.optim.Optimizer],
    reference_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    iterations: int,
    mask_samples: int,
    clip_low: float,
    clip_high: float,
    kl_coefficient: float,
    surrogate_mode: str = "conditional_grpo",
    stable_log_clip: float = 5.0,
    max_grad_norm: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Run clipped sequence-ELBO reuse with exact bounded-memory gradients."""

    if iterations <= 0:
        raise ValueError("ESPO iterations must be positive")
    replay = _prepare_espo_replay(
        wrapped_model,
        reference_model,
        rollout_batch,
        result,
        group_size=group_size,
        mask_samples=mask_samples,
        generator=generator,
    )
    totals: Dict[str, float] = {}
    grad_norms: list[float] = []
    for _iteration in range(iterations):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)

        # First derive dL/dlogp on tiny detached tensors. Then replay one
        # corruption at a time so the width-2048 activation graph never spans
        # all Monte Carlo samples simultaneously.
        with torch.no_grad():
            selected_snapshot = torch.stack(
                [
                    _espo_selected_log_probs(
                        wrapped_model,
                        rollout_batch,
                        replay.candidates,
                        replay.masks[index],
                        outer_timestep=replay.clocks[index],
                    )
                    for index in range(mask_samples)
                ]
            )
        selected_leaf = selected_snapshot.detach().requires_grad_(True)
        current_scores, active_rows = espo_sequence_elbo_scores(
            selected_leaf,
            replay.masks,
            replay.eligible_mask,
            replay.mask_probabilities,
            replay.sample_weights,
        )
        if not torch.equal(active_rows, replay.active_rows):
            raise RuntimeError("ESPO replay activity changed")
        loss, diagnostics = espo_clipped_sequence_loss(
            current_scores,
            replay.behavior_scores,
            replay.reference_scores,
            replay.advantages,
            active_rows,
            group_size=group_size,
            clip_low=clip_low,
            clip_high=clip_high,
            kl_coefficient=kl_coefficient,
            surrogate_mode=surrogate_mode,
            stable_log_clip=stable_log_clip,
        )
        selected_gradient = torch.autograd.grad(loss, selected_leaf)[0].detach()
        for index in range(mask_samples):
            replay_selected = _espo_selected_log_probs(
                wrapped_model,
                rollout_batch,
                replay.candidates,
                replay.masks[index],
                outer_timestep=replay.clocks[index],
            )
            (replay_selected * selected_gradient[index]).sum().backward()

        grad_norms.append(
            float(
                torch.nn.utils.clip_grad_norm_(
                    wrapped_model.parameters(), max_grad_norm
                )
            )
        )
        for optimizer in optimizers:
            optimizer.step()

        active = diagnostics["espo_active"].to(torch.bool)
        active_ratios = diagnostics["espo_ratio"][active].to(torch.float64)
        active_log_ratios = diagnostics["espo_log_ratio"][active].to(
            torch.float64
        )
        stable_weights = diagnostics["espo_stable_weight"].reshape(
            -1, group_size
        ).to(torch.float64)
        stable_active_groups = active.reshape(-1, group_size).any(dim=1)
        stable_group_ess = torch.where(
            stable_active_groups,
            1.0
            / (
                float(group_size)
                * stable_weights.square().sum(dim=1).clamp_min(
                    torch.finfo(torch.float64).tiny
                )
            ),
            torch.ones_like(stable_active_groups, dtype=torch.float64),
        )
        if active_ratios.numel():
            ratio_sum = active_ratios.sum()
            ratio_square_sum = active_ratios.square().sum()
            normalized_weights = active_ratios / ratio_sum.clamp_min(
                torch.finfo(active_ratios.dtype).tiny
            )
            effective_sample_fraction = (
                ratio_sum.square()
                / (
                    float(active_ratios.numel())
                    * ratio_square_sum.clamp_min(
                        torch.finfo(active_ratios.dtype).tiny
                    )
                )
            )
        else:
            normalized_weights = active_ratios
            effective_sample_fraction = active_ratios.new_tensor(1.0)
        iteration_metrics = {
            "policy_loss": float(loss.detach()),
            "espo_loss": float(loss.detach()),
            "espo_objective": float(diagnostics["espo_objective"]),
            "espo_ratio": (
                float(active_ratios.mean())
                if active_ratios.numel()
                else 1.0
            ),
            "espo_ratio_std": (
                float(active_ratios.std(correction=0))
                if active_ratios.numel()
                else 0.0
            ),
            "espo_log_ratio_abs_max": (
                float(active_log_ratios.abs().max())
                if active_log_ratios.numel()
                else 0.0
            ),
            "espo_ratio_outside_clip_fraction": (
                float(
                    diagnostics["espo_outside_clip"][active]
                    .to(torch.float32)
                    .mean()
                )
                if bool(active.any())
                else 0.0
            ),
            "espo_clipped_fraction": (
                float(diagnostics["espo_clipped"][active].to(torch.float32).mean())
                if bool(active.any())
                else 0.0
            ),
            "espo_conditional_clip_bypass_fraction": (
                float(
                    diagnostics["espo_clip_bypass"][active]
                    .to(torch.float32)
                    .mean()
                )
                if bool(active.any())
                else 0.0
            ),
            "espo_importance_ess_fraction": float(effective_sample_fraction),
            "espo_importance_max_weight": (
                float(normalized_weights.max())
                if normalized_weights.numel()
                else 0.0
            ),
            "espo_stable_group_ess_fraction": (
                float(stable_group_ess[stable_active_groups].mean())
                if bool(stable_active_groups.any())
                else 1.0
            ),
            "espo_stable_max_weight": (
                float(stable_weights[stable_active_groups].max())
                if bool(stable_active_groups.any())
                else 0.0
            ),
            "espo_k2": (
                float(diagnostics["espo_k2"][active].mean())
                if bool(active.any())
                else 0.0
            ),
            "espo_active_fraction": float(active.to(torch.float32).mean()),
            "espo_advantage_abs_mean": float(replay.advantages.abs().mean()),
        }
        for key, value in iteration_metrics.items():
            totals[key] = totals.get(key, 0.0) + value / float(iterations)

    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    totals["espo_optimizer_updates"] = float(iterations)
    totals["espo_grad_norm"] = float(np.mean(grad_norms))
    totals["espo_mask_samples"] = float(mask_samples)
    totals["espo_timestep"] = float(
        (
            replay.timesteps[:, 0].to(torch.float32) * replay.sample_weights
        ).sum()
    )
    return totals


def _on_policy_elbo_self_distill_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    coefficient: float,
    mask_samples: int,
    timestep_region: str,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Tighten DRM's denoising ELBO on its own sampled completions.

    This is the discrete-DRM analogue of DiPOD's practical on-policy
    self-distillation term.  Unlike UDM-GRPO, every sampled completion is a
    positive pseudo-target: verifier advantages do not enter this loss.  A
    dedicated RNG keeps the matched UDM control's corruption stream unchanged.
    """

    if coefficient <= 0:
        return {
            "dipod_elbo_loss": 0.0,
            "dipod_elbo_log_prob": 0.0,
            "dipod_active_fraction": 0.0,
            "dipod_mask_fraction": 0.0,
            "dipod_timestep": 0.0,
        }
    if mask_samples <= 0:
        raise ValueError("on-policy ELBO mask samples must be positive")
    candidates = result.predictions.to(rollout_batch["inputs"].device)
    masks, clocks, timesteps, sample_weights = (
        _sample_on_policy_elbo_forward_corruptions(
            wrapped_model,
            candidates,
            samples=mask_samples,
            timestep_region=timestep_region,
            generator=generator,
        )
    )
    losses: list[float] = []
    scores: list[float] = []
    active_fractions: list[float] = []
    mask_fractions: list[float] = []
    base = _base_model(wrapped_model)
    eligible = candidates.ne(0) & candidates.ne(int(base.config.mask_token_id))
    for index, corruption_mask in enumerate(masks):
        score, active = _completion_state_score(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
            centralized=False,
        )
        if active.any():
            loss = -score[active].mean()
            mean_score = score[active].mean()
        else:
            loss = score.sum() * 0
            mean_score = score.sum() * 0
        (coefficient * loss * sample_weights[index]).backward()
        losses.append(float(loss.detach()))
        scores.append(float(mean_score.detach()))
        active_fractions.append(float(active.to(torch.float32).mean()))
        mask_fractions.append(
            float(
                (
                    corruption_mask.sum(dim=1).to(torch.float32)
                    / eligible.sum(dim=1).clamp_min(1).to(torch.float32)
                ).mean()
            )
        )
    return {
        "dipod_elbo_loss": float(
            np.average(losses, weights=sample_weights.cpu().numpy())
        ),
        "dipod_elbo_log_prob": float(
            np.average(scores, weights=sample_weights.cpu().numpy())
        ),
        "dipod_active_fraction": float(
            np.average(active_fractions, weights=sample_weights.cpu().numpy())
        ),
        "dipod_mask_fraction": float(
            np.average(mask_fractions, weights=sample_weights.cpu().numpy())
        ),
        "dipod_timestep": float(
            (
                timesteps.to(torch.float32).mean(dim=1)
                * sample_weights
            ).sum()
        ),
    }


@torch.no_grad()
def _terminal_energy_features(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    candidates: torch.Tensor,
) -> torch.Tensor:
    """Build label-free prompt/completion features for the DGA energy head."""

    base = _base_model(wrapped_model)
    clean_mask = torch.zeros_like(candidates, dtype=torch.bool)
    clock = torch.zeros(
        candidates.shape[0], device=candidates.device, dtype=torch.float32
    )
    terminal_state, logits = _completion_state_forward(
        wrapped_model,
        rollout_batch,
        candidates,
        clean_mask,
        outer_timestep=clock,
    )
    proposal_log_probs = policy_log_probs(
        logits,
        mask_token_id=int(base.config.mask_token_id),
        temperature=1.0,
    )
    return path_state_features(
        terminal_state.decode_latent,
        proposal_log_probs,
        candidates,
        clock,
        clock,
        mask_token_id=int(base.config.mask_token_id),
        puzzle_prefix_length=int(base.core.puzzle_emb_len),
    )


def _dga_energy_update(
    energy_head: TerminalEnergyHead,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    rewards: torch.Tensor,
    *,
    group_size: int,
    epochs: int,
    beta: float,
    minimum_reward_gap: float,
    temperature: float,
    clip_factor: float,
    max_grad_norm: float,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Fit terminal rankings, then form detached Gibbs policy weights."""

    if epochs <= 0:
        raise ValueError("DGA energy epochs must be positive")
    features = features.detach()
    rewards = rewards.detach().to(features.device)
    energy_head.train()
    losses: list[float] = []
    grad_norms: list[float] = []
    pair_count = 0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        energies = energy_head(features)
        loss, ranking_metrics = strict_pairwise_energy_ranking_loss(
            energies,
            rewards,
            group_size=group_size,
            beta=beta,
            minimum_reward_gap=minimum_reward_gap,
        )
        pair_count = int(ranking_metrics["energy_pair_count"].item())
        losses.append(float(loss.detach()))
        if pair_count:
            loss.backward()
            grad_norms.append(
                float(
                    torch.nn.utils.clip_grad_norm_(
                        energy_head.parameters(), max_grad_norm
                    )
                )
            )
            optimizer.step()

    energy_head.eval()
    with torch.no_grad():
        energies = energy_head(features)
        _ranking_loss, ranking_metrics = strict_pairwise_energy_ranking_loss(
            energies,
            rewards,
            group_size=group_size,
            beta=beta,
            minimum_reward_gap=minimum_reward_gap,
        )
        weights, weight_metrics = clipped_self_normalized_energy_weights(
            energies,
            group_size=group_size,
            temperature=temperature,
            clip_factor=clip_factor,
        )
    return weights.detach(), {
        "dga/energy_loss": float(np.mean(losses)),
        "dga/energy_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "dga/energy_mean": float(energies.mean()),
        "dga/energy_std": float(energies.std(correction=0)),
        **{f"dga/{key}": float(value) for key, value in ranking_metrics.items()},
        **{f"dga/{key}": float(value) for key, value in weight_metrics.items()},
    }


def _dga_backward(
    wrapped_model: nn.Module,
    reference_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    sample_weights: torch.Tensor,
    *,
    group_size: int,
    mask_samples: int,
    kl_coefficient: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Energy-weighted forward diffusion fitting with a masked KL trust region."""

    candidates = result.predictions.to(rollout_batch["inputs"].device)
    weights = sample_weights.detach().to(candidates.device)
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        wrapped_model,
        candidates,
        samples=mask_samples,
        timestep_region="uniform",
        generator=generator,
    )
    losses: list[float] = []
    nlls: list[float] = []
    kls: list[float] = []
    active_fractions: list[float] = []
    mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
    for index, corruption_mask in enumerate(masks):
        _policy_state, policy_logits = _completion_state_forward(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
        )
        with torch.no_grad():
            _reference_state, reference_logits = _completion_state_forward(
                reference_model,
                rollout_batch,
                candidates,
                corruption_mask,
                outer_timestep=clocks[index],
            )
        policy_log_probabilities = policy_log_probs(
            policy_logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        reference_log_probabilities = policy_log_probs(
            reference_logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        loss, alignment_metrics = weighted_masked_diffusion_alignment_loss(
            policy_log_probabilities,
            reference_log_probabilities,
            candidates,
            corruption_mask,
            weights,
            group_size=group_size,
            kl_coefficient=kl_coefficient,
        )
        (loss / float(mask_samples)).backward()
        losses.append(float(loss.detach()))
        nlls.append(float(alignment_metrics["dga_weighted_diffusion_nll"]))
        kls.append(float(alignment_metrics["dga_weighted_masked_kl"]))
        active_fractions.append(float(alignment_metrics["dga_active_fraction"]))
    return {
        "policy_loss": float(np.mean(losses)),
        "dga_loss": float(np.mean(losses)),
        "dga_weighted_diffusion_nll": float(np.mean(nlls)),
        "dga_weighted_masked_kl": float(np.mean(kls)),
        "dga_active_fraction": float(np.mean(active_fractions)),
        "dga_timestep": float(timesteps.to(torch.float32).mean()),
    }


def _grow_backward(
    wrapped_model: nn.Module,
    reference_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    mask_samples: int,
    reference_kl_coefficient: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Signed advantage-weighted categorical denoising with reference KL."""

    candidates = result.predictions.to(rollout_batch["inputs"].device)
    advantages = result.advantages.detach().to(candidates.device)
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        wrapped_model,
        candidates,
        samples=mask_samples,
        timestep_region="uniform",
        generator=generator,
    )
    losses: list[float] = []
    signed_losses: list[float] = []
    reference_kls: list[float] = []
    active_fractions: list[float] = []
    advantage_means: list[float] = []
    advantage_abs_means: list[float] = []
    mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
    for index, corruption_mask in enumerate(masks):
        _policy_state, policy_logits = _completion_state_forward(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
        )
        with torch.no_grad():
            _reference_state, reference_logits = _completion_state_forward(
                reference_model,
                rollout_batch,
                candidates,
                corruption_mask,
                outer_timestep=clocks[index],
            )
        policy_log_probabilities = policy_log_probs(
            policy_logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        reference_log_probabilities = policy_log_probs(
            reference_logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        loss, grow_metrics = signed_advantage_masked_diffusion_loss(
            policy_log_probabilities,
            reference_log_probabilities,
            candidates,
            corruption_mask,
            advantages,
            reference_kl_coefficient=reference_kl_coefficient,
        )
        (loss / float(mask_samples)).backward()
        losses.append(float(loss.detach()))
        signed_losses.append(float(grow_metrics["grow_signed_diffusion_loss"]))
        reference_kls.append(float(grow_metrics["grow_reference_kl"]))
        active_fractions.append(float(grow_metrics["grow_active_fraction"]))
        advantage_means.append(float(grow_metrics["grow_advantage_mean"]))
        advantage_abs_means.append(
            float(grow_metrics["grow_advantage_abs_mean"])
        )
    return {
        "policy_loss": float(np.mean(losses)),
        "grow_loss": float(np.mean(losses)),
        "grow_signed_diffusion_loss": float(np.mean(signed_losses)),
        "grow_reference_kl": float(np.mean(reference_kls)),
        "grow_active_fraction": float(np.mean(active_fractions)),
        "grow_advantage_mean": float(np.mean(advantage_means)),
        "grow_advantage_abs_mean": float(np.mean(advantage_abs_means)),
        "grow_timestep": float(timesteps.to(torch.float32).mean()),
    }


def _dtm_backward(
    wrapped_model: nn.Module,
    reference_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    mask_samples: int,
    tilt_increment: float,
    max_log_weight: float,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Fit the ``c=1`` DTM target on forward-masked online completions."""

    candidates = result.predictions.to(rollout_batch["inputs"].device)
    rewards = result.rewards.detach().to(candidates.device)
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        wrapped_model,
        candidates,
        samples=mask_samples,
        timestep_region="uniform",
        generator=generator,
    )
    losses: list[float] = []
    forward_kls: list[float] = []
    reward_terms: list[float] = []
    active_fractions: list[float] = []
    weight_means: list[float] = []
    weight_stds: list[float] = []
    log_weight_magnitudes: list[float] = []
    mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
    for index, corruption_mask in enumerate(masks):
        _policy_state, policy_logits = _completion_state_forward(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
            outer_timestep=clocks[index],
        )
        with torch.no_grad():
            _reference_state, reference_logits = _completion_state_forward(
                reference_model,
                rollout_batch,
                candidates,
                corruption_mask,
                outer_timestep=clocks[index],
            )
        policy_log_probabilities = policy_log_probs(
            policy_logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        reference_log_probabilities = policy_log_probs(
            reference_logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        )
        loss, dtm_metrics = discrete_tilt_matching_loss(
            policy_log_probabilities,
            reference_log_probabilities,
            candidates,
            corruption_mask,
            rewards,
            group_size=group_size,
            tilt_increment=tilt_increment,
            max_log_weight=max_log_weight,
        )
        (loss / float(mask_samples)).backward()
        losses.append(float(loss.detach()))
        forward_kls.append(float(dtm_metrics["dtm_forward_kl"]))
        reward_terms.append(float(dtm_metrics["dtm_reward_tilt_term"]))
        active_fractions.append(float(dtm_metrics["dtm_active_fraction"]))
        weight_means.append(float(dtm_metrics["dtm_weight_mean"]))
        weight_stds.append(float(dtm_metrics["dtm_weight_std"]))
        log_weight_magnitudes.append(
            float(dtm_metrics["dtm_log_weight_abs_mean"])
        )
    return {
        "policy_loss": float(np.mean(losses)),
        "dtm_loss": float(np.mean(losses)),
        "dtm_forward_kl": float(np.mean(forward_kls)),
        # Compatibility alias for existing W&B panels and result parsers.
        "dtm_reverse_kl": float(np.mean(forward_kls)),
        "dtm_reward_tilt_term": float(np.mean(reward_terms)),
        "dtm_active_fraction": float(np.mean(active_fractions)),
        "dtm_weight_mean": float(np.mean(weight_means)),
        "dtm_weight_std": float(np.mean(weight_stds)),
        "dtm_log_weight_abs_mean": float(np.mean(log_weight_magnitudes)),
        "dtm_tilt_increment": float(tilt_increment),
        "dtm_timestep": float(timesteps.to(torch.float32).mean()),
    }


def _new_dtm_ema(model: nn.Module, *, decay: float) -> EMAHelper:
    """Start a fresh within-phase EMA from the current student policy."""

    helper = EMAHelper(mu=decay)
    helper.register(model)
    return helper


def _promote_dtm_phase(
    student_model: nn.Module,
    teacher_model: nn.Module,
    ema_helper: EMAHelper,
    *,
    decay: float,
) -> EMAHelper:
    """Promote the EMA student into policy and frozen teacher atomically.

    DTM keeps ``pi_a`` fixed while optimizing one reward-tilt increment.  At
    the phase boundary, the official algorithm promotes the EMA student to
    become both the next deployed student and the next fixed teacher.  Model
    buffers follow the live student; all trainable parameters use their EMA.
    """

    ema_helper.ema(student_model)
    teacher_model.load_state_dict(student_model.state_dict(), strict=True)
    teacher_model.eval()
    teacher_model.requires_grad_(False)
    return _new_dtm_ema(student_model, decay=decay)


def _trafl_prompt_features(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Detached mean-pooled prompt representation for the log-Z head."""
    base = _base_model(wrapped_model)
    was_training = base.training
    base.eval()
    try:
        with torch.no_grad():
            task_prefix = base.core.encode_task(rollout_batch)
            if task_prefix is None:
                raise RuntimeError("TraFL requires a task/prompt representation")
            return task_prefix.to(torch.float32).mean(dim=1).detach()
    finally:
        base.train(was_training)


def _trafl_backward(
    wrapped_model: nn.Module,
    reference_model: nn.Module,
    normalizer: TrajectoryFlowNormalizer,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    beta: float,
    mask_samples: int,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Backpropagate the exact gradient of the MC TraFL squared residual.

    A no-grad scoring pass obtains the residual. Replaying each antithetic mask
    separately with coefficient ``2 * residual / K`` avoids retaining K large
    DRM graphs while preserving the first-order gradient of the squared loss.
    """
    candidates = result.predictions.to(rollout_batch["inputs"].device)
    mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    masks = antithetic_completion_masks(
        eligible,
        samples=mask_samples,
        generator=generator,
    )
    prompt_features = _trafl_prompt_features(wrapped_model, rollout_batch)
    with torch.no_grad():
        current_samples = []
        reference_samples = []
        active_samples = []
        for corruption_mask in masks:
            current_score, current_active = _trafl_completion_score(
                wrapped_model,
                rollout_batch,
                candidates,
                corruption_mask,
            )
            reference_score, reference_active = _trafl_completion_score(
                reference_model,
                rollout_batch,
                candidates,
                corruption_mask,
            )
            if not torch.equal(current_active, reference_active):
                raise RuntimeError("current and reference TraFL activity disagree")
            current_samples.append(current_score)
            reference_samples.append(reference_score)
            active_samples.append(current_active)
        current_mean = torch.stack(current_samples).mean(dim=0)
        reference_mean = torch.stack(reference_samples).mean(dim=0)
        detached_log_z = normalizer(prompt_features).detach()
        loss, flow_metrics = trajectory_flow_balance_loss(
            current_mean,
            reference_mean,
            result.rewards.to(current_mean.device),
            detached_log_z,
            group_size=group_size,
            beta=beta,
        )
        residual = flow_metrics["trafl_residual"]

    for corruption_mask in masks:
        current_score, _active = _trafl_completion_score(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
        )
        (
            2.0 * residual * current_score / float(mask_samples)
        ).mean().backward()

    log_z = normalizer(prompt_features)
    (2.0 * residual * log_z).mean().backward()
    active = torch.stack(active_samples).any(dim=0)
    return {
        "policy_loss": float(loss),
        "trafl_loss": float(loss),
        "trafl_residual_rms": float(residual.square().mean().sqrt()),
        "trafl_score_delta": float(
            flow_metrics["trafl_score_delta"].mean()
        ),
        "trafl_centered_reward_abs": float(
            flow_metrics["trafl_centered_reward"].abs().mean()
        ),
        "trafl_log_z": float(detached_log_z.mean()),
        "trafl_active_fraction": float(active.to(torch.float32).mean()),
    }


def _rspo_backward(
    wrapped_model: nn.Module,
    reference_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    group_size: int,
    feedback_scale: float,
    mask_samples: int,
    generator: torch.Generator,
) -> Dict[str, float]:
    """Backpropagate RSPO through coupled masked-completion score estimates."""
    candidates = result.predictions.to(rollout_batch["inputs"].device)
    mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
    eligible = candidates.ne(0) & candidates.ne(mask_token_id)
    masks = antithetic_completion_masks(
        eligible,
        samples=mask_samples,
        generator=generator,
    )
    with torch.no_grad():
        current_samples = []
        reference_samples = []
        active_samples = []
        for corruption_mask in masks:
            current_score, current_active = _trafl_completion_score(
                wrapped_model,
                rollout_batch,
                candidates,
                corruption_mask,
            )
            reference_score, reference_active = _trafl_completion_score(
                reference_model,
                rollout_batch,
                candidates,
                corruption_mask,
            )
            if not torch.equal(current_active, reference_active):
                raise RuntimeError("current and reference RSPO activity disagree")
            current_samples.append(current_score)
            reference_samples.append(reference_score)
            active_samples.append(current_active)
        current_mean = torch.stack(current_samples).mean(dim=0)
        reference_mean = torch.stack(reference_samples).mean(dim=0)
        loss, score_metrics = relative_score_policy_loss(
            current_mean,
            reference_mean,
            result.advantages.to(current_mean.device),
            group_size=group_size,
            feedback_scale=feedback_scale,
        )
        feedback = score_metrics["rspo_feedback"]

    # The group center and feedback coefficient are detached. Replaying one
    # score estimate at a time therefore gives RSPO's exact first-order update
    # without retaining every width-2048 activation graph simultaneously.
    for corruption_mask in masks:
        current_score, _active = _trafl_completion_score(
            wrapped_model,
            rollout_batch,
            candidates,
            corruption_mask,
        )
        (-feedback * current_score / float(mask_samples)).mean().backward()

    active = torch.stack(active_samples).any(dim=0)
    return {
        "policy_loss": float(loss),
        "rspo_loss": float(loss),
        "rspo_relative_score": float(
            score_metrics["rspo_relative_score"].mean()
        ),
        "rspo_centered_score_abs": float(
            score_metrics["rspo_centered_score"].abs().mean()
        ),
        "rspo_feedback_abs": float(feedback.abs().mean()),
        "rspo_score_variance": float(score_metrics["rspo_score_variance"]),
        "rspo_active_fraction": float(active.to(torch.float32).mean()),
    }


def _sampled_token_confidences(actions) -> torch.Tensor:
    """Return each sampled proposal's own probability under the behavior policy."""

    return (
        actions.token_log_probs_by_value.gather(
            dim=-1,
            index=actions.tokens.unsqueeze(-1),
        )
        .squeeze(-1)
        .exp()
    )


@torch.no_grad()
def rollout_uncertainty_entropy(
    logits: torch.Tensor,
    *,
    mask_token_id: int,
    temperature: float,
) -> torch.Tensor:
    """Return mean-grid entropy at a verifier temperature independent of sampling."""

    if logits.ndim != 3:
        raise ValueError("rollout uncertainty logits must be [batch,cells,vocab]")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("rollout uncertainty temperature must be finite and positive")
    log_probs = policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=temperature,
    )
    finite_log_probs = torch.where(
        torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs)
    )
    probabilities = torch.where(
        torch.isfinite(log_probs), log_probs.exp(), torch.zeros_like(log_probs)
    )
    return -(probabilities * finite_log_probs).sum(dim=-1).mean(dim=1)


@torch.no_grad()
def generate_rollouts(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    group_size: int,
    token_temperature: float,
    position_temperature: float,
    gradient_boundaries: int,
    gradient_boundary_selection: str = "uniform",
    boundary_generator: torch.Generator | None = None,
    rldf_sampling_temperature: float = 1.0,
    papo_entropy_alpha: float = 1.0,
    generator: torch.Generator,
    record_progress_logits: bool = False,
    record_critic_features: bool = False,
    record_critic_feature_pool_bank: bool = False,
    record_gdsd_context: bool = False,
    record_holder_context: bool = False,
    record_stepwise_context: bool = False,
    record_delta_context: bool = False,
    record_zvp_context: bool = False,
    record_continuous_time_potentials: bool = False,
    trajectory_potential_exact_bonus: float = 1.0,
    trajectory_potential_incorrect_weight: float = 1.0,
    record_fixed_state_context: bool = False,
    fixed_state_late_power: float = 4.0,
    fixed_state_generator: torch.Generator | None = None,
    record_dopsd_context: bool = False,
    dopsd_mask_threshold: float = 0.5,
    dopsd_generator: torch.Generator | None = None,
    rollout_remasking: str = "scheduled",
    rollout_position_order: str = "sampled",
    tau_threshold: float = 0.9,
    tau_budget_multiplier: float = 1.0,
    tau_progress_floor: bool = False,
    uncertainty_temperature: float | None = None,
    topd_teacher_model: nn.Module | None = None,
    rollout_odd_alpha: float = 0.0,
    rollout_odd_quality_scale: float = 1.0,
    rollout_odd_feature_mode: str = "vocab_max",
    fixed_output_hints: torch.Tensor | None = None,
    fixed_output_hint_mask: torch.Tensor | None = None,
    fixed_output_hint_steps: torch.Tensor | None = None,
) -> tuple[
    Dict[str, torch.Tensor],
    list[BoundaryRecord],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    FixedStateBoundaryRecord | None,
    torch.Tensor | None,
    DOPSDTraceBatch | None,
]:
    base = _base_model(wrapped_model)
    base.eval()
    rollout_batch = repeat_batch(prompt_batch, group_size)
    with torch.device(prompt_batch["inputs"].device):
        carry: ACTLoopState = base.initial_carry(rollout_batch)
    timesteps = base.get_drm_inference_timesteps()
    topd_teacher_base = None
    topd_teacher_carry = None
    topd_teacher_puzzle_prefix = None
    if topd_teacher_model is not None:
        topd_teacher_base = _base_model(topd_teacher_model)
        topd_teacher_base.eval()
        with torch.device(prompt_batch["inputs"].device):
            topd_teacher_carry = topd_teacher_base.initial_carry(rollout_batch)
        teacher_timesteps = topd_teacher_base.get_drm_inference_timesteps()
        if list(teacher_timesteps) != list(timesteps):
            raise ValueError(
                "TOPD teacher and student must use the same inference schedule"
            )
        if int(topd_teacher_base.config.seq_len) != int(base.config.seq_len):
            raise ValueError("TOPD teacher and student sequence lengths differ")
        topd_teacher_puzzle_prefix = (
            topd_teacher_base.get_drm_eval_puzzle_prefix(topd_teacher_carry)
        )
    if rollout_remasking not in {"scheduled", "tau_budget"}:
        raise ValueError(f"unknown rollout remasking: {rollout_remasking}")
    if rollout_position_order not in {"sampled", "raster"}:
        raise ValueError(f"unknown rollout position order: {rollout_position_order}")
    if rollout_position_order == "raster" and rollout_remasking != "scheduled":
        raise ValueError("raster position order requires scheduled remasking")
    if rollout_remasking == "tau_budget" and (
        not 0.0 < tau_threshold < 1.0 or tau_budget_multiplier < 1.0
    ):
        raise ValueError("tau rollout threshold or budget multiplier is invalid")
    if uncertainty_temperature is not None and (
        not math.isfinite(uncertainty_temperature)
        or uncertainty_temperature <= 0
    ):
        raise ValueError("rollout uncertainty temperature must be finite and positive")
    if not math.isfinite(rldf_sampling_temperature) or rldf_sampling_temperature <= 0:
        raise ValueError("RLDF sampling temperature must be finite and positive")
    if not math.isfinite(papo_entropy_alpha) or papo_entropy_alpha < 0:
        raise ValueError("PAPO entropy alpha must be finite and nonnegative")
    if not math.isfinite(rollout_odd_alpha) or rollout_odd_alpha < 0:
        raise ValueError("rollout ODD alpha must be finite and nonnegative")
    if not math.isfinite(rollout_odd_quality_scale) or rollout_odd_quality_scale < 0:
        raise ValueError("rollout ODD quality scale must be finite and nonnegative")
    if rollout_odd_feature_mode not in {"vocab_max", "spatial_flat"}:
        raise ValueError("rollout ODD feature mode must be vocab_max or spatial_flat")
    if gradient_boundary_selection not in {
        "uniform",
        "early_half",
        "late_half",
        "random_uniform",
        "random_uniform_all",
        "stratified_uniform_all",
        "entropy_topk",
        "rldf_weighted",
        "papo_entropy_weighted",
    }:
        raise ValueError(
            f"unknown gradient boundary selection: {gradient_boundary_selection}"
        )
    if gradient_boundary_selection == "uniform":
        selected_boundaries = _boundary_indices(
            len(timesteps), gradient_boundaries
        )
    elif gradient_boundary_selection in {"early_half", "late_half"}:
        selected_boundaries = _half_window_boundary_indices(
            len(timesteps),
            gradient_boundaries,
            early=gradient_boundary_selection == "early_half",
        )
    elif gradient_boundary_selection in {
        "random_uniform",
        "random_uniform_all",
        "stratified_uniform_all",
    }:
        if boundary_generator is None:
            raise ValueError(
                "random-uniform boundary selection requires a dedicated generator"
            )
        if gradient_boundary_selection == "stratified_uniform_all":
            selected_boundaries = _stratified_boundary_indices(
                len(timesteps),
                gradient_boundaries,
                generator=boundary_generator,
            )
        else:
            selected_boundaries = _random_boundary_indices(
                len(timesteps),
                gradient_boundaries,
                generator=boundary_generator,
                include_initial=(
                    gradient_boundary_selection == "random_uniform_all"
                ),
            )
    else:
        selected_boundaries = set()
    if topd_teacher_model is not None:
        if gradient_boundaries != len(timesteps):
            raise ValueError(
                "TOPD must retain every native denoising action boundary"
            )
        # The historical uniform replay deliberately excludes the initial
        # action. TOPD equation 7 includes every t with a nonempty accepted
        # action set, so retain step zero as well.
        selected_boundaries = set(range(len(timesteps)))
    entropy_boundary_limit = max(
        1,
        min(
            gradient_boundaries,
            max(len(timesteps) - 1, 1),
        ),
    )
    rldf_boundary_limit = max(1, min(gradient_boundaries, len(timesteps)))
    entropy_records: list[tuple[float, int, BoundaryRecord]] = []
    rldf_records: list[tuple[float, int, BoundaryRecord]] = []
    papo_records: list[tuple[float, int, BoundaryRecord]] = []
    mask_token_id = int(base.config.mask_token_id)
    num_positions = int(base.config.seq_len)
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    puzzle_prefix = base.get_drm_eval_puzzle_prefix(carry)

    hint_arguments = (
        fixed_output_hints,
        fixed_output_hint_mask,
        fixed_output_hint_steps,
    )
    if any(value is not None for value in hint_arguments):
        if not all(value is not None for value in hint_arguments):
            raise ValueError(
                "fixed output hints, mask, and activation steps must be supplied together"
            )
        assert fixed_output_hints is not None
        assert fixed_output_hint_mask is not None
        assert fixed_output_hint_steps is not None
        expected_shape = (rollout_batch["inputs"].shape[0], num_positions)
        if fixed_output_hints.shape != expected_shape:
            raise ValueError("fixed output hints must match the repeated rollout batch")
        if fixed_output_hint_mask.shape != expected_shape:
            raise ValueError("fixed output hint mask must match the repeated rollout batch")
        if fixed_output_hint_mask.dtype != torch.bool:
            raise ValueError("fixed output hint mask must be boolean")
        if fixed_output_hint_steps.shape != (expected_shape[0],):
            raise ValueError("fixed output hint steps must have shape [rollout batch]")
        if fixed_output_hint_steps.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise ValueError("fixed output hint steps must be integral")
        if bool((fixed_output_hint_steps < 0).any()) or bool(
            (fixed_output_hint_steps >= len(timesteps)).any()
        ):
            raise ValueError("fixed output hint activation step is outside the rollout")
        fixed_output_hints = fixed_output_hints.to(
            device=rollout_batch["inputs"].device,
            dtype=rollout_batch["inputs"].dtype,
        )
        fixed_output_hint_mask = fixed_output_hint_mask.to(
            device=rollout_batch["inputs"].device
        )
        fixed_output_hint_steps = fixed_output_hint_steps.to(
            device=rollout_batch["inputs"].device
        )
        hinted_values = fixed_output_hints[fixed_output_hint_mask]
        if bool((hinted_values == mask_token_id).any()) or bool(
            (hinted_values == IGNORE_LABEL_ID).any()
        ):
            raise ValueError("fixed output hints cannot contain MASK or ignored labels")
        if bool((hinted_values < 0).any()) or bool(
            (hinted_values >= mask_token_id).any()
        ):
            raise ValueError("fixed output hints must be valid non-MASK vocabulary values")

    fixed_state_selection = None
    fixed_state_fragments: list[
        tuple[torch.Tensor, dict[str, torch.Tensor]]
    ] = []
    if record_fixed_state_context:
        if fixed_state_generator is None:
            raise ValueError("fixed-state collection requires its own generator")
        if not math.isfinite(fixed_state_late_power) or fixed_state_late_power < 0:
            raise ValueError("fixed-state late power must be finite and nonnegative")
        progress = torch.arange(
            1, len(timesteps) + 1, dtype=torch.float64, device="cpu"
        ) / len(timesteps)
        weights = progress.pow(fixed_state_late_power)
        fixed_state_selection = torch.multinomial(
            weights,
            num_samples=rollout_batch["inputs"].shape[0],
            replacement=True,
            generator=fixed_state_generator,
        ).to(rollout_batch["inputs"].device)

    dopsd_selection = None
    dopsd_fragments: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
    dopsd_teacher_probabilities: list[torch.Tensor] = []
    dopsd_trajectory_masked: list[torch.Tensor] = []
    if record_dopsd_context:
        if dopsd_generator is None:
            raise ValueError("dOPSD collection requires its own generator")
        if (
            not math.isfinite(dopsd_mask_threshold)
            or not 0 <= dopsd_mask_threshold < 1
        ):
            raise ValueError("dOPSD mask threshold must be finite and in [0, 1)")
        input_mask_counts = [num_positions]
        for previous_timestep in timesteps[:-1]:
            target_mask_count = round(
                float(previous_timestep) / float(train_timesteps) * num_positions
            )
            previous_keep_count = max(
                0,
                min(num_positions, num_positions - target_mask_count),
            )
            input_mask_counts.append(num_positions - previous_keep_count)
        eligible_steps = [
            index
            for index, mask_count in enumerate(input_mask_counts[:-1])
            if mask_count / num_positions > dopsd_mask_threshold
        ]
        if not eligible_steps:
            raise ValueError("no dOPSD student step exceeds the mask threshold")
        sampled_offsets = torch.randint(
            len(eligible_steps),
            (rollout_batch["inputs"].shape[0],),
            generator=dopsd_generator,
            device="cpu",
        )
        dopsd_selection = torch.tensor(
            eligible_steps,
            dtype=torch.long,
        )[sampled_offsets].to(rollout_batch["inputs"].device)

    records: list[BoundaryRecord] = []
    token_log_probs = []
    position_log_probs = []
    entropies = []
    full_step_potentials: list[torch.Tensor] = []
    final_predictions = None
    current_grid = torch.full(
        (rollout_batch["inputs"].shape[0], num_positions),
        mask_token_id,
        device=rollout_batch["inputs"].device,
        dtype=rollout_batch["inputs"].dtype,
    )
    active_hint_mask = torch.zeros_like(current_grid, dtype=torch.bool)

    for step_index, timestep in enumerate(timesteps):
        if fixed_output_hint_mask is not None:
            assert fixed_output_hints is not None
            assert fixed_output_hint_steps is not None
            next_active_hint_mask = fixed_output_hint_mask & (
                fixed_output_hint_steps <= step_index
            ).unsqueeze(1)
            newly_active = next_active_hint_mask & ~active_hint_mask
            if bool(newly_active.any()):
                current_grid = current_grid.clone()
                current_grid[next_active_hint_mask] = fixed_output_hints[
                    next_active_hint_mask
                ]
                full_embedding = base.core._embed_labels(
                    current_grid, carry.task_prefix
                )
                decode_latent = torch.cat(
                    [
                        puzzle_prefix,
                        full_embedding[:, base.core.puzzle_emb_len :, :],
                    ],
                    dim=1,
                )
                carry = ACTLoopState(
                    recurrent_state=RecurrentState(
                        decode_latent=decode_latent,
                        scratchpad_latent=carry.recurrent_state.scratchpad_latent,
                        outer_timestep=carry.recurrent_state.outer_timestep,
                        mask_fraction=(current_grid == mask_token_id)
                        .to(torch.float32)
                        .mean(dim=1),
                    ),
                    step_count=carry.step_count,
                    is_halted=carry.is_halted,
                    active_batch=rollout_batch,
                    task_prefix=carry.task_prefix,
                )
            active_hint_mask = next_active_hint_mask
        input_state = carry.recurrent_state
        new_carry, outputs = base(carry=carry, batch=rollout_batch)
        teacher_new_carry = None
        teacher_log_probabilities = None
        if topd_teacher_base is not None:
            if topd_teacher_carry is None:
                raise RuntimeError("TOPD teacher carry was not initialized")
            teacher_new_carry, teacher_outputs = topd_teacher_base(
                carry=topd_teacher_carry,
                batch=rollout_batch,
            )
            teacher_log_probabilities = policy_log_probs(
                teacher_outputs["logits"],
                mask_token_id=int(topd_teacher_base.config.mask_token_id),
                temperature=token_temperature,
            ).to(torch.float16)

        if dopsd_selection is not None:
            dopsd_teacher_probabilities.append(
                torch.softmax(
                    outputs["logits"].detach().to(torch.float32),
                    dim=-1,
                ).to(torch.float16)
            )
            dopsd_trajectory_masked.append(
                (current_grid == mask_token_id).detach().clone()
            )
            selected_rows = torch.nonzero(
                dopsd_selection == step_index,
                as_tuple=False,
            ).flatten()
            if selected_rows.numel():
                if input_state.outer_timestep is None or input_state.mask_fraction is None:
                    raise RuntimeError("dOPSD student boundary clocks are missing")
                dopsd_fragments.append(
                    (
                        _cpu_snapshot(selected_rows),
                        {
                            "decode_latent": _cpu_snapshot(
                                input_state.decode_latent.index_select(0, selected_rows)
                            ),
                            "scratchpad_latent": _cpu_snapshot(
                                input_state.scratchpad_latent.index_select(
                                    0, selected_rows
                                )
                            ),
                            "outer_timestep": _cpu_snapshot(
                                input_state.outer_timestep.index_select(
                                    0, selected_rows
                                )
                            ),
                            "mask_fraction": _cpu_snapshot(
                                input_state.mask_fraction.index_select(
                                    0, selected_rows
                                )
                            ),
                            "state_tokens": _cpu_snapshot(
                                current_grid.index_select(0, selected_rows)
                            ),
                        },
                    )
                )

        if rollout_remasking == "tau_budget":
            # SLIM's trace-free objective does not optimize a position-action
            # likelihood. Sample every token proposal, then choose the
            # monotonic commit set from calibrated confidence below.
            keep_count = num_positions
        elif step_index == len(timesteps) - 1:
            keep_count = num_positions
        else:
            target_mask_count = round(
                float(timestep) / float(train_timesteps) * num_positions
            )
            keep_count = max(0, min(num_positions, num_positions - target_mask_count))

        sampling_logits = outputs["logits"]
        if rollout_odd_alpha > 0:
            effective_odd_alpha = rollout_odd_alpha * (
                1.0 - float(step_index) / max(len(timesteps) - 1, 1)
            )
            sampling_logits, _odd_metrics = orthogonal_diverse_diffusion_logits(
                sampling_logits,
                current_grid,
                group_size=group_size,
                mask_token_id=mask_token_id,
                alpha=effective_odd_alpha,
                quality_scale=rollout_odd_quality_scale,
                feature_mode=rollout_odd_feature_mode,
            )

        if rollout_position_order == "raster":
            actions = sample_raster_actions(
                sampling_logits,
                keep_count=keep_count,
                mask_token_id=mask_token_id,
                token_temperature=token_temperature,
                generator=generator,
            )
        else:
            actions = sample_actions(
                sampling_logits,
                keep_count=keep_count,
                mask_token_id=mask_token_id,
                token_temperature=token_temperature,
                position_temperature=position_temperature,
                generator=generator,
            )
        token_log_probs.append(actions.token_log_prob)
        position_log_probs.append(actions.position_log_prob)
        entropies.append(
            actions.token_entropy
            if uncertainty_temperature is None
            else rollout_uncertainty_entropy(
                sampling_logits,
                mask_token_id=mask_token_id,
                temperature=uncertainty_temperature,
            )
        )
        final_predictions = actions.tokens

        if fixed_state_selection is not None:
            selected_rows = torch.nonzero(
                fixed_state_selection == step_index, as_tuple=False
            ).flatten()
            if selected_rows.numel():
                if input_state.outer_timestep is None or input_state.mask_fraction is None:
                    raise RuntimeError("fixed-state boundary clocks are missing")
                fixed_state_fragments.append(
                    (
                        _cpu_snapshot(selected_rows),
                        {
                            "decode_latent": _cpu_snapshot(
                                input_state.decode_latent.index_select(0, selected_rows)
                            ),
                            "scratchpad_latent": _cpu_snapshot(
                                input_state.scratchpad_latent.index_select(
                                    0, selected_rows
                                )
                            ),
                            "outer_timestep": _cpu_snapshot(
                                input_state.outer_timestep.index_select(
                                    0, selected_rows
                                )
                            ),
                            "mask_fraction": _cpu_snapshot(
                                input_state.mask_fraction.index_select(0, selected_rows)
                            ),
                            "state_tokens": _cpu_snapshot(
                                current_grid.index_select(0, selected_rows)
                            ),
                            "proposal_log_probs": _cpu_snapshot(
                                actions.token_log_probs_by_value.index_select(
                                    0, selected_rows
                                )
                            ),
                        },
                    )
                )

        is_uniform_boundary = step_index in selected_boundaries
        is_entropy_candidate = gradient_boundary_selection == "entropy_topk" and (
            len(timesteps) == 1 or step_index > 0
        )
        is_rldf_candidate = gradient_boundary_selection == "rldf_weighted"
        is_papo_candidate = (
            gradient_boundary_selection == "papo_entropy_weighted"
        )
        entropy_score = None
        retain_entropy_candidate = False
        rldf_priority = None
        retain_rldf_candidate = False
        papo_priority = None
        retain_papo_candidate = False
        if is_entropy_candidate:
            entropy_score = float(actions.token_entropy.mean().detach())
            entropy_key = (entropy_score, step_index)
            retain_entropy_candidate = (
                len(entropy_records) < entropy_boundary_limit
                or entropy_key
                > min((item[0], item[1]) for item in entropy_records)
            )
        if is_rldf_candidate:
            if boundary_generator is None:
                raise ValueError(
                    "RLDF weighted boundary selection requires a dedicated generator"
                )
            selected_positions = actions.position_order[:, :keep_count]
            sampled_log_probs = actions.token_log_probs_by_value.gather(
                -1, actions.tokens.unsqueeze(-1)
            ).squeeze(-1)
            selected_log_probs = sampled_log_probs.gather(1, selected_positions)
            selected_valid = (
                rollout_batch["labels"].gather(1, selected_positions)
                != IGNORE_LABEL_ID
            )
            if bool(selected_valid.any()):
                entropy_score = float(
                    -selected_log_probs[selected_valid].to(torch.float32).mean()
                )
                uniform = float(
                    torch.rand((), generator=boundary_generator).clamp_(
                        min=torch.finfo(torch.float32).tiny,
                        max=1.0 - torch.finfo(torch.float32).eps,
                    )
                )
                gumbel = -math.log(-math.log(uniform))
                rldf_priority = entropy_score / rldf_sampling_temperature + gumbel
                retain_rldf_candidate = (
                    len(rldf_records) < rldf_boundary_limit
                    or (rldf_priority, step_index)
                    > min((item[0], item[1]) for item in rldf_records)
                )
        if is_papo_candidate:
            if boundary_generator is None:
                raise ValueError(
                    "PAPO entropy-weighted boundary selection requires a "
                    "dedicated generator"
                )
            masked_valid = current_grid.eq(mask_token_id) & rollout_batch[
                "labels"
            ].ne(IGNORE_LABEL_ID)
            if bool(masked_valid.any()):
                finite_log_probs = torch.where(
                    torch.isfinite(actions.token_log_probs_by_value),
                    actions.token_log_probs_by_value,
                    torch.zeros_like(actions.token_log_probs_by_value),
                )
                probabilities = torch.where(
                    torch.isfinite(actions.token_log_probs_by_value),
                    actions.token_log_probs_by_value.exp(),
                    torch.zeros_like(actions.token_log_probs_by_value),
                )
                token_entropy_by_position = -(
                    probabilities * finite_log_probs
                ).sum(dim=-1)
                entropy_score = float(
                    token_entropy_by_position.to(torch.float32)[masked_valid].mean()
                )
            else:
                entropy_score = 0.0
            uniform = float(
                torch.rand((), generator=boundary_generator).clamp_(
                    min=torch.finfo(torch.float32).tiny,
                    max=1.0 - torch.finfo(torch.float32).eps,
                )
            )
            gumbel = -math.log(-math.log(uniform))
            # Gumbel top-K without replacement for weights H**alpha.  PAPO
            # samples a separate timestep per trajectory; retaining one shared
            # full-batch state is our bounded-memory approximation.
            log_weight = papo_entropy_alpha * math.log(
                max(entropy_score, torch.finfo(torch.float32).tiny)
            )
            papo_priority = log_weight + gumbel
            retain_papo_candidate = (
                len(papo_records) < rldf_boundary_limit
                or (papo_priority, step_index)
                > min((item[0], item[1]) for item in papo_records)
            )
        # Snapshotting DRM latents is the expensive part of replay collection.
        # Score every eligible boundary, but copy tensors to CPU only when the
        # candidate actually enters the bounded top-K reservoir.
        if (
            is_uniform_boundary
            or retain_entropy_candidate
            or retain_rldf_candidate
            or retain_papo_candidate
        ):
            if entropy_score is None:
                entropy_score = float(actions.token_entropy.mean().detach())
            critic_features = None
            critic_feature_pool_bank = None
            if record_critic_feature_pool_bank:
                critic_feature_pool_bank = path_state_feature_pool_bank(
                    new_carry.recurrent_state.decode_latent,
                    actions.token_log_probs_by_value,
                    current_grid,
                    input_state.outer_timestep,
                    input_state.mask_fraction,
                    mask_token_id=mask_token_id,
                    puzzle_prefix_length=int(base.core.puzzle_emb_len),
                )
                if record_critic_features:
                    critic_features = critic_feature_pool_bank["mean"]
            elif record_critic_features:
                critic_features = path_state_features(
                    new_carry.recurrent_state.decode_latent,
                    actions.token_log_probs_by_value,
                    current_grid,
                    input_state.outer_timestep,
                    input_state.mask_fraction,
                    mask_token_id=mask_token_id,
                    puzzle_prefix_length=int(base.core.puzzle_emb_len),
                )
            record_context = (
                record_progress_logits
                or record_gdsd_context
                or record_holder_context
                or record_stepwise_context
                or topd_teacher_base is not None
            )
            delta_proxy_hidden = None
            delta_chosen_probability = None
            delta_token_entropy = None
            if record_delta_context or record_zvp_context:
                selected_positions = actions.position_order[:, :keep_count]
                if record_delta_context:
                    policy_hidden = new_carry.recurrent_state.decode_latent[
                        :, int(base.core.puzzle_emb_len) :
                    ]
                    hidden_index = selected_positions.unsqueeze(-1).expand(
                        -1, -1, policy_hidden.shape[-1]
                    )
                    delta_proxy_hidden = policy_hidden.gather(1, hidden_index)
                    chosen_probability = actions.token_log_probs_by_value.gather(
                        -1, actions.tokens.unsqueeze(-1)
                    ).squeeze(-1).exp()
                    delta_chosen_probability = chosen_probability.gather(
                        1, selected_positions
                    )
                finite_log_prob = torch.where(
                    torch.isfinite(actions.token_log_probs_by_value),
                    actions.token_log_probs_by_value,
                    torch.zeros_like(actions.token_log_probs_by_value),
                )
                probability = torch.where(
                    torch.isfinite(actions.token_log_probs_by_value),
                    actions.token_log_probs_by_value.exp(),
                    torch.zeros_like(actions.token_log_probs_by_value),
                )
                token_entropy = -(probability * finite_log_prob).sum(dim=-1)
                delta_token_entropy = token_entropy.gather(
                    1, selected_positions
                )
            record = _snapshot_boundary(
                step_index=step_index,
                timestep=int(timestep),
                state=input_state,
                tokens=actions.tokens,
                position_order=actions.position_order,
                keep_count=keep_count,
                selection_entropy=entropy_score,
                state_tokens=current_grid if record_context else None,
                proposal_log_probs=(
                    actions.token_log_probs_by_value if record_context else None
                ),
                critic_features=critic_features,
                critic_feature_pool_bank=critic_feature_pool_bank,
                behavior_latent_action_log_prob=actions.latent_action_log_prob,
                delta_proxy_hidden=delta_proxy_hidden,
                delta_chosen_probability=delta_chosen_probability,
                delta_token_entropy=delta_token_entropy,
                teacher_log_probabilities=teacher_log_probabilities,
            )
            if is_uniform_boundary:
                records.append(record)
            elif retain_entropy_candidate:
                assert entropy_score is not None
                entropy_records.append((entropy_score, step_index, record))
                entropy_records.sort(key=lambda item: (item[0], item[1]))
                if len(entropy_records) > entropy_boundary_limit:
                    entropy_records.pop(0)
            elif retain_rldf_candidate:
                assert rldf_priority is not None
                rldf_records.append((rldf_priority, step_index, record))
                rldf_records.sort(key=lambda item: (item[0], item[1]))
                if len(rldf_records) > rldf_boundary_limit:
                    rldf_records.pop(0)
            else:
                assert papo_priority is not None
                papo_records.append((papo_priority, step_index, record))
                papo_records.sort(key=lambda item: (item[0], item[1]))
                if len(papo_records) > rldf_boundary_limit:
                    papo_records.pop(0)

        if rollout_remasking == "tau_budget":
            from models.drm_rl import tau_budget_commit_mask

            still_masked = current_grid == mask_token_id
            if step_index == len(timesteps) - 1:
                commit_mask = still_masked
            else:
                # SLIM-RL samples a proposal at every still-masked position and
                # budgets the uncertainty of that sampled proposal.  Ranking by
                # the distribution maximum instead would assign confidence to a
                # different token whenever temperature sampling is non-greedy.
                confidences = _sampled_token_confidences(actions)
                minimum_commit_count: int | torch.Tensor = 0
                if tau_progress_floor:
                    target_mask_count = round(
                        float(timestep) / float(train_timesteps) * num_positions
                    )
                    scheduled_total = num_positions - target_mask_count
                    already_committed = (~still_masked).sum(dim=1)
                    minimum_commit_count = (
                        scheduled_total - already_committed
                    ).clamp_min(0)
                    minimum_commit_count = torch.minimum(
                        minimum_commit_count,
                        still_masked.sum(dim=1),
                    )
                commit_mask = tau_budget_commit_mask(
                    confidences,
                    still_masked,
                    threshold=tau_threshold,
                    budget_multiplier=tau_budget_multiplier,
                    minimum_commit_count=minimum_commit_count,
                )
            next_grid = current_grid.clone()
            next_grid[commit_mask] = actions.tokens[commit_mask]
            final_predictions = next_grid
        else:
            next_grid = apply_position_action(
                actions.tokens,
                actions.position_order,
                keep_count=keep_count,
                mask_token_id=mask_token_id,
            )
        if fixed_output_hints is not None and bool(active_hint_mask.any()):
            next_grid[active_hint_mask] = fixed_output_hints[active_hint_mask]
        final_predictions = next_grid
        if record_continuous_time_potentials:
            potential, _potential_metrics = partial_grid_potential(
                next_grid,
                rollout_batch["labels"],
                mask_token_id=mask_token_id,
                exact_bonus=trajectory_potential_exact_bonus,
                incorrect_weight=trajectory_potential_incorrect_weight,
            )
            # Keep the tiny detached vector on device during rollout and make
            # one CPU transfer after the trajectory, avoiding a synchronization
            # at every denoising action.
            full_step_potentials.append(potential.detach().clone())
        current_grid = next_grid
        outer_timestep, mask_fraction = _drm_rollout_clocks(
            next_grid,
            timestep=int(timestep),
            num_train_timesteps=train_timesteps,
            mask_token_id=mask_token_id,
        )
        full_embedding = base.core._embed_labels(next_grid, carry.task_prefix)
        decode_latent = torch.cat(
            [puzzle_prefix, full_embedding[:, base.core.puzzle_emb_len :, :]],
            dim=1,
        )
        carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=decode_latent,
                scratchpad_latent=new_carry.recurrent_state.scratchpad_latent,
                outer_timestep=outer_timestep,
                mask_fraction=mask_fraction,
            ),
            step_count=new_carry.step_count,
            is_halted=new_carry.is_halted,
            active_batch=rollout_batch,
            task_prefix=carry.task_prefix,
        )
        if topd_teacher_base is not None:
            if (
                topd_teacher_carry is None
                or teacher_new_carry is None
                or topd_teacher_puzzle_prefix is None
            ):
                raise RuntimeError("TOPD teacher trajectory state is incomplete")
            teacher_train_timesteps = int(
                topd_teacher_base.core.masking_scheduler.num_train_timesteps
            )
            teacher_outer_timestep, teacher_mask_fraction = _drm_rollout_clocks(
                next_grid,
                timestep=int(timestep),
                num_train_timesteps=teacher_train_timesteps,
                mask_token_id=int(topd_teacher_base.config.mask_token_id),
            )
            teacher_full_embedding = topd_teacher_base.core._embed_labels(
                next_grid,
                topd_teacher_carry.task_prefix,
            )
            teacher_decode_latent = torch.cat(
                [
                    topd_teacher_puzzle_prefix,
                    teacher_full_embedding[
                        :, int(topd_teacher_base.core.puzzle_emb_len) :, :
                    ],
                ],
                dim=1,
            )
            topd_teacher_carry = ACTLoopState(
                recurrent_state=RecurrentState(
                    decode_latent=teacher_decode_latent,
                    scratchpad_latent=(
                        teacher_new_carry.recurrent_state.scratchpad_latent
                    ),
                    outer_timestep=teacher_outer_timestep,
                    mask_fraction=teacher_mask_fraction,
                ),
                step_count=teacher_new_carry.step_count,
                is_halted=teacher_new_carry.is_halted,
                active_batch=rollout_batch,
                task_prefix=topd_teacher_carry.task_prefix,
            )

    if final_predictions is None:
        raise RuntimeError("DRM returned no inference timesteps")
    if gradient_boundary_selection == "entropy_topk":
        records = [
            item[2]
            for item in sorted(entropy_records, key=lambda item: item[1])
        ]
    elif gradient_boundary_selection == "rldf_weighted":
        records = [
            item[2]
            for item in sorted(rldf_records, key=lambda item: item[1])
        ]
    elif gradient_boundary_selection == "papo_entropy_weighted":
        records = [
            item[2]
            for item in sorted(papo_records, key=lambda item: item[1])
        ]
    fixed_state_boundary = None
    if fixed_state_selection is not None:
        if not fixed_state_fragments:
            raise RuntimeError("no fixed-state boundary fragments were collected")
        rows = torch.cat([fragment[0] for fragment in fixed_state_fragments])
        order = rows.argsort()
        expected = torch.arange(rows.numel(), dtype=rows.dtype)
        if not torch.equal(rows[order], expected):
            raise RuntimeError("fixed-state rows were not collected exactly once")

        def assemble(name: str) -> torch.Tensor:
            return torch.cat(
                [fragment[1][name] for fragment in fixed_state_fragments], dim=0
            )[order]

        fixed_state_boundary = FixedStateBoundaryRecord(
            step_indices=fixed_state_selection.detach().to("cpu"),
            decode_latent=assemble("decode_latent"),
            scratchpad_latent=assemble("scratchpad_latent"),
            outer_timestep=assemble("outer_timestep"),
            mask_fraction=assemble("mask_fraction"),
            state_tokens=assemble("state_tokens"),
            proposal_log_probs=assemble("proposal_log_probs"),
        )
    dopsd_trace = None
    if dopsd_selection is not None:
        if not dopsd_fragments:
            raise RuntimeError("no dOPSD student boundary fragments were collected")
        rows = torch.cat([fragment[0] for fragment in dopsd_fragments])
        order = rows.argsort()
        expected = torch.arange(rows.numel(), dtype=rows.dtype)
        if not torch.equal(rows[order], expected):
            raise RuntimeError("dOPSD student rows were not collected exactly once")

        def assemble_dopsd(name: str) -> torch.Tensor:
            return torch.cat(
                [fragment[1][name] for fragment in dopsd_fragments],
                dim=0,
            )[order]

        dopsd_trace = DOPSDTraceBatch(
            student_step_indices=dopsd_selection.detach().to("cpu"),
            decode_latent=assemble_dopsd("decode_latent"),
            scratchpad_latent=assemble_dopsd("scratchpad_latent"),
            outer_timestep=assemble_dopsd("outer_timestep"),
            mask_fraction=assemble_dopsd("mask_fraction"),
            state_tokens=assemble_dopsd("state_tokens"),
            teacher_probabilities=_cpu_snapshot(
                torch.stack(dopsd_teacher_probabilities, dim=1)
            ),
            trajectory_masked=_cpu_snapshot(
                torch.stack(dopsd_trajectory_masked, dim=1)
            ),
        )
    return (
        rollout_batch,
        records,
        final_predictions,
        torch.stack(token_log_probs, dim=1),
        torch.stack(position_log_probs, dim=1),
        torch.stack(entropies, dim=1),
        fixed_state_boundary,
        (
            _cpu_snapshot(torch.stack(full_step_potentials, dim=0))
            if record_continuous_time_potentials
            else None
        ),
        dopsd_trace,
    )


@torch.no_grad()
def generate_tree_rollouts(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    branch_indices: list[int],
    branching_factor: int,
    token_temperature: float,
    position_temperature: float,
    generator: torch.Generator,
) -> tuple[
    Dict[str, torch.Tensor],
    list[BoundaryRecord],
    torch.Tensor,
    torch.Tensor,
]:
    """Generate a balanced DRM suffix tree with shared deterministic prefixes.

    Model evaluation is performed once per parent at each branch boundary;
    only its action distribution and post-forward recurrent state are copied to
    children. Non-branch boundaries use deterministic greedy actions and do not
    contribute to path probability. Returned records contain one stochastic
    edge per node at each depth, while returned path scores contain the sum of
    edge log-probabilities for every terminal leaf.
    """

    base = _base_model(wrapped_model)
    base.eval()
    timesteps = base.get_drm_inference_timesteps()
    if branching_factor <= 1:
        raise ValueError("branching_factor must exceed one")
    if not branch_indices:
        raise ValueError("tree rollouts require at least one branch boundary")
    if branch_indices != sorted(set(branch_indices)):
        raise ValueError("branch indices must be strictly increasing and unique")
    if branch_indices[0] < 0 or branch_indices[-1] >= len(timesteps):
        raise ValueError("branch index is outside the inference trajectory")

    rollout_batch = prompt_batch
    with torch.device(prompt_batch["inputs"].device):
        carry: ACTLoopState = base.initial_carry(rollout_batch)
    mask_token_id = int(base.config.mask_token_id)
    num_positions = int(base.config.seq_len)
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    puzzle_prefix = base.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full(
        (rollout_batch["inputs"].shape[0], num_positions),
        mask_token_id,
        device=rollout_batch["inputs"].device,
        dtype=rollout_batch["inputs"].dtype,
    )

    branch_set = set(branch_indices)
    records: list[BoundaryRecord] = []
    edge_log_probs: list[torch.Tensor] = []
    final_predictions = None
    for step_index, timestep in enumerate(timesteps):
        input_carry = carry
        new_carry, outputs = base(carry=carry, batch=rollout_batch)

        if step_index in branch_set:
            (
                branched_input_carry,
                branched_batch,
                branched_grid,
                branched_prefix,
            ) = branch_rollout_state(
                input_carry,
                rollout_batch,
                current_grid,
                puzzle_prefix,
                branching_factor=branching_factor,
            )
            branched_new_carry, _, _, _ = branch_rollout_state(
                new_carry,
                rollout_batch,
                current_grid,
                puzzle_prefix,
                branching_factor=branching_factor,
            )
            input_carry = branched_input_carry
            new_carry = branched_new_carry
            rollout_batch = branched_batch
            current_grid = branched_grid
            puzzle_prefix = branched_prefix
            logits = outputs["logits"].repeat_interleave(
                branching_factor, dim=0
            )
        else:
            logits = outputs["logits"]

        if step_index == len(timesteps) - 1:
            keep_count = num_positions
        else:
            target_mask_count = round(
                float(timestep) / float(train_timesteps) * num_positions
            )
            keep_count = max(
                0, min(num_positions, num_positions - target_mask_count)
            )

        if step_index in branch_set:
            actions = sample_actions(
                logits,
                keep_count=keep_count,
                mask_token_id=mask_token_id,
                token_temperature=token_temperature,
                position_temperature=position_temperature,
                generator=generator,
            )
            records.append(
                _snapshot_boundary(
                    step_index=step_index,
                    timestep=int(timestep),
                    state=input_carry.recurrent_state,
                    tokens=actions.tokens,
                    position_order=actions.position_order,
                    keep_count=keep_count,
                    selection_entropy=float(actions.token_entropy.mean()),
                    state_tokens=current_grid,
                    proposal_log_probs=actions.token_log_probs_by_value,
                    behavior_latent_action_log_prob=(
                        actions.latent_action_log_prob
                    ),
                )
            )
            edge_log_probs.append(actions.latent_action_log_prob)
        else:
            actions = greedy_actions(
                logits,
                keep_count=keep_count,
                mask_token_id=mask_token_id,
                token_temperature=token_temperature,
                position_temperature=position_temperature,
            )
        final_predictions = actions.tokens

        next_grid = apply_position_action(
            actions.tokens,
            actions.position_order,
            keep_count=keep_count,
            mask_token_id=mask_token_id,
        )
        current_grid = next_grid
        outer_timestep, mask_fraction = _drm_rollout_clocks(
            next_grid,
            timestep=int(timestep),
            num_train_timesteps=train_timesteps,
            mask_token_id=mask_token_id,
        )
        full_embedding = base.core._embed_labels(next_grid, input_carry.task_prefix)
        decode_latent = torch.cat(
            [puzzle_prefix, full_embedding[:, base.core.puzzle_emb_len :, :]],
            dim=1,
        )
        carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=decode_latent,
                scratchpad_latent=new_carry.recurrent_state.scratchpad_latent,
                outer_timestep=outer_timestep,
                mask_fraction=mask_fraction,
            ),
            step_count=new_carry.step_count,
            is_halted=new_carry.is_halted,
            active_batch=rollout_batch,
            task_prefix=input_carry.task_prefix,
        )

    if final_predictions is None:
        raise RuntimeError("DRM returned no inference timesteps")
    depth = len(branch_indices)
    expanded_edges = [
        score.repeat_interleave(branching_factor ** (depth - level - 1), dim=0)
        for level, score in enumerate(edge_log_probs)
    ]
    path_log_probs = torch.stack(expanded_edges, dim=0).sum(dim=0)
    return rollout_batch, records, final_predictions, path_log_probs


def select_self_reset_suffix_sources(
    records: list[BoundaryRecord],
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    prompt_count: int,
    group_size: int,
    retained_base_rollouts: int,
    random_reset_generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Choose one failed base rollout and two label-free reset boundaries.

    The support verifier is used only to prefer a failed source trajectory,
    matching SRPO's failed-response refinement setting.  Boundary localization
    itself is label-free: it uses proposal entropy, confidence regression, and
    proposal revision.  The random arm resumes the exact same source trajectory
    at a uniformly sampled interior boundary, isolating localization quality.
    """

    if len(records) < 3:
        raise ValueError("self-reset suffix selection requires three boundaries")
    if prompt_count <= 0 or group_size <= 1:
        raise ValueError("self-reset prompts and rollout group must be positive")
    if not 1 <= retained_base_rollouts <= group_size:
        raise ValueError("retained base rollouts must lie in [1, group size]")
    expected_rows = prompt_count * group_size
    if predictions.ndim != 2 or predictions.shape[0] != expected_rows:
        raise ValueError("base predictions do not match prompt and group counts")
    if labels.shape != predictions.shape:
        raise ValueError("self-reset labels must align with base predictions")
    if any(
        record.state_tokens is None or record.proposal_log_probs is None
        for record in records
    ):
        raise ValueError("self-reset selection requires complete boundary context")
    if [record.step_index for record in records] != sorted(
        record.step_index for record in records
    ):
        raise ValueError("self-reset records must be trajectory ordered")

    proposal_log_probs = torch.stack(
        [record.proposal_log_probs for record in records], dim=0  # type: ignore[arg-type]
    ).to(torch.float32)
    if proposal_log_probs.shape[:3] != (
        len(records),
        expected_rows,
        predictions.shape[1],
    ):
        raise ValueError("self-reset proposal traces have inconsistent shape")
    probabilities = proposal_log_probs.exp()
    top_confidence = probabilities.amax(dim=-1)
    entropy = -torch.where(
        probabilities > 0,
        probabilities * proposal_log_probs,
        torch.zeros_like(probabilities),
    ).sum(dim=-1)
    legal_count = torch.isfinite(proposal_log_probs).sum(dim=-1).clamp_min(2)
    normalized_entropy = entropy / legal_count.to(torch.float32).log()

    proposals = torch.stack([record.tokens for record in records], dim=0)
    changed = torch.zeros_like(proposals, dtype=torch.bool)
    changed[1:] = proposals[1:] != proposals[:-1]
    eligible = labels.detach().to("cpu").ne(IGNORE_LABEL_ID)
    eligible_trace = eligible.unsqueeze(0).expand(len(records), -1, -1)
    selected_record_indices, boundary_scores = self_reset_boundary_scores(
        top_confidence,
        normalized_entropy,
        changed,
        eligible_trace,
    )
    selected_scores = boundary_scores.gather(
        0, selected_record_indices.unsqueeze(0)
    ).squeeze(0)

    predictions_cpu = predictions.detach().to("cpu")
    labels_cpu = labels.detach().to("cpu")
    exact = (
        (predictions_cpu == torch.where(eligible, labels_cpu, 0)) | ~eligible
    ).all(dim=1) & eligible.any(dim=1)
    valid_count = eligible.sum(dim=1).clamp_min(1).to(torch.float32)
    cell_accuracy = (
        ((predictions_cpu == labels_cpu) & eligible).sum(dim=1).to(torch.float32)
        / valid_count
    )

    chosen_rows: list[int] = []
    chosen_offsets: list[int] = []
    source_failed: list[bool] = []
    for prompt_index in range(prompt_count):
        start = prompt_index * group_size
        rows = torch.arange(start, start + retained_base_rollouts)
        failed = ~exact.index_select(0, rows)
        if bool(failed.any()):
            candidate_rows = rows[failed]
            # Highest label-free boundary score among failed candidates.
            local = selected_scores.index_select(0, candidate_rows).argmax()
            chosen = int(candidate_rows[local])
            source_failed.append(True)
        else:
            # Saturated support group: refine its weakest candidate rather than
            # leaking a boundary choice from labels.
            local = cell_accuracy.index_select(0, rows).argmin()
            chosen = int(rows[local])
            source_failed.append(False)
        chosen_rows.append(chosen)
        chosen_offsets.append(chosen - start)

    chosen_rows_tensor = torch.tensor(chosen_rows, dtype=torch.long)
    self_record_indices = selected_record_indices.index_select(
        0, chosen_rows_tensor
    ).to(torch.long)
    random_record_indices = torch.randint(
        1,
        len(records) - 1,
        (prompt_count,),
        generator=random_reset_generator,
        device="cpu",
    )
    return {
        "source_rows": chosen_rows_tensor,
        "source_offsets": torch.tensor(chosen_offsets, dtype=torch.long),
        "source_failed": torch.tensor(source_failed, dtype=torch.bool),
        "self_record_indices": self_record_indices,
        "random_record_indices": random_record_indices,
        "self_step_indices": torch.tensor(
            [records[int(index)].step_index for index in self_record_indices],
            dtype=torch.long,
        ),
        "random_step_indices": torch.tensor(
            [records[int(index)].step_index for index in random_record_indices],
            dtype=torch.long,
        ),
        "self_boundary_scores": selected_scores.index_select(
            0, chosen_rows_tensor
        ),
    }


@torch.no_grad()
def generate_suffix_rollouts_from_records(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    records: list[BoundaryRecord],
    *,
    source_rows: torch.Tensor,
    record_indices: torch.Tensor,
    branches: int,
    token_temperature: float,
    position_temperature: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resume stochastic DRM suffixes from row-local cached prefix states.

    Each prompt may select a different reset boundary.  Prompts sharing a
    boundary are batched together; every selected state is then cloned into
    ``branches`` independent continuations.  Returned action counts measure
    candidate-denoising steps per prompt so the diagnostic reports its compute
    rather than treating a short suffix as a full rollout.
    """

    if branches <= 1:
        raise ValueError("self-reset suffix generation requires multiple branches")
    if source_rows.ndim != 1 or record_indices.shape != source_rows.shape:
        raise ValueError("self-reset source rows and record indices must align")
    if source_rows.numel() == 0:
        raise ValueError("self-reset suffix generation requires a source row")
    if bool((source_rows < 0).any()) or bool(
        (source_rows >= rollout_batch["inputs"].shape[0]).any()
    ):
        raise ValueError("self-reset source row is out of range")
    if bool((record_indices < 0).any()) or bool(
        (record_indices >= len(records)).any()
    ):
        raise ValueError("self-reset record index is out of range")
    if any(record.state_tokens is None for record in records):
        raise ValueError("self-reset suffix generation requires cached grids")

    base = _base_model(wrapped_model)
    base.eval()
    timesteps = base.get_drm_inference_timesteps()
    mask_token_id = int(base.config.mask_token_id)
    num_positions = int(base.config.seq_len)
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    device = rollout_batch["inputs"].device
    prompt_count = int(source_rows.numel())
    predictions = torch.empty(
        prompt_count,
        branches,
        num_positions,
        dtype=rollout_batch["inputs"].dtype,
        device=device,
    )
    action_steps = torch.empty(prompt_count, dtype=torch.long)

    for record_index in record_indices.unique(sorted=True).tolist():
        prompt_rows = torch.nonzero(
            record_indices == int(record_index), as_tuple=False
        ).flatten()
        source = source_rows.index_select(0, prompt_rows).to(device=device)
        selected_batch = {
            key: value.index_select(0, source) for key, value in rollout_batch.items()
        }
        suffix_batch = repeat_batch(selected_batch, branches)
        record = records[int(record_index)]
        start_step = int(record.step_index)
        if not 0 <= start_step < len(timesteps):
            raise ValueError("cached self-reset step is outside inference trajectory")

        source_cpu = source.detach().to("cpu")

        def selected_state(name: str) -> torch.Tensor:
            value = getattr(record, name)
            if value is None:
                raise ValueError(f"cached self-reset state is missing {name}")
            return value.index_select(0, source_cpu).repeat_interleave(
                branches, dim=0
            ).to(device)

        current_grid = selected_state("state_tokens")
        initial = base.initial_carry(suffix_batch)
        puzzle_prefix = selected_state("decode_latent")[
            :, : int(base.core.puzzle_emb_len)
        ].clone()
        carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=selected_state("decode_latent"),
                scratchpad_latent=selected_state("scratchpad_latent"),
                outer_timestep=selected_state("outer_timestep"),
                mask_fraction=selected_state("mask_fraction"),
            ),
            step_count=torch.zeros(
                suffix_batch["inputs"].shape[0],
                dtype=torch.int32,
                device=device,
            ),
            is_halted=torch.zeros(
                suffix_batch["inputs"].shape[0],
                dtype=torch.bool,
                device=device,
            ),
            active_batch=suffix_batch,
            task_prefix=initial.task_prefix,
        )
        final_predictions = None
        for step_index in range(start_step, len(timesteps)):
            timestep = timesteps[step_index]
            input_carry = carry
            new_carry, outputs = base(carry=carry, batch=suffix_batch)
            if step_index == len(timesteps) - 1:
                keep_count = num_positions
            else:
                target_mask_count = round(
                    float(timestep) / float(train_timesteps) * num_positions
                )
                keep_count = max(
                    0, min(num_positions, num_positions - target_mask_count)
                )
            actions = sample_actions(
                outputs["logits"],
                keep_count=keep_count,
                mask_token_id=mask_token_id,
                token_temperature=token_temperature,
                position_temperature=position_temperature,
                generator=generator,
            )
            final_predictions = actions.tokens
            next_grid = apply_position_action(
                actions.tokens,
                actions.position_order,
                keep_count=keep_count,
                mask_token_id=mask_token_id,
            )
            outer_timestep, mask_fraction = _drm_rollout_clocks(
                next_grid,
                timestep=int(timestep),
                num_train_timesteps=train_timesteps,
                mask_token_id=mask_token_id,
            )
            full_embedding = base.core._embed_labels(
                next_grid, input_carry.task_prefix
            )
            decode_latent = torch.cat(
                [
                    puzzle_prefix,
                    full_embedding[:, int(base.core.puzzle_emb_len) :, :],
                ],
                dim=1,
            )
            current_grid = next_grid
            carry = ACTLoopState(
                recurrent_state=RecurrentState(
                    decode_latent=decode_latent,
                    scratchpad_latent=(
                        new_carry.recurrent_state.scratchpad_latent
                    ),
                    outer_timestep=outer_timestep,
                    mask_fraction=mask_fraction,
                ),
                step_count=new_carry.step_count,
                is_halted=new_carry.is_halted,
                active_batch=suffix_batch,
                task_prefix=input_carry.task_prefix,
            )
        if final_predictions is None:
            raise RuntimeError("self-reset suffix returned no prediction")
        predictions[prompt_rows.to(device)] = final_predictions.reshape(
            prompt_rows.numel(), branches, num_positions
        )
        action_steps[prompt_rows] = len(timesteps) - start_step

    return predictions, action_steps


def tree_policy_backward(
    wrapped_model: nn.Module,
    leaf_batch: Dict[str, torch.Tensor],
    records: list[BoundaryRecord],
    leaf_rewards: torch.Tensor,
    behavior_path_log_probs: torch.Tensor,
    *,
    branching_factor: int,
    token_temperature: float,
    position_temperature: float,
    objective: str,
    tmpo_beta: float = 1.0,
    path_log_prob_scale: float = 1.0,
    self_distill_lambda_max: float = 0.0,
    self_distill_gamma: float = 2.0,
    self_distill_tau_max: float = 2.0,
    self_distill_tau_beta: float = 0.7,
    update_index: int = 0,
    total_updates: int = 1,
) -> Dict[str, float]:
    """Replay tree edges with optional late-rising d-TreeRPO distillation."""

    if objective not in {"terminal", "bottom_up", "tmpo"}:
        raise ValueError("tree objective must be terminal, bottom_up, or tmpo")
    if not records:
        raise ValueError("tree replay requires stochastic boundary records")
    depth = len(records)
    leaves_per_prompt = branching_factor**depth
    leaf_count = leaf_rewards.numel()
    if leaf_count % leaves_per_prompt:
        raise ValueError("leaf rewards do not contain complete rollout trees")
    if behavior_path_log_probs.shape != leaf_rewards.shape:
        raise ValueError("behavior path scores must align with leaf rewards")
    if any(value.shape[0] != leaf_count for value in leaf_batch.values()):
        raise ValueError("leaf batch tensors must align with terminal rewards")
    if self_distill_lambda_max > 0 and objective != "bottom_up":
        raise ValueError("tree self-distillation requires bottom-up tree credit")
    if (
        not math.isfinite(self_distill_lambda_max)
        or self_distill_lambda_max < 0
        or not math.isfinite(self_distill_gamma)
        or self_distill_gamma <= 0
        or not math.isfinite(self_distill_tau_max)
        or self_distill_tau_max <= 0
        or not math.isfinite(self_distill_tau_beta)
        or self_distill_tau_beta <= 0
    ):
        raise ValueError("tree self-distillation schedule parameters are invalid")
    if total_updates <= 0 or not 0 <= update_index < total_updates:
        raise ValueError("tree update index must lie inside the training stage")

    progress = float(update_index) / float(total_updates)
    if self_distill_lambda_max > 0:
        lambda_t = float(self_distill_lambda_max) * (
            math.exp(float(self_distill_gamma) * progress) - 1.0
        ) / (math.exp(float(self_distill_gamma)) - 1.0)
        tau_t = max(
            float(self_distill_tau_max)
            * max(0.0, 1.0 - progress) ** float(self_distill_tau_beta),
            1e-6,
        )
    else:
        lambda_t = 0.0
        tau_t = float(self_distill_tau_max)

    if objective == "terminal":
        centered_leaf_rewards = group_centered_rewards(
            leaf_rewards.detach().to("cpu"),
            group_size=leaves_per_prompt,
        )
        coefficient_rows = tree_descendant_means(
            centered_leaf_rewards,
            branching_factor=branching_factor,
            depth=depth,
        )
        forward_kl = 0.0
    elif objective == "bottom_up":
        _, tree_metrics = tree_bottom_up_advantages(
            leaf_rewards.detach().to("cpu"),
            branching_factor=branching_factor,
            depth=depth,
        )
        coefficient_rows = [
            row.reshape(-1) for row in tree_metrics["tree_node_advantages"]
        ]
        forward_kl = 0.0
    else:
        leaf_advantages, tmpo_metrics = softmax_trajectory_matching_advantages(
            leaf_rewards.detach().to("cpu"),
            behavior_path_log_probs.detach().to("cpu"),
            group_size=leaves_per_prompt,
            beta=tmpo_beta,
            path_log_prob_scale=path_log_prob_scale,
        )
        coefficient_rows = tree_descendant_means(
            leaf_advantages,
            branching_factor=branching_factor,
            depth=depth,
        )
        forward_kl = float(tmpo_metrics["tmpo_forward_kl"].mean())

    base = _base_model(wrapped_model)
    base.train()
    replay_device = leaf_batch["inputs"].device
    total_loss = 0.0
    total_policy_loss = 0.0
    total_distill_kl = 0.0
    total_weighted_distill = 0.0
    total_distill_active = 0.0
    total_distill_entropy = 0.0
    total_distill_support = 0.0
    total_distill_positive = 0.0
    total_score = 0.0
    total_coefficient = 0.0
    for level, (record, coefficients) in enumerate(
        zip(records, coefficient_rows, strict=True)
    ):
        descendant_count = branching_factor ** (depth - level - 1)
        level_batch = {
            key: value[::descendant_count]
            for key, value in leaf_batch.items()
        }
        expected_nodes = leaf_count // descendant_count
        if record.tokens.shape[0] != expected_nodes:
            raise ValueError("tree record width does not match its depth")
        state = _restore_boundary_state(record, device=replay_device)
        task_prefix = base.core.encode_task(level_batch)
        logits = core_logits(
            base.core(
                state,
                level_batch,
                task_prefix=task_prefix,
                state_noise_scheduler=None,
            )
        )
        current_score, _, _ = latent_action_log_probs(
            logits,
            tokens=record.tokens.to(replay_device),
            position_order=record.position_order.to(replay_device),
            keep_count=record.keep_count,
            mask_token_id=int(base.config.mask_token_id),
            token_temperature=token_temperature,
            position_temperature=position_temperature,
        )
        coefficients = coefficients.to(replay_device).detach()
        score_for_loss = (
            current_score * path_log_prob_scale
            if objective == "tmpo"
            else current_score
        )
        policy_loss = -(coefficients * score_for_loss).mean()
        distill_loss = policy_loss.sum() * 0
        distill_metrics: Dict[str, torch.Tensor] | None = None
        if lambda_t > 0:
            if record.state_tokens is None:
                raise ValueError(
                    "tree self-distillation requires recorded parent grid tokens"
                )
            if expected_nodes % branching_factor:
                raise ValueError("tree sibling rows do not form complete parents")
            parent_tokens = record.state_tokens.to(replay_device)
            child_grids = apply_position_action(
                record.tokens.to(replay_device),
                record.position_order.to(replay_device),
                keep_count=record.keep_count,
                mask_token_id=int(base.config.mask_token_id),
            )
            newly_unmasked = parent_tokens.eq(int(base.config.mask_token_id)) & (
                ~child_grids.eq(int(base.config.mask_token_id))
            )
            parent_log_probabilities = policy_log_probs(
                logits[::branching_factor],
                mask_token_id=int(base.config.mask_token_id),
                temperature=token_temperature,
            )
            parent_count = expected_nodes // branching_factor
            distill_loss, distill_metrics = (
                tree_positive_advantage_distillation_loss(
                    parent_log_probabilities,
                    child_grids.reshape(
                        parent_count, branching_factor, child_grids.shape[1]
                    ),
                    newly_unmasked.reshape(
                        parent_count, branching_factor, newly_unmasked.shape[1]
                    ),
                    coefficients.reshape(parent_count, branching_factor),
                    temperature=tau_t,
                )
            )
        combined_loss = policy_loss + lambda_t * distill_loss
        combined_loss.backward()
        total_loss += float(combined_loss.detach())
        total_policy_loss += float(policy_loss.detach())
        if distill_metrics is not None:
            total_distill_kl += float(distill_metrics["tree_distill_kl"])
            total_weighted_distill += lambda_t * float(
                distill_metrics["tree_distill_kl"]
            )
            total_distill_active += float(
                distill_metrics["tree_distill_active_cell_fraction"]
            )
            total_distill_entropy += float(
                distill_metrics["tree_distill_target_entropy"]
            )
            total_distill_support += float(
                distill_metrics["tree_distill_target_support"]
            )
            total_distill_positive += float(
                distill_metrics["tree_distill_positive_child_fraction"]
            )
        total_score += float(current_score.detach().mean()) / depth
        total_coefficient += float(coefficients.abs().mean()) / depth

    return {
        "tree_policy_loss": total_loss,
        "tree_rl_policy_loss": total_policy_loss,
        "tree_path_score": total_score,
        "tree_coefficient_abs": total_coefficient,
        "tmpo_forward_kl": forward_kl,
        "tree_self_distill_lambda": lambda_t,
        "tree_self_distill_tau": tau_t,
        "tree_self_distill_kl": total_distill_kl / depth,
        "tree_self_distill_weighted_loss": total_weighted_distill / depth,
        "tree_self_distill_active_cell_fraction": total_distill_active / depth,
        "tree_self_distill_target_entropy": total_distill_entropy / depth,
        "tree_self_distill_target_support": total_distill_support / depth,
        "tree_self_distill_positive_child_fraction": total_distill_positive / depth,
    }


def collect_rollout_result(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    group_size: int,
    token_temperature: float,
    position_temperature: float,
    gradient_boundaries: int,
    gradient_boundary_selection: str = "uniform",
    boundary_generator: torch.Generator | None = None,
    rldf_sampling_temperature: float = 1.0,
    papo_entropy_alpha: float = 1.0,
    generator: torch.Generator,
    prompt_count: int,
    augmentation_views: int,
    generalization_minimum_weight: float,
    generalization_consistency_weight: float,
    generalization_advantage_coef: float,
    local_advantage_coef: float = 1.0,
    exact_reward_mode: str = "decoded",
    decoded_exact_bonus_weight: float = 0.0,
    view_credit_mode: str = "generalized",
    view_pool_normalization: str = "group_std",
    pass_at_k: int = 1,
    pass_at_k_exact_coef: float = 0.0,
    binary_sign_exact_coef: float = 0.0,
    rl_zvp_exact_coef: float = 0.0,
    rldf_coef: float = 0.0,
    token_objective: str = "reinforce",
    holder_context: bool = False,
    token_exact_coef: float = 0.0,
    token_exact_min_cell_accuracy: float = 0.0,
    row_exact_coef: float = 0.0,
    trajectory_delta_coef: float = 0.0,
    continuous_time_rtg_coef: float = 0.0,
    trajectory_potential_exact_bonus: float = 1.0,
    trajectory_potential_incorrect_weight: float = 1.0,
    denoising_progress_coef: float = 0.0,
    denoising_process_reward_coef: float = 0.0,
    denoising_process_branches: int = 2,
    denoising_process_boundary_generator: torch.Generator | None = None,
    denoising_process_suffix_generator: torch.Generator | None = None,
    stepwise_advantage_coef: float = 0.0,
    stepwise_credit_mode: str = "terminal_delta",
    turning_point_include_initial_aligned: bool = False,
    critic_gae_coef: float = 0.0,
    record_critic_feature_pool_bank: bool = False,
    fixed_state_step_coef: float = 0.0,
    fixed_state_branches: int = 2,
    fixed_state_late_power: float = 4.0,
    fixed_state_generator: torch.Generator | None = None,
    dopsd_mask_threshold: float = 0.5,
    dopsd_generator: torch.Generator | None = None,
    rollout_remasking: str = "scheduled",
    rollout_position_order: str = "sampled",
    tau_threshold: float = 0.9,
    tau_budget_multiplier: float = 1.0,
    tau_progress_floor: bool = False,
    lightning_decoupled_rewards: bool = False,
    topd_teacher_model: nn.Module | None = None,
    fixed_output_hints: torch.Tensor | None = None,
    fixed_output_hint_mask: torch.Tensor | None = None,
    reward_action_mask: torch.Tensor | None = None,
    masked_region_cell_reward_weight: float = 0.0,
) -> tuple[Dict[str, torch.Tensor], RolloutResult]:
    (
        rollout_batch,
        records,
        predictions,
        token_log_probs,
        position_log_probs,
        entropies,
        fixed_state_boundary,
        full_step_potentials,
        dopsd_trace,
    ) = generate_rollouts(
        wrapped_model,
        prompt_batch,
        group_size=group_size,
        token_temperature=token_temperature,
        position_temperature=position_temperature,
        gradient_boundaries=gradient_boundaries,
        gradient_boundary_selection=gradient_boundary_selection,
        boundary_generator=boundary_generator,
        rldf_sampling_temperature=rldf_sampling_temperature,
        papo_entropy_alpha=papo_entropy_alpha,
        generator=generator,
        record_progress_logits=denoising_progress_coef > 0,
        record_critic_features=critic_gae_coef > 0,
        record_critic_feature_pool_bank=record_critic_feature_pool_bank,
        record_gdsd_context=token_objective == "gdsd_tlc",
        record_holder_context=holder_context,
        record_zvp_context=rl_zvp_exact_coef > 0,
        record_stepwise_context=(
            stepwise_advantage_coef > 0
            or denoising_process_reward_coef > 0
            or token_objective == "wd1_stepwise"
            or rldf_coef > 0
        ),
        record_continuous_time_potentials=continuous_time_rtg_coef > 0,
        trajectory_potential_exact_bonus=trajectory_potential_exact_bonus,
        trajectory_potential_incorrect_weight=(
            trajectory_potential_incorrect_weight
        ),
        record_fixed_state_context=fixed_state_step_coef > 0,
        fixed_state_late_power=fixed_state_late_power,
        fixed_state_generator=fixed_state_generator,
        record_dopsd_context=token_objective in {"dopsd", "sdrl"},
        dopsd_mask_threshold=dopsd_mask_threshold,
        dopsd_generator=dopsd_generator,
        rollout_remasking=rollout_remasking,
        rollout_position_order=rollout_position_order,
        tau_threshold=tau_threshold,
        tau_budget_multiplier=tau_budget_multiplier,
        tau_progress_floor=tau_progress_floor,
        topd_teacher_model=topd_teacher_model,
        fixed_output_hints=fixed_output_hints,
        fixed_output_hint_mask=fixed_output_hint_mask,
        fixed_output_hint_steps=(
            torch.zeros(
                fixed_output_hints.shape[0],
                dtype=torch.long,
                device=fixed_output_hints.device,
            )
            if fixed_output_hints is not None
            else None
        ),
    )
    rewards, reward_metrics = arc_verifier_reward(
        predictions,
        rollout_batch["labels"],
        exact_mode=exact_reward_mode,
        decoded_exact_bonus_weight=decoded_exact_bonus_weight,
    )
    if reward_action_mask is not None:
        if (
            reward_action_mask.shape != predictions.shape
            or reward_action_mask.dtype != torch.bool
        ):
            raise ValueError(
                "masked-region reward action mask must be boolean and prediction-aligned"
            )
        valid_actions = rollout_batch["labels"].ne(IGNORE_LABEL_ID)
        if bool((reward_action_mask & ~valid_actions).any()):
            raise ValueError("masked-region reward includes ignored padding")
        if not math.isfinite(masked_region_cell_reward_weight) or not (
            0 <= masked_region_cell_reward_weight <= 1
        ):
            raise ValueError("masked-region cell reward weight must be in [0, 1]")
        region_exact, region_cell = masked_region_rewards(
            predictions,
            rollout_batch["labels"],
            reward_action_mask,
        )
        full_output_metrics = reward_metrics
        reward_metrics = {
            **full_output_metrics,
            **{
                f"full_output_{key}": value
                for key, value in full_output_metrics.items()
            },
            "exact": region_exact,
            "decoded_exact": region_exact,
            "cell_accuracy": region_cell,
            "mosc_region_exact": region_exact,
            "mosc_region_cell_accuracy": region_cell,
            "mosc_hidden_action_fraction": reward_action_mask.to(torch.float32).mean(
                dim=1
            ),
        }
        rewards = (
            (1.0 - masked_region_cell_reward_weight) * region_exact
            + masked_region_cell_reward_weight * region_cell
        )
    token_exact_advantages = None
    if token_exact_coef > 0:
        (
            token_exact_advantages,
            _active_token_cells,
            token_exact_metrics,
        ) = token_exact_group_advantages(
            predictions,
            rollout_batch["labels"],
            group_size=group_size,
            minimum_candidate_cell_accuracy=token_exact_min_cell_accuracy,
        )
        reward_metrics.update(token_exact_metrics)
    row_exact_advantages = None
    if row_exact_coef > 0:
        (
            row_exact_advantages,
            _active_rows,
            row_exact_metrics,
        ) = row_exact_view_group_advantages(
            predictions,
            rollout_batch["labels"],
            prompt_count=prompt_count,
            augmentation_views=augmentation_views,
            group_size=group_size,
        )
        reward_metrics.update(row_exact_metrics)
    trajectory_delta_advantages = None
    trajectory_delta_active_groups = None
    if trajectory_delta_coef > 0:
        mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
        committed_predictions = torch.stack(
            [
                apply_position_action(
                    record.tokens,
                    record.position_order,
                    keep_count=record.keep_count,
                    mask_token_id=mask_token_id,
                )
                for record in records
            ],
            dim=0,
        )
        raw_deltas, _potentials, trajectory_metrics = (
            trajectory_potential_differences(
                committed_predictions,
                rollout_batch["labels"].detach().to("cpu"),
                mask_token_id=mask_token_id,
                exact_bonus=trajectory_potential_exact_bonus,
                incorrect_weight=trajectory_potential_incorrect_weight,
            )
        )
        delta_advantages = []
        delta_active_groups = []
        for boundary_deltas in raw_deltas:
            if augmentation_views > 1:
                boundary_advantages, boundary_active, _ = (
                    generalized_view_advantages(
                        boundary_deltas,
                        prompt_count=prompt_count,
                        augmentation_views=augmentation_views,
                        group_size=group_size,
                        minimum_weight=generalization_minimum_weight,
                        consistency_weight=generalization_consistency_weight,
                        generalization_coef=generalization_advantage_coef,
                        local_advantage_coef=local_advantage_coef,
                    )
                )
            else:
                boundary_advantages, boundary_active = group_relative_advantages(
                    boundary_deltas,
                    group_size=group_size,
                )
            delta_advantages.append(boundary_advantages)
            delta_active_groups.append(boundary_active)
        trajectory_delta_advantages = torch.stack(delta_advantages, dim=0)
        trajectory_delta_active_groups = torch.stack(delta_active_groups, dim=0)
        reward_metrics.update(trajectory_metrics)
    continuous_time_advantages = None
    continuous_time_active_groups = None
    if continuous_time_rtg_coef > 0:
        if full_step_potentials is None:
            raise RuntimeError("continuous-time full-step potentials were not collected")
        previous = torch.cat(
            [torch.zeros_like(full_step_potentials[:1]), full_step_potentials[:-1]],
            dim=0,
        )
        full_running_rewards = full_step_potentials - previous
        all_step_advantages, continuous_time_active_groups, ctrl_metrics = (
            continuous_time_group_reward_to_go(
                full_running_rewards,
                rewards.detach().to("cpu"),
                prompt_count=prompt_count,
                augmentation_views=augmentation_views,
                group_size=group_size,
            )
        )
        retained_indices = torch.tensor(
            [record.step_index for record in records], dtype=torch.long
        )
        continuous_time_advantages = all_step_advantages.index_select(
            0, retained_indices
        )
        reward_metrics.update(
            {
                **ctrl_metrics,
                "continuous_time_full_step_potential": full_step_potentials,
                "continuous_time_retained_advantage": (
                    continuous_time_advantages
                ),
            }
        )
    progress_weights = None
    if denoising_progress_coef > 0:
        if any(
            record.state_tokens is None or record.proposal_log_probs is None
            for record in records
        ):
            raise RuntimeError("denoising progress snapshots were not collected")
        progress_weights, _progress_deltas, progress_metrics = (
            denoising_progress_weights(
                torch.stack(
                    [record.proposal_log_probs for record in records], dim=0
                ),
                torch.stack([record.state_tokens for record in records], dim=0),
                predictions.detach().to("cpu"),
                mask_token_id=int(_base_model(wrapped_model).config.mask_token_id),
                coefficient=denoising_progress_coef,
            )
        )
        reward_metrics.update(progress_metrics)
    stepwise_advantages = None
    stepwise_active_groups = None
    if stepwise_advantage_coef > 0:
        if any(
            record.state_tokens is None or record.proposal_log_probs is None
            for record in records
        ):
            raise RuntimeError("stepwise one-shot snapshots were not collected")
        mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
        labels_cpu = rollout_batch["labels"].detach().to("cpu")
        one_shot_rewards = []
        one_shot_metrics: dict[str, list[torch.Tensor]] = {}
        sampled_one_shot = stepwise_credit_mode == "papo_one_shot"
        for record in records:
            assert record.state_tokens is not None
            assert record.proposal_log_probs is not None
            if sampled_one_shot:
                one_shot_completion = sampled_boundary_completion(
                    record.tokens,
                    record.state_tokens,
                    mask_token_id=mask_token_id,
                )
            else:
                one_shot_completion = greedy_boundary_completion(
                    record.proposal_log_probs,
                    record.state_tokens,
                    mask_token_id=mask_token_id,
                )
            boundary_rewards, boundary_metrics = arc_verifier_reward(
                one_shot_completion,
                labels_cpu,
            )
            one_shot_rewards.append(boundary_rewards)
            for key, value in boundary_metrics.items():
                one_shot_metrics.setdefault(key, []).append(value)
        one_shot_reward_tensor = torch.stack(one_shot_rewards, dim=0)
        if stepwise_credit_mode == "terminal_delta":
            effective_rewards, stepwise_deltas = stepwise_effective_rewards(
                rewards.detach().to("cpu"),
                one_shot_reward_tensor,
                coefficient=stepwise_advantage_coef,
            )
            stepwise_aggregated = rewards.detach().to("cpu").unsqueeze(0) - (
                one_shot_reward_tensor
            )
            stepwise_turning_points = torch.zeros_like(
                one_shot_reward_tensor, dtype=torch.bool
            )
        elif stepwise_credit_mode == "papo_one_shot":
            stepwise_deltas = one_shot_reward_tensor
            effective_rewards = rewards.detach().to("cpu").unsqueeze(0) + (
                stepwise_advantage_coef * one_shot_reward_tensor
            )
            stepwise_aggregated = one_shot_reward_tensor
            stepwise_turning_points = torch.zeros_like(
                one_shot_reward_tensor, dtype=torch.bool
            )
        elif stepwise_credit_mode in {
            "adjacent_one_shot",
            "joint_adjacent_one_shot",
            "turning_point_one_shot",
        }:
            (
                effective_rewards,
                stepwise_deltas,
                stepwise_aggregated,
                stepwise_turning_points,
            ) = turning_point_stepwise_rewards(
                rewards.detach().to("cpu"),
                one_shot_reward_tensor,
                coefficient=stepwise_advantage_coef,
                include_initial_aligned=(
                    turning_point_include_initial_aligned
                ),
                enable_turning_points=(
                    stepwise_credit_mode == "turning_point_one_shot"
                ),
            )
            prefix_length = int(
                _base_model(wrapped_model).core.puzzle_emb_len
            )
            pooled_latents = torch.stack(
                [
                    record.decode_latent[:, prefix_length:]
                    .to(torch.float32)
                    .mean(dim=1)
                    for record in records
                ],
                dim=0,
            )
            (
                stepwise_latent_similarity,
                stepwise_latent_delta,
            ) = retained_latent_cosine_progress(pooled_latents)
            if stepwise_latent_delta.shape[0] > 1:
                latent_flat = stepwise_latent_delta[:-1].flatten()
                reward_flat = stepwise_deltas[:-1].to(torch.float32).flatten()
                latent_centered = latent_flat - latent_flat.mean()
                reward_centered = reward_flat - reward_flat.mean()
                denominator = (
                    latent_centered.square().sum().sqrt()
                    * reward_centered.square().sum().sqrt()
                )
                latent_reward_correlation = torch.where(
                    denominator > 1e-12,
                    (latent_centered * reward_centered).sum() / denominator,
                    denominator.new_zeros(()),
                )
            else:
                latent_reward_correlation = stepwise_latent_delta.new_zeros(())
        else:
            raise ValueError(
                f"unsupported stepwise credit mode: {stepwise_credit_mode}"
            )
        joint_metrics: dict[str, torch.Tensor] = {}
        if stepwise_credit_mode == "joint_adjacent_one_shot":
            (
                stepwise_advantages,
                stepwise_active_groups,
                joint_metrics,
            ) = joint_stepwise_group_advantages(
                stepwise_deltas,
                prompt_count=prompt_count,
                augmentation_views=augmentation_views,
                group_size=group_size,
            )
        else:
            normalized = []
            active = []
            for boundary_rewards in effective_rewards:
                if augmentation_views > 1:
                    boundary_advantages, boundary_active, _ = (
                        generalized_view_advantages(
                            boundary_rewards,
                            prompt_count=prompt_count,
                            augmentation_views=augmentation_views,
                            group_size=group_size,
                            minimum_weight=generalization_minimum_weight,
                            consistency_weight=generalization_consistency_weight,
                            generalization_coef=generalization_advantage_coef,
                            local_advantage_coef=local_advantage_coef,
                        )
                    )
                else:
                    boundary_advantages, boundary_active = group_relative_advantages(
                        boundary_rewards,
                        group_size=group_size,
                    )
                normalized.append(boundary_advantages)
                active.append(boundary_active)
            stepwise_advantages = torch.stack(normalized, dim=0)
            stepwise_active_groups = torch.stack(active, dim=0)
        reward_metrics.update(
            {
                "stepwise_one_shot_reward": one_shot_reward_tensor,
                **(
                    {
                        "stepwise_sampled_reward": one_shot_reward_tensor,
                        "stepwise_process_reward": one_shot_reward_tensor,
                    }
                    if sampled_one_shot
                    else {"stepwise_greedy_reward": one_shot_reward_tensor}
                ),
                "stepwise_reward_delta": stepwise_deltas,
                "stepwise_aggregated_reward": stepwise_aggregated,
                "stepwise_turning_point": stepwise_turning_points.to(
                    torch.float32
                ),
                **(
                    {
                        "stepwise_latent_cosine_similarity": (
                            stepwise_latent_similarity
                        ),
                        "stepwise_latent_cosine_delta": stepwise_latent_delta,
                        "stepwise_latent_reward_correlation": (
                            latent_reward_correlation
                        ),
                    }
                    if stepwise_credit_mode
                    in {
                        "adjacent_one_shot",
                        "joint_adjacent_one_shot",
                        "turning_point_one_shot",
                    }
                    else {}
                ),
                "stepwise_effective_reward": effective_rewards,
                **joint_metrics,
                **{
                    f"stepwise_{'sampled' if sampled_one_shot else 'greedy'}_{key}": torch.stack(values, dim=0)
                    for key, values in one_shot_metrics.items()
                },
            }
        )
    fixed_state_branch_batch = None
    if fixed_state_step_coef > 0:
        if fixed_state_boundary is None or fixed_state_generator is None:
            raise RuntimeError("fixed-state branch context was not collected")
        mask_token_id = int(_base_model(wrapped_model).config.mask_token_id)
        completions, _action_mask = sample_fixed_state_branch_completions(
            fixed_state_boundary.proposal_log_probs,
            fixed_state_boundary.state_tokens,
            mask_token_id=mask_token_id,
            branches=fixed_state_branches,
            generator=fixed_state_generator,
        )
        batch_size, branches, sequence_length = completions.shape
        branch_labels = rollout_batch["labels"].detach().to("cpu").repeat_interleave(
            branches, dim=0
        )
        branch_rewards_flat, branch_reward_metrics = arc_verifier_reward(
            completions.reshape(batch_size * branches, sequence_length),
            branch_labels,
        )
        branch_rewards = branch_rewards_flat.reshape(batch_size, branches)
        branch_advantages, active_states = fixed_state_branch_advantages(
            branch_rewards
        )
        behavior_log_probs, action_counts = (
            fixed_state_action_log_probs_from_log_probs(
                fixed_state_boundary.proposal_log_probs,
                completions,
                fixed_state_boundary.state_tokens,
                mask_token_id=mask_token_id,
            )
        )
        fixed_state_branch_batch = FixedStateBranchBatch(
            boundary=fixed_state_boundary,
            completions=completions,
            rewards=branch_rewards,
            advantages=branch_advantages,
            behavior_log_probs=behavior_log_probs,
            active_states=active_states,
            action_counts=action_counts,
        )
        reward_metrics.update(
            {
                "fixed_state_branch_reward": branch_rewards,
                "fixed_state_branch_advantage": branch_advantages,
                "fixed_state_branch_advantage_abs": branch_advantages.abs(),
                "fixed_state_active": active_states.to(torch.float32),
                "fixed_state_action_count": action_counts.to(torch.float32),
                "fixed_state_boundary_index": (
                    fixed_state_boundary.step_indices.to(torch.float32)
                ),
                **{
                    f"fixed_state_branch_{key}": value.reshape(
                        batch_size, branches
                    )
                    for key, value in branch_reward_metrics.items()
                },
            }
        )
    if lightning_decoupled_rewards:
        dense_reward = (
            0.5 * reward_metrics["dimensions"]
            + reward_metrics["cell_accuracy"]
            - 0.25 * reward_metrics["invalid_fraction"]
        )
        reward_components = torch.stack(
            (reward_metrics["exact"], dense_reward), dim=-1
        )
        if augmentation_views > 1:
            component_advantages = []
            component_activity = []
            for component_index in range(reward_components.shape[1]):
                component = reward_components[:, component_index]
                if view_credit_mode == "transform_pooled":
                    component_advantage, component_active, _ = (
                        transform_augmented_group_advantages(
                            component,
                            prompt_count=prompt_count,
                            augmentation_views=augmentation_views,
                            group_size=group_size,
                            normalization=view_pool_normalization,
                        )
                    )
                elif view_credit_mode == "generalized":
                    component_advantage, component_active, _ = (
                        generalized_view_advantages(
                            component,
                            prompt_count=prompt_count,
                            augmentation_views=augmentation_views,
                            group_size=group_size,
                            minimum_weight=generalization_minimum_weight,
                            consistency_weight=generalization_consistency_weight,
                            generalization_coef=generalization_advantage_coef,
                            local_advantage_coef=local_advantage_coef,
                        )
                    )
                else:
                    raise ValueError(f"unknown view credit mode: {view_credit_mode}")
                component_advantages.append(component_advantage)
                component_activity.append(component_active)
            composite = torch.stack(component_advantages, dim=-1).sum(dim=-1)
            composite_std = composite.std(correction=0)
            advantages = torch.where(
                composite_std > 1e-6,
                (composite - composite.mean()) / composite_std.clamp_min(1e-6),
                torch.zeros_like(composite),
            )
            active_groups = torch.stack(component_activity, dim=0).any(dim=0)
            reward_metrics.update(
                {
                    "lightning_reward_components": reward_components,
                    "lightning_component_advantages": torch.stack(
                        component_advantages, dim=-1
                    ),
                    "lightning_composite_batch_std": composite_std,
                }
            )
        else:
            advantages, active_groups, lightning_metrics = (
                decoupled_group_reward_advantages(
                    reward_components,
                    group_size=group_size,
                )
            )
            reward_metrics.update(
                {
                    "lightning_reward_components": reward_components,
                    **lightning_metrics,
                }
            )
    elif augmentation_views > 1:
        if view_credit_mode == "transform_pooled":
            advantages, active_groups, generalization_metrics = (
                transform_augmented_group_advantages(
                    rewards,
                    prompt_count=prompt_count,
                    augmentation_views=augmentation_views,
                    group_size=group_size,
                    normalization=view_pool_normalization,
                )
            )
        elif view_credit_mode == "generalized":
            advantages, active_groups, generalization_metrics = (
                generalized_view_advantages(
                    rewards,
                    prompt_count=prompt_count,
                    augmentation_views=augmentation_views,
                    group_size=group_size,
                    minimum_weight=generalization_minimum_weight,
                    consistency_weight=generalization_consistency_weight,
                    generalization_coef=generalization_advantage_coef,
                    local_advantage_coef=local_advantage_coef,
                )
            )
        else:
            raise ValueError(f"unknown view credit mode: {view_credit_mode}")
        reward_metrics.update(generalization_metrics)
    else:
        advantages, active_groups = group_relative_advantages(
            rewards,
            group_size=group_size,
        )
    if pass_at_k_exact_coef > 0:
        pkpo_advantages, pkpo_active, pkpo_metrics = pass_at_k_grpo_advantages(
            reward_metrics["exact"],
            group_size=group_size,
            target_k=pass_at_k,
        )
        advantages = (
            (1.0 - pass_at_k_exact_coef) * advantages
            + pass_at_k_exact_coef * pkpo_advantages
        )
        active_groups = active_groups | pkpo_active.reshape_as(active_groups)
        reward_metrics.update(pkpo_metrics)
    if binary_sign_exact_coef > 0:
        sign_advantages, sign_active, sign_metrics = binary_sign_advantages(
            reward_metrics["exact"],
            group_size=group_size,
        )
        advantages = (
            (1.0 - binary_sign_exact_coef) * advantages
            + binary_sign_exact_coef * sign_advantages
        )
        active_groups = active_groups | sign_active.reshape_as(active_groups)
        reward_metrics.update(sign_metrics)
    if rl_zvp_exact_coef > 0:
        exact_advantages, exact_active = group_relative_advantages(
            reward_metrics["exact"],
            group_size=group_size,
        )
        advantages = (
            (1.0 - rl_zvp_exact_coef) * advantages
            + rl_zvp_exact_coef * exact_advantages
        )
        active_groups = active_groups | exact_active.reshape_as(active_groups)
        reward_metrics.update(
            {
                "rl_zvp_exact_grpo_advantage": exact_advantages.detach(),
                "rl_zvp_exact_mixed_group": exact_active.to(torch.float32).detach(),
            }
        )
    if denoising_process_reward_coef > 0:
        if (
            denoising_process_boundary_generator is None
            or denoising_process_suffix_generator is None
        ):
            raise RuntimeError("DPR collection requires dedicated random generators")
        if not records or any(record.state_tokens is None for record in records):
            raise RuntimeError("DPR collection requires cached intermediate states")
        rollout_count = int(rollout_batch["inputs"].shape[0])
        source_rows = torch.arange(rollout_count, dtype=torch.long)
        record_indices = torch.randint(
            0,
            len(records),
            (rollout_count,),
            generator=denoising_process_boundary_generator,
            device="cpu",
        )
        suffix_predictions, suffix_action_steps = (
            generate_suffix_rollouts_from_records(
                wrapped_model,
                rollout_batch,
                records,
                source_rows=source_rows,
                record_indices=record_indices,
                branches=denoising_process_branches,
                token_temperature=token_temperature,
                position_temperature=position_temperature,
                generator=denoising_process_suffix_generator,
            )
        )
        sequence_length = int(suffix_predictions.shape[-1])
        suffix_labels = rollout_batch["labels"].repeat_interleave(
            denoising_process_branches, dim=0
        )
        _, suffix_reward_metrics = arc_verifier_reward(
            suffix_predictions.reshape(-1, sequence_length),
            suffix_labels,
        )
        suffix_exact = suffix_reward_metrics["exact"].reshape(
            rollout_count, denoising_process_branches
        )
        advantages, dpr_active_groups, dpr_metrics = (
            denoising_process_reward_advantages(
                advantages,
                reward_metrics["exact"],
                suffix_exact,
                group_size=group_size,
                coefficient=denoising_process_reward_coef,
            )
        )
        active_groups = active_groups | dpr_active_groups.reshape_as(active_groups)
        reward_metrics.update(
            {
                **dpr_metrics,
                "dpr_suffix_exact": suffix_exact,
                "dpr_selected_boundary_step": torch.tensor(
                    [records[int(index)].step_index for index in record_indices],
                    dtype=torch.float32,
                ),
                "dpr_suffix_action_steps": suffix_action_steps.to(torch.float32),
                **{
                    f"dpr_suffix_{key}": value.reshape(
                        rollout_count, denoising_process_branches
                    )
                    for key, value in suffix_reward_metrics.items()
                },
            }
        )
    valid_credit_actions = (
        rollout_batch["labels"].detach().to("cpu") != IGNORE_LABEL_ID
    )
    global_credit = advantages.detach().to("cpu").unsqueeze(1).expand_as(
        valid_credit_actions
    )
    if group_size > 1:
        reward_metrics.update(
            {
                f"credit_global_{key}": value
                for key, value in grouped_credit_coefficient_rank_metrics(
                    global_credit,
                    valid_credit_actions,
                    group_size=group_size,
                ).items()
            }
        )
    if token_exact_advantages is not None and group_size > 1:
        reward_metrics.update(
            {
                f"credit_token_exact_{key}": value
                for key, value in grouped_credit_coefficient_rank_metrics(
                    token_exact_advantages.detach().to("cpu"),
                    valid_credit_actions,
                    group_size=group_size,
                ).items()
            }
        )
    return rollout_batch, RolloutResult(
        records=records,
        predictions=predictions,
        rewards=rewards,
        advantages=advantages,
        token_exact_advantages=token_exact_advantages,
        row_exact_advantages=row_exact_advantages,
        trajectory_delta_advantages=trajectory_delta_advantages,
        trajectory_delta_active_groups=trajectory_delta_active_groups,
        continuous_time_advantages=continuous_time_advantages,
        continuous_time_active_groups=continuous_time_active_groups,
        denoising_progress_weights=progress_weights,
        stepwise_advantages=stepwise_advantages,
        stepwise_active_groups=stepwise_active_groups,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=active_groups,
        reward_metrics=reward_metrics,
        rollout_token_log_prob=token_log_probs,
        rollout_position_log_prob=position_log_probs,
        rollout_entropy=entropies,
        fixed_state_branches=fixed_state_branch_batch,
        dopsd_trace=dopsd_trace,
        policy_action_mask=(
            reward_action_mask.detach().to("cpu")
            if reward_action_mask is not None
            else None
        ),
    )


def _prepare_critic_gae(
    result: RolloutResult,
    target_critic: PathStateCritic,
    *,
    device: torch.device,
    group_size: int,
    prompt_count: int,
    augmentation_views: int,
    generalization_minimum_weight: float,
    generalization_consistency_weight: float,
    generalization_advantage_coef: float,
    local_advantage_coef: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Predict boundary values and install normalized label-free GAE residuals."""
    if any(record.critic_features is None for record in result.records):
        raise RuntimeError("critic path-state features were not collected")
    features = torch.stack(
        [record.critic_features for record in result.records], dim=0
    ).to(device=device)
    target_critic.eval()
    with torch.no_grad():
        values = target_critic(features)
        raw_advantages = critic_gae_advantages(
            values,
            result.rewards,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        normalized_scale_advantages = normalize_terminal_gae_scale(
            raw_advantages,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

    normalized = []
    active_groups = []
    for boundary_advantages in normalized_scale_advantages:
        if augmentation_views > 1:
            boundary_normalized, boundary_active, _ = generalized_view_advantages(
                boundary_advantages,
                prompt_count=prompt_count,
                augmentation_views=augmentation_views,
                group_size=group_size,
                minimum_weight=generalization_minimum_weight,
                consistency_weight=generalization_consistency_weight,
                generalization_coef=generalization_advantage_coef,
                local_advantage_coef=local_advantage_coef,
            )
        else:
            boundary_normalized, boundary_active = group_relative_advantages(
                boundary_advantages,
                group_size=group_size,
            )
        normalized.append(boundary_normalized)
        active_groups.append(boundary_active)
    result.critic_gae_advantages = torch.stack(normalized, dim=0).to("cpu")
    result.critic_gae_active_groups = torch.stack(active_groups, dim=0).to("cpu")
    return features, {
        "critic/value_mean": float(values.mean()),
        "critic/value_std": float(values.std(correction=0)),
        "critic/raw_gae_mean": float(raw_advantages.mean()),
        "critic/raw_gae_std": float(raw_advantages.std(correction=0)),
        "critic/scale_normalized_gae_mean": float(
            normalized_scale_advantages.mean()
        ),
        "critic/scale_normalized_gae_std": float(
            normalized_scale_advantages.std(correction=0)
        ),
        "critic/active_group_fraction": float(
            result.critic_gae_active_groups.to(torch.float32).mean()
        ),
    }


def _prepare_critic_passk_mc(
    result: RolloutResult,
    critic: PathStateCritic,
    *,
    device: torch.device,
    target_k: int,
    terminal_correction_coef: float,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Install detached SR-PPO-style exact Pass@K boundary credit."""

    if any(record.critic_features is None for record in result.records):
        raise RuntimeError("critic path-state features were not collected")
    features = torch.stack(
        [record.critic_features for record in result.records], dim=0
    ).to(device=device)
    critic.eval()
    with torch.no_grad():
        logits = critic(features)
        pass_k_values = logits.sigmoid()
        advantages = monte_carlo_pass_k_advantages(
            pass_k_values,
            result.reward_metrics["exact"].to(device),
            terminal_correction_coef=terminal_correction_coef,
        )
    result.critic_gae_advantages = advantages.to("cpu")
    result.critic_gae_active_groups = (advantages.abs() > 0).to("cpu")
    local_progress = torch.cat(
        (pass_k_values[1:] - pass_k_values[:-1], torch.zeros_like(pass_k_values[-1:])),
        dim=0,
    )
    terminal_residual = (
        result.reward_metrics["exact"].to(device) - pass_k_values[-1]
    )
    return features, {
        "critic/pass_k": float(target_k),
        "critic/pass_k_value_mean": float(pass_k_values.mean()),
        "critic/pass_k_value_std": float(pass_k_values.std(correction=0)),
        "critic/pass_k_local_progress_abs": float(local_progress.abs().mean()),
        "critic/pass_k_terminal_residual_abs": float(terminal_residual.abs().mean()),
        "critic/pass_k_advantage_mean": float(advantages.mean()),
        "critic/pass_k_advantage_std": float(advantages.std(correction=0)),
        "critic/active_group_fraction": float(
            result.critic_gae_active_groups.to(torch.float32).mean()
        ),
    }


def _critic_update(
    critic: PathStateCritic,
    target_critic: PathStateCritic,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    rewards: torch.Tensor,
    *,
    epochs: int,
    polyak: float,
) -> Dict[str, float]:
    """Fit the online critic to Monte-Carlo returns, then update its target."""
    targets = rewards.detach().to(features.device).unsqueeze(0).expand(
        features.shape[0], -1
    )
    losses = []
    grad_norms = []
    critic.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        predictions = critic(features.detach())
        loss = torch.nn.functional.smooth_l1_loss(predictions, targets)
        loss.backward()
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)))
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        for target_parameter, parameter in zip(
            target_critic.parameters(), critic.parameters(), strict=True
        ):
            target_parameter.lerp_(parameter, 1.0 - polyak)
        final_predictions = critic(features)
        mae = (final_predictions - targets).abs().mean()
    return {
        "critic/loss": sum(losses) / len(losses),
        "critic/grad_norm": sum(grad_norms) / len(grad_norms),
        "critic/mae": float(mae),
    }


def _critic_passk_mc_update(
    critic: PathStateCritic,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    exact: torch.Tensor,
    *,
    target_k: int,
    brier_coef: float,
    prompt_anchor_coef: float,
    epochs: int,
) -> Dict[str, float]:
    """Fit the disposable critic to exact Monte-Carlo trajectory outcomes."""

    losses = []
    grad_norms = []
    critic.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = critic(features.detach())
        loss, _ = pass_k_monte_carlo_calibration_loss(
            logits,
            exact.detach().to(features.device),
            target_k=target_k,
            brier_coef=brier_coef,
            prompt_anchor_coef=prompt_anchor_coef,
        )
        loss.backward()
        grad_norms.append(
            float(torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0))
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        logits = critic(features)
        _, calibration = pass_k_monte_carlo_calibration_loss(
            logits,
            exact.detach().to(features.device),
            target_k=target_k,
            brier_coef=brier_coef,
            prompt_anchor_coef=prompt_anchor_coef,
        )
    return {
        "critic/loss": sum(losses) / len(losses),
        "critic/grad_norm": sum(grad_norms) / len(grad_norms),
        "critic/pass_k_probability": float(
            calibration["pass_k_probability"].mean()
        ),
        "critic/induced_pass_one_probability": float(
            calibration["induced_pass_one_probability"].mean()
        ),
        "critic/bce": float(calibration["pass_k_bce"].mean()),
        "critic/brier": float(calibration["pass_k_brier"].mean()),
    }


def _fixed_state_branch_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    coefficient: float,
    token_temperature: float,
) -> Dict[str, float]:
    """Apply one DiSPO-style same-state action-only policy-gradient loss."""

    if coefficient <= 0:
        return {
            "fixed_state_policy_loss": 0.0,
            "fixed_state_ratio": 1.0,
            "fixed_state_log_ratio_abs_max": 0.0,
            "fixed_state_active_fraction": 0.0,
            "fixed_state_action_count": 0.0,
        }
    branch_batch = result.fixed_state_branches
    if branch_batch is None:
        raise RuntimeError("fixed-state branches were not collected")
    base = _base_model(wrapped_model)
    # Fixed-state branches are sampled with the deployment recurrence while
    # the model is in eval mode.  ``eval()`` does not disable autograd; keeping
    # the same recurrence here is required for an on-policy ratio of one.
    base.eval()
    device = rollout_batch["inputs"].device
    non_blocking = device.type == "cuda"
    boundary = branch_batch.boundary
    state = RecurrentState(
        decode_latent=boundary.decode_latent.to(
            device=device, non_blocking=non_blocking
        ),
        scratchpad_latent=boundary.scratchpad_latent.to(
            device=device, non_blocking=non_blocking
        ),
        outer_timestep=boundary.outer_timestep.to(
            device=device, non_blocking=non_blocking
        ),
        mask_fraction=boundary.mask_fraction.to(
            device=device, non_blocking=non_blocking
        ),
    )
    task_prefix = base.core.encode_task(rollout_batch)
    logits = core_logits(
        base.core(
            state,
            rollout_batch,
            task_prefix=task_prefix,
            state_noise_scheduler=None,
        )
    )
    current_log_probs, action_counts = fixed_state_action_log_probs(
        logits,
        branch_batch.completions.to(
            device=device, non_blocking=non_blocking
        ),
        boundary.state_tokens.to(device=device, non_blocking=non_blocking),
        mask_token_id=int(base.config.mask_token_id),
        token_temperature=token_temperature,
    )
    expected_counts = branch_batch.action_counts.to(
        device=device, non_blocking=non_blocking
    )
    if not torch.equal(action_counts, expected_counts):
        raise RuntimeError("fixed-state replay changed the actionable token set")
    behavior_log_probs = branch_batch.behavior_log_probs.to(
        device=device, non_blocking=non_blocking
    ).detach()
    log_ratio = current_log_probs - behavior_log_probs
    ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
    advantages = branch_batch.advantages.to(
        device=device, non_blocking=non_blocking
    ).detach()
    loss = -(ratio * advantages).mean()
    (coefficient * loss).backward()
    return {
        "fixed_state_policy_loss": float(loss.detach()),
        "fixed_state_ratio": float(ratio.detach().mean()),
        "fixed_state_log_ratio_abs_max": float(log_ratio.detach().abs().max()),
        "fixed_state_active_fraction": float(
            branch_batch.active_states.to(torch.float32).mean()
        ),
        "fixed_state_action_count": float(
            branch_batch.action_counts.to(torch.float32).mean()
        ),
    }


def _dopsd_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    coefficient: float,
    beta: float,
    verifier: str = "exact",
) -> Dict[str, float]:
    """Replay one true student state against detached future trace teachers."""

    trace = result.dopsd_trace
    if trace is None:
        raise RuntimeError("dOPSD trajectory context was not collected")
    base = _base_model(wrapped_model)
    base.train()
    device = rollout_batch["inputs"].device
    non_blocking = device.type == "cuda"
    state = RecurrentState(
        decode_latent=trace.decode_latent.to(
            device=device,
            non_blocking=non_blocking,
        ),
        scratchpad_latent=trace.scratchpad_latent.to(
            device=device,
            non_blocking=non_blocking,
        ),
        outer_timestep=trace.outer_timestep.to(
            device=device,
            non_blocking=non_blocking,
        ),
        mask_fraction=trace.mask_fraction.to(
            device=device,
            non_blocking=non_blocking,
        ),
    )
    task_prefix = base.core.encode_task(rollout_batch)
    student_logits = core_logits(
        base.core(
            state,
            rollout_batch,
            task_prefix=task_prefix,
            state_noise_scheduler=None,
            bypass_training_only_input_denoising=True,
        )
    )
    trajectory_masked = trace.trajectory_masked.to(
        device=device,
        non_blocking=non_blocking,
    )
    teacher_probabilities = trace.teacher_probabilities.to(
        device=device,
        non_blocking=non_blocking,
    )
    student_steps = trace.student_step_indices.to(
        device=device,
        non_blocking=non_blocking,
    )
    student_masked = trace.state_tokens.to(
        device=device,
        non_blocking=non_blocking,
    ) == int(base.config.mask_token_id)
    teacher_targets, eligible_cells, teacher_counts = (
        dopsd_future_teacher_targets(
            teacher_probabilities,
            trajectory_masked,
            student_steps,
            student_masked,
        )
    )
    valid_cells = rollout_batch["labels"] != IGNORE_LABEL_ID
    eligible_cells = eligible_cells & valid_cells
    exact_rows = result.reward_metrics["exact"].to(
        device=device,
        non_blocking=non_blocking,
    ) > 0.5
    if verifier == "exact":
        row_weights = exact_rows.to(torch.float32)
    elif verifier == "cell_validity":
        cell_accuracy = result.reward_metrics["cell_accuracy"].to(
            device=device, non_blocking=non_blocking
        ).clamp(0, 1)
        invalid_fraction = result.reward_metrics["invalid_fraction"].to(
            device=device, non_blocking=non_blocking
        ).clamp(0, 1)
        row_weights = (cell_accuracy.square() * (1.0 - invalid_fraction)).detach()
    elif verifier == "none":
        row_weights = torch.ones_like(exact_rows, dtype=torch.float32)
    else:
        raise ValueError(f"unknown dOPSD verifier: {verifier}")
    loss, loss_metrics = dopsd_generalized_jsd_loss(
        student_logits,
        teacher_targets,
        eligible_cells,
        row_weights,
        beta=beta,
    )
    (coefficient * loss).backward()
    effective_cells = eligible_cells & (row_weights > 0)[:, None]
    effective_counts = teacher_counts[effective_cells].to(torch.float32)
    ordering_metrics = denoising_order_confidence_diagnostics(
        teacher_probabilities,
        trajectory_masked,
        rollout_batch["labels"],
        ignore_label_id=IGNORE_LABEL_ID,
    )
    return {
        **{key: float(value) for key, value in loss_metrics.items()},
        **{key: float(value) for key, value in ordering_metrics.items()},
        "dopsd_scaled_loss": float((coefficient * loss).detach()),
        "dopsd_verifier_exact": float(verifier == "exact"),
        "dopsd_verifier_cell_validity": float(verifier == "cell_validity"),
        "dopsd_exact_rollout_fraction": float(exact_rows.float().mean()),
        "dopsd_teacher_steps_per_cell": (
            float(effective_counts.mean()) if effective_counts.numel() else 0.0
        ),
        "dopsd_student_step_mean": float(student_steps.float().mean()),
        "dopsd_student_mask_fraction": float(
            (student_masked & valid_cells).float().sum()
            / valid_cells.float().sum().clamp_min(1.0)
        ),
    }


def _topd_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    coefficient: float,
    token_temperature: float,
    divergence_mode: str = "sampled_token",
) -> Dict[str, float]:
    """Replay the student's full trace against a frozen state-matched teacher."""

    if not result.records:
        raise RuntimeError("TOPD requires at least one recorded denoising boundary")
    base = _base_model(wrapped_model)
    base.train()
    device = rollout_batch["inputs"].device
    non_blocking = device.type == "cuda"
    metric_totals: dict[str, float] = {}
    total_loss = 0.0
    final_predictions = result.predictions.to(
        device=device,
        non_blocking=non_blocking,
    )
    valid_cells = rollout_batch["labels"].ne(IGNORE_LABEL_ID)

    for record in result.records:
        if record.teacher_log_probabilities is None:
            raise RuntimeError("TOPD boundary is missing frozen teacher scores")
        # Each retained boundary has its own backward pass. Rebuild the
        # trainable support-prefix graph so later boundaries never reuse a
        # graph that an earlier backward has already freed.
        task_prefix = base.core.encode_task(rollout_batch)
        state = _restore_boundary_state(
            record,
            device=device,
            non_blocking=non_blocking,
        )
        logits = core_logits(
            base.core(
                state,
                rollout_batch,
                task_prefix=task_prefix,
                state_noise_scheduler=None,
                bypass_training_only_input_denoising=True,
            )
        )
        student_log_probabilities = policy_log_probs(
            logits,
            mask_token_id=int(base.config.mask_token_id),
            temperature=token_temperature,
        )
        accepted_actions = torch.zeros_like(valid_cells)
        selected = record.position_order.to(
            device=device,
            non_blocking=non_blocking,
        )[:, : record.keep_count]
        accepted_actions.scatter_(1, selected, True)
        objective = (
            topd_trace_aligned_reverse_kl_loss
            if divergence_mode == "full_vocab"
            else topd_trace_aligned_score_function_loss
        )
        if divergence_mode not in {"sampled_token", "full_vocab"}:
            raise ValueError(f"unknown TOPD divergence mode: {divergence_mode}")
        loss, metrics = objective(
            student_log_probabilities,
            record.teacher_log_probabilities.to(
                device=device,
                non_blocking=non_blocking,
            ),
            record.tokens.to(device=device, non_blocking=non_blocking),
            accepted_actions,
            final_predictions,
            valid_cells,
        )
        (coefficient * loss).backward()
        total_loss += float(loss.detach())
        for key, value in metrics.items():
            metric_totals[key] = metric_totals.get(key, 0.0) + float(value)

    boundary_count = len(result.records)
    averaged = {
        key: value / boundary_count for key, value in metric_totals.items()
    }
    # Equation 7 sums the within-step position means over t, then averages BG.
    averaged["topd_loss"] = total_loss
    averaged["topd_scaled_loss"] = coefficient * total_loss
    averaged["topd_boundary_count"] = float(boundary_count)
    averaged["policy_loss"] = coefficient * total_loss
    return averaged


def _sdrl_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    dopsd_coefficient: float,
    dopsd_beta: float,
    token_temperature: float,
    group_size: int,
) -> Dict[str, float]:
    """Accumulate exact-reward policy and future-state distillation gradients."""

    metrics = _policy_backward(
        wrapped_model,
        rollout_batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=token_temperature,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        continuous_time_rtg_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        critic_gae_coef=0.0,
        use_gspo_clipping=False,
        group_size=group_size,
    )
    metrics.update(
        _dopsd_backward(
            wrapped_model,
            rollout_batch,
            result,
            coefficient=dopsd_coefficient,
            beta=dopsd_beta,
        )
    )
    return metrics


def _policy_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    token_objective: str,
    reinforce_token_normalization: str = "boundary_mean",
    reinforce_action_score: str = "normalized",
    exact_augmented_action_scale: float = 1 / 900,
    gdsd_psi: float,
    token_temperature: float,
    position_temperature: float,
    position_coef: float,
    entropy_coef: float,
    latent_loop_credit_coef: float = 0.0,
    latent_loop_weighting: str = "uniform",
    latent_loop_progressive_alpha: float = 1.0,
    token_exact_coef: float,
    rl_zvp_exact_coef: float = 0.0,
    rl_zvp_alpha: float = 1.0,
    rldf_coef: float = 0.0,
    rldf_probability_threshold: float = 0.2,
    trajectory_delta_coef: float,
    continuous_time_rtg_coef: float = 0.0,
    denoising_progress_coef: float,
    stepwise_advantage_coef: float,
    lp_reg_coef: float = 0.0,
    lp_reg_percentile: float = 0.01,
    lp_reg_min_p_ratio: float = 0.02,
    taco_diagnostics: bool = False,
    taco_coef: float = 0.0,
    taco_alpha: float = 0.01,
    taco_suppression: float = 0.9,
    fixed_state_step_coef: float = 0.0,
    critic_gae_coef: float = 0.0,
    use_gspo_clipping: bool = False,
    psn_importance_cap: float = 0.0,
    holder_p: float | None = None,
    apmpo_p: float | None = None,
    apmpo_clip_high: float | None = None,
    pmpo_ess_clip_threshold: float | None = None,
    pmpo_log_clip: float = 0.4,
    pmpo_p_min: float = 0.01,
    pmpo_p_max: float = 0.99,
    pmpo_bisection_steps: int = 10,
    gspo_clip_low: float = 3e-4,
    gspo_clip_high: float = 4e-4,
    group_size: int = 0,
    dpo_beta: float = 0.1,
    dpo_min_reward_gap: float = 1e-6,
    row_exact_coef: float = 0.0,
    lightning_nll_coef: float = 0.0,
) -> Dict[str, float]:
    base = _base_model(wrapped_model)
    # Rollouts are generated with the deployment recurrence in eval mode.
    # Replaying their actions in train mode can select a different elastic
    # recurrence depth, so the supposed behavior action is no longer the same
    # action distribution (observed as O(10-100) log-probability errors).  Eval
    # mode still records gradients; supervised stabilization explicitly
    # switches back to train mode in ``_supervised_backward``.
    base.eval()
    num_records = len(result.records)
    if num_records == 0:
        raise RuntimeError("no gradient boundaries were recorded")
    advantages = result.advantages.detach()
    if taco_coef > 0 and (
        token_objective != "reinforce"
        or use_gspo_clipping
        or reinforce_token_normalization != "boundary_mean"
    ):
        raise ValueError(
            "TACO requires one-epoch boundary-mean REINFORCE token replay"
        )
    if latent_loop_credit_coef > 0:
        if (
            token_objective != "reinforce"
            or use_gspo_clipping
            or reinforce_token_normalization != "boundary_mean"
        ):
            raise ValueError(
                "latent-loop credit requires one-epoch boundary-mean REINFORCE"
            )
        if float(base.config.routed_intermediate_loss_weight) > 0:
            raise ValueError(
                "latent-loop credit requires the pretraining intermediate-loss "
                "objective to be disabled"
            )
    active_trajectories = advantages.abs() > 0
    active_power_mean_estimators = sum(
        value is not None
        for value in (holder_p, apmpo_p, pmpo_ess_clip_threshold)
    )
    if active_power_mean_estimators > 1:
        raise ValueError(
            "Holder, APMPO, and clip-aware PMPO aggregation are mutually exclusive"
        )
    if active_power_mean_estimators and (
        not use_gspo_clipping
        or token_objective != "reinforce"
        or reinforce_token_normalization != "boundary_mean"
    ):
        raise ValueError(
            "Holder/APMPO/PMPO aggregation requires clipped multi-epoch boundary-mean "
            "REINFORCE replay"
        )
    if psn_importance_cap > 0 and (
        token_objective != "reinforce"
        or reinforce_token_normalization != "boundary_mean"
        or holder_p is not None
        or apmpo_p is not None
        or pmpo_ess_clip_threshold is not None
        or use_gspo_clipping
    ):
        raise ValueError(
            "PSN truncated importance replay requires isolated boundary-mean "
            "REINFORCE without Holder or GSPO clipping"
        )
    if rldf_coef > 0 and (
        token_objective != "reinforce"
        or use_gspo_clipping
        or reinforce_token_normalization != "boundary_mean"
    ):
        raise ValueError(
            "RLDF replay requires one-epoch boundary-mean REINFORCE"
        )
    if result.policy_action_mask is not None and (
        token_objective != "reinforce"
        or use_gspo_clipping
        or psn_importance_cap > 0
        or reinforce_token_normalization != "boundary_mean"
        or position_coef != 0
        or token_exact_coef > 0
        or row_exact_coef > 0
    ):
        raise ValueError(
            "masked-action replay requires isolated unclipped boundary-mean "
            "REINFORCE with zero position credit and no localized auxiliary"
        )
    rl_zvp_response_max_entropy = None
    if rl_zvp_exact_coef > 0:
        if token_objective != "reinforce" or use_gspo_clipping:
            raise ValueError("RL-ZVP requires one-epoch REINFORCE replay")
        labels_cpu = rollout_batch["labels"].detach().to("cpu")
        rl_zvp_response_max_entropy = torch.zeros(
            advantages.shape[0], dtype=torch.float32
        )
        rl_zvp_seen_valid = torch.zeros(
            advantages.shape[0], dtype=torch.bool
        )
        for zvp_record in result.records:
            if zvp_record.delta_token_entropy is None:
                raise RuntimeError("RL-ZVP behavior token entropies were not collected")
            selected_cpu = zvp_record.position_order[:, : zvp_record.keep_count]
            if selected_cpu.numel() == 0:
                continue
            valid_cpu = labels_cpu.gather(1, selected_cpu) != IGNORE_LABEL_ID
            entropy_cpu = zvp_record.delta_token_entropy.to(torch.float32)
            if entropy_cpu.shape != valid_cpu.shape:
                raise RuntimeError("RL-ZVP behavior entropy/action layout mismatch")
            boundary_max = entropy_cpu.masked_fill(~valid_cpu, float("-inf")).amax(
                dim=1
            )
            boundary_has_valid = valid_cpu.any(dim=1)
            rl_zvp_response_max_entropy = torch.where(
                boundary_has_valid,
                torch.maximum(rl_zvp_response_max_entropy, boundary_max),
                rl_zvp_response_max_entropy,
            )
            rl_zvp_seen_valid |= boundary_has_valid
        if not bool(rl_zvp_seen_valid.all()):
            raise RuntimeError("RL-ZVP found a rollout without any valid replay action")
    if reinforce_token_normalization not in {
        "boundary_mean",
        "global_action_mean",
    }:
        raise ValueError("unknown REINFORCE token normalization")
    if reinforce_action_score not in {"normalized", "exact_augmented"}:
        raise ValueError("unknown REINFORCE action score")
    if reinforce_action_score == "exact_augmented" and (
        token_objective != "reinforce"
        or use_gspo_clipping
        or reinforce_token_normalization != "boundary_mean"
        or position_coef != 1.0
        or entropy_coef != 0.0
        or not math.isfinite(exact_augmented_action_scale)
        or exact_augmented_action_scale <= 0
        or any(
            coefficient > 0
            for coefficient in (
                token_exact_coef,
                rl_zvp_exact_coef,
                rldf_coef,
                row_exact_coef,
                trajectory_delta_coef,
                continuous_time_rtg_coef,
                denoising_progress_coef,
                stepwise_advantage_coef,
                lp_reg_coef,
                taco_coef,
                critic_gae_coef,
                lightning_nll_coef,
                latent_loop_credit_coef,
                psn_importance_cap,
            )
        )
    ):
        raise ValueError(
            "exact augmented-action replay requires one-epoch boundary-mean "
            "REINFORCE and a finite positive scale"
        )
    total_selected_token_actions = int(advantages.numel()) * sum(
        max(int(record.keep_count), 0) for record in result.records
    )
    if (
        token_objective == "reinforce"
        and reinforce_token_normalization == "global_action_mean"
        and total_selected_token_actions <= 0
    ):
        raise RuntimeError("global token normalization found no committed actions")

    total_policy_loss = 0.0
    total_token_log_prob = 0.0
    total_action_weighted_token_log_prob = 0.0
    total_position_log_prob = 0.0
    total_exact_augmented_action_log_prob = 0.0
    total_exact_augmented_behavior_delta_abs = 0.0
    total_entropy = 0.0
    total_lp_reg_loss = 0.0
    lp_reg_metric_totals: dict[str, float] = {}
    holder_metric_totals: dict[str, float] = {}
    taco_metric_totals: dict[str, float] = {}
    total_taco_policy_loss = 0.0
    total_token_exact_policy_loss = 0.0
    total_rl_zvp_policy_loss = 0.0
    total_rl_zvp_active_action_fraction = 0.0
    total_rl_zvp_advantage_abs = 0.0
    total_token_exact_alignment_active_actions = 0.0
    total_token_exact_sign_agreement = 0.0
    total_token_exact_sign_conflict = 0.0
    total_token_exact_advantage_cosine = 0.0
    total_row_exact_policy_loss = 0.0
    total_trajectory_delta_policy_loss = 0.0
    total_critic_gae_policy_loss = 0.0
    total_gdsd_tlc_loss = 0.0
    total_gdsd_score_delta = 0.0
    total_gdsd_residual = 0.0
    total_gdsd_active_fraction = 0.0
    total_dpo_loss = 0.0
    total_dpo_pair_margin = 0.0
    total_dpo_reward_gap = 0.0
    total_dpo_pair_count = 0.0
    total_dpo_active_group_fraction = 0.0
    total_token_ratio = 0.0
    total_position_ratio = 0.0
    total_psn_token_log_ratio_abs = 0.0
    total_psn_position_log_ratio_abs = 0.0
    total_token_clipped_fraction = 0.0
    total_position_clipped_fraction = 0.0
    total_lightning_nll_loss = 0.0
    total_lightning_nll_action_count = 0.0
    total_lightning_correct_fraction = 0.0
    total_latent_loop_token_log_prob = 0.0
    total_latent_loop_policy_loss = 0.0
    total_latent_loop_count = 0.0
    total_latent_loop_terminal_weight = 0.0
    total_rldf_token_log_prob = 0.0
    total_rldf_active_row_fraction = 0.0
    total_rldf_active_token_fraction = 0.0
    total_rldf_probability_retained_fraction = 0.0
    total_rldf_current_action_fallback_fraction = 0.0
    total_rldf_emergency_fallback_fraction = 0.0
    replay_device = rollout_batch["inputs"].device
    replay_non_blocking = replay_device.type == "cuda"
    for boundary_index, record in enumerate(result.records):
        state = _restore_boundary_state(
            record,
            device=replay_device,
            non_blocking=replay_non_blocking,
        )
        task_prefix = base.core.encode_task(rollout_batch)
        previous_retain_intermediate = bool(
            getattr(base.core, "rl_retain_intermediate_logits", False)
        )
        base.core.rl_retain_intermediate_logits = latent_loop_credit_coef > 0
        try:
            core_outputs = base.core(
                state,
                rollout_batch,
                task_prefix=task_prefix,
                state_noise_scheduler=None,
                # Boundary replay optimizes the sampled output action.  The
                # conjoint input denoiser is a training-only pretraining head;
                # re-running it here would require synthetic corruption
                # controls and would change the recorded rollout state.
                bypass_training_only_input_denoising=True,
            )
        finally:
            base.core.rl_retain_intermediate_logits = (
                previous_retain_intermediate
            )
        logits = core_logits(core_outputs)
        (
            token_log_prob,
            position_log_prob,
            entropy,
            sampled_token_log_probs,
        ) = action_log_probs_with_tokens(
            logits,
            tokens=record.tokens.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ),
            position_order=record.position_order.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ),
            keep_count=record.keep_count,
            mask_token_id=int(base.config.mask_token_id),
            token_temperature=token_temperature,
            position_temperature=position_temperature,
        )
        log_prob = token_log_prob + position_coef * position_log_prob
        exact_augmented_action_log_prob = token_log_prob.new_zeros(
            token_log_prob.shape
        )
        exact_augmented_behavior_delta_abs = token_log_prob.new_zeros(())
        if reinforce_action_score == "exact_augmented":
            if record.behavior_latent_action_log_prob is None:
                raise RuntimeError(
                    "exact augmented-action replay is missing its behavior score"
                )
            exact_augmented_action_log_prob, _, _ = latent_action_log_probs(
                logits,
                tokens=record.tokens.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ),
                position_order=record.position_order.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ),
                keep_count=record.keep_count,
                mask_token_id=int(base.config.mask_token_id),
                token_temperature=token_temperature,
                position_temperature=position_temperature,
            )
            behavior_score = record.behavior_latent_action_log_prob.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ).detach()
            exact_augmented_behavior_delta_abs = (
                exact_augmented_action_log_prob.detach() - behavior_score
            ).abs().mean()
        selected_for_diagnostics = record.position_order.to(
            device=replay_device,
            non_blocking=replay_non_blocking,
        )[:, : record.keep_count]
        selected_log_probs_for_diagnostics = sampled_token_log_probs.gather(
            1, selected_for_diagnostics
        )
        rldf_token_log_prob = token_log_prob.new_zeros(token_log_prob.shape)
        rldf_active_rows = torch.zeros_like(token_log_prob, dtype=torch.bool)
        rldf_metrics: dict[str, torch.Tensor] = {}
        if rldf_coef > 0:
            if record.state_tokens is None:
                raise RuntimeError("RLDF replay state tokens were not collected")
            state_tokens = record.state_tokens.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )
            valid_cells = rollout_batch["labels"] != IGNORE_LABEL_ID
            current_action = torch.zeros_like(valid_cells)
            current_action.scatter_(1, selected_for_diagnostics, True)
            current_action &= valid_cells
            # In monotone MDMs the current decoded positions are necessarily a
            # subset of the remaining masked suffix. DRM may revise an already
            # visible cell, so include the current action explicitly while
            # still excluding other visible context tokens from the clean
            # replay score.
            active_clean_action = (
                (state_tokens == int(base.config.mask_token_id))
                | current_action
            ) & valid_cells
            rldf_token_log_prob, rldf_active_rows, rldf_metrics = (
                rldf_clipped_completion_log_prob_from_log_probs(
                    policy_log_probs(
                        logits,
                        mask_token_id=int(base.config.mask_token_id),
                        temperature=token_temperature,
                    ),
                    result.predictions.to(
                        device=replay_device,
                        non_blocking=replay_non_blocking,
                    ),
                    active_clean_action,
                    current_action,
                    probability_threshold=rldf_probability_threshold,
                )
            )
        latent_loop_token_log_prob = token_log_prob
        latent_loop_metrics: dict[str, torch.Tensor] = {}
        if latent_loop_credit_coef > 0:
            routing_outputs = core_outputs[3]
            if not isinstance(routing_outputs, dict) or (
                "intermediate_logits" not in routing_outputs
            ):
                raise RuntimeError(
                    "latent-loop replay did not retain intermediate logits"
                )
            latent_loop_token_log_prob, latent_loop_metrics = (
                latent_loop_action_log_prob(
                    routing_outputs["intermediate_logits"],
                    logits,
                    record.tokens.to(
                        device=replay_device,
                        non_blocking=replay_non_blocking,
                    ),
                    record.position_order.to(
                        device=replay_device,
                        non_blocking=replay_non_blocking,
                    ),
                    keep_count=record.keep_count,
                    mask_token_id=int(base.config.mask_token_id),
                    temperature=token_temperature,
                    weighting=latent_loop_weighting,
                    progressive_alpha=latent_loop_progressive_alpha,
                )
            )
        if total_selected_token_actions > 0:
            total_action_weighted_token_log_prob += float(
                selected_log_probs_for_diagnostics.detach().sum()
            ) / total_selected_token_actions
        boundary_advantages = advantages
        if continuous_time_rtg_coef > 0:
            if result.continuous_time_advantages is None:
                raise RuntimeError(
                    "continuous-time reward-to-go advantages were not collected"
                )
            continuous_time_advantage = result.continuous_time_advantages[
                boundary_index
            ].to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ).detach()
            boundary_advantages = (
                (1.0 - continuous_time_rtg_coef) * advantages
                + continuous_time_rtg_coef * continuous_time_advantage
            )
        if stepwise_advantage_coef > 0:
            if result.stepwise_advantages is None:
                raise RuntimeError("stepwise advantages were not collected")
            boundary_advantages = result.stepwise_advantages[
                boundary_index
            ].to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ).detach()
        if denoising_progress_coef > 0:
            if result.denoising_progress_weights is None:
                raise RuntimeError("denoising progress weights were not collected")
            boundary_advantages = advantages * result.denoising_progress_weights[
                boundary_index
            ].to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ).detach()
        lp_reg_loss = token_log_prob.new_zeros(())
        lp_reg_metrics: dict[str, torch.Tensor] = {}
        selected_actions: torch.Tensor | None = None
        if lp_reg_coef > 0:
            selected_actions = torch.zeros_like(
                record.tokens,
                dtype=torch.bool,
                device=replay_device,
            )
            selected_actions.scatter_(1, selected_for_diagnostics, True)
            lp_reg_loss, lp_reg_metrics = low_probability_regularization_loss(
                policy_log_probs(
                    logits,
                    mask_token_id=int(base.config.mask_token_id),
                    temperature=token_temperature,
                ),
                record.tokens.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ),
                selected_actions,
                boundary_advantages,
                percentile=lp_reg_percentile,
                min_p_ratio=lp_reg_min_p_ratio,
            )
        taco_policy_loss = token_log_prob.new_zeros(())
        if taco_diagnostics or taco_coef > 0:
            if selected_actions is None:
                selected_actions = torch.zeros_like(
                    record.tokens,
                    dtype=torch.bool,
                    device=replay_device,
                )
                selected_actions.scatter_(1, selected_for_diagnostics, True)
            replay_policy_log_probs = policy_log_probs(
                logits,
                mask_token_id=int(base.config.mask_token_id),
                temperature=token_temperature,
            )
            replay_tokens = record.tokens.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )
            if taco_coef > 0:
                taco_policy_loss, taco_metrics = (
                    taco_calibrated_token_policy_loss(
                        replay_policy_log_probs,
                        replay_tokens,
                        selected_actions,
                        boundary_advantages,
                        alpha=taco_alpha,
                        suppression=taco_suppression,
                    )
                )
            else:
                taco_metrics = taco_tail_credit_diagnostics(
                    replay_policy_log_probs,
                    replay_tokens,
                    selected_actions,
                    boundary_advantages,
                    alpha=taco_alpha,
                    suppression=taco_suppression,
                )
            for key, value in taco_metrics.items():
                taco_metric_totals[key] = taco_metric_totals.get(key, 0.0) + (
                    float(value.detach()) / num_records
                )
        gdsd_tlc_loss = token_log_prob.new_zeros(())
        gdsd_score_delta = token_log_prob.new_zeros(())
        gdsd_residual = token_log_prob.new_zeros(())
        gdsd_active_fraction = token_log_prob.new_zeros(())
        dpo_loss = token_log_prob.new_zeros(())
        dpo_pair_margin = token_log_prob.new_zeros(())
        dpo_reward_gap = token_log_prob.new_zeros(())
        dpo_pair_count = token_log_prob.new_zeros(())
        dpo_active_group_fraction = token_log_prob.new_zeros(())
        dpo_active_trajectories = None
        holder_metrics: dict[str, torch.Tensor] = {}
        if reinforce_action_score == "exact_augmented":
            policy_loss = -(
                boundary_advantages
                * exact_augmented_action_log_prob
                * exact_augmented_action_scale
            ).mean()
            token_ratio = torch.ones_like(token_log_prob)
            position_ratio = torch.ones_like(position_log_prob)
            token_clipped = torch.zeros_like(token_log_prob, dtype=torch.bool)
            position_clipped = torch.zeros_like(position_log_prob, dtype=torch.bool)
        elif token_objective == "gdsd_tlc":
            if use_gspo_clipping:
                raise RuntimeError("GDSD-TLC does not support replay clipping")
            if record.state_tokens is None or record.proposal_log_probs is None:
                raise RuntimeError("GDSD-TLC rollout context was not collected")
            state_tokens = record.state_tokens.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )
            active_mask = (
                (state_tokens == int(base.config.mask_token_id))
                & (rollout_batch["labels"] != IGNORE_LABEL_ID)
            )
            target_tokens = result.predictions.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )
            current_score, active_rows = centralized_sequence_score(
                logits,
                target_tokens,
                active_mask,
                mask_token_id=int(base.config.mask_token_id),
                temperature=token_temperature,
            )
            old_score, old_active_rows = centralized_sequence_score_from_log_probs(
                record.proposal_log_probs.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ),
                target_tokens,
                active_mask,
            )
            if not torch.equal(active_rows, old_active_rows):
                raise RuntimeError("current and behavior GDSD activity disagree")
            gdsd_tlc_loss, gdsd_metrics = gdsd_tlc_regression_loss(
                current_score,
                old_score,
                boundary_advantages,
                active_rows,
                psi=gdsd_psi,
            )
            position_policy_loss = -(
                boundary_advantages * position_log_prob
            ).mean()
            policy_loss = (
                gdsd_tlc_loss + position_coef * position_policy_loss
            )
            token_ratio = torch.ones_like(token_log_prob)
            position_ratio = torch.ones_like(position_log_prob)
            token_clipped = torch.zeros_like(token_log_prob, dtype=torch.bool)
            position_clipped = torch.zeros_like(position_log_prob, dtype=torch.bool)
            gdsd_active_fraction = active_rows.to(torch.float32).mean()
            if active_rows.any():
                gdsd_score_delta = gdsd_metrics["gdsd_score_delta"][
                    active_rows
                ].mean()
                gdsd_residual = gdsd_metrics["gdsd_residual"][
                    active_rows
                ].square().mean().sqrt()
        elif token_objective == "reinforce" and result.policy_action_mask is not None:
            policy_loss, _masked_policy_metrics = masked_selected_action_policy_loss(
                sampled_token_log_probs,
                record.position_order.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ),
                keep_count=record.keep_count,
                advantages=boundary_advantages,
                credit_mask=result.policy_action_mask.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ),
            )
            token_ratio = torch.ones_like(token_log_prob)
            position_ratio = torch.ones_like(position_log_prob)
            token_clipped = torch.zeros_like(token_log_prob, dtype=torch.bool)
            position_clipped = torch.zeros_like(position_log_prob, dtype=torch.bool)
        elif token_objective == "reinforce" and psn_importance_cap > 0:
            old_token_log_prob = result.rollout_token_log_prob[
                :, record.step_index
            ].to(device=replay_device, non_blocking=replay_non_blocking).detach()
            old_position_log_prob = result.rollout_position_log_prob[
                :, record.step_index
            ].to(device=replay_device, non_blocking=replay_non_blocking).detach()
            token_surrogate, token_ratio, token_clipped = (
                truncated_importance_surrogate(
                    token_log_prob,
                    old_token_log_prob,
                    boundary_advantages,
                    maximum_ratio=psn_importance_cap,
                )
            )
            position_surrogate, position_ratio, position_clipped = (
                truncated_importance_surrogate(
                    position_log_prob,
                    old_position_log_prob,
                    boundary_advantages,
                    maximum_ratio=psn_importance_cap,
                )
            )
            policy_loss = -(
                token_surrogate + position_coef * position_surrogate
            ).mean()
        elif token_objective == "reinforce" and use_gspo_clipping:
            old_token_log_prob = result.rollout_token_log_prob[
                :, record.step_index
            ].to(device=replay_device, non_blocking=replay_non_blocking).detach()
            old_position_log_prob = result.rollout_position_log_prob[
                :, record.step_index
            ].to(device=replay_device, non_blocking=replay_non_blocking).detach()
            if active_power_mean_estimators == 0:
                token_surrogate, token_ratio, token_clipped = (
                    gspo_clipped_surrogate(
                        token_log_prob,
                        old_token_log_prob,
                        boundary_advantages,
                        clip_low=gspo_clip_low,
                        clip_high=gspo_clip_high,
                    )
                )
            else:
                if record.proposal_log_probs is None:
                    raise RuntimeError(
                        "Holder/APMPO/PMPO replay requires retained behavior cell scores"
                    )
                behavior_log_probs = record.proposal_log_probs.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                )
                replay_tokens = record.tokens.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                )
                behavior_selected_log_probs = behavior_log_probs.gather(
                    -1,
                    replay_tokens.unsqueeze(-1),
                ).squeeze(-1).gather(1, selected_for_diagnostics)
                if pmpo_ess_clip_threshold is not None:
                    token_surrogate, holder_metrics = (
                        pmpo_clip_aware_ess_surrogate(
                            selected_log_probs_for_diagnostics,
                            behavior_selected_log_probs,
                            boundary_advantages,
                            log_clip=pmpo_log_clip,
                            ess_clip_threshold=pmpo_ess_clip_threshold,
                            p_min=pmpo_p_min,
                            p_max=pmpo_p_max,
                            bisection_steps=pmpo_bisection_steps,
                        )
                    )
                    # These scalar summaries feed legacy aggregate telemetry;
                    # full PMPO diagnostics remain in holder_metrics.
                    token_ratio = holder_metrics["pmpo_ratio"]
                    token_clipped = holder_metrics[
                        "pmpo_action_clipped_fraction"
                    ]
                elif apmpo_p is None:
                    (
                        token_surrogate,
                        token_ratio,
                        token_clipped,
                        holder_metrics,
                    ) = holder_clipped_surrogate(
                        selected_log_probs_for_diagnostics,
                        behavior_selected_log_probs,
                        boundary_advantages,
                        p=holder_p,
                        clip_low=gspo_clip_low,
                        clip_high=gspo_clip_high,
                    )
                else:
                    if apmpo_clip_high is None:
                        raise RuntimeError("APMPO replay requires an upper clip")
                    token_surrogate, holder_metrics = (
                        apmpo_clipped_power_surrogate(
                            selected_log_probs_for_diagnostics,
                            behavior_selected_log_probs,
                            boundary_advantages,
                            p=apmpo_p,
                            clip_low=gspo_clip_low,
                            clip_high=apmpo_clip_high,
                        )
                    )
                    # These values feed legacy aggregate telemetry only; the
                    # exact per-action APMPO diagnostics are retained below.
                    token_ratio = holder_metrics["apmpo_ratio"]
                    token_clipped = holder_metrics[
                        "apmpo_action_clipped_fraction"
                    ]
            position_surrogate, position_ratio, position_clipped = (
                gspo_clipped_surrogate(
                    position_log_prob,
                    old_position_log_prob,
                    boundary_advantages,
                    clip_low=gspo_clip_low,
                    clip_high=gspo_clip_high,
                )
            )
            policy_loss = -(
                token_surrogate + position_coef * position_surrogate
            ).mean()
        elif token_objective == "reinforce":
            token_ratio = torch.ones_like(token_log_prob)
            position_ratio = torch.ones_like(position_log_prob)
            token_clipped = torch.zeros_like(token_log_prob, dtype=torch.bool)
            position_clipped = torch.zeros_like(position_log_prob, dtype=torch.bool)
            if reinforce_token_normalization == "global_action_mean":
                selected = record.position_order.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                )[:, : record.keep_count]
                selected_log_probs = sampled_token_log_probs.gather(1, selected)
                # The outer replay loop divides boundary_loss by num_records.
                # Undo that division for this token contribution so the sum
                # across boundaries has one shared action-count denominator.
                token_policy_loss = globally_normalized_token_policy_loss(
                    selected_log_probs,
                    boundary_advantages,
                    total_action_count=total_selected_token_actions,
                )
                position_policy_loss = -(
                    boundary_advantages * position_log_prob
                ).mean()
                policy_loss = (
                    num_records * token_policy_loss
                    + position_coef * position_policy_loss
                )
            elif taco_coef > 0:
                baseline_token_policy_loss = -(
                    boundary_advantages * token_log_prob
                ).mean()
                position_policy_loss = -(
                    boundary_advantages * position_log_prob
                ).mean()
                policy_loss = (
                    (1.0 - taco_coef) * baseline_token_policy_loss
                    + taco_coef * taco_policy_loss
                    + position_coef * position_policy_loss
                )
            else:
                effective_token_log_prob = (
                    (1.0 - latent_loop_credit_coef) * token_log_prob
                    + latent_loop_credit_coef * latent_loop_token_log_prob
                )
                if rldf_coef > 0:
                    effective_token_log_prob = (
                        (1.0 - rldf_coef) * effective_token_log_prob
                        + rldf_coef * rldf_token_log_prob
                    )
                policy_loss = -(
                    boundary_advantages
                    * (effective_token_log_prob + position_coef * position_log_prob)
                ).mean()
        elif token_objective == "pairwise_dpo":
            old_token_log_prob = result.rollout_token_log_prob[
                :, record.step_index
            ].to(device=replay_device, non_blocking=replay_non_blocking).detach()
            old_position_log_prob = result.rollout_position_log_prob[
                :, record.step_index
            ].to(device=replay_device, non_blocking=replay_non_blocking).detach()
            old_log_prob = old_token_log_prob + position_coef * old_position_log_prob
            dpo_loss, dpo_metrics = group_pairwise_dpo_loss(
                log_prob,
                old_log_prob,
                result.rewards.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ),
                group_size=group_size,
                beta=dpo_beta,
                minimum_reward_gap=dpo_min_reward_gap,
            )
            policy_loss = dpo_loss
            token_ratio = torch.exp(
                (token_log_prob - old_token_log_prob).clamp(min=-20.0, max=20.0)
            )
            position_ratio = torch.exp(
                (position_log_prob - old_position_log_prob).clamp(
                    min=-20.0, max=20.0
                )
            )
            token_clipped = torch.zeros_like(token_log_prob, dtype=torch.bool)
            position_clipped = torch.zeros_like(position_log_prob, dtype=torch.bool)
            active_groups = dpo_metrics["dpo_active_groups"]
            dpo_active_trajectories = active_groups.repeat_interleave(group_size)
            dpo_active_group_fraction = active_groups.to(torch.float32).mean()
            dpo_pair_count = dpo_metrics["dpo_pair_count"].to(torch.float32)
            if dpo_metrics["dpo_pair_margin"].numel():
                dpo_pair_margin = dpo_metrics["dpo_pair_margin"].mean()
                dpo_reward_gap = dpo_metrics["dpo_reward_gap"].mean()
        else:
            raise ValueError(f"unknown token objective: {token_objective}")
        rl_zvp_policy_loss = policy_loss.new_zeros(())
        rl_zvp_active_rows = torch.zeros_like(
            boundary_advantages, dtype=torch.bool
        )
        rl_zvp_metrics: Dict[str, torch.Tensor] = {}
        if rl_zvp_exact_coef > 0:
            if (
                rl_zvp_response_max_entropy is None
                or record.delta_token_entropy is None
            ):
                raise RuntimeError("RL-ZVP replay context is incomplete")
            selected = record.position_order.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )[:, : record.keep_count]
            if selected.numel():
                selected_log_probs = sampled_token_log_probs.gather(1, selected)
                selected_valid = (
                    rollout_batch["labels"].gather(1, selected) != IGNORE_LABEL_ID
                )
                zvp_advantages, _zvp_active_groups, rl_zvp_metrics = (
                    rl_zvp_token_advantages(
                        result.reward_metrics["exact"].to(
                            device=replay_device,
                            non_blocking=replay_non_blocking,
                        ),
                        record.delta_token_entropy.to(
                            device=replay_device,
                            non_blocking=replay_non_blocking,
                        ),
                        selected_valid,
                        rl_zvp_response_max_entropy.to(
                            device=replay_device,
                            non_blocking=replay_non_blocking,
                        ),
                        group_size=group_size,
                        alpha=rl_zvp_alpha,
                    )
                )
                active_zvp_actions = selected_valid & (zvp_advantages.abs() > 0)
                rl_zvp_active_rows = active_zvp_actions.any(dim=1)
                if active_zvp_actions.any():
                    rl_zvp_policy_loss = -(
                        zvp_advantages[active_zvp_actions]
                        * selected_log_probs[active_zvp_actions]
                    ).mean()
        token_exact_policy_loss = policy_loss.new_zeros(())
        token_exact_alignment = {
            "active_action_count": policy_loss.new_zeros(()),
            "sign_agreement_fraction": policy_loss.new_zeros(()),
            "sign_conflict_fraction": policy_loss.new_zeros(()),
            "advantage_cosine": policy_loss.new_zeros(()),
        }
        if token_exact_coef > 0:
            if result.token_exact_advantages is None:
                raise RuntimeError("token-exact advantages were not collected")
            selected = record.position_order.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )[:, : record.keep_count]
            if selected.numel():
                selected_advantages = result.token_exact_advantages.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ).gather(1, selected).detach()
                selected_log_probs = sampled_token_log_probs.gather(1, selected)
                active_cell_actions = selected_advantages.abs() > 0
                token_exact_alignment = local_global_advantage_alignment(
                    selected_advantages,
                    boundary_advantages.to(
                        device=replay_device,
                        non_blocking=replay_non_blocking,
                    ).detach(),
                )
                if active_cell_actions.any():
                    token_exact_policy_loss = -(
                        selected_advantages[active_cell_actions]
                        * selected_log_probs[active_cell_actions]
                    ).mean()
        row_exact_policy_loss = policy_loss.new_zeros(())
        if row_exact_coef > 0:
            if result.row_exact_advantages is None:
                raise RuntimeError("row-exact advantages were not collected")
            selected = record.position_order.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )[:, : record.keep_count]
            if selected.numel():
                selected_advantages = result.row_exact_advantages.to(
                    device=replay_device,
                    non_blocking=replay_non_blocking,
                ).gather(1, selected).detach()
                selected_log_probs = sampled_token_log_probs.gather(1, selected)
                active_row_actions = selected_advantages.abs() > 0
                if active_row_actions.any():
                    row_exact_policy_loss = -(
                        selected_advantages[active_row_actions]
                        * selected_log_probs[active_row_actions]
                    ).mean()
        trajectory_delta_policy_loss = policy_loss.new_zeros(())
        critic_gae_policy_loss = policy_loss.new_zeros(())
        boundary_active_trajectories = boundary_advantages.abs() > 0
        boundary_active_trajectories = (
            boundary_active_trajectories | rl_zvp_active_rows
        )
        if dpo_active_trajectories is not None:
            boundary_active_trajectories = dpo_active_trajectories
        if trajectory_delta_coef > 0:
            if result.trajectory_delta_advantages is None:
                raise RuntimeError("trajectory-delta advantages were not collected")
            boundary_delta_advantages = result.trajectory_delta_advantages[
                boundary_index
            ].to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ).detach()
            if use_gspo_clipping:
                delta_token_surrogate, _, _ = gspo_clipped_surrogate(
                    token_log_prob,
                    old_token_log_prob,
                    boundary_delta_advantages,
                    clip_low=gspo_clip_low,
                    clip_high=gspo_clip_high,
                )
                delta_position_surrogate, _, _ = gspo_clipped_surrogate(
                    position_log_prob,
                    old_position_log_prob,
                    boundary_delta_advantages,
                    clip_low=gspo_clip_low,
                    clip_high=gspo_clip_high,
                )
                trajectory_delta_policy_loss = -(
                    delta_token_surrogate
                    + position_coef * delta_position_surrogate
                ).mean()
            else:
                trajectory_delta_policy_loss = -(
                    boundary_delta_advantages * log_prob
                ).mean()
            boundary_active_trajectories = (
                boundary_active_trajectories
                | (boundary_delta_advantages.abs() > 0)
            )
        if critic_gae_coef > 0:
            if result.critic_gae_advantages is None:
                raise RuntimeError("critic GAE advantages were not collected")
            boundary_critic_advantages = result.critic_gae_advantages[
                boundary_index
            ].to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ).detach()
            if use_gspo_clipping:
                critic_token_surrogate, _, _ = gspo_clipped_surrogate(
                    token_log_prob,
                    old_token_log_prob,
                    boundary_critic_advantages,
                    clip_low=gspo_clip_low,
                    clip_high=gspo_clip_high,
                )
                critic_position_surrogate, _, _ = gspo_clipped_surrogate(
                    position_log_prob,
                    old_position_log_prob,
                    boundary_critic_advantages,
                    clip_low=gspo_clip_low,
                    clip_high=gspo_clip_high,
                )
                critic_gae_policy_loss = -(
                    critic_token_surrogate
                    + position_coef * critic_position_surrogate
                ).mean()
            else:
                critic_gae_policy_loss = -(
                    boundary_critic_advantages * log_prob
                ).mean()
            boundary_active_trajectories = (
                boundary_active_trajectories
                | (boundary_critic_advantages.abs() > 0)
            )
        if boundary_active_trajectories.any():
            entropy_bonus = entropy[boundary_active_trajectories].mean()
        else:
            entropy_bonus = entropy.new_zeros(())
        lightning_nll_loss = policy_loss.new_zeros(())
        lightning_nll_action_count = policy_loss.new_zeros(())
        correct_trajectories = torch.zeros_like(
            boundary_active_trajectories,
            dtype=torch.bool,
        )
        if lightning_nll_coef > 0:
            exact_rewards = result.reward_metrics.get("exact")
            if exact_rewards is None:
                raise RuntimeError(
                    "LightningRL correct-trajectory NLL requires exact rewards"
                )
            correct_trajectories = exact_rewards.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            ) > 0.5
            selected = record.position_order.to(
                device=replay_device,
                non_blocking=replay_non_blocking,
            )[:, : record.keep_count]
            selected_log_probs = sampled_token_log_probs.gather(1, selected)
            selected_valid = (
                rollout_batch["labels"].gather(1, selected) != IGNORE_LABEL_ID
            )
            lightning_nll_loss, lightning_nll_action_count = (
                correct_trajectory_token_nll(
                    selected_log_probs,
                    selected_valid,
                    correct_trajectories,
                )
            )
        # Treat critic credit as a redistribution of the existing policy
        # objective, not extra RL weight. GAE mode starts exactly on the
        # baseline gradient; Monte-Carlo Pass@K mode deliberately starts with
        # its fixed 0.5 terminal calibration residual.
        boundary_loss = (
            blend_terminal_and_critic_policy_loss(
                policy_loss,
                critic_gae_policy_loss,
                coefficient=critic_gae_coef,
            )
            + token_exact_coef * token_exact_policy_loss
            + rl_zvp_exact_coef * rl_zvp_policy_loss
            + row_exact_coef * row_exact_policy_loss
            + trajectory_delta_coef * trajectory_delta_policy_loss
            + lightning_nll_coef * lightning_nll_loss
            + lp_reg_coef * lp_reg_loss
            - entropy_coef * entropy_bonus
        ) / num_records
        boundary_loss.backward()

        total_policy_loss += float(policy_loss.detach()) / num_records
        total_token_log_prob += float(token_log_prob.detach().mean()) / num_records
        total_position_log_prob += (
            float(position_log_prob.detach().mean()) / num_records
        )
        total_exact_augmented_action_log_prob += (
            float(exact_augmented_action_log_prob.detach().mean()) / num_records
        )
        total_exact_augmented_behavior_delta_abs += (
            float(exact_augmented_behavior_delta_abs.detach()) / num_records
        )
        total_entropy += float(entropy.detach().mean()) / num_records
        total_lp_reg_loss += float(lp_reg_loss.detach()) / num_records
        total_taco_policy_loss += (
            float(taco_policy_loss.detach()) / num_records
        )
        for key, value in lp_reg_metrics.items():
            lp_reg_metric_totals[key] = lp_reg_metric_totals.get(key, 0.0) + (
                float(value.detach()) / num_records
            )
        for key, value in holder_metrics.items():
            holder_metric_totals[key] = holder_metric_totals.get(key, 0.0) + (
                float(value.detach()) / num_records
            )
        total_token_exact_policy_loss += (
            float(token_exact_policy_loss.detach()) / num_records
        )
        total_rl_zvp_policy_loss += (
            float(rl_zvp_policy_loss.detach()) / num_records
        )
        if rl_zvp_metrics:
            total_rl_zvp_active_action_fraction += float(
                rl_zvp_metrics["rl_zvp_active_action_fraction"].mean()
            ) / num_records
            total_rl_zvp_advantage_abs += float(
                rl_zvp_metrics["rl_zvp_token_advantage_abs"].mean()
            ) / num_records
        total_token_exact_alignment_active_actions += (
            float(token_exact_alignment["active_action_count"].detach())
            / num_records
        )
        total_token_exact_sign_agreement += (
            float(token_exact_alignment["sign_agreement_fraction"].detach())
            / num_records
        )
        total_token_exact_sign_conflict += (
            float(token_exact_alignment["sign_conflict_fraction"].detach())
            / num_records
        )
        total_token_exact_advantage_cosine += (
            float(token_exact_alignment["advantage_cosine"].detach())
            / num_records
        )
        total_row_exact_policy_loss += (
            float(row_exact_policy_loss.detach()) / num_records
        )
        total_trajectory_delta_policy_loss += (
            float(trajectory_delta_policy_loss.detach()) / num_records
        )
        total_critic_gae_policy_loss += (
            float(critic_gae_policy_loss.detach()) / num_records
        )
        total_gdsd_tlc_loss += float(gdsd_tlc_loss.detach()) / num_records
        total_gdsd_score_delta += (
            float(gdsd_score_delta.detach()) / num_records
        )
        total_gdsd_residual += float(gdsd_residual.detach()) / num_records
        total_gdsd_active_fraction += (
            float(gdsd_active_fraction.detach()) / num_records
        )
        total_dpo_loss += float(dpo_loss.detach()) / num_records
        total_dpo_pair_margin += float(dpo_pair_margin.detach()) / num_records
        total_dpo_reward_gap += float(dpo_reward_gap.detach()) / num_records
        total_dpo_pair_count += float(dpo_pair_count.detach()) / num_records
        total_dpo_active_group_fraction += (
            float(dpo_active_group_fraction.detach()) / num_records
        )
        total_token_ratio += float(token_ratio.detach().mean()) / num_records
        total_position_ratio += float(position_ratio.detach().mean()) / num_records
        if psn_importance_cap > 0:
            total_psn_token_log_ratio_abs += (
                float(token_ratio.detach().clamp_min(1e-30).log().abs().mean())
                / num_records
            )
            total_psn_position_log_ratio_abs += (
                float(position_ratio.detach().clamp_min(1e-30).log().abs().mean())
                / num_records
            )
        total_token_clipped_fraction += (
            float(token_clipped.to(torch.float32).mean()) / num_records
        )
        total_position_clipped_fraction += (
            float(position_clipped.to(torch.float32).mean()) / num_records
        )
        total_lightning_nll_loss += (
            float(lightning_nll_loss.detach()) / num_records
        )
        total_lightning_nll_action_count += (
            float(lightning_nll_action_count.detach()) / num_records
        )
        total_lightning_correct_fraction += (
            float(correct_trajectories.to(torch.float32).mean()) / num_records
        )
        latent_loop_policy_loss = -(
            boundary_advantages * latent_loop_token_log_prob
        ).mean()
        total_latent_loop_token_log_prob += (
            float(latent_loop_token_log_prob.detach().mean()) / num_records
        )
        total_latent_loop_policy_loss += (
            float(latent_loop_policy_loss.detach()) / num_records
        )
        if latent_loop_metrics:
            total_latent_loop_count += (
                float(latent_loop_metrics["latent_loop_count"]) / num_records
            )
            total_latent_loop_terminal_weight += (
                float(latent_loop_metrics["latent_loop_terminal_weight"])
                / num_records
            )
        total_rldf_token_log_prob += (
            float(rldf_token_log_prob.detach().mean()) / num_records
        )
        total_rldf_active_row_fraction += (
            float(rldf_active_rows.to(torch.float32).mean()) / num_records
        )
        if rldf_metrics:
            total_rldf_active_token_fraction += float(
                rldf_metrics["rldf_active_token_fraction"].mean()
            ) / num_records
            total_rldf_probability_retained_fraction += float(
                rldf_metrics["rldf_probability_retained_fraction"].mean()
            ) / num_records
            total_rldf_current_action_fallback_fraction += float(
                rldf_metrics["rldf_current_action_fallback_fraction"].mean()
            ) / num_records
            total_rldf_emergency_fallback_fraction += float(
                rldf_metrics["rldf_emergency_fallback_fraction"].mean()
            ) / num_records

    fixed_state_metrics = _fixed_state_branch_backward(
        wrapped_model,
        rollout_batch,
        result,
        coefficient=fixed_state_step_coef,
        token_temperature=token_temperature,
    )
    return {
        "policy_loss": total_policy_loss,
        "token_log_prob": total_token_log_prob,
        "action_weighted_token_log_prob": (
            total_action_weighted_token_log_prob
        ),
        "selected_token_action_count": float(total_selected_token_actions),
        "global_action_token_normalization": float(
            reinforce_token_normalization == "global_action_mean"
        ),
        "position_log_prob": total_position_log_prob,
        "exact_augmented_action_log_prob": (
            total_exact_augmented_action_log_prob
        ),
        "exact_augmented_behavior_delta_abs": (
            total_exact_augmented_behavior_delta_abs
        ),
        "exact_augmented_action_scale": float(exact_augmented_action_scale),
        "exact_augmented_action_scoring": float(
            reinforce_action_score == "exact_augmented"
        ),
        "token_entropy": total_entropy,
        "lp_reg_loss": total_lp_reg_loss,
        **lp_reg_metric_totals,
        "taco_policy_loss": total_taco_policy_loss,
        **taco_metric_totals,
        "token_exact_policy_loss": total_token_exact_policy_loss,
        "rl_zvp_policy_loss": total_rl_zvp_policy_loss,
        "rl_zvp_active_action_fraction": total_rl_zvp_active_action_fraction,
        "rl_zvp_token_advantage_abs": total_rl_zvp_advantage_abs,
        "token_exact_alignment_active_actions": (
            total_token_exact_alignment_active_actions
        ),
        "token_exact_sign_agreement": total_token_exact_sign_agreement,
        "token_exact_sign_conflict": total_token_exact_sign_conflict,
        "token_exact_advantage_cosine": total_token_exact_advantage_cosine,
        "row_exact_policy_loss": total_row_exact_policy_loss,
        "trajectory_delta_policy_loss": total_trajectory_delta_policy_loss,
        "critic_gae_policy_loss": total_critic_gae_policy_loss,
        "gdsd_tlc_loss": total_gdsd_tlc_loss,
        "gdsd_score_delta": total_gdsd_score_delta,
        "gdsd_residual": total_gdsd_residual,
        "gdsd_active_fraction": total_gdsd_active_fraction,
        "dpo_loss": total_dpo_loss,
        "dpo_pair_margin": total_dpo_pair_margin,
        "dpo_reward_gap": total_dpo_reward_gap,
        "dpo_pair_count": total_dpo_pair_count,
        "dpo_active_group_fraction": total_dpo_active_group_fraction,
        "token_ratio": total_token_ratio,
        "position_ratio": total_position_ratio,
        "psn_token_log_ratio_abs": total_psn_token_log_ratio_abs,
        "psn_position_log_ratio_abs": total_psn_position_log_ratio_abs,
        "token_clipped_fraction": total_token_clipped_fraction,
        "position_clipped_fraction": total_position_clipped_fraction,
        **holder_metric_totals,
        "lightning_nll_loss": total_lightning_nll_loss,
        "lightning_nll_action_count": total_lightning_nll_action_count,
        "lightning_correct_fraction": total_lightning_correct_fraction,
        "latent_loop_token_log_prob": total_latent_loop_token_log_prob,
        "latent_loop_policy_loss": total_latent_loop_policy_loss,
        "latent_loop_count": total_latent_loop_count,
        "latent_loop_terminal_weight": total_latent_loop_terminal_weight,
        "rldf_token_log_prob": total_rldf_token_log_prob,
        "rldf_active_row_fraction": total_rldf_active_row_fraction,
        "rldf_active_token_fraction": total_rldf_active_token_fraction,
        "rldf_probability_retained_fraction": (
            total_rldf_probability_retained_fraction
        ),
        "rldf_current_action_fallback_fraction": (
            total_rldf_current_action_fallback_fraction
        ),
        "rldf_emergency_fallback_fraction": (
            total_rldf_emergency_fallback_fraction
        ),
        **fixed_state_metrics,
    }


def _clean_input_denoising_training_batch(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Supply an exact-clean, zero-auxiliary endpoint for conjoint models.

    Policy rollouts and boundary replay already use clean inputs without the
    input-reconstruction objective.  The stabilizing SFT branch, however, runs
    the full model in training mode, where a conjoint architecture requires
    explicit corruption controls.  Return a shallow batch copy with a zero
    corruption mask and zero auxiliary scale so the same SFT coefficient can
    be used for conjoint and ordinary DRM sources without changing inference.
    """

    base = _base_model(wrapped_model)
    if not bool(getattr(base.config, "input_denoising", False)):
        return prompt_batch
    clean_inputs = prompt_batch["inputs"]
    batch_size = clean_inputs.shape[0]
    clean_batch = dict(prompt_batch)
    clean_batch.update(
        {
            "clean_inputs": clean_inputs,
            "input_corruption_mask": torch.zeros_like(
                clean_inputs, dtype=torch.bool
            ),
            "input_timesteps": torch.zeros(
                batch_size, device=clean_inputs.device, dtype=torch.float32
            ),
            "input_denoising_aux_scale": torch.zeros(
                batch_size, device=clean_inputs.device, dtype=torch.float32
            ),
            "input_denoising_effective_clean_probability": torch.ones(
                batch_size, device=clean_inputs.device, dtype=torch.float32
            ),
        }
    )
    return clean_batch


def _supervised_backward(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    coefficient: float,
) -> Dict[str, float]:
    if coefficient <= 0:
        return {"sft_loss": 0.0}
    wrapped_model.train()
    training_batch = _clean_input_denoising_training_batch(
        wrapped_model, prompt_batch
    )
    # A zero auxiliary coefficient still creates explicit zero gradients for
    # the adapter. AdamW would then weight-decay those parameters even though
    # conjoint post-TTT RL is intentionally clean and never deploys the
    # adapter. Temporarily freezing only this training-side module leaves its
    # checkpoint tensors bitwise unchanged while the shared DRM receives the
    # ordinary clean-input SFT gradient.
    base = _base_model(wrapped_model)
    input_denoiser = getattr(getattr(base, "core", None), "input_denoiser", None)
    frozen_parameters: list[tuple[nn.Parameter, bool]] = []
    if input_denoiser is not None:
        frozen_parameters = [
            (parameter, parameter.requires_grad)
            for parameter in input_denoiser.parameters()
        ]
        for parameter, _ in frozen_parameters:
            parameter.requires_grad_(False)
    try:
        with torch.device(training_batch["inputs"].device):
            carry = wrapped_model.initial_carry(training_batch)  # type: ignore[attr-defined]
        _, loss, metrics, _, _ = wrapped_model(
            carry=carry,
            batch=training_batch,
            return_keys=[],
        )
        normalized = loss / training_batch["inputs"].shape[0]
        (coefficient * normalized).backward()
    finally:
        for parameter, requires_grad in frozen_parameters:
            parameter.requires_grad_(requires_grad)
    return {
        "sft_loss": float(normalized.detach()),
        "sft_lm_loss": float(
            metrics["lm_loss"].detach() / training_batch["inputs"].shape[0]
        ),
    }


def _batch_stream(loader: Iterator) -> Iterator:
    while True:
        yielded = False
        for item in loader:
            yielded = True
            yield item
        if not yielded:
            raise RuntimeError("training dataloader yielded no full batch")


def _algorithm_name(args: argparse.Namespace) -> str:
    if args.tree_objective != "none":
        if (
            args.tree_objective == "bottom_up"
            and getattr(args, "tree_self_distill_lambda_max", 0.0) > 0
        ):
            return (
                "d-TreeRPO-inspired bottom-up tree policy optimization with "
                "time-scheduled positive-sibling self-distillation"
            )
        return {
            "terminal": "shared-prefix terminal-return tree policy optimization",
            "bottom_up": "shared-prefix bottom-up tree policy optimization",
            "tmpo": "shared-prefix Softmax-TB trajectory matching",
        }[args.tree_objective]
    if getattr(args, "latent_loop_credit_coef", 0.0) > 0:
        return "RLTT-inspired inner-recurrence trajectory policy optimization"
    if getattr(args, "psn_importance_cap", 0.0) > 0:
        if getattr(args, "rollout_parameter_noise_relative_std", 0.0) > 0:
            return "PSN-inspired noisy-sampler clean-learner GRPO with truncated IS"
        return "clean-sampler truncated-IS GRPO control"
    if (
        getattr(args, "lp_reg_coef", 0.0) > 0
        and getattr(args, "taco_coef", 0.0) > 0
    ):
        return "combined Lp-Reg and TACO tail-calibrated GRPO"
    if getattr(args, "taco_coef", 0.0) > 0:
        return "TACO positive-tail credit-calibrated GRPO"
    if getattr(args, "lp_reg_coef", 0.0) > 0:
        return "Lp-Reg selective low-probability support-preserving GRPO"
    if getattr(args, "pass_at_k_exact_coef", 0.0) > 0:
        if float(args.pass_at_k_exact_coef) == 1.0:
            return f"direct Pass@{args.pass_at_k} exact-verifier policy optimization"
        return (
            f"blended direct Pass@{args.pass_at_k} exact-verifier and "
            "shaped-reward policy optimization"
        )
    if getattr(args, "binary_sign_exact_coef", 0.0) > 0:
        if float(args.binary_sign_exact_coef) == 1.0:
            return "fixed-baseline binary Sign exact-verifier policy optimization"
        return (
            "blended fixed-baseline binary Sign exact-verifier and "
            "shaped-reward policy optimization"
        )
    if getattr(args, "rl_zvp_exact_coef", 0.0) > 0:
        if float(args.rl_zvp_exact_coef) == 1.0:
            return "RL-ZVP entropy-guided zero-variance exact policy optimization"
        return (
            "blended RL-ZVP entropy-guided exact and shaped-reward policy "
            "optimization"
        )
    if getattr(args, "lightning_decoupled_rewards", False):
        return (
            "LightningRL-inspired decoupled exact/dense reward GRPO with "
            "correct-trajectory token NLL anchoring"
        )
    if getattr(args, "pmpo_ess_clip_threshold", None) is not None:
        return "PMPO clip-aware ESS-matched multi-epoch policy optimization"
    if getattr(args, "apmpo_gamma", None) is not None:
        return (
            "APMPO adaptive power-mean multi-epoch policy optimization"
            + (
                " with feedback-adaptive clipping"
                if getattr(args, "apmpo_fac", False)
                else ""
            )
        )
    if getattr(args, "holder_p_start", None) is not None:
        return (
            "HolderPO per-cell power-mean multi-epoch policy optimization"
        )
    if (
        getattr(args, "critic_gae_coef", 0.0) > 0
        and getattr(args, "critic_credit_mode", "gae_shaped") == "passk_mc_exact"
    ):
        return "Monte-Carlo Pass@K exact prefix-critic policy optimization"
    if (
        getattr(args, "stepwise_advantage_coef", 0.0) > 0
        and getattr(args, "stepwise_credit_mode", "terminal_delta")
        == "papo_one_shot"
    ):
        if (
            getattr(args, "gradient_boundary_selection", "uniform")
            == "papo_entropy_weighted"
        ):
            return (
                "PAPO-inspired sampled one-step process reward with "
                "batch-shared entropy-guided historical replay"
            )
        return "PAPO-inspired sampled one-step process-reward ablation"
    if getattr(args, "view_credit_mode", "generalized") == "transform_pooled":
        if getattr(args, "view_pool_normalization", "group_std") == "center_only":
            return "TA-GRPO-inspired symmetry-pooled center-only Dr. GRPO"
        return "TA-GRPO-inspired symmetry-pooled GRPO"
    if getattr(args, "rollout_position_order", "sampled") == "raster":
        return "JustGRPO-inspired fixed-raster exploration GRPO"
    if (
        getattr(args, "stepwise_advantage_coef", 0.0) > 0
        and getattr(args, "stepwise_credit_mode", "terminal_delta")
        == "turning_point_one_shot"
    ):
        return "TP-GRPO-inspired retained-boundary one-shot process credit"
    if (
        getattr(args, "stepwise_advantage_coef", 0.0) > 0
        and getattr(args, "stepwise_credit_mode", "terminal_delta")
        == "adjacent_one_shot"
    ):
        return "adjacent retained-boundary one-shot process credit control"
    if (
        getattr(args, "stepwise_advantage_coef", 0.0) > 0
        and getattr(args, "stepwise_credit_mode", "terminal_delta")
        == "joint_adjacent_one_shot"
    ):
        return (
            "Stepwise-Flow-GRPO-inspired jointly normalized one-shot "
            "denoising gains"
        )
    if getattr(args, "denoising_process_reward_coef", 0.0) > 0:
        return "exact-gated denoising process reward shaped group-relative REINFORCE"
    if args.fixed_state_step_coef > 0:
        return "DiSPO-style fixed-state branch credit with terminal REINFORCE"
    if args.token_objective == "dopsd":
        verifier = getattr(args, "dopsd_verifier", "exact")
        return {
            "exact": "verified trajectory-derived on-policy self-distillation",
            "cell_validity": (
                "soft-verified trajectory-derived on-policy self-distillation"
            ),
            "none": "unverified trajectory-derived on-policy self-distillation",
        }[verifier]
    names = {
        "gdsd_tlc": "GDSD-TLC adaptation with mask-aware position REINFORCE",
        "sdrl": (
            "joint exact-reward policy optimization and verified trajectory "
            "self-distillation"
        ),
        "topd": (
            "trace-based on-policy distillation with a frozen stronger DRM teacher"
        ),
        "dtm": "variance-controlled categorical Discrete Tilt Matching adaptation",
        "grow": (
            "signed advantage-weighted categorical denoising with "
            "frozen-reference KL"
        ),
        "dga": "energy-ranked weighted diffusion Gibbs alignment",
        "trafl": "reference-anchored trajectory flow balancing",
        "rspo": "fixed-reference relative score policy optimization",
        "pairwise_dpo": "behavior-referenced pairwise trajectory DPO",
        "slim_grpo": (
            "SLIM-RL cached-behavior minibatch quadrature policy optimization"
        ),
        "espo": "ESPO clipped sequence-ELBO policy optimization",
        "wd1": "wd1 ratio-free weighted diffusion policy optimization",
        "wd1_stepwise": "wd1++ denoising-stepwise weighted policy optimization",
        "gempo": "GeMPO signed-linear measure matching policy optimization",
        "spg": "SPG sandwiched terminal-grid diffusion policy optimization",
    }
    if args.token_objective in names:
        return names[args.token_objective]
    if args.token_objective == "udm_grpo":
        return (
            "DiPOD-stabilized forward-reconstructed final-action group-relative "
            "policy optimization"
            if args.on_policy_elbo_coef > 0
            else "forward-reconstructed final-action group-relative policy optimization"
        )
    if getattr(args, "rldf_coef", 0.0) > 0:
        return (
            "RLDF-inspired clipped final-clean recurrent-state replay with "
            "sampled position REINFORCE"
        )
    if args.continuous_time_rtg_coef > 0:
        return "continuous-time group-and-time normalized reward-to-go"
    if (
        getattr(args, "reinforce_token_normalization", "boundary_mean")
        == "global_action_mean"
    ):
        return "DiPO-inspired globally token-action-normalized REINFORCE"
    if getattr(args, "reinforce_action_score", "normalized") == "exact_augmented":
        return "exact augmented-action trajectory REINFORCE"
    if args.policy_epochs > 1:
        return "mask-aware GSPO"
    return "mask-aware group-relative REINFORCE"


def _write_run_metadata(
    args: argparse.Namespace,
    config: PretrainConfig,
) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "all_config.yaml").write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=True),
        encoding="utf-8",
    )
    metadata = {
        "algorithm": _algorithm_name(args),
        "exact_reward_mode": args.exact_reward_mode,
        "decoded_exact_bonus_weight": args.decoded_exact_bonus_weight,
        "exact_reward_semantics": (
            "evaluator_maximum_color_rectangle_at_augmented_output_origin"
            if args.exact_reward_mode == "decoded"
            else (
                "evaluator_decoded_exact_and_zero_outside_color_emissions"
                if args.exact_reward_mode == "strict"
                else "historical_target_content_match_ignoring_padded_canvas"
            )
        ),
        "source_config": args.source_config,
        "load_checkpoint": args.load_checkpoint,
        "data_path": args.data_path,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "optimizer": config.optimizer,
        "group_size": args.group_size,
        "augmentation_views": args.augmentation_views,
        "augmentation_view_mode": args.augmentation_view_mode,
        "view_credit_mode": args.view_credit_mode,
        "view_pool_normalization": args.view_pool_normalization,
        "transform_pooling_scope": (
            "joint_advantage_normalization_across_transformed_views"
            if args.view_credit_mode == "transform_pooled"
            else None
        ),
        "ta_grpo_original_prompt_ratio_anchoring": False,
        "ta_grpo_equation_coverage": (
            "equation_3_joint_advantages_only"
            if args.view_credit_mode == "transform_pooled"
            else "not_applicable"
        ),
        "generalization_minimum_weight": args.generalization_minimum_weight,
        "generalization_consistency_weight": args.generalization_consistency_weight,
        "generalization_advantage_coef": args.generalization_advantage_coef,
        "local_advantage_coef": args.local_advantage_coef,
        "lightning_decoupled_rewards": args.lightning_decoupled_rewards,
        "lightning_reward_channels": ["exact", "dense_shape_cell_invalid"],
        "lightning_final_batch_normalization": True,
        "lightning_nll_coef": args.lightning_nll_coef,
        "lightning_nll_target": "selected_valid_tokens_on_exact_rollouts",
        "lp_reg_coef": args.lp_reg_coef,
        "lp_reg_percentile": args.lp_reg_percentile,
        "lp_reg_min_p_ratio": args.lp_reg_min_p_ratio,
        "lp_reg_proxy": "stopped_current_policy_min_p_renormalization",
        "lp_reg_scope": "selected_negative_advantage_token_actions",
        "lp_reg_kl_direction": "forward_proxy_to_policy",
        "taco_diagnostics": args.taco_diagnostics,
        "taco_coef": args.taco_coef,
        "taco_alpha": args.taco_alpha,
        "taco_suppression": args.taco_suppression,
        "pass_at_k": args.pass_at_k,
        "pass_at_k_exact_coef": args.pass_at_k_exact_coef,
        "pass_at_k_reward": "binary_exact_grid_verifier",
        "pass_at_k_estimator": "direct_asymmetric_grpo_k_leave_one_out",
        "binary_sign_exact_coef": args.binary_sign_exact_coef,
        "binary_sign_reward": "binary_exact_grid_verifier",
        "binary_sign_estimator": "fixed_reward_baseline_0.5_wrong_minus1_correct_plus1",
        "rl_zvp_exact_coef": args.rl_zvp_exact_coef,
        "rl_zvp_alpha": args.rl_zvp_alpha,
        "rl_zvp_reward": "binary_exact_grid_verifier",
        "rl_zvp_estimator": (
            "mixed_group_exact_grpo_else_entropy_guided_token_advantage"
        ),
        "rl_zvp_entropy_scope": (
            "valid_selected_token_actions_across_retained_denoising_boundaries"
        ),
        "rldf_coef": args.rldf_coef,
        "rldf_probability_threshold": args.rldf_probability_threshold,
        "rldf_sampling_temperature": args.rldf_sampling_temperature,
        "rldf_target": "sampled_final_clean_grid_from_recorded_recurrent_state",
        "rldf_boundary_sampling": (
            "batch_shared_gumbel_top_k_over_sampled_action_surprisal"
        ),
        "rldf_position_policy": "retained_sampled_plackett_luce_reinforce",
        "rldf_paper_fidelity": (
            "inspired_nonmonotonic_drm_adaptation_not_masked_ctmc_exact"
        ),
        "papo_entropy_alpha": args.papo_entropy_alpha,
        "papo_historical_state_sampling": (
            "gumbel_top_k_with_weights_mean_masked_token_entropy_power_alpha"
            if args.gradient_boundary_selection == "papo_entropy_weighted"
            else None
        ),
        "papo_state_sampling_scope": (
            "one_batch_shared_boundary_subset_not_per_rollout"
            if args.gradient_boundary_selection == "papo_entropy_weighted"
            else None
        ),
        "papo_process_reward": (
            "terminal_verifier_plus_scaled_sampled_one_step_verifier"
            if args.stepwise_credit_mode == "papo_one_shot"
            else None
        ),
        "papo_paper_fidelity": (
            "authentic_cached_states_and_sampled_one_step_reward_but_"
            "batch_shared_EHR_approximation"
            if args.stepwise_credit_mode == "papo_one_shot"
            and args.gradient_boundary_selection == "papo_entropy_weighted"
            else None
        ),
        "token_objective": args.token_objective,
        "reinforce_token_normalization": args.reinforce_token_normalization,
        "reinforce_token_normalization_scope": (
            "selected_committed_cells_across_fixed_replay_boundaries"
        ),
        "reinforce_action_score": args.reinforce_action_score,
        "exact_augmented_action_scale": args.exact_augmented_action_scale,
        "tree_objective": args.tree_objective,
        "tree_branch_indices": args.tree_branch_indices,
        "tree_branching_factor": args.tree_branching_factor,
        "tmpo_beta": args.tmpo_beta,
        "tree_path_log_prob_scale": args.tree_path_log_prob_scale,
        "tree_self_distill_lambda_max": args.tree_self_distill_lambda_max,
        "tree_self_distill_gamma": args.tree_self_distill_gamma,
        "tree_self_distill_tau_max": args.tree_self_distill_tau_max,
        "tree_self_distill_tau_beta": args.tree_self_distill_tau_beta,
        "tree_self_distill_target": (
            "positive_local_advantage_weighted_empirical_sibling_tokens_on_"
            "newly_unmasked_cells"
        ),
        "gdsd_psi": args.gdsd_psi,
        "dpo_beta": args.dpo_beta,
        "dpo_min_reward_gap": args.dpo_min_reward_gap,
        "trafl_beta": args.trafl_beta,
        "trafl_hidden_size": args.trafl_hidden_size,
        "trafl_head_learning_rate": args.trafl_head_learning_rate,
        "trafl_mask_samples": args.trafl_mask_samples,
        "trafl_mask_domain": "sampled_nonpad_including_arc_eos",
        "trafl_mask_count_support": "1_to_completion_length_minus_1",
        "trafl_reference": "frozen_exact_source_model",
        "rspo_feedback_scale": args.rspo_feedback_scale,
        "rspo_mask_samples": args.rspo_mask_samples,
        "rspo_mask_domain": "sampled_nonpad_including_arc_eos",
        "rspo_mask_count_support": "1_to_completion_length_minus_1",
        "rspo_reference": "frozen_exact_source_model",
        "udm_mask_samples": args.udm_mask_samples,
        "udm_timestep_region": args.udm_timestep_region,
        "udm_action": "final_sampled_clean_grid",
        "udm_state_source": "forward_masking_of_final_sample",
        "udm_reference_kl": "omitted_in_bounded_arc_pilot",
        "udm_score_temperature": 1.0,
        "spg_eubo_beta": args.spg_eubo_beta,
        "spg_mixture_weight": args.spg_mixture_weight,
        "spg_positive_bound": "forward_reconstruction_elbo",
        "spg_negative_bound": "eubo_elbo_mixture",
        "spg_mask_probability": "exact_scheduler_bernoulli_probability",
        "spg_time_weight": "normalized_discrete_mask_schedule_increment",
        "spg_block_mask_adaptation": "uniform_spatial_forward_masks_not_text_blocks",
        "spg_gradient_replay": "exact_first_order_two_pass_bounded_memory",
        "espo_iterations": args.espo_iterations,
        "espo_mask_samples": args.espo_mask_samples,
        "espo_kl_coef": args.espo_kl_coef,
        "espo_clip_low": args.espo_clip_low,
        "espo_clip_high": args.espo_clip_high,
        "espo_surrogate_mode": args.espo_surrogate_mode,
        "stable_drl_log_clip": args.stable_drl_log_clip,
        "espo_action": "entire_sampled_arc_completion_as_one_sequence",
        "espo_score": "mc_forward_corruption_elbo_per_clean_token",
        "espo_advantage": "leave_one_out_reward_without_std_normalization",
        "espo_reference": "frozen_exact_source_model",
        "espo_kl_estimator": "k2_half_squared_sequence_elbo_delta",
        "espo_gradient_replay": "exact_first_order_two_pass_bounded_memory",
        "espo_rng_seed": args.seed + 9_000_003,
        "wd1_temperature": args.wd1_temperature,
        "wd1_weight_normalization": args.wd1_weight_normalization,
        "wd1_mask_samples": args.wd1_mask_samples,
        "wd1_positive_weight": "softmax_centered_reward",
        "wd1_negative_weight": "softmax_negative_centered_reward",
        "wd1_policy_ratio": "none",
        "wd1_sequence_score": "length_normalized_current_policy_log_likelihood",
        "wd1_reference_policy": "none_beta_zero_reported_best_setting",
        "wd1_official_repository_commit": "1a2e254fa8d258822a63942fd7eac680100b1789",
        "wd1_stepwise_state": (
            "uniformly_sampled_native_drm_boundary_full_token_proposal"
            if args.token_objective == "wd1_stepwise"
            else None
        ),
        "gempo_temperature": args.gempo_temperature,
        "gempo_negative_floor": args.gempo_negative_floor,
        "gempo_normalization": "per_prompt_unit_signed_mass",
        "gempo_weight_function": "max((reward-nu)/lambda,negative_floor)",
        "slim_quadrature_nodes": args.slim_quadrature_nodes,
        "slim_quadrature_rule": "gauss_legendre_on_unit_diffusion_interval",
        "slim_advantage": "unnormalized_within_group_centered_reward",
        "slim_kl_coef": args.slim_kl_coef,
        "slim_kl_estimator": "k3",
        "slim_minibatch_size": args.slim_minibatch_size,
        "slim_update_partitioning": "sequential_rollout_row_minibatches",
        "slim_behavior_score_refresh": "complete_rollout_batch_before_any_update",
        "slim_ratio_at_gradient_evaluation": "one_for_first_minibatch_then_behavior_referenced",
        "slim_clip_and_k3_first_order_activity": "active_after_first_minibatch",
        "slim_released_minibatch_fidelity": True,
        "slim_checkpoint_step_unit": "rollout_batches",
        "slim_optimizer_update_metric": "train/optimizer_updates",
        "slim_rollout_decoder": (
            "scheduled_drm_stepmerge"
            if args.rollout_remasking == "scheduled"
            else (
                "tau_budget_with_scheduled_floor"
                if args.tau_progress_floor
                else "tau_budget_strict_paper_rule"
            )
        ),
        "slim_rollout_token": (
            "temperature_sample_with_scheduled_position_order"
            if args.rollout_remasking == "scheduled"
            else "temperature_sample_ranked_by_sampled_token_probability"
        ),
        "slim_empty_arc_mask_policy": "uniform_one_eligible_cell_fallback",
        "slim_rng_seed": args.seed + 8_000_003,
        "on_policy_elbo_coef": args.on_policy_elbo_coef,
        "on_policy_elbo_mask_samples": args.on_policy_elbo_mask_samples,
        "on_policy_elbo_timestep_region": args.on_policy_elbo_timestep_region,
        "on_policy_elbo_target": "current_on_policy_sampled_final_grid",
        "on_policy_elbo_advantage_weighting": "none",
        "on_policy_elbo_reference_refresh": "every_rollout_batch",
        "on_policy_elbo_rng_seed": args.seed + 6_000_003,
        "dopsd_coef": args.dopsd_coef,
        "dopsd_mask_threshold": args.dopsd_mask_threshold,
        "dopsd_jsd_beta": args.dopsd_jsd_beta,
        "dopsd_teacher_horizon": "all_strictly_later_states_where_cell_is_masked",
        "dopsd_endpoint_fallback": False,
        "dopsd_verifier": (
            "exact_support_output"
            if args.dopsd_verifier == "exact"
            else (
                "squared_cell_accuracy_times_spatial_validity"
                if args.dopsd_verifier == "cell_validity"
                else "none_all_eligible_support_rows"
            )
        ),
        "dopsd_teacher_gradient": "stopped",
        "dopsd_rng_seed": args.seed + 7_000_003,
        "topd_teacher_config": getattr(args, "topd_teacher_config", None),
        "topd_teacher_checkpoint": getattr(
            args, "topd_teacher_checkpoint", None
        ),
        "topd_coef": getattr(args, "topd_coef", 0.0),
        "topd_state_source": "current_student_native_denoising_trajectory",
        "topd_teacher_state": (
            "frozen_teacher_forced_along_student_partial_grid_trace_with_"
            "teacher_owned_recurrent_latents"
        ),
        "topd_trace_alignment": (
            "accepted_sampled_token_equals_student_final_response_token"
        ),
        "topd_objective": (
            "exact_full_vocabulary_reverse_kl"
            if args.topd_divergence_mode == "full_vocab"
            else "sampled_token_reverse_kl_score_function_estimator"
        ),
        "topd_divergence_mode": args.topd_divergence_mode,
        "topd_normalization": "mean_retained_positions_per_step_then_sum_steps",
        "topd_reward_or_labels_used_for_credit": False,
        "rollout_inference_steps": int(
            config.arch.diffusion_num_inference_steps
        ),
        "dga_energy_hidden_size": args.dga_energy_hidden_size,
        "dga_energy_learning_rate": args.dga_energy_learning_rate,
        "dga_energy_epochs": args.dga_energy_epochs,
        "dga_energy_beta": args.dga_energy_beta,
        "dga_min_reward_gap": args.dga_min_reward_gap,
        "dga_temperature": args.dga_temperature,
        "dga_weight_clip_factor": args.dga_weight_clip_factor,
        "dga_kl_coef": args.dga_kl_coef,
        "dga_mask_samples": args.dga_mask_samples,
        "dga_weight_source": args.dga_weight_source,
        "dga_timestep_region": "uniform",
        "dga_energy_features": "clean_completion_recurrent_state_label_free",
        "dga_reference": "frozen_exact_source_model",
        "dga_reference_update": "none_frozen_for_complete_run",
        "dga_temperature_schedule": "fixed_prespecified",
        "dga_candidate_estimator": "full_group_weighted_expectation",
        "dga_deployment_head": False,
        "grow_reference_kl_coef": args.grow_reference_kl_coef,
        "grow_mask_samples": args.grow_mask_samples,
        "grow_timestep_region": "uniform",
        "grow_weight": "signed_group_normalized_advantage",
        "grow_reference": "frozen_exact_source_model",
        "grow_reference_update": "none_frozen_for_complete_run",
        "grow_anchor_adaptation": (
            "categorical_same_state_kl_not_continuous_wasserstein2"
        ),
        "dtm_tilt_increment": args.dtm_tilt_increment,
        "dtm_phase_steps": args.dtm_phase_steps,
        "dtm_phase_count": (
            args.steps // args.dtm_phase_steps
            if args.token_objective == "dtm"
            and getattr(
                args,
                "dtm_reference_update",
                "phase_boundary_ema_promotion",
            )
            == "phase_boundary_ema_promotion"
            else (1 if args.token_objective == "dtm" else None)
        ),
        "dtm_total_tilt": (
            args.dtm_tilt_increment * (args.steps // args.dtm_phase_steps)
            if args.token_objective == "dtm"
            and getattr(
                args,
                "dtm_reference_update",
                "phase_boundary_ema_promotion",
            )
            == "phase_boundary_ema_promotion"
            else (args.dtm_tilt_increment if args.token_objective == "dtm" else None)
        ),
        "dtm_ema_decay": args.dtm_ema_decay,
        "dtm_mask_samples": args.dtm_mask_samples,
        "dtm_max_log_weight": args.dtm_max_log_weight,
        "dtm_control_variate": 1.0,
        "dtm_reward_baseline": "within_prompt_rollout_group_mean",
        "dtm_state_source": "uniform_forward_masking_of_fresh_teacher_completion",
        "dtm_reference": (
            "fixed_phase_teacher"
            if getattr(
                args,
                "dtm_reference_update",
                "phase_boundary_ema_promotion",
            )
            == "phase_boundary_ema_promotion"
            else "frozen_exact_source_model"
        ),
        "dtm_reference_update": getattr(
            args,
            "dtm_reference_update",
            "phase_boundary_ema_promotion",
        ),
        "dtm_rollout_buffer": "fresh_teacher_rollouts_each_update",
        "dtm_deployed_sampler_fidelity": (
            "adaptation_nonmonotone_drm_inference_not_ctmc_exact"
        ),
        "token_exact_coef": args.token_exact_coef,
        "latent_loop_credit_coef": args.latent_loop_credit_coef,
        "latent_loop_weighting": args.latent_loop_weighting,
        "latent_loop_progressive_alpha": (
            args.latent_loop_progressive_alpha
        ),
        "latent_loop_semantics": (
            "RLTT_style_shared_lm_head_credit_over_inner_recurrence_"
            "including_terminal_loop"
        ),
        "token_exact_min_cell_accuracy": args.token_exact_min_cell_accuracy,
        "token_exact_anneal_start_fraction": (
            args.token_exact_anneal_start_fraction
        ),
        "token_exact_anneal_end_fraction": args.token_exact_anneal_end_fraction,
        "row_exact_coef": args.row_exact_coef,
        "trajectory_delta_coef": args.trajectory_delta_coef,
        "continuous_time_rtg_coef": args.continuous_time_rtg_coef,
        "continuous_time_running_reward": (
            "adjacent_full_step_committed_grid_potential_difference"
        ),
        "continuous_time_normalization": (
            "running_over_group_and_time_terminal_over_group_per_prompt_view"
        ),
        "continuous_time_reference_kl": "replaced_by_existing_sft_anchor",
        "trajectory_potential_exact_bonus": (
            args.trajectory_potential_exact_bonus
        ),
        "trajectory_potential_incorrect_weight": (
            args.trajectory_potential_incorrect_weight
        ),
        "denoising_progress_coef": args.denoising_progress_coef,
        "denoising_process_reward_coef": args.denoising_process_reward_coef,
        "denoising_process_branches": args.denoising_process_branches,
        "denoising_process_baseline": (
            "within_prompt_view_full_rollout_exact_success_mean"
        ),
        "denoising_process_integration": (
            "outcome_advantage_plus_positive_outcome_gated_process_reward"
        ),
        "stepwise_advantage_coef": args.stepwise_advantage_coef,
        "stepwise_credit_mode": args.stepwise_credit_mode,
        "turning_point_include_initial_aligned": (
            args.turning_point_include_initial_aligned
        ),
        "stepwise_completion_baseline": (
            "cached_behavior-policy_sampled_one_step_fill"
            if args.stepwise_credit_mode == "papo_one_shot"
            else "cached_current-policy_greedy_one_shot_fill_not_full_ode_suffix"
        ),
        "stepwise_latent_progress_diagnostic": (
            "spatial_mean_retained_decode_latent_cosine_to_latest_retained_state"
            if args.stepwise_credit_mode
            in {"adjacent_one_shot", "turning_point_one_shot"}
            else None
        ),
        "fixed_state_step_coef": args.fixed_state_step_coef,
        "fixed_state_branches": args.fixed_state_branches,
        "fixed_state_late_power": args.fixed_state_late_power,
        "fixed_state_source": "https://arxiv.org/abs/2602.06462",
        "fixed_state_sampling": (
            "one_row_local_boundary_per_rollout_with_progress_power_late_bias"
        ),
        "fixed_state_branch_generation": (
            "independent_complete_fills_from_cached_behavior_policy_logits"
        ),
        "fixed_state_gradient_scope": "only_cells_masked_in_selected_state",
        "fixed_state_paper_fidelity": (
            "paper_matched_fixed_state_action_only_estimator_with_z_branches_"
            "and_within_state_mean_advantage"
        ),
        "critic_gae_coef": args.critic_gae_coef,
        "critic_hidden_size": args.critic_hidden_size,
        "critic_learning_rate": args.critic_learning_rate,
        "critic_epochs": args.critic_epochs,
        "critic_gamma": args.critic_gamma,
        "critic_gae_lambda": args.critic_gae_lambda,
        "critic_polyak": args.critic_polyak,
        "critic_credit_mode": args.critic_credit_mode,
        "critic_pass_k": args.critic_pass_k,
        "critic_brier_coef": args.critic_brier_coef,
        "critic_prompt_anchor_coef": args.critic_prompt_anchor_coef,
        "critic_terminal_correction_coef": args.critic_terminal_correction_coef,
        "critic_pass_k_terminal_label": "binary_exact_grid_verifier",
        "critic_pass_k_head_deployed": False,
        "critic_target_update": (
            "none_online_monte_carlo_head"
            if args.critic_credit_mode == "passk_mc_exact"
            else f"polyak_{args.critic_polyak}"
        ),
        "prompt_batch_size": args.prompt_batch_size,
        "token_temperature": args.token_temperature,
        "position_temperature": args.position_temperature,
        "rollout_parameter_noise_relative_std": (
            args.rollout_parameter_noise_relative_std
        ),
        "rollout_parameter_noise_scope": args.rollout_parameter_noise_scope,
        "rollout_parameter_noise_lifecycle": (
            "one_batch_coherent_draw_for_complete_behavior_trajectory_then_"
            "explicitly_cleared_before_clean_learner_replay"
            if args.psn_importance_cap > 0
            else "disabled"
        ),
        "psn_importance_cap": args.psn_importance_cap,
        "psn_importance_estimator": (
            "separate_length_normalized_token_and_position_upper_truncated_IS"
            if args.psn_importance_cap > 0
            else "disabled"
        ),
        "rollout_remasking": args.rollout_remasking,
        "rollout_position_order": args.rollout_position_order,
        "rollout_position_policy": (
            "deterministic_row_major_prefix_no_position_likelihood"
            if args.rollout_position_order == "raster"
            else "sampled_plackett_luce"
        ),
        "tau_threshold": args.tau_threshold,
        "tau_budget_multiplier": args.tau_budget_multiplier,
        "tau_progress_floor": args.tau_progress_floor,
        "gradient_boundaries": args.gradient_boundaries,
        "gradient_boundary_selection": args.gradient_boundary_selection,
        "boundary_generator_seed": args.seed + 5_000_003,
        "policy_epochs": args.policy_epochs,
        "gspo_clip_low": args.gspo_clip_low,
        "gspo_clip_high": args.gspo_clip_high,
        "holder_p_start": args.holder_p_start,
        "holder_p_end": args.holder_p_end,
        "holder_p_schedule": args.holder_p_schedule,
        "holder_p_switch_fraction": args.holder_p_switch_fraction,
        "holder_aggregation": (
            "per_selected_cell_power_mean_with_sequence_clipping"
            if args.holder_p_start is not None
            else None
        ),
        "holder_schedule": (
            (
                "two_stage_over_rollout_batches"
                if args.holder_p_schedule == "two_stage"
                else "linear_over_rollout_batches"
            )
            if args.holder_p_start is not None
            else None
        ),
        "apmpo_gamma": args.apmpo_gamma,
        "apmpo_fac": args.apmpo_fac,
        "apmpo_delta": args.apmpo_delta,
        "apmpo_clip_min": args.apmpo_clip_min,
        "apmpo_clip_max": args.apmpo_clip_max,
        "apmpo_reward_source": (
            "evaluator_decoded_exact_binary_batch_mean"
            if args.apmpo_gamma is not None
            else None
        ),
        "apmpo_token_estimator": (
            "per_action_clipped_advantage_power_mean_sign_restored"
            if args.apmpo_gamma is not None
            else None
        ),
        "apmpo_position_estimator": (
            "existing_length_normalized_gspo_control"
            if args.apmpo_gamma is not None
            else None
        ),
        "pmpo_ess_clip_threshold": args.pmpo_ess_clip_threshold,
        "pmpo_log_clip": args.pmpo_log_clip,
        "pmpo_p_min": args.pmpo_p_min,
        "pmpo_p_max": args.pmpo_p_max,
        "pmpo_bisection_steps": args.pmpo_bisection_steps,
        "pmpo_token_estimator": (
            "per_rollout_clip_aware_ess_matched_sign_clipped_power_mean"
            if args.pmpo_ess_clip_threshold is not None
            else None
        ),
        "pmpo_position_estimator": (
            "existing_length_normalized_gspo_control"
            if args.pmpo_ess_clip_threshold is not None
            else None
        ),
        "position_coef": args.position_coef,
        "entropy_coef": args.entropy_coef,
        "sft_coef": args.sft_coef,
        "max_grad_norm": args.max_grad_norm,
        "checkpoint_interval": args.checkpoint_interval,
        "checkpoint_keep": args.checkpoint_keep,
        "wandb_project": args.wandb_project,
        "wandb_mode": args.wandb_mode,
        "seed": args.seed,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (output_dir / "rl_run.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _save_critic_checkpoint(
    args: argparse.Namespace,
    critic: PathStateCritic,
    target_critic: PathStateCritic,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
) -> None:
    """Save the training-only critic separately from deployable DRM weights."""
    output_dir = Path(args.output_dir)
    destination = output_dir / f"critic_step_{step}.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "critic": critic.state_dict(),
            "target_critic": target_critic.state_dict(),
            "optimizer": optimizer.state_dict(),
            "input_dim": critic.network[0].normalized_shape[0],
            "hidden_dim": args.critic_hidden_size,
            "credit_mode": args.critic_credit_mode,
            "pass_k": args.critic_pass_k,
            "brier_coef": args.critic_brier_coef,
            "prompt_anchor_coef": args.critic_prompt_anchor_coef,
            "terminal_correction_coef": args.critic_terminal_correction_coef,
        },
        temporary,
    )
    os.replace(temporary, destination)
    checkpoints = sorted(
        output_dir.glob("critic_step_*.pt"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    for stale in checkpoints[: -args.checkpoint_keep]:
        stale.unlink()


def _save_trafl_checkpoint(
    args: argparse.Namespace,
    normalizer: TrajectoryFlowNormalizer,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
) -> None:
    """Save the training-only TraFL partition head beside deployable weights."""
    output_dir = Path(args.output_dir)
    destination = output_dir / f"trafl_step_{step}.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "normalizer": normalizer.state_dict(),
            "optimizer": optimizer.state_dict(),
            "input_dim": int(normalizer.network[0].normalized_shape[0]),
            "hidden_dim": args.trafl_hidden_size,
            "beta": args.trafl_beta,
            "mask_samples": args.trafl_mask_samples,
            "mask_domain": "sampled_nonpad_including_arc_eos",
            "mask_count_support": "1_to_completion_length_minus_1",
            "reference": "frozen_exact_source_model",
        },
        temporary,
    )
    os.replace(temporary, destination)
    checkpoints = sorted(
        output_dir.glob("trafl_step_*.pt"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    for stale in checkpoints[: -args.checkpoint_keep]:
        stale.unlink()


def _save_dga_checkpoint(
    args: argparse.Namespace,
    energy_head: TerminalEnergyHead,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
) -> None:
    """Save the training-only DGA energy head beside deployable DRM weights."""

    output_dir = Path(args.output_dir)
    destination = output_dir / f"dga_energy_step_{step}.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "energy_head": energy_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "input_dim": int(energy_head.network[0].normalized_shape[0]),
            "hidden_dim": args.dga_energy_hidden_size,
            "energy_beta": args.dga_energy_beta,
            "temperature": args.dga_temperature,
            "weight_clip_factor": args.dga_weight_clip_factor,
            "kl_coefficient": args.dga_kl_coef,
            "mask_samples": args.dga_mask_samples,
            "deployment_use": "none_training_only",
        },
        temporary,
    )
    os.replace(temporary, destination)
    checkpoints = sorted(
        output_dir.glob("dga_energy_step_*.pt"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    for stale in checkpoints[: -args.checkpoint_keep]:
        stale.unlink()


def _validate_tree_configuration(
    args: argparse.Namespace,
    *,
    inference_steps: int,
) -> None:
    if args.tree_objective == "none":
        return
    if args.tree_branching_factor <= 1:
        raise ValueError("tree branching factor must exceed one")
    if (
        not args.tree_branch_indices
        or args.tree_branch_indices != sorted(set(args.tree_branch_indices))
        or args.tree_branch_indices[0] < 0
        or args.tree_branch_indices[-1] >= inference_steps
    ):
        raise ValueError(
            "tree branch indices must be unique, increasing, and inside the "
            "DRM inference trajectory"
        )
    expected_group_size = args.tree_branching_factor ** len(
        args.tree_branch_indices
    )
    if args.group_size != expected_group_size:
        raise ValueError(
            "tree group size must equal branching_factor ** branch_count "
            f"({expected_group_size})"
        )
    if (
        args.policy_epochs != 1
        or args.augmentation_views != 1
        or args.token_objective != "reinforce"
    ):
        raise ValueError(
            "tree pilots require one policy epoch, one augmentation view, "
            "and the isolated reinforce token path"
        )
    incompatible = (
        getattr(args, "lp_reg_coef", 0.0),
        getattr(args, "taco_coef", 0.0),
        args.token_exact_coef,
        args.row_exact_coef,
        args.trajectory_delta_coef,
        args.continuous_time_rtg_coef,
        args.denoising_progress_coef,
        args.stepwise_advantage_coef,
        args.fixed_state_step_coef,
        args.critic_gae_coef,
    )
    if any(coefficient > 0 for coefficient in incompatible):
        raise ValueError("tree pilots must isolate all other credit auxiliaries")
    if (
        not math.isfinite(args.tmpo_beta)
        or args.tmpo_beta <= 0
        or not math.isfinite(args.tree_path_log_prob_scale)
        or args.tree_path_log_prob_scale <= 0
    ):
        raise ValueError("tree beta and path-log-probability scale must be positive")
    if (
        not math.isfinite(args.tree_self_distill_lambda_max)
        or args.tree_self_distill_lambda_max < 0
        or not math.isfinite(args.tree_self_distill_gamma)
        or args.tree_self_distill_gamma <= 0
        or not math.isfinite(args.tree_self_distill_tau_max)
        or args.tree_self_distill_tau_max <= 0
        or not math.isfinite(args.tree_self_distill_tau_beta)
        or args.tree_self_distill_tau_beta <= 0
    ):
        raise ValueError("tree self-distillation schedule parameters are invalid")
    if (
        args.tree_self_distill_lambda_max > 0
        and args.tree_objective != "bottom_up"
    ):
        raise ValueError("tree self-distillation requires bottom-up tree credit")


def _validate_reinforce_token_normalization(args: argparse.Namespace) -> None:
    """Keep the global-action pilot a single-variable causal ablation."""
    if args.reinforce_token_normalization == "boundary_mean":
        return
    if args.reinforce_token_normalization != "global_action_mean":
        raise ValueError("unknown REINFORCE token normalization")
    if args.token_objective != "reinforce" or args.policy_epochs != 1:
        raise ValueError(
            "global-action REINFORCE token normalization requires the one-epoch "
            "reinforce objective"
        )
    if args.gradient_boundary_selection != "uniform":
        raise ValueError(
            "global-action token normalization requires fixed uniform replay "
            "boundaries; a random self-normalized action denominator is not "
            "the prespecified estimator"
        )
    if args.tree_objective != "none":
        raise ValueError("global-action token normalization does not support trees")
    incompatible = (
        getattr(args, "lp_reg_coef", 0.0),
        getattr(args, "taco_coef", 0.0),
        args.pass_at_k_exact_coef,
        args.binary_sign_exact_coef,
        getattr(args, "rl_zvp_exact_coef", 0.0),
        args.token_exact_coef,
        args.row_exact_coef,
        args.trajectory_delta_coef,
        args.continuous_time_rtg_coef,
        args.denoising_progress_coef,
        args.stepwise_advantage_coef,
        args.fixed_state_step_coef,
        args.critic_gae_coef,
        args.lightning_nll_coef,
    )
    if any(coefficient > 0 for coefficient in incompatible):
        raise ValueError(
            "global-action token normalization must isolate all other "
            "credit-assignment auxiliaries"
        )


def _validate_reinforce_action_score(args: argparse.Namespace) -> None:
    """Keep exact-action replay flat and free of unrelated auxiliaries.

    Fixed-state branch credit is intentionally allowed: the DiSPO arm adds it
    to exact augmented-action replay as its sole treatment.  All other credit
    and regularization auxiliaries remain fail-closed.
    """

    if args.reinforce_action_score == "normalized":
        return
    if args.reinforce_action_score != "exact_augmented":
        raise ValueError("unknown REINFORCE action score")
    if (
        args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.reinforce_token_normalization != "boundary_mean"
    ):
        raise ValueError(
            "exact augmented-action scoring requires one-epoch boundary-mean "
            "REINFORCE"
        )
    if args.gradient_boundary_selection != "uniform" or args.tree_objective != "none":
        raise ValueError(
            "exact augmented-action scoring requires fixed uniform flat replay"
        )
    if args.position_coef != 1.0 or args.entropy_coef != 0.0:
        raise ValueError(
            "exact augmented-action scoring requires position coefficient one "
            "and zero entropy coefficient"
        )
    if (
        not math.isfinite(args.exact_augmented_action_scale)
        or args.exact_augmented_action_scale <= 0
    ):
        raise ValueError("exact augmented-action scale must be finite and positive")
    incompatible = (
        args.pass_at_k_exact_coef,
        args.binary_sign_exact_coef,
        getattr(args, "rl_zvp_exact_coef", 0.0),
        args.token_exact_coef,
        args.row_exact_coef,
        args.trajectory_delta_coef,
        args.continuous_time_rtg_coef,
        args.denoising_progress_coef,
        args.denoising_process_reward_coef,
        args.stepwise_advantage_coef,
        args.critic_gae_coef,
        args.lightning_nll_coef,
        args.lp_reg_coef,
        args.taco_coef,
        args.latent_loop_credit_coef,
        args.on_policy_elbo_coef,
    )
    if any(coefficient > 0 for coefficient in incompatible):
        raise ValueError(
            "exact augmented-action scoring must isolate likelihood accounting "
            "from unrelated credit and regularization auxiliaries"
        )


def _validate_exact_action_replay_metrics(
    metrics: Dict[str, float],
    *,
    action_score: str,
    tolerance: float = 1e-3,
) -> None:
    """Fail before an optimizer update when exact behavior replay drifts."""

    if action_score != "exact_augmented":
        return
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("exact-action replay tolerance must be finite and nonnegative")
    key = "exact_augmented_behavior_delta_abs"
    if key not in metrics:
        raise RuntimeError("exact-action replay did not report behavior fidelity")
    error = float(metrics[key])
    if not math.isfinite(error) or error > tolerance:
        raise RuntimeError(
            "exact-action behavior replay exceeded tolerance before optimizer "
            f"step: error={error!r}, tolerance={tolerance!r}"
        )
    if float(metrics.get("exact_augmented_action_scoring", 0.0)) != 1.0:
        raise RuntimeError("exact-action replay metric did not confirm exact scoring")


def _holder_exponent_for_step(
    *,
    start: float,
    end: float,
    step: int,
    total_steps: int,
    schedule: str = "linear",
    switch_fraction: float = 0.5,
) -> float:
    """Return a rollout-clock Holder exponent for a prespecified schedule."""

    if step < 1 or total_steps < 1 or step > total_steps:
        raise ValueError("Holder schedule step is outside the rollout horizon")
    if schedule == "linear":
        progress = (step - 1) / max(total_steps - 1, 1)
        return start + progress * (end - start)
    if schedule == "two_stage":
        if not 0.0 < switch_fraction < 1.0:
            raise ValueError("two-stage Holder switch fraction must be in (0, 1)")
        switch_step = max(1, min(total_steps, math.ceil(total_steps * switch_fraction)))
        return start if step <= switch_step else end
    raise ValueError(f"unknown Holder schedule: {schedule}")


def _validate_holder_configuration(args: argparse.Namespace) -> None:
    """Require isolated repeated replay for HolderPO or adaptive PMPO."""

    start = args.holder_p_start
    end = args.holder_p_end
    apmpo_gamma = getattr(args, "apmpo_gamma", None)
    pmpo_threshold = getattr(args, "pmpo_ess_clip_threshold", None)
    schedule = getattr(args, "holder_p_schedule", "linear")
    switch_fraction = getattr(args, "holder_p_switch_fraction", 0.5)
    if schedule not in {"linear", "two_stage"}:
        raise ValueError("unknown Holder schedule")
    if not math.isfinite(switch_fraction) or not 0.0 < switch_fraction < 1.0:
        raise ValueError("Holder switch fraction must be finite and in (0, 1)")
    if start is None and end is None and apmpo_gamma is None and pmpo_threshold is None:
        if getattr(args, "apmpo_fac", False):
            raise ValueError("APMPO FAC requires --apmpo-gamma")
        return
    if sum(
        enabled
        for enabled in (
            start is not None or end is not None,
            apmpo_gamma is not None,
            pmpo_threshold is not None,
        )
    ) > 1:
        raise ValueError(
            "Holder, APMPO, and clip-aware PMPO are mutually exclusive"
        )
    if start is None or end is None:
        if apmpo_gamma is None and pmpo_threshold is None:
            raise ValueError("Holder aggregation requires both p-start and p-end")
    elif not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("Holder exponents must be finite")
    if apmpo_gamma is not None:
        if not math.isfinite(apmpo_gamma) or apmpo_gamma < 0:
            raise ValueError("APMPO gamma must be finite and nonnegative")
        apmpo_delta = getattr(args, "apmpo_delta", 1e-6)
        clip_min = getattr(args, "apmpo_clip_min", 1e-4)
        clip_max = getattr(args, "apmpo_clip_max", 4e-4)
        if not math.isfinite(apmpo_delta) or apmpo_delta <= 0:
            raise ValueError("APMPO delta must be finite and positive")
        if (
            not math.isfinite(clip_min)
            or not math.isfinite(clip_max)
            or clip_min < 0
            or clip_max < clip_min
        ):
            raise ValueError("APMPO clip bounds must be finite and ordered")
    if pmpo_threshold is not None:
        log_clip = getattr(args, "pmpo_log_clip", 0.4)
        p_min = getattr(args, "pmpo_p_min", 0.01)
        p_max = getattr(args, "pmpo_p_max", 0.99)
        bisection_steps = getattr(args, "pmpo_bisection_steps", 10)
        if not math.isfinite(pmpo_threshold) or pmpo_threshold < 0:
            raise ValueError("PMPO ESS clip threshold must be finite and nonnegative")
        if not math.isfinite(log_clip) or log_clip <= 0:
            raise ValueError("PMPO log clip must be finite and positive")
        if (
            not math.isfinite(p_min)
            or not math.isfinite(p_max)
            or not 0 < p_min < p_max <= 4
        ):
            raise ValueError("PMPO exponent bounds must satisfy 0 < min < max <= 4")
        if bisection_steps <= 0:
            raise ValueError("PMPO bisection steps must be positive")
    if (
        args.token_objective != "reinforce"
        or args.policy_epochs <= 1
        or args.tree_objective != "none"
        or args.reinforce_token_normalization != "boundary_mean"
    ):
        raise ValueError(
            "Holder/APMPO/PMPO aggregation requires non-tree, multi-epoch, boundary-mean "
            "REINFORCE replay"
        )
    incompatible = (
        args.lp_reg_coef,
        args.taco_coef,
        args.pass_at_k_exact_coef,
        args.binary_sign_exact_coef,
        args.rl_zvp_exact_coef,
        args.rldf_coef,
        args.token_exact_coef,
        args.row_exact_coef,
        args.trajectory_delta_coef,
        args.continuous_time_rtg_coef,
        args.denoising_progress_coef,
        args.denoising_process_reward_coef,
        args.stepwise_advantage_coef,
        args.fixed_state_step_coef,
        args.critic_gae_coef,
        args.lightning_nll_coef,
        args.latent_loop_credit_coef,
    )
    if any(coefficient > 0 for coefficient in incompatible):
        raise ValueError(
            "Holder/APMPO/PMPO aggregation must isolate other policy-credit auxiliaries"
        )


def _validate_rollout_batch_arguments(args: argparse.Namespace) -> None:
    """Allow group-one rollouts only for objectives without relative credit."""

    if args.steps <= 0 or args.prompt_batch_size <= 0 or args.group_size <= 0:
        raise ValueError("steps, prompt batch size, and group size must be positive")
    if args.token_objective in {"topd", "dopsd"}:
        if args.group_size != 1:
            raise ValueError(
                f"{args.token_objective.upper()} uses exactly one on-policy "
                "trajectory per prompt"
            )
    elif args.group_size <= 1:
        raise ValueError("group-relative objectives require group size > 1")


def _validate_psn_configuration(args: argparse.Namespace) -> None:
    """Fail closed around the first noisy-sampler/clean-learner treatment."""

    relative_std = args.rollout_parameter_noise_relative_std
    importance_cap = args.psn_importance_cap
    if (
        not math.isfinite(relative_std)
        or relative_std < 0
        or not math.isfinite(importance_cap)
        or (0 < importance_cap <= 1)
    ):
        raise ValueError("PSN noise scale or importance cap is invalid")
    if relative_std > 0 and importance_cap <= 1:
        raise ValueError("rollout parameter noise requires PSN truncated importance")
    if importance_cap <= 0:
        return
    incompatible_credit = (
        args.pass_at_k_exact_coef,
        args.binary_sign_exact_coef,
        args.rl_zvp_exact_coef,
        args.token_exact_coef,
        args.row_exact_coef,
        args.trajectory_delta_coef,
        args.continuous_time_rtg_coef,
        args.denoising_progress_coef,
        args.denoising_process_reward_coef,
        args.stepwise_advantage_coef,
        args.fixed_state_step_coef,
        args.critic_gae_coef,
        args.lp_reg_coef,
        args.taco_coef,
        args.latent_loop_credit_coef,
        args.on_policy_elbo_coef,
    )
    if (
        args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.reinforce_token_normalization != "boundary_mean"
        or args.tree_objective != "none"
        or args.holder_p_start is not None
        or getattr(args, "apmpo_gamma", None) is not None
        or getattr(args, "pmpo_ess_clip_threshold", None) is not None
        or any(value > 0 for value in incompatible_credit)
    ):
        raise ValueError(
            "PSN pilot requires isolated one-epoch boundary-mean REINFORCE"
        )


def main() -> int:
    args = parse_args()
    _validate_rollout_batch_arguments(args)
    if (
        args.mosc_patch_cells <= 0
        or not math.isfinite(args.mosc_cell_reward_weight)
        or not 0 <= args.mosc_cell_reward_weight <= 1
    ):
        raise ValueError("MOSC patch size or cell reward weight is invalid")
    if args.mosc and (
        args.tree_objective != "none"
        or args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.reinforce_token_normalization != "boundary_mean"
        or args.position_coef != 0
        or args.policy_epochs > 1
        or args.psn_importance_cap > 0
        or args.lightning_decoupled_rewards
        or any(
            coefficient > 0
            for coefficient in (
                args.pass_at_k_exact_coef,
                args.binary_sign_exact_coef,
                args.rl_zvp_exact_coef,
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.denoising_process_reward_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
                args.lp_reg_coef,
                args.taco_coef,
                args.latent_loop_credit_coef,
                args.on_policy_elbo_coef,
            )
        )
    ):
        raise ValueError(
            "MOSC requires isolated one-epoch unclipped boundary-mean REINFORCE "
            "with zero position credit and no other policy-credit objective"
        )
    if args.mosc_mixed_context and (
        not args.mosc
        or not args.mosc_reveal_context
        or args.group_size % 2
    ):
        raise ValueError(
            "mixed MOSC context requires MOSC, revealed context, and an even group"
        )
    if (
        not math.isfinite(args.lp_reg_coef)
        or args.lp_reg_coef < 0
        or not math.isfinite(args.lp_reg_percentile)
        or not 0.0 < args.lp_reg_percentile <= 1.0
        or not math.isfinite(args.lp_reg_min_p_ratio)
        or not 0.0 < args.lp_reg_min_p_ratio < 1.0
    ):
        raise ValueError("Lp-Reg coefficient, percentile, or min-p ratio is invalid")
    if args.lp_reg_coef > 0 and (
        args.token_objective != "reinforce" or args.policy_epochs != 1
    ):
        raise ValueError("Lp-Reg requires one-epoch on-policy REINFORCE replay")
    if (
        not math.isfinite(args.taco_coef)
        or not 0.0 <= args.taco_coef <= 1.0
        or not math.isfinite(args.taco_alpha)
        or not 0.0 < args.taco_alpha < 1.0
        or not math.isfinite(args.taco_suppression)
        or not 0.0 < args.taco_suppression < 1.0
    ):
        raise ValueError("TACO coefficient, alpha, or suppression is invalid")
    if args.taco_coef > 0 and (
        args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.reinforce_token_normalization != "boundary_mean"
    ):
        raise ValueError(
            "TACO requires one-epoch boundary-mean REINFORCE token replay"
        )
    _validate_reinforce_token_normalization(args)
    _validate_reinforce_action_score(args)
    _validate_holder_configuration(args)
    if (
        not 0.0 < args.tau_threshold < 1.0
        or args.tau_budget_multiplier < 1.0
    ):
        raise ValueError("tau rollout threshold or budget multiplier is invalid")
    if (
        args.rollout_remasking == "tau_budget"
        and args.token_objective != "slim_grpo"
    ):
        raise ValueError(
            "tau-budget rollout remasking is isolated to SLIM-GRPO"
        )
    if args.tau_progress_floor and args.rollout_remasking != "tau_budget":
        raise ValueError("tau progress floor requires tau-budget rollout remasking")
    if args.rollout_position_order == "raster" and (
        args.rollout_remasking != "scheduled"
        or args.augmentation_view_mode != "row_aligned"
        or args.tree_objective != "none"
        or args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.position_coef != 0
        or args.pass_at_k_exact_coef != 0
        or args.binary_sign_exact_coef != 0
        or args.rl_zvp_exact_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "fixed-raster exploration requires isolated one-epoch REINFORCE, "
            "scheduled row-aligned views, zero position likelihood, and no "
            "other credit-assignment auxiliaries"
        )
    if args.augmentation_views <= 0:
        raise ValueError("augmentation views must be positive")
    if not math.isfinite(args.lightning_nll_coef) or args.lightning_nll_coef < 0:
        raise ValueError("LightningRL NLL coefficient must be finite and nonnegative")
    if args.lightning_decoupled_rewards and (
        args.tree_objective != "none"
        or args.token_objective != "reinforce"
        or args.pass_at_k_exact_coef != 0
        or args.binary_sign_exact_coef != 0
        or args.rl_zvp_exact_coef != 0
    ):
        raise ValueError(
            "LightningRL decoupled rewards require isolated non-tree REINFORCE "
            "without additional exact-advantage blends"
        )
    if args.lightning_nll_coef > 0 and (
        not args.lightning_decoupled_rewards
        or args.token_objective != "reinforce"
    ):
        raise ValueError(
            "LightningRL correct-trajectory NLL requires decoupled REINFORCE"
        )
    if args.view_credit_mode == "transform_pooled" and (
        args.augmentation_views <= 1
        or args.generalization_advantage_coef != 0
        or args.local_advantage_coef != 1
    ):
        raise ValueError(
            "transform-pooled credit requires multiple views, zero generalized "
            "bundle coefficient, and unit pooled local coefficient"
        )
    if not 1 <= args.pass_at_k <= args.group_size:
        raise ValueError("Pass@K target must be in [1, group size]")
    if (
        not math.isfinite(args.pass_at_k_exact_coef)
        or not 0 <= args.pass_at_k_exact_coef <= 1
    ):
        raise ValueError("Pass@K exact coefficient must be finite and in [0, 1]")
    if args.pass_at_k_exact_coef > 0 and args.tree_objective != "none":
        raise ValueError("Pass@K exact credit is not implemented for tree rollouts")
    if (
        not math.isfinite(args.binary_sign_exact_coef)
        or not 0 <= args.binary_sign_exact_coef <= 1
    ):
        raise ValueError("binary Sign exact coefficient must be finite and in [0, 1]")
    if args.binary_sign_exact_coef > 0 and args.tree_objective != "none":
        raise ValueError("binary Sign exact credit is not implemented for tree rollouts")
    if args.binary_sign_exact_coef > 0 and args.pass_at_k_exact_coef > 0:
        raise ValueError("binary Sign and Pass@K exact credit must be isolated")
    if (
        not math.isfinite(args.rl_zvp_exact_coef)
        or not 0 <= args.rl_zvp_exact_coef <= 1
        or not math.isfinite(args.rl_zvp_alpha)
        or args.rl_zvp_alpha <= 0
    ):
        raise ValueError("RL-ZVP coefficient and alpha must be finite and valid")
    if args.rl_zvp_exact_coef > 0 and (
        args.tree_objective != "none"
        or args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.reinforce_token_normalization != "boundary_mean"
    ):
        raise ValueError(
            "RL-ZVP requires isolated non-tree, one-epoch, boundary-mean REINFORCE"
        )
    if args.rl_zvp_exact_coef > 0 and (
        args.pass_at_k_exact_coef > 0 or args.binary_sign_exact_coef > 0
    ):
        raise ValueError("RL-ZVP, binary Sign, and Pass@K exact credit must be isolated")
    if (
        not math.isfinite(args.rldf_coef)
        or not 0 <= args.rldf_coef <= 1
        or not math.isfinite(args.rldf_probability_threshold)
        or not 0 < args.rldf_probability_threshold < 1
        or not math.isfinite(args.rldf_sampling_temperature)
        or args.rldf_sampling_temperature <= 0
    ):
        raise ValueError("RLDF coefficient, threshold, and temperature are invalid")
    if not math.isfinite(args.papo_entropy_alpha) or args.papo_entropy_alpha < 0:
        raise ValueError("PAPO entropy alpha must be finite and nonnegative")
    if args.rldf_coef > 0 and (
        args.tree_objective != "none"
        or args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.reinforce_token_normalization != "boundary_mean"
        or args.gradient_boundary_selection != "rldf_weighted"
    ):
        raise ValueError(
            "RLDF requires non-tree one-epoch boundary-mean REINFORCE with "
            "rldf_weighted boundary selection"
        )
    if args.rldf_coef > 0 and any(
        coefficient > 0
        for coefficient in (
            args.rl_zvp_exact_coef,
            args.pass_at_k_exact_coef,
            args.binary_sign_exact_coef,
            args.token_exact_coef,
            args.row_exact_coef,
            args.trajectory_delta_coef,
            args.continuous_time_rtg_coef,
            args.denoising_progress_coef,
            args.denoising_process_reward_coef,
            args.stepwise_advantage_coef,
            args.fixed_state_step_coef,
            args.critic_gae_coef,
            args.lp_reg_coef,
            args.taco_coef,
            args.lightning_nll_coef,
            args.latent_loop_credit_coef,
        )
    ):
        raise ValueError("RLDF replay must isolate other policy-credit auxiliaries")
    if args.checkpoint_interval <= 0 or args.checkpoint_keep <= 0:
        raise ValueError("checkpoint interval and keep count must be positive")
    if args.policy_epochs <= 0:
        raise ValueError("policy epochs must be positive")
    _validate_psn_configuration(args)
    if args.slim_minibatch_size <= 0:
        raise ValueError("SLIM minibatch size must be positive")
    if not math.isfinite(args.gdsd_psi) or args.gdsd_psi <= 0:
        raise ValueError("GDSD psi must be finite and positive")
    if not math.isfinite(args.dpo_beta) or args.dpo_beta <= 0:
        raise ValueError("DPO beta must be finite and positive")
    if (
        not math.isfinite(args.dpo_min_reward_gap)
        or args.dpo_min_reward_gap < 0
    ):
        raise ValueError("minimum DPO reward gap must be finite and nonnegative")
    if (
        not math.isfinite(args.trafl_beta)
        or args.trafl_beta <= 0
        or args.trafl_hidden_size <= 0
        or not math.isfinite(args.trafl_head_learning_rate)
        or args.trafl_head_learning_rate <= 0
        or args.trafl_mask_samples <= 0
        or args.trafl_mask_samples % 2
    ):
        raise ValueError(
            "TraFL beta, head dimensions/rate, and positive even mask samples "
            "must be valid"
        )
    if (
        not math.isfinite(args.rspo_feedback_scale)
        or args.rspo_feedback_scale <= 0
        or args.rspo_mask_samples <= 0
        or args.rspo_mask_samples % 2
    ):
        raise ValueError(
            "RSPO feedback scale and positive even mask samples must be valid"
        )
    if args.udm_mask_samples <= 0:
        raise ValueError("UDM-GRPO forward-mask samples must be positive")
    if (
        not math.isfinite(args.spg_eubo_beta)
        or args.spg_eubo_beta <= 0
        or not math.isfinite(args.spg_mixture_weight)
        or not 0 <= args.spg_mixture_weight <= 1
    ):
        raise ValueError("SPG EUBO beta or mixture weight is invalid")
    if (
        args.slim_quadrature_nodes <= 1
        or not math.isfinite(args.slim_kl_coef)
        or args.slim_kl_coef < 0
    ):
        raise ValueError("SLIM-RL quadrature nodes or KL coefficient are invalid")
    if (
        args.espo_iterations <= 0
        or args.espo_mask_samples <= 0
        or not math.isfinite(args.espo_kl_coef)
        or args.espo_kl_coef < 0
        or not 0 <= args.espo_clip_low < 1
        or not math.isfinite(args.espo_clip_high)
        or args.espo_clip_high < 0
        or not math.isfinite(args.stable_drl_log_clip)
        or args.stable_drl_log_clip <= 0
    ):
        raise ValueError("ESPO iterations, masks, clipping, or KL are invalid")
    if (
        not math.isfinite(args.wd1_temperature)
        or args.wd1_temperature <= 0
        or args.wd1_mask_samples <= 0
    ):
        raise ValueError("wd1 temperature and mask samples must be positive")
    if (
        not math.isfinite(args.gempo_temperature)
        or args.gempo_temperature <= 0
        or not math.isfinite(args.gempo_negative_floor)
        or args.gempo_negative_floor > 0
    ):
        raise ValueError("GeMPO temperature must be positive and floor nonpositive")
    if (
        not math.isfinite(args.on_policy_elbo_coef)
        or args.on_policy_elbo_coef < 0
        or args.on_policy_elbo_mask_samples <= 0
    ):
        raise ValueError("on-policy ELBO coefficient and mask samples are invalid")
    if args.on_policy_elbo_coef > 0 and args.token_objective != "udm_grpo":
        raise ValueError(
            "the bounded DiPOD arm requires the variational UDM-GRPO objective"
        )
    if (
        not math.isfinite(args.dopsd_coef)
        or args.dopsd_coef <= 0
        or not math.isfinite(args.dopsd_mask_threshold)
        or not 0 <= args.dopsd_mask_threshold < 1
        or not math.isfinite(args.dopsd_jsd_beta)
        or not 0 <= args.dopsd_jsd_beta <= 1
    ):
        raise ValueError(
            "dOPSD coefficient, mask threshold, or divergence beta is invalid"
        )
    if not 0 <= args.gspo_clip_low < 1 or args.gspo_clip_high < 0:
        raise ValueError(
            "GSPO lower clipping width must be in [0, 1); upper must be nonnegative"
        )
    if args.policy_epochs > 1 and (
        args.token_exact_coef > 0
        or args.row_exact_coef > 0
        or args.fixed_state_step_coef > 0
    ):
        raise ValueError(
            "dense exactness credit does not yet retain per-cell behavior-policy "
            "log probabilities required for off-policy replay"
        )
    if args.token_objective == "gdsd_tlc" and args.policy_epochs != 1:
        raise ValueError("GDSD-TLC currently requires one on-policy epoch")
    if args.token_objective == "gdsd_tlc" and any(
        coefficient > 0
        for coefficient in (
            args.token_exact_coef,
            args.row_exact_coef,
            args.trajectory_delta_coef,
            args.continuous_time_rtg_coef,
            args.denoising_progress_coef,
            args.stepwise_advantage_coef,
            args.fixed_state_step_coef,
            args.critic_gae_coef,
        )
    ):
        raise ValueError(
            "GDSD-TLC pilot must isolate its token objective from other "
            "credit-assignment auxiliaries"
        )
    if args.token_objective in {"udm_grpo", "spg"} and (
        args.policy_epochs != 1
        or args.position_coef != 0
        or args.entropy_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "UDM-GRPO/SPG requires one on-policy update, zero explicit position/"
            "entropy coefficients, and isolation from other credit-assignment "
            "auxiliaries"
        )
    if args.token_objective == "slim_grpo" and (
        args.policy_epochs != 1
        or args.augmentation_views != 1
        or args.position_coef != 0
        or args.entropy_coef != 0
        or args.sft_coef != 0
        or args.on_policy_elbo_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "SLIM-GRPO requires one view, one policy epoch, zero explicit "
            "position/entropy/SFT/ELBO coefficients, and isolation from other "
            "credit auxiliaries"
        )
    if args.token_objective == "espo" and (
        args.policy_epochs != 1
        or args.augmentation_views != 1
        or args.position_coef != 0
        or args.entropy_coef != 0
        or args.sft_coef != 0
        or args.on_policy_elbo_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "ESPO requires one view and outer policy epoch, zero explicit "
            "position/entropy/SFT/ELBO coefficients, and isolation from other "
            "credit auxiliaries"
        )
    gempo_transform_pool = (
        args.token_objective == "gempo"
        and args.augmentation_views > 1
        and args.augmentation_view_mode in {"full", "row_aligned"}
        and args.view_credit_mode == "transform_pooled"
    )
    if args.token_objective in {"wd1", "wd1_stepwise", "gempo"} and (
        (args.augmentation_views != 1 and not gempo_transform_pool)
        or args.tree_objective != "none"
        or args.position_coef != 0
        or args.entropy_coef != 0
        or args.sft_coef != 0
        or args.on_policy_elbo_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "wd1/GeMPO requires one view (except complete transform-pooled "
            "GeMPO), zero position/entropy/SFT/ELBO coefficients, and isolation "
            "from tree or other credit objectives"
        )
    if args.token_objective == "wd1_stepwise" and (
        args.gradient_boundaries != 1
        or args.gradient_boundary_selection != "random_uniform_all"
        or args.rollout_remasking != "scheduled"
    ):
        raise ValueError(
            "wd1++ requires one uniformly sampled native scheduled DRM boundary"
        )
    if args.token_objective in {"dopsd", "sdrl"} and (
        args.policy_epochs != 1
        or args.position_coef != 0
        or args.entropy_coef != 0
        or args.on_policy_elbo_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "dOPSD/SDRL requires one on-policy replay, zero position/entropy/ELBO "
            "coefficients, and isolation from other credit auxiliaries"
        )
    if args.token_objective == "topd" and (
        not args.topd_teacher_config
        or not args.topd_teacher_checkpoint
        or not math.isfinite(args.topd_coef)
        or args.topd_coef <= 0
        or args.policy_epochs != 1
        or args.augmentation_views != 1
        or args.tree_objective != "none"
        or args.gradient_boundary_selection != "uniform"
        or args.position_coef != 0
        or args.entropy_coef != 0
        or args.sft_coef != 0
        or args.on_policy_elbo_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.denoising_process_reward_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
                args.pass_at_k_exact_coef,
                args.binary_sign_exact_coef,
                args.rl_zvp_exact_coef,
                args.rldf_coef,
                args.lp_reg_coef,
                args.taco_coef,
                args.lightning_nll_coef,
                args.latent_loop_credit_coef,
            )
        )
    ):
        raise ValueError(
            "TOPD requires a frozen teacher, positive coefficient, one view, "
            "one uniform-boundary replay epoch, and isolation from reward, "
            "position, entropy, SFT, tree, and other policy auxiliaries"
        )
    if args.token_objective != "topd" and (
        args.topd_teacher_config is not None
        or args.topd_teacher_checkpoint is not None
    ):
        raise ValueError("TOPD teacher arguments require --token-objective topd")
    if (
        args.dga_energy_hidden_size <= 0
        or not math.isfinite(args.dga_energy_learning_rate)
        or args.dga_energy_learning_rate <= 0
        or args.dga_energy_epochs <= 0
        or not math.isfinite(args.dga_energy_beta)
        or args.dga_energy_beta <= 0
        or not math.isfinite(args.dga_min_reward_gap)
        or args.dga_min_reward_gap < 0
        or not math.isfinite(args.dga_temperature)
        or args.dga_temperature <= 0
        or not math.isfinite(args.dga_weight_clip_factor)
        or args.dga_weight_clip_factor <= 0
        or not math.isfinite(args.dga_kl_coef)
        or args.dga_kl_coef < 0
        or args.dga_mask_samples <= 0
    ):
        raise ValueError("DGA head, weighting, KL, and mask settings are invalid")
    if (
        not math.isfinite(args.grow_reference_kl_coef)
        or args.grow_reference_kl_coef <= 0
        or args.grow_mask_samples <= 0
    ):
        raise ValueError("GROW reference KL and mask samples must be positive")
    if (
        not math.isfinite(args.dtm_tilt_increment)
        or args.dtm_tilt_increment < 0
        or args.dtm_phase_steps <= 0
        or not math.isfinite(args.dtm_ema_decay)
        or not 0 <= args.dtm_ema_decay < 1
        or args.dtm_mask_samples <= 0
        or not math.isfinite(args.dtm_max_log_weight)
        or args.dtm_max_log_weight <= 0
    ):
        raise ValueError("DTM tilt and mask settings are invalid")
    if args.token_objective == "dga" and (
        args.policy_epochs != 1
        or args.position_coef != 0
        or args.entropy_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "DGA requires one policy update, zero explicit position/entropy "
            "coefficients, and isolation from other credit auxiliaries"
        )
    if args.token_objective == "grow" and (
        args.policy_epochs != 1
        or args.position_coef != 0
        or args.entropy_coef != 0
        or args.on_policy_elbo_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "categorical GROW requires one online update, zero explicit "
            "position/entropy/ELBO coefficients, and isolation from other "
            "credit auxiliaries"
        )
    if args.token_objective == "dtm" and (
        args.policy_epochs != 1
        or (
            args.dtm_reference_update == "phase_boundary_ema_promotion"
            and args.steps % args.dtm_phase_steps != 0
        )
        or args.position_coef != 0
        or args.entropy_coef != 0
        or args.on_policy_elbo_coef != 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "categorical DTM requires complete fixed-teacher phases, one "
            "online update, zero explicit position/entropy/ELBO coefficients, "
            "and isolation from other credit auxiliaries"
        )
    if args.token_objective == "pairwise_dpo" and any(
        coefficient > 0
        for coefficient in (
            args.token_exact_coef,
            args.row_exact_coef,
            args.trajectory_delta_coef,
            args.continuous_time_rtg_coef,
            args.denoising_progress_coef,
            args.stepwise_advantage_coef,
            args.fixed_state_step_coef,
            args.critic_gae_coef,
        )
    ):
        raise ValueError(
            "pairwise-DPO pilot must isolate preference optimization from "
            "other credit-assignment auxiliaries"
        )
    if args.token_objective == "trafl" and (
        args.policy_epochs != 1
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "TraFL requires one online update and isolation from other "
            "credit-assignment auxiliaries"
        )
    if args.token_objective == "rspo" and (
        args.policy_epochs != 1
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "RSPO requires one online update and isolation from other "
            "credit-assignment auxiliaries"
        )
    if (
        not math.isfinite(args.decoded_exact_bonus_weight)
        or args.decoded_exact_bonus_weight < 0
        or args.token_exact_coef < 0
        or not math.isfinite(args.token_exact_min_cell_accuracy)
        or not 0 <= args.token_exact_min_cell_accuracy <= 1
        or not math.isfinite(args.token_exact_anneal_start_fraction)
        or not math.isfinite(args.token_exact_anneal_end_fraction)
        or not 0
        <= args.token_exact_anneal_start_fraction
        <= args.token_exact_anneal_end_fraction
        <= 1
        or args.row_exact_coef < 0
        or not math.isfinite(args.latent_loop_credit_coef)
        or not 0 <= args.latent_loop_credit_coef <= 1
        or not math.isfinite(args.latent_loop_progressive_alpha)
        or args.latent_loop_progressive_alpha < 0
        or args.trajectory_delta_coef < 0
        or not math.isfinite(args.continuous_time_rtg_coef)
        or not 0 <= args.continuous_time_rtg_coef <= 1
        or not math.isfinite(args.denoising_progress_coef)
        or args.denoising_progress_coef < 0
        or not math.isfinite(args.denoising_process_reward_coef)
        or args.denoising_process_reward_coef < 0
        or not math.isfinite(args.stepwise_advantage_coef)
        or args.stepwise_advantage_coef < 0
        or not math.isfinite(args.fixed_state_step_coef)
        or args.fixed_state_step_coef < 0
        or not 0 <= args.critic_gae_coef <= 1
    ):
        raise ValueError(
            "RL auxiliary coefficients and decoded exact bonus must be "
            "finite and nonnegative, while critic GAE coefficient and "
            "token-exact anneal fractions must be in [0, 1]"
        )
    if args.latent_loop_credit_coef > 0 and (
        args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.reinforce_token_normalization != "boundary_mean"
        or args.tree_objective != "none"
        or args.lp_reg_coef > 0
        or args.taco_coef > 0
        or args.lightning_nll_coef > 0
        or args.on_policy_elbo_coef > 0
        or args.pass_at_k_exact_coef > 0
        or args.binary_sign_exact_coef > 0
        or args.rl_zvp_exact_coef > 0
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.denoising_process_reward_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "latent-loop credit requires an isolated one-epoch boundary-mean "
            "REINFORCE objective; matched supervised anchoring may remain active"
        )
    if args.denoising_process_reward_coef > 0 and (
        args.denoising_process_branches <= 1
        or args.policy_epochs != 1
        or args.token_objective != "reinforce"
        or args.tree_objective != "none"
        or args.gradient_boundary_selection != "random_uniform_all"
        or args.pass_at_k_exact_coef > 0
        or args.binary_sign_exact_coef > 0
        or args.rl_zvp_exact_coef > 0
        or args.lightning_decoupled_rewards
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "DPR requires multiple suffix branches, one isolated REINFORCE "
            "epoch, and random-uniform retained boundaries"
        )
    if args.stepwise_advantage_coef > 0 and any(
        coefficient > 0
        for coefficient in (
            args.token_exact_coef,
            args.row_exact_coef,
            args.trajectory_delta_coef,
            args.continuous_time_rtg_coef,
            args.denoising_progress_coef,
            args.fixed_state_step_coef,
            args.critic_gae_coef,
        )
    ):
        raise ValueError(
            "stepwise one-shot credit must be isolated from other "
            "credit-assignment auxiliaries"
        )
    if (
        args.stepwise_credit_mode
        in {
            "adjacent_one_shot",
            "joint_adjacent_one_shot",
            "turning_point_one_shot",
            "papo_one_shot",
        }
        and not 0 <= args.stepwise_advantage_coef <= 1
    ):
        raise ValueError(
            "one-shot stepwise coefficient must be in [0, 1]"
        )
    if (
        args.stepwise_credit_mode == "joint_adjacent_one_shot"
        and args.stepwise_advantage_coef != 1.0
    ):
        raise ValueError(
            "joint adjacent one-shot credit requires coefficient 1 so its "
            "advantages are exactly the jointly normalized gains"
        )
    if (
        args.turning_point_include_initial_aligned
        and args.stepwise_credit_mode != "turning_point_one_shot"
    ):
        raise ValueError(
            "initial turning-point aggregation requires turning-point mode"
        )
    if args.fixed_state_step_coef > 0 and (
        args.fixed_state_branches <= 1
        or not math.isfinite(args.fixed_state_late_power)
        or args.fixed_state_late_power < 0
        or args.policy_epochs != 1
        or args.token_objective != "reinforce"
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.continuous_time_rtg_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "fixed-state credit requires at least two branches, finite "
            "late-biased sampling, one REINFORCE epoch, and isolation from "
            "other credit-assignment auxiliaries"
        )
    if args.continuous_time_rtg_coef > 0 and (
        args.token_objective != "reinforce"
        or args.policy_epochs != 1
        or args.gradient_boundary_selection != "random_uniform_all"
        or any(
            coefficient > 0
            for coefficient in (
                args.token_exact_coef,
                args.row_exact_coef,
                args.trajectory_delta_coef,
                args.denoising_progress_coef,
                args.stepwise_advantage_coef,
                args.fixed_state_step_coef,
                args.critic_gae_coef,
            )
        )
    ):
        raise ValueError(
            "continuous-time reward-to-go requires isolated one-epoch "
            "REINFORCE with all-action random-uniform boundary subsampling"
        )
    if args.row_exact_coef > 0 and (
        args.augmentation_views <= 1
        or args.augmentation_view_mode != "row_aligned"
        or args.token_objective != "reinforce"
    ):
        raise ValueError(
            "row-exact credit requires multiple row_aligned views and the "
            "REINFORCE token objective"
        )
    if (
        args.trajectory_potential_exact_bonus < 0
        or args.trajectory_potential_incorrect_weight < 0
    ):
        raise ValueError("trajectory-potential weights must be nonnegative")
    if args.critic_gae_coef > 0 and (
        args.critic_hidden_size <= 0
        or args.critic_learning_rate <= 0
        or args.critic_epochs <= 0
        or not 0 < args.critic_gamma <= 1
        or not 0 < args.critic_gae_lambda <= 1
        or not 0 <= args.critic_polyak < 1
    ):
        raise ValueError("critic dimensions, rates, epochs, and decay are invalid")
    if args.critic_credit_mode == "passk_mc_exact" and (
        args.critic_gae_coef <= 0
        or args.critic_pass_k <= 1
        or not math.isfinite(args.critic_brier_coef)
        or args.critic_brier_coef < 0
        or not math.isfinite(args.critic_prompt_anchor_coef)
        or args.critic_prompt_anchor_coef < 0
        or not math.isfinite(args.critic_terminal_correction_coef)
        or args.critic_terminal_correction_coef < 0
        or args.policy_epochs != 1
        or args.token_objective != "reinforce"
    ):
        raise ValueError(
            "Monte-Carlo Pass@K critic requires enabled critic credit, K > 1, "
            "finite nonnegative calibration coefficients, and one-epoch REINFORCE"
        )
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    config = _load_config(args)
    if args.token_objective == "topd" and args.gradient_boundaries != int(
        config.arch.diffusion_num_inference_steps
    ):
        raise ValueError(
            "faithful TOPD must replay every native denoising boundary; set "
            "--gradient-boundaries to diffusion_num_inference_steps"
        )
    _validate_tree_configuration(
        args,
        inference_steps=int(config.arch.diffusion_num_inference_steps),
    )
    _write_run_metadata(args, config)
    output_dir = Path(args.output_dir)
    train_loader, metadata = create_dataloader(
        config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.total_steps = args.steps
    for optimizer in train_state.optimizers:
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate

    topd_teacher_model = None
    if args.token_objective == "topd":
        topd_teacher_model = _load_frozen_topd_teacher(args, metadata)

    critic = None
    target_critic = None
    critic_optimizer = None
    if args.critic_gae_coef > 0:
        critic_input_dim = int(config.arch.hidden_size) + 9
        critic = PathStateCritic(
            critic_input_dim,
            hidden_dim=args.critic_hidden_size,
        ).to("cuda")
        target_critic = copy.deepcopy(critic).to("cuda")
        target_critic.requires_grad_(False)
        critic_optimizer = torch.optim.AdamW(
            critic.parameters(),
            lr=args.critic_learning_rate,
            weight_decay=1e-4,
        )

    frozen_score_reference_model = None
    trafl_normalizer = None
    trafl_optimizer = None
    dga_energy_head = None
    dga_energy_optimizer = None
    dtm_ema_helper = None
    if args.token_objective in ("trafl", "rspo", "dga", "grow", "dtm", "espo"):
        # Freeze an exact copy before the first online policy update. It is
        # training-only and never enters the deployable policy checkpoint.
        frozen_score_reference_model = copy.deepcopy(train_state.model).to("cuda")
        frozen_score_reference_model.eval()
        frozen_score_reference_model.requires_grad_(False)
    if (
        args.token_objective == "dtm"
        and args.dtm_reference_update == "phase_boundary_ema_promotion"
    ):
        dtm_ema_helper = _new_dtm_ema(
            train_state.model,
            decay=args.dtm_ema_decay,
        )
    if args.token_objective == "trafl":
        trafl_normalizer = TrajectoryFlowNormalizer(
            int(config.arch.hidden_size),
            hidden_dim=args.trafl_hidden_size,
        ).to("cuda")
        trafl_optimizer = torch.optim.AdamW(
            trafl_normalizer.parameters(),
            lr=args.trafl_head_learning_rate,
            weight_decay=1e-4,
        )
    if args.token_objective == "dga" and args.dga_weight_source == "energy":
        dga_energy_head = TerminalEnergyHead(
            int(config.arch.hidden_size) + 9,
            hidden_dim=args.dga_energy_hidden_size,
        ).to("cuda")
        dga_energy_optimizer = torch.optim.AdamW(
            dga_energy_head.parameters(),
            lr=args.dga_energy_learning_rate,
            weight_decay=1e-4,
        )

    run = wandb.init(
        project=args.wandb_project,
        name=config.run_name,
        config={
            **config.model_dump(),
            "rl": vars(args),
        },
        settings=wandb.Settings(_disable_stats=True),
    )
    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed + 1_000_003)
    score_generator = torch.Generator(device="cuda")
    score_generator.manual_seed(args.seed + 3_000_003)
    on_policy_elbo_generator = torch.Generator(device="cuda")
    on_policy_elbo_generator.manual_seed(args.seed + 6_000_003)
    slim_generator = torch.Generator(device="cuda")
    slim_generator.manual_seed(args.seed + 8_000_003)
    espo_generator = torch.Generator(device="cuda")
    espo_generator.manual_seed(args.seed + 9_000_003)
    dopsd_generator = torch.Generator(device="cpu")
    dopsd_generator.manual_seed(args.seed + 7_000_003)
    fixed_state_generator = torch.Generator(device="cpu")
    fixed_state_generator.manual_seed(args.seed + 4_000_003)
    boundary_generator = torch.Generator(device="cpu")
    boundary_generator.manual_seed(args.seed + 5_000_003)
    mosc_generator = torch.Generator(device="cpu")
    mosc_generator.manual_seed(args.seed + 13_000_003)
    denoising_process_boundary_generator = torch.Generator(device="cpu")
    denoising_process_boundary_generator.manual_seed(args.seed + 10_000_003)
    denoising_process_suffix_generator = torch.Generator(device="cuda")
    denoising_process_suffix_generator.manual_seed(args.seed + 11_000_003)
    view_rng = np.random.Generator(np.random.Philox(args.seed + 2_000_003))
    stream = _batch_stream(train_loader)
    started = time.monotonic()
    optimizer_updates_total = 0

    print(
        "[rl] Starting mask-aware DRM post-training | "
        f"steps={args.steps} prompts={args.prompt_batch_size} "
        f"group={args.group_size} boundaries={args.gradient_boundaries} "
        f"boundary_selection={args.gradient_boundary_selection} "
        f"token_objective={args.token_objective}"
    )
    for step in range(1, args.steps + 1):
        token_exact_anneal_scale = linear_auxiliary_anneal_scale(
            step,
            args.steps,
            start_fraction=args.token_exact_anneal_start_fraction,
            end_fraction=args.token_exact_anneal_end_fraction,
        )
        token_exact_effective_coef = (
            args.token_exact_coef * token_exact_anneal_scale
        )
        holder_p = None
        if args.holder_p_start is not None:
            holder_p = _holder_exponent_for_step(
                start=args.holder_p_start,
                end=args.holder_p_end,
                step=step,
                total_steps=args.steps,
                schedule=args.holder_p_schedule,
                switch_fraction=args.holder_p_switch_fraction,
            )
        set_name, cpu_batch, effective_batch = next(stream)
        cpu_batch = _trim_padded_prompt_batch(cpu_batch, effective_batch)
        prompt_count = int(cpu_batch["inputs"].shape[0])
        cpu_batch = _augment_prompt_views(
            cpu_batch,
            views=args.augmentation_views,
            rng=view_rng,
            mode=args.augmentation_view_mode,
        )
        prompt_batch = _to_device(cpu_batch)
        mosc_context = None
        if args.mosc:
            sequence_length = int(prompt_batch["labels"].shape[1])
            grid_size = math.isqrt(sequence_length)
            if grid_size * grid_size != sequence_length:
                raise ValueError("MOSC requires a square flattened output canvas")
            mosc_context = build_grouped_rollout_context(
                prompt_batch["labels"],
                group_size=args.group_size,
                mask_token_id=int(config.arch.mask_token_id),
                grid_size=grid_size,
                region_kind=curriculum_region_kind(step, args.steps),
                patch_cells=args.mosc_patch_cells,
                generator=mosc_generator,
            )
        # Elastic-recurrence checkpoints require the same depth/optimizer-step
        # controls as pretraining.  RL uses a fresh stage clock, so attach the
        # controls before rollout and supervised passes.
        train_state.step = step
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        # Release the previous update's gradient buffers before the relatively
        # large no-grad rollout. Later inner epochs clear again after each
        # optimizer step, but the first epoch can reuse this clearing.
        for optimizer in train_state.optimizers:
            optimizer.zero_grad(set_to_none=True)
        if trafl_optimizer is not None:
            trafl_optimizer.zero_grad(set_to_none=True)
        if dga_energy_optimizer is not None:
            dga_energy_optimizer.zero_grad(set_to_none=True)
        tree_behavior_path_log_probs = None
        if args.tree_objective != "none":
            (
                rollout_batch,
                tree_records,
                tree_predictions,
                tree_behavior_path_log_probs,
            ) = generate_tree_rollouts(
                train_state.model,
                prompt_batch,
                branch_indices=args.tree_branch_indices,
                branching_factor=args.tree_branching_factor,
                token_temperature=args.token_temperature,
                position_temperature=args.position_temperature,
                generator=generator,
            )
            tree_rewards, tree_reward_metrics = arc_verifier_reward(
                tree_predictions,
                rollout_batch["labels"],
                exact_mode=args.exact_reward_mode,
                decoded_exact_bonus_weight=args.decoded_exact_bonus_weight,
            )
            tree_advantages, tree_active_groups = group_relative_advantages(
                tree_rewards,
                group_size=args.group_size,
            )
            empty_scores = torch.empty(
                tree_rewards.shape[0],
                0,
                device=tree_rewards.device,
            )
            result = RolloutResult(
                records=tree_records,
                predictions=tree_predictions,
                rewards=tree_rewards,
                advantages=tree_advantages,
                token_exact_advantages=None,
                trajectory_delta_advantages=None,
                trajectory_delta_active_groups=None,
                continuous_time_advantages=None,
                continuous_time_active_groups=None,
                denoising_progress_weights=None,
                stepwise_advantages=None,
                stepwise_active_groups=None,
                critic_gae_advantages=None,
                critic_gae_active_groups=None,
                active_groups=tree_active_groups,
                reward_metrics=tree_reward_metrics,
                rollout_token_log_prob=empty_scores,
                rollout_position_log_prob=empty_scores,
                rollout_entropy=empty_scores,
            )
        else:
            rollout_model = (
                frozen_score_reference_model
                if args.token_objective == "dtm"
                else train_state.model
            )
            if rollout_model is None:
                raise RuntimeError("rollout model was not initialized")
            rollout_prompt_batch = prompt_batch
            if args.psn_importance_cap > 0:
                rollout_prompt_batch = _parameter_noisy_rollout_batch(
                    prompt_batch,
                    relative_std=args.rollout_parameter_noise_relative_std,
                    scope=args.rollout_parameter_noise_scope,
                    seed=(args.seed + 12_000_019 + step) % ((1 << 63) - 1),
                )
            rollout_batch, result = collect_rollout_result(
                rollout_model,
                rollout_prompt_batch,
                group_size=args.group_size,
                token_temperature=args.token_temperature,
                position_temperature=args.position_temperature,
                gradient_boundaries=args.gradient_boundaries,
                gradient_boundary_selection=args.gradient_boundary_selection,
                boundary_generator=boundary_generator,
                rldf_sampling_temperature=args.rldf_sampling_temperature,
                papo_entropy_alpha=args.papo_entropy_alpha,
                generator=generator,
                prompt_count=prompt_count,
                augmentation_views=args.augmentation_views,
                generalization_minimum_weight=args.generalization_minimum_weight,
                generalization_consistency_weight=(
                    args.generalization_consistency_weight
                ),
                generalization_advantage_coef=(
                    args.generalization_advantage_coef
                ),
                local_advantage_coef=args.local_advantage_coef,
                exact_reward_mode=args.exact_reward_mode,
                decoded_exact_bonus_weight=args.decoded_exact_bonus_weight,
                view_credit_mode=args.view_credit_mode,
                view_pool_normalization=args.view_pool_normalization,
                pass_at_k=args.pass_at_k,
                pass_at_k_exact_coef=args.pass_at_k_exact_coef,
                binary_sign_exact_coef=args.binary_sign_exact_coef,
                rl_zvp_exact_coef=args.rl_zvp_exact_coef,
                rldf_coef=args.rldf_coef,
                token_objective=args.token_objective,
                holder_context=(
                    args.holder_p_start is not None
                    or args.apmpo_gamma is not None
                    or args.pmpo_ess_clip_threshold is not None
                ),
                token_exact_coef=args.token_exact_coef,
                token_exact_min_cell_accuracy=(
                    args.token_exact_min_cell_accuracy
                ),
                row_exact_coef=args.row_exact_coef,
                trajectory_delta_coef=args.trajectory_delta_coef,
                continuous_time_rtg_coef=args.continuous_time_rtg_coef,
                trajectory_potential_exact_bonus=(
                    args.trajectory_potential_exact_bonus
                ),
                trajectory_potential_incorrect_weight=(
                    args.trajectory_potential_incorrect_weight
                ),
                denoising_progress_coef=args.denoising_progress_coef,
                denoising_process_reward_coef=(
                    args.denoising_process_reward_coef
                ),
                denoising_process_branches=args.denoising_process_branches,
                denoising_process_boundary_generator=(
                    denoising_process_boundary_generator
                ),
                denoising_process_suffix_generator=(
                    denoising_process_suffix_generator
                ),
                stepwise_advantage_coef=args.stepwise_advantage_coef,
                stepwise_credit_mode=args.stepwise_credit_mode,
                turning_point_include_initial_aligned=(
                    args.turning_point_include_initial_aligned
                ),
                critic_gae_coef=args.critic_gae_coef,
                fixed_state_step_coef=args.fixed_state_step_coef,
                fixed_state_branches=args.fixed_state_branches,
                fixed_state_late_power=args.fixed_state_late_power,
                fixed_state_generator=fixed_state_generator,
                dopsd_mask_threshold=args.dopsd_mask_threshold,
                dopsd_generator=dopsd_generator,
                rollout_remasking=args.rollout_remasking,
                rollout_position_order=args.rollout_position_order,
                tau_threshold=args.tau_threshold,
                tau_budget_multiplier=args.tau_budget_multiplier,
                tau_progress_floor=args.tau_progress_floor,
                lightning_decoupled_rewards=args.lightning_decoupled_rewards,
                topd_teacher_model=topd_teacher_model,
                fixed_output_hints=(
                    mosc_context.fixed_output_hints
                    if mosc_context is not None
                    else None
                ),
                fixed_output_hint_mask=(
                    (
                        mixed_answer_guided_hint_mask(
                            mosc_context.fixed_output_hint_mask,
                            group_size=args.group_size,
                        )
                        if args.mosc_mixed_context
                        else mosc_context.fixed_output_hint_mask
                        if args.mosc_reveal_context
                        else torch.zeros_like(
                            mosc_context.fixed_output_hint_mask,
                            dtype=torch.bool,
                        )
                    )
                    if mosc_context is not None
                    else None
                ),
                reward_action_mask=(
                    mosc_context.hidden_mask if mosc_context is not None else None
                ),
                masked_region_cell_reward_weight=args.mosc_cell_reward_weight,
            )
            if args.psn_importance_cap > 0:
                rollout_batch = _clean_learner_batch(rollout_batch)
                rollout_base = _base_model(rollout_model)
                rollout_base.core.recurrent_block.set_training_weight_noise(
                    relative_std=0.0,
                    seed=0,
                )
        apmpo_p = None
        apmpo_clip_high = None
        apmpo_feedback_metrics: dict[str, float] = {}
        if args.apmpo_gamma is not None:
            (
                apmpo_p,
                candidate_apmpo_clip_high,
                feedback_tensors,
            ) = apmpo_feedback_schedule(
                result.reward_metrics["decoded_exact"].detach(),
                gamma=args.apmpo_gamma,
                delta=args.apmpo_delta,
                clip_min=args.apmpo_clip_min,
                clip_max=args.apmpo_clip_max,
            )
            apmpo_clip_high = (
                candidate_apmpo_clip_high
                if args.apmpo_fac
                else args.gspo_clip_high
            )
            apmpo_feedback_metrics = {
                key: float(value) for key, value in feedback_tensors.items()
            }
            apmpo_feedback_metrics.update(
                {
                    "apmpo_candidate_clip_high": candidate_apmpo_clip_high,
                    "apmpo_active_clip_high": apmpo_clip_high,
                    "apmpo_fac_enabled": float(args.apmpo_fac),
                }
            )
        critic_metrics: Dict[str, float] = {}
        critic_features = None
        if args.critic_gae_coef > 0:
            if critic is None or target_critic is None or critic_optimizer is None:
                raise RuntimeError("critic training state was not initialized")
            if args.critic_credit_mode == "passk_mc_exact":
                critic_features, critic_metrics = _prepare_critic_passk_mc(
                    result,
                    critic,
                    device=prompt_batch["inputs"].device,
                    target_k=args.critic_pass_k,
                    terminal_correction_coef=(
                        args.critic_terminal_correction_coef
                    ),
                )
            else:
                critic_features, critic_metrics = _prepare_critic_gae(
                    result,
                    target_critic,
                    device=prompt_batch["inputs"].device,
                    group_size=args.group_size,
                    prompt_count=prompt_count,
                    augmentation_views=args.augmentation_views,
                    generalization_minimum_weight=(
                        args.generalization_minimum_weight
                    ),
                    generalization_consistency_weight=(
                        args.generalization_consistency_weight
                    ),
                    generalization_advantage_coef=(
                        args.generalization_advantage_coef
                    ),
                    local_advantage_coef=args.local_advantage_coef,
                    gamma=args.critic_gamma,
                    gae_lambda=args.critic_gae_lambda,
                )
        dga_metrics: Dict[str, float] = {}
        dga_weights = None
        if args.token_objective == "dga":
            if args.dga_weight_source == "energy":
                if dga_energy_head is None or dga_energy_optimizer is None:
                    raise RuntimeError("DGA energy training state was not initialized")
                energy_features = _terminal_energy_features(
                    train_state.model,
                    rollout_batch,
                    result.predictions.to(prompt_batch["inputs"].device),
                )
                dga_weights, dga_metrics = _dga_energy_update(
                    dga_energy_head,
                    dga_energy_optimizer,
                    energy_features,
                    result.rewards,
                    group_size=args.group_size,
                    epochs=args.dga_energy_epochs,
                    beta=args.dga_energy_beta,
                    minimum_reward_gap=args.dga_min_reward_gap,
                    temperature=args.dga_temperature,
                    clip_factor=args.dga_weight_clip_factor,
                    max_grad_norm=args.max_grad_norm,
                )
                dga_metrics["dga/raw_reward_weighting"] = 0.0
            else:
                dga_weights, raw_weight_metrics = (
                    clipped_self_normalized_energy_weights(
                        -result.rewards.detach(),
                        group_size=args.group_size,
                        temperature=args.dga_temperature,
                        clip_factor=args.dga_weight_clip_factor,
                    )
                )
                dga_metrics = {
                    "dga/raw_reward_weighting": 1.0,
                    **{
                        f"dga/{key}": float(value)
                        for key, value in raw_weight_metrics.items()
                    },
                }
        policy_epoch_metrics = []
        on_policy_elbo_epoch_metrics = []
        sft_epoch_metrics = []
        grad_norms = []
        trafl_head_grad_norms = []
        for _policy_epoch in range(args.policy_epochs):
            if _policy_epoch:
                for optimizer in train_state.optimizers:
                    optimizer.zero_grad(set_to_none=True)
                if trafl_optimizer is not None:
                    trafl_optimizer.zero_grad(set_to_none=True)
                if dga_energy_optimizer is not None:
                    dga_energy_optimizer.zero_grad(set_to_none=True)
            if args.tree_objective != "none":
                if tree_behavior_path_log_probs is None:
                    raise RuntimeError("tree behavior path scores were not collected")
                policy_epoch_metrics.append(
                    tree_policy_backward(
                        train_state.model,
                        rollout_batch,
                        result.records,
                        result.rewards,
                        tree_behavior_path_log_probs,
                        branching_factor=args.tree_branching_factor,
                        token_temperature=args.token_temperature,
                        position_temperature=args.position_temperature,
                        objective=args.tree_objective,
                        tmpo_beta=args.tmpo_beta,
                        path_log_prob_scale=args.tree_path_log_prob_scale,
                        self_distill_lambda_max=(
                            args.tree_self_distill_lambda_max
                        ),
                        self_distill_gamma=args.tree_self_distill_gamma,
                        self_distill_tau_max=args.tree_self_distill_tau_max,
                        self_distill_tau_beta=args.tree_self_distill_tau_beta,
                        update_index=step - 1,
                        total_updates=args.steps,
                    )
                )
            elif args.token_objective == "trafl":
                if (
                    frozen_score_reference_model is None
                    or trafl_normalizer is None
                    or trafl_optimizer is None
                ):
                    raise RuntimeError("TraFL training state was not initialized")
                policy_epoch_metrics.append(
                    _trafl_backward(
                        train_state.model,
                        frozen_score_reference_model,
                        trafl_normalizer,
                        rollout_batch,
                        result,
                        group_size=args.group_size,
                        beta=args.trafl_beta,
                        mask_samples=args.trafl_mask_samples,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "rspo":
                if frozen_score_reference_model is None:
                    raise RuntimeError("RSPO reference model was not initialized")
                policy_epoch_metrics.append(
                    _rspo_backward(
                        train_state.model,
                        frozen_score_reference_model,
                        rollout_batch,
                        result,
                        group_size=args.group_size,
                        feedback_scale=args.rspo_feedback_scale,
                        mask_samples=args.rspo_mask_samples,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "udm_grpo":
                policy_epoch_metrics.append(
                    _udm_grpo_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        mask_samples=args.udm_mask_samples,
                        timestep_region=args.udm_timestep_region,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "spg":
                policy_epoch_metrics.append(
                    _spg_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        mask_samples=args.udm_mask_samples,
                        timestep_region=args.udm_timestep_region,
                        eubo_beta=args.spg_eubo_beta,
                        mixture_weight=args.spg_mixture_weight,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "wd1":
                policy_epoch_metrics.append(
                    _wd1_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        group_size=args.group_size,
                        temperature=args.wd1_temperature,
                        normalization=args.wd1_weight_normalization,
                        mask_samples=args.wd1_mask_samples,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "wd1_stepwise":
                policy_epoch_metrics.append(
                    _wd1_stepwise_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        group_size=args.group_size,
                        temperature=args.wd1_temperature,
                        normalization=args.wd1_weight_normalization,
                    )
                )
            elif args.token_objective == "gempo":
                policy_epoch_metrics.append(
                    _gempo_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        population_group_size=_gempo_population_group_size(
                            group_size=args.group_size,
                            augmentation_views=args.augmentation_views,
                            view_credit_mode=args.view_credit_mode,
                        ),
                        temperature=args.gempo_temperature,
                        negative_floor=args.gempo_negative_floor,
                        mask_samples=args.wd1_mask_samples,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "espo":
                if frozen_score_reference_model is None:
                    raise RuntimeError("ESPO frozen reference is missing")
                policy_epoch_metrics.append(
                    _espo_update(
                        train_state.model,
                        train_state.optimizers,
                        frozen_score_reference_model,
                        rollout_batch,
                        result,
                        group_size=args.group_size,
                        iterations=args.espo_iterations,
                        mask_samples=args.espo_mask_samples,
                        clip_low=args.espo_clip_low,
                        clip_high=args.espo_clip_high,
                        kl_coefficient=args.espo_kl_coef,
                        surrogate_mode=args.espo_surrogate_mode,
                        stable_log_clip=args.stable_drl_log_clip,
                        max_grad_norm=args.max_grad_norm,
                        generator=espo_generator,
                    )
                )
            elif args.token_objective == "slim_grpo":
                policy_epoch_metrics.append(
                    _slim_grpo_update(
                        train_state.model,
                        train_state.optimizers,
                        rollout_batch,
                        result,
                        group_size=args.group_size,
                        quadrature_nodes=args.slim_quadrature_nodes,
                        minibatch_size=args.slim_minibatch_size,
                        clip_low=args.gspo_clip_low,
                        clip_high=args.gspo_clip_high,
                        kl_coefficient=args.slim_kl_coef,
                        max_grad_norm=args.max_grad_norm,
                        generator=slim_generator,
                    )
                )
            elif args.token_objective == "dga":
                if frozen_score_reference_model is None or dga_weights is None:
                    raise RuntimeError("DGA reference or energy weights are missing")
                policy_epoch_metrics.append(
                    _dga_backward(
                        train_state.model,
                        frozen_score_reference_model,
                        rollout_batch,
                        result,
                        dga_weights,
                        group_size=args.group_size,
                        mask_samples=args.dga_mask_samples,
                        kl_coefficient=args.dga_kl_coef,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "grow":
                if frozen_score_reference_model is None:
                    raise RuntimeError("GROW frozen reference is missing")
                policy_epoch_metrics.append(
                    _grow_backward(
                        train_state.model,
                        frozen_score_reference_model,
                        rollout_batch,
                        result,
                        mask_samples=args.grow_mask_samples,
                        reference_kl_coefficient=args.grow_reference_kl_coef,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "dtm":
                if frozen_score_reference_model is None:
                    raise RuntimeError("DTM online reference is missing")
                policy_epoch_metrics.append(
                    _dtm_backward(
                        train_state.model,
                        frozen_score_reference_model,
                        rollout_batch,
                        result,
                        group_size=args.group_size,
                        mask_samples=args.dtm_mask_samples,
                        tilt_increment=args.dtm_tilt_increment,
                        max_log_weight=args.dtm_max_log_weight,
                        generator=score_generator,
                    )
                )
            elif args.token_objective == "dopsd":
                policy_epoch_metrics.append(
                    _dopsd_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        coefficient=args.dopsd_coef,
                        beta=args.dopsd_jsd_beta,
                        verifier=args.dopsd_verifier,
                    )
                )
            elif args.token_objective == "sdrl":
                policy_epoch_metrics.append(
                    _sdrl_backward(
                    train_state.model,
                    rollout_batch,
                    result,
                    dopsd_coefficient=args.dopsd_coef,
                    dopsd_beta=args.dopsd_jsd_beta,
                    token_temperature=args.token_temperature,
                    group_size=args.group_size,
                    )
                )
            elif args.token_objective == "topd":
                policy_epoch_metrics.append(
                    _topd_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        coefficient=args.topd_coef,
                        token_temperature=args.token_temperature,
                        divergence_mode=args.topd_divergence_mode,
                    )
                )
            else:
                policy_epoch_metrics.append(
                    _policy_backward(
                        train_state.model,
                        rollout_batch,
                        result,
                        token_objective=args.token_objective,
                        reinforce_token_normalization=(
                            args.reinforce_token_normalization
                        ),
                        reinforce_action_score=args.reinforce_action_score,
                        exact_augmented_action_scale=(
                            args.exact_augmented_action_scale
                        ),
                        gdsd_psi=args.gdsd_psi,
                        token_temperature=args.token_temperature,
                        position_temperature=args.position_temperature,
                        position_coef=args.position_coef,
                        entropy_coef=args.entropy_coef,
                        latent_loop_credit_coef=args.latent_loop_credit_coef,
                        latent_loop_weighting=args.latent_loop_weighting,
                        latent_loop_progressive_alpha=(
                            args.latent_loop_progressive_alpha
                        ),
                        lp_reg_coef=args.lp_reg_coef,
                        lp_reg_percentile=args.lp_reg_percentile,
                        lp_reg_min_p_ratio=args.lp_reg_min_p_ratio,
                        taco_diagnostics=args.taco_diagnostics,
                        taco_coef=args.taco_coef,
                        taco_alpha=args.taco_alpha,
                        taco_suppression=args.taco_suppression,
                        token_exact_coef=token_exact_effective_coef,
                        rl_zvp_exact_coef=args.rl_zvp_exact_coef,
                        rl_zvp_alpha=args.rl_zvp_alpha,
                        rldf_coef=args.rldf_coef,
                        rldf_probability_threshold=(
                            args.rldf_probability_threshold
                        ),
                        row_exact_coef=args.row_exact_coef,
                        trajectory_delta_coef=args.trajectory_delta_coef,
                        continuous_time_rtg_coef=args.continuous_time_rtg_coef,
                        denoising_progress_coef=args.denoising_progress_coef,
                        stepwise_advantage_coef=args.stepwise_advantage_coef,
                        fixed_state_step_coef=args.fixed_state_step_coef,
                        critic_gae_coef=args.critic_gae_coef,
                        use_gspo_clipping=args.policy_epochs > 1,
                        psn_importance_cap=args.psn_importance_cap,
                        holder_p=holder_p,
                        apmpo_p=apmpo_p,
                        apmpo_clip_high=apmpo_clip_high,
                        pmpo_ess_clip_threshold=(
                            args.pmpo_ess_clip_threshold
                        ),
                        pmpo_log_clip=args.pmpo_log_clip,
                        pmpo_p_min=args.pmpo_p_min,
                        pmpo_p_max=args.pmpo_p_max,
                        pmpo_bisection_steps=args.pmpo_bisection_steps,
                        gspo_clip_low=args.gspo_clip_low,
                        gspo_clip_high=args.gspo_clip_high,
                        group_size=args.group_size,
                        dpo_beta=args.dpo_beta,
                        dpo_min_reward_gap=args.dpo_min_reward_gap,
                        lightning_nll_coef=args.lightning_nll_coef,
                    )
                )
            _validate_exact_action_replay_metrics(
                policy_epoch_metrics[-1],
                action_score=args.reinforce_action_score,
            )
            on_policy_elbo_epoch_metrics.append(
                _on_policy_elbo_self_distill_backward(
                    train_state.model,
                    rollout_batch,
                    result,
                    coefficient=args.on_policy_elbo_coef,
                    mask_samples=args.on_policy_elbo_mask_samples,
                    timestep_region=args.on_policy_elbo_timestep_region,
                    generator=on_policy_elbo_generator,
                )
            )
            sft_epoch_metrics.append(
                _supervised_backward(
                    train_state.model,
                    prompt_batch,
                    coefficient=args.sft_coef,
                )
            )
            if args.token_objective in {"slim_grpo", "espo"}:
                grad_norms.append(
                    policy_epoch_metrics[-1][
                        "slim_grad_norm"
                        if args.token_objective == "slim_grpo"
                        else "espo_grad_norm"
                    ]
                )
            else:
                grad_norms.append(
                    float(
                        torch.nn.utils.clip_grad_norm_(
                            train_state.model.parameters(), args.max_grad_norm
                        )
                    )
                )
            if trafl_normalizer is not None:
                trafl_head_grad_norms.append(
                    float(
                        torch.nn.utils.clip_grad_norm_(
                            trafl_normalizer.parameters(), args.max_grad_norm
                        )
                    )
                )
            if args.token_objective not in {"slim_grpo", "espo"}:
                for optimizer in train_state.optimizers:
                    optimizer.step()
            if trafl_optimizer is not None:
                trafl_optimizer.step()

        dtm_phase_promoted = False
        if args.token_objective == "dtm":
            if frozen_score_reference_model is None:
                raise RuntimeError("DTM reference model was not initialized")
            if args.dtm_reference_update == "phase_boundary_ema_promotion":
                if dtm_ema_helper is None:
                    raise RuntimeError("DTM phase EMA was not initialized")
                dtm_ema_helper.update(train_state.model)
                if step % args.dtm_phase_steps == 0:
                    dtm_ema_helper = _promote_dtm_phase(
                        train_state.model,
                        frozen_score_reference_model,
                        dtm_ema_helper,
                        decay=args.dtm_ema_decay,
                    )
                    dtm_phase_promoted = True

        if args.critic_gae_coef > 0:
            assert critic is not None
            assert target_critic is not None
            assert critic_optimizer is not None
            assert critic_features is not None
            if args.critic_credit_mode == "passk_mc_exact":
                critic_metrics.update(
                    _critic_passk_mc_update(
                        critic,
                        critic_optimizer,
                        critic_features,
                        result.reward_metrics["exact"],
                        target_k=args.critic_pass_k,
                        brier_coef=args.critic_brier_coef,
                        prompt_anchor_coef=args.critic_prompt_anchor_coef,
                        epochs=args.critic_epochs,
                    )
                )
            else:
                critic_metrics.update(
                    _critic_update(
                        critic,
                        target_critic,
                        critic_optimizer,
                        critic_features,
                        result.rewards,
                        epochs=args.critic_epochs,
                        polyak=args.critic_polyak,
                    )
                )

        policy_metrics = {
            key: sum(row[key] for row in policy_epoch_metrics) / args.policy_epochs
            for key in policy_epoch_metrics[0]
        }
        policy_metrics.update(apmpo_feedback_metrics)
        if args.token_objective in {"slim_grpo", "espo"}:
            optimizer_updates_total += int(
                round(
                    policy_metrics[
                        "slim_optimizer_updates"
                        if args.token_objective == "slim_grpo"
                        else "espo_optimizer_updates"
                    ]
                )
            )
        else:
            optimizer_updates_total += args.policy_epochs
        sft_metrics = {
            key: sum(row[key] for row in sft_epoch_metrics) / args.policy_epochs
            for key in sft_epoch_metrics[0]
        }
        on_policy_elbo_metrics = {
            key: sum(row[key] for row in on_policy_elbo_epoch_metrics)
            / args.policy_epochs
            for key in on_policy_elbo_epoch_metrics[0]
        }
        grad_norm = sum(grad_norms) / args.policy_epochs
        trafl_head_grad_norm = (
            sum(trafl_head_grad_norms) / len(trafl_head_grad_norms)
            if trafl_head_grad_norms
            else 0.0
        )

        train_state.step = step
        elapsed = time.monotonic() - started
        shaped_group_metrics = _group_shaped_activity_metrics(
            result.rewards,
            group_size=args.group_size,
        )
        exact_group_metrics = _group_exact_activity_metrics(
            result.reward_metrics["exact"],
            group_size=args.group_size,
        )
        gepo_entropy_metrics = _gepo_group_entropy_diagnostics(
            result.rollout_token_log_prob,
            result.advantages,
            result.reward_metrics["exact"],
            group_size=args.group_size,
        )
        metrics = {
            "rl/reward": float(result.rewards.mean()),
            "rl/reward_std": float(result.rewards.std(correction=0)),
            **{f"rl/{key}": value for key, value in shaped_group_metrics.items()},
            "rl/active_group_fraction": float(
                result.active_groups.to(torch.float32).mean()
            ),
            "rl/exact": float(result.reward_metrics["exact"].mean()),
            "rl/content_exact_without_shape": float(
                result.reward_metrics["content_exact_without_shape"].mean()
            ),
            "rl/decoded_exact": float(
                result.reward_metrics["decoded_exact"].mean()
            ),
            "rl/decoded_exact_bonus": float(
                result.reward_metrics["decoded_exact_bonus"].mean()
            ),
            "rl/strict_exact": float(
                result.reward_metrics["strict_exact"].mean()
            ),
            **{f"rl/{key}": value for key, value in exact_group_metrics.items()},
            **{f"rl/{key}": value for key, value in gepo_entropy_metrics.items()},
            "rl/dimensions": float(result.reward_metrics["dimensions"].mean()),
            "rl/cell_accuracy": float(
                result.reward_metrics["cell_accuracy"].mean()
            ),
            "rl/invalid_fraction": float(
                result.reward_metrics["invalid_fraction"].mean()
            ),
            "rl/unique_fraction": float(
                torch.unique(result.predictions, dim=0).shape[0]
                / result.predictions.shape[0]
            ),
            "rl/augmentation_views": args.augmentation_views,
            "rl/boundary_step_mean": float(
                np.mean([record.step_index for record in result.records])
            ),
            "rl/boundary_step_min": float(
                min(record.step_index for record in result.records)
            ),
            "rl/boundary_step_max": float(
                max(record.step_index for record in result.records)
            ),
            "rl/boundary_keep_count_mean": float(
                np.mean([record.keep_count for record in result.records])
            ),
            "rl/boundary_keep_count_min": float(
                min(record.keep_count for record in result.records)
            ),
            "rl/boundary_keep_count_max": float(
                max(record.keep_count for record in result.records)
            ),
            "rl/boundary_selection_entropy": float(
                0.0
                if args.gradient_boundary_selection == "rldf_weighted"
                else np.mean(
                    [
                        record.selection_entropy
                        for record in result.records
                        if record.selection_entropy is not None
                    ]
                )
            ),
            "rl/boundary_selection_surprisal": float(
                np.mean(
                    [
                        record.selection_entropy
                        for record in result.records
                        if record.selection_entropy is not None
                    ]
                )
                if args.gradient_boundary_selection == "rldf_weighted"
                else 0.0
            ),
            "train/grad_norm": float(grad_norm),
            "train/trafl_head_grad_norm": float(trafl_head_grad_norm),
            "train/steps_per_second": step / max(elapsed, 1e-6),
            "train/max_cuda_memory_allocated_gib": (
                torch.cuda.max_memory_allocated() / float(1 << 30)
                if torch.cuda.is_available()
                else 0.0
            ),
            "train/max_cuda_memory_reserved_gib": (
                torch.cuda.max_memory_reserved() / float(1 << 30)
                if torch.cuda.is_available()
                else 0.0
            ),
            "train/optimizer_updates": optimizer_updates_total,
            "train/optimizer_updates_per_second": (
                optimizer_updates_total / max(elapsed, 1e-6)
            ),
            "train/policy_epochs": args.policy_epochs,
            "train/rollout_parameter_noise_relative_std": (
                args.rollout_parameter_noise_relative_std
            ),
            "train/psn_importance_cap": args.psn_importance_cap,
            "train/effective_prompt_batch": effective_batch,
            "train/set": set_name,
            "train/dtm_phase_index": (
                (step - 1) // args.dtm_phase_steps
                if args.token_objective == "dtm"
                else 0
            ),
            "train/dtm_phase_step": (
                (step - 1) % args.dtm_phase_steps + 1
                if args.token_objective == "dtm"
                else 0
            ),
            "train/dtm_phase_promoted": float(dtm_phase_promoted),
            "rl/token_exact_anneal_scale": token_exact_anneal_scale,
            "rl/token_exact_effective_coef": token_exact_effective_coef,
            "rl/mosc_enabled": float(args.mosc),
            "rl/mosc_reveal_context": float(
                args.mosc and args.mosc_reveal_context
            ),
            "rl/mosc_mixed_context": float(
                args.mosc and args.mosc_mixed_context
            ),
            "rl/mosc_region_stage": float(
                ("cell", "patch", "row", "column", "full").index(
                    mosc_context.region_kind
                )
                if mosc_context is not None
                else -1
            ),
            **{f"rl/{key}": value for key, value in policy_metrics.items()},
            **{
                f"rl/{key}": value
                for key, value in on_policy_elbo_metrics.items()
            },
            **{f"train/{key}": value for key, value in sft_metrics.items()},
            **critic_metrics,
            **dga_metrics,
        }
        if result.trajectory_delta_active_groups is not None:
            metrics["rl/trajectory_delta_active_group_fraction"] = float(
                result.trajectory_delta_active_groups.to(torch.float32).mean()
            )
        if result.continuous_time_active_groups is not None:
            metrics["rl/continuous_time_active_group_fraction"] = float(
                result.continuous_time_active_groups.to(torch.float32).mean()
            )
        if result.critic_gae_active_groups is not None:
            metrics["critic/active_group_fraction"] = float(
                result.critic_gae_active_groups.to(torch.float32).mean()
            )
        if result.stepwise_active_groups is not None:
            metrics["rl/stepwise_active_group_fraction"] = float(
                result.stepwise_active_groups.to(torch.float32).mean()
            )
        for key in (
            "bundle_reward",
            "mean_view_reward",
            "minimum_view_reward",
            "view_consistency",
            "token_exact_correct_fraction",
            "token_exact_active_cell_fraction",
            "token_exact_eligible_candidate_fraction",
            "row_exact_correct_fraction",
            "row_exact_active_row_fraction",
            "trajectory_final_potential",
            "trajectory_delta",
            "trajectory_regression",
            "potential_correct_fraction",
            "potential_incorrect_fraction",
            "potential_committed_fraction",
            "potential_exact",
            "continuous_time_running_reward",
            "continuous_time_normalized_running_reward",
            "continuous_time_terminal_advantage",
            "continuous_time_reward_to_go",
            "continuous_time_running_std",
            "continuous_time_terminal_std",
            "continuous_time_active_fraction",
            "continuous_time_full_step_potential",
            "continuous_time_retained_advantage",
            "denoising_progress_delta",
            "denoising_progress_zscore",
            "denoising_progress_weight",
            "denoising_progress_active_fraction",
            "dpr_baseline_success",
            "dpr_process_success",
            "dpr_process_reward",
            "dpr_gated_process_reward",
            "dpr_positive_outcome",
            "dpr_total_advantage",
            "dpr_active_group",
            "dpr_suffix_exact",
            "dpr_selected_boundary_step",
            "dpr_suffix_action_steps",
            "dpr_suffix_dimensions",
            "dpr_suffix_cell_accuracy",
            "dpr_suffix_invalid_fraction",
            "stepwise_greedy_reward",
            "stepwise_reward_delta",
            "stepwise_aggregated_reward",
            "stepwise_turning_point",
            "stepwise_latent_cosine_similarity",
            "stepwise_latent_cosine_delta",
            "stepwise_latent_reward_correlation",
            "stepwise_effective_reward",
            "stepwise_joint_gain",
            "stepwise_joint_advantage",
            "stepwise_joint_mean",
            "stepwise_joint_std",
            "stepwise_joint_active_fraction",
            "stepwise_joint_boundary_abs",
            "stepwise_joint_boundary_abs_first",
            "stepwise_joint_boundary_abs_last",
            "stepwise_joint_boundary_abs_ratio",
            "stepwise_joint_max_abs_boundary_fraction",
            "stepwise_greedy_exact",
            "stepwise_greedy_dimensions",
            "stepwise_greedy_cell_accuracy",
            "stepwise_greedy_invalid_fraction",
            "fixed_state_branch_reward",
            "fixed_state_branch_advantage",
            "fixed_state_branch_advantage_abs",
            "fixed_state_active",
            "fixed_state_action_count",
            "fixed_state_boundary_index",
            "fixed_state_branch_exact",
            "fixed_state_branch_dimensions",
            "fixed_state_branch_cell_accuracy",
            "fixed_state_branch_invalid_fraction",
            "pkpo_pass_at_k_estimate",
            "pkpo_fail_weight",
            "pkpo_advantage_abs",
            "pkpo_correct_fail_weight",
            "pkpo_wrong_fail_weight",
            "sign_advantage_abs",
            "sign_all_fail_group_fraction",
            "sign_all_pass_group_fraction",
            "sign_mixed_group_fraction",
            "mosc_region_exact",
            "mosc_region_cell_accuracy",
            "mosc_hidden_action_fraction",
            "full_output_decoded_exact",
            "full_output_cell_accuracy",
        ):
            if key in result.reward_metrics:
                metrics[f"rl/{key}"] = float(result.reward_metrics[key].mean())
        # W&B is convenient for live monitoring, but experiment selection and
        # diagnostics must remain reproducible when the service is unavailable.
        # Each line is a complete post-update record; opening in append mode for
        # every step also keeps all prior records durable after an interrupted
        # remote process.
        with (output_dir / "training_metrics.jsonl").open(
            "a", encoding="utf-8"
        ) as metrics_stream:
            metrics_stream.write(
                json.dumps({"step": step, **metrics}, sort_keys=True) + "\n"
            )
        wandb.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                "[rl] "
                f"step={step}/{args.steps} reward={metrics['rl/reward']:.4f} "
                f"exact={metrics['rl/exact']:.4f} "
                f"cell={metrics['rl/cell_accuracy']:.4f} "
                f"active_groups={metrics['rl/active_group_fraction']:.3f} "
                f"exact_dead={metrics['rl/exact_all_wrong_group_fraction']:.3f} "
                f"exact_mixed={metrics['rl/exact_mixed_group_fraction']:.3f} "
                f"unique={metrics['rl/unique_fraction']:.3f} "
                f"grad={metrics['train/grad_norm']:.3f} "
                f"steps_s={metrics['train/steps_per_second']:.4f}",
                flush=True,
            )

        if step % args.checkpoint_interval == 0 or step == args.steps:
            save_train_state(config, train_state)
            if critic is not None and target_critic is not None:
                assert critic_optimizer is not None
                _save_critic_checkpoint(
                    args,
                    critic,
                    target_critic,
                    critic_optimizer,
                    step=step,
                )
            if trafl_normalizer is not None and trafl_optimizer is not None:
                _save_trafl_checkpoint(
                    args,
                    trafl_normalizer,
                    trafl_optimizer,
                    step=step,
                )
            if dga_energy_head is not None and dga_energy_optimizer is not None:
                _save_dga_checkpoint(
                    args,
                    dga_energy_head,
                    dga_energy_optimizer,
                    step=step,
                )

        del prompt_batch, rollout_batch, result

    print(
        "[rl] Complete | "
        f"elapsed={time.monotonic() - started:.1f}s "
        f"peak_allocated={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB "
        f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.2f}GiB"
    )
    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
