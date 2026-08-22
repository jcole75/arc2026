#!/usr/bin/env python3
"""Train a small revocable remasking policy around a frozen DRM checkpoint."""

from __future__ import annotations

import argparse
import hashlib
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
    RevocableSchedulerHead,
    apply_position_action,
    arc_verifier_reward,
    group_centered_rewards,
    group_relative_advantages,
    load_prism_quality_head_checkpoint,
    policy_log_probs,
    retained_cell_correctness_reward,
    repeat_batch,
    revocable_scheduler_features,
    sample_scheduler_actions,
    scheduler_position_log_prob,
    self_aware_scheduler_reward,
)
from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
from pretrain import (
    PretrainConfig,
    _attach_elastic_recurrence_controls,
    create_dataloader,
    init_train_state,
)


FEATURE_SCHEMA = [
    "top_token_confidence",
    "token_entropy",
    "current_mask_bit",
    "normalized_time",
    "row_coordinate",
    "column_coordinate",
]
REMEDI_FEATURE_SCHEMA = FEATURE_SCHEMA + ["remedi_confidence_probability"]
LATENT_UPM_FEATURE_SCHEMA = [
    "frozen_final_decode_hidden",
    "current_mask_bit",
    "normalized_time",
    "row_coordinate",
    "column_coordinate",
]
POLICY_SEMANTICS = "revocable_eligible_ordered_prefix_v1"
CONFIDENCE_REFERENCE_POLICY_SEMANTICS = "revocable_confidence_reference_ordered_prefix_v1"
REMEDI_POLICY_SEMANTICS = "revocable_eligible_ordered_prefix_with_remedi_prior_v1"
LATENT_UPM_POLICY_SEMANTICS = "revocable_latent_upm_ordered_prefix_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument(
        "--quality-head-checkpoint",
        help=(
            "Optional source-matched RemeDi dense-confidence checkpoint. "
            "Its stopped probability initializes the Plackett-Luce policy; "
            "RL trains only the zero-initialized scheduler residual."
        ),
    )
    parser.add_argument(
        "--feature-mode",
        choices=("summary", "latent_upm"),
        default="summary",
        help=(
            "Use handcrafted logit summaries or the frozen final DRM cell states for the generation-order controller."
        ),
    )
    parser.add_argument("--data-path")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--feedforward-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--policy-epochs", type=int, default=2)
    parser.add_argument("--ppo-clip", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument(
        "--confidence-reference-temperature",
        type=float,
        help=(
            "Initialize from and optionally regularize toward a stochastic "
            "top-token-confidence Plackett-Luce policy. Omit for the existing "
            "uniform-reference scheduler."
        ),
    )
    parser.add_argument(
        "--reference-kl-coef",
        type=float,
        default=0.0,
        help=(
            "Weight for the trajectory-level confidence-reference UPO KL "
            "gradient surrogate. Requires --confidence-reference-temperature."
        ),
    )
    parser.add_argument("--adam-beta2", type=float, default=0.99)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument(
        "--advantage-normalization",
        choices=("center", "standardize"),
        default="center",
        help=(
            "Center-only matches Learning Unmasking Policies; standardize "
            "also divides by each group's reward standard deviation."
        ),
    )
    parser.add_argument(
        "--boundary-reward-coef",
        type=float,
        default=0.0,
        help=("Weight for support-only group-relative retained-cell correctness credit at each scheduler boundary."),
    )
    parser.add_argument(
        "--terminal-reward-coef",
        type=float,
        default=1.0,
        help="Weight for the terminal ARC verifier advantage.",
    )
    parser.add_argument(
        "--self-aware-reward-coef",
        type=float,
        default=0.0,
        help=(
            "Weight for the group-relative frozen-denoiser path-likelihood "
            "return. The boundary means are summed over the rollout and the "
            "resulting trajectory advantage is replayed at every boundary."
        ),
    )
    parser.add_argument("--max-grad-norm", type=float, default=0.2)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--checkpoint-keep", type=int, default=4)
    parser.add_argument(
        "--save-initial-checkpoint",
        action="store_true",
        help="Persist the exact pre-update scheduler as step zero.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", default="ARC-2026-DRM-Scheduler-RL")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(args: argparse.Namespace) -> PretrainConfig:
    raw = yaml.safe_load(Path(args.source_config).read_text(encoding="utf-8"))
    raw.update(
        {
            "global_batch_size": args.prompt_batch_size,
            "epochs": max(int(raw.get("epochs", 1)), args.steps + 1),
            "max_steps": args.steps,
            "load_checkpoint": args.load_checkpoint,
            "resume_checkpoint_state": False,
            "checkpoint_path": args.output_dir,
            "run_name": args.run_name or "drm_revocable_scheduler_" + time.strftime("%Y%m%d_%H%M%S"),
            "project_name": args.wandb_project,
            "seed": args.seed,
            "support_aux_loss": "none",
            "support_aux_weight": 0.0,
            "support_aux_views": False,
            "eval_interval": None,
            "evaluators": [],
        }
    )
    if args.data_path:
        path = str(Path(args.data_path).resolve())
        raw["data_paths"] = [path]
        raw["data_paths_test"] = [path]
        raw["data_sampling_weights"] = None
    config = PretrainConfig(**raw)
    augmentation_contract = {
        key: bool(getattr(config, key))
        for key in (
            "augment_train",
            "augment_dihedral",
            "augment_color",
            "augment_translate",
        )
    }
    if not all(augmentation_contract.values()):
        raise ValueError(
            "revocable scheduler RL requires complete dynamic online dihedral, color, and translation augmentations"
        )
    return config


def _base_model(wrapped_model: nn.Module) -> nn.Module:
    model = getattr(wrapped_model, "_orig_mod", wrapped_model)
    model = getattr(model, "model", model)
    if not hasattr(model, "core"):
        raise TypeError("expected an ACT loss wrapper around RecursiveReasoningModel")
    return model


def _to_device(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {key: value.cuda(non_blocking=True) for key, value in batch.items()}


def _batch_stream(loader) -> Iterator[tuple[str, Dict[str, torch.Tensor], int]]:
    while True:
        yielded = False
        for item in loader:
            yielded = True
            yield item
        if not yielded:
            raise RuntimeError("training dataloader yielded no full batch")


def _rollout_clocks(
    grid: torch.Tensor,
    *,
    timestep: int,
    num_train_timesteps: int,
    mask_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = grid.shape[0]
    outer_timestep = torch.full(
        (batch,),
        float(timestep) / num_train_timesteps,
        device=grid.device,
        dtype=torch.float32,
    )
    mask_fraction = grid.eq(mask_token_id).to(torch.float32).mean(dim=1)
    return outer_timestep, mask_fraction


@torch.no_grad()
def generate_scheduler_rollouts(
    wrapped_model: nn.Module,
    scheduler: RevocableSchedulerHead,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    group_size: int,
    generator: torch.Generator,
    use_quality_prior: bool = False,
    use_latent_features: bool = False,
    confidence_reference_temperature: float | None = None,
) -> tuple[
    Dict[str, torch.Tensor],
    torch.Tensor,
    list[dict[str, torch.Tensor]],
    torch.Tensor,
    dict[str, torch.Tensor],
    torch.Tensor,
    dict[str, torch.Tensor],
]:
    """Roll out greedy DRM tokens with stochastic scheduler-only decisions."""

    base = _base_model(wrapped_model)
    base.eval()
    scheduler.eval()
    rollout_batch = repeat_batch(prompt_batch, group_size)
    carry: ACTLoopState = base.initial_carry(rollout_batch)
    timesteps = base.get_drm_inference_timesteps()
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    mask_token_id = int(base.config.mask_token_id)
    grid_size = math.isqrt(int(base.config.seq_len))
    if grid_size * grid_size != int(base.config.seq_len):
        raise ValueError("revocable scheduler requires a square DRM sequence")
    puzzle_prefix = base.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full_like(rollout_batch["inputs"], mask_token_id)
    records: list[dict[str, torch.Tensor]] = []
    boundary_rewards: list[torch.Tensor] = []
    boundary_metric_rows: dict[str, list[torch.Tensor]] = {
        "correct_fraction": [],
        "invalid_fraction": [],
        "retained_count": [],
    }
    self_aware_rewards: list[torch.Tensor] = []
    self_aware_metric_rows: dict[str, list[torch.Tensor]] = {
        "mean_target_log_prob": [],
        "selected_target_accuracy": [],
        "selected_count": [],
        "active": [],
    }
    final_predictions = None

    for timestep in timesteps:
        new_carry, outputs = base(carry=carry, batch=rollout_batch)
        logits = outputs["logits"]
        predictions = policy_log_probs(
            logits,
            mask_token_id=mask_token_id,
            temperature=1.0,
        ).argmax(dim=-1)
        final_predictions = predictions
        proportion = float(timestep) / train_timesteps
        eligible = predictions.ne(0)
        eligible_counts = eligible.sum(dim=1)
        num_to_mask = torch.minimum(
            (proportion * eligible_counts.to(torch.float32)).to(torch.long),
            eligible_counts,
        )
        keep_counts = eligible_counts - num_to_mask
        policy_eligible = eligible.clone()
        empty = ~policy_eligible.any(dim=1)
        if bool(empty.any()):
            policy_eligible[empty, 0] = True
        if use_quality_prior and "prism_quality_logits" not in outputs:
            raise RuntimeError("RemeDi scheduler rollouts require an attached quality head")
        features = revocable_scheduler_features(
            logits,
            current_grid,
            mask_token_id=mask_token_id,
            step_fraction=proportion,
            grid_size=grid_size,
            quality_probabilities=(torch.sigmoid(outputs["prism_quality_logits"]) if use_quality_prior else None),
            hidden_states=(
                new_carry.recurrent_state.decode_latent[:, base.core.puzzle_emb_len :] if use_latent_features else None
            ),
        )
        scores = scheduler(features, policy_eligible)
        actions = sample_scheduler_actions(
            scores,
            policy_eligible,
            keep_count=keep_counts,
            generator=generator,
        )
        record = {
            "features": features.detach(),
            "eligible": policy_eligible.detach(),
            "position_order": actions.position_order.detach(),
            "keep_counts": keep_counts.detach(),
            "old_log_prob": actions.position_log_prob.detach(),
        }
        if confidence_reference_temperature is not None:
            reference_scores = features[..., 0].to(torch.float32) / float(confidence_reference_temperature)
            record["old_trajectory_log_prob"] = scheduler_position_log_prob(
                scores,
                actions.position_order,
                policy_eligible,
                keep_count=keep_counts,
                normalize_by_keep_count=False,
            ).detach()
            record["reference_trajectory_log_prob"] = scheduler_position_log_prob(
                reference_scores,
                actions.position_order,
                policy_eligible,
                keep_count=keep_counts,
                normalize_by_keep_count=False,
            ).detach()
        records.append(record)
        self_aware_reward, self_aware_metrics = self_aware_scheduler_reward(
            logits,
            rollout_batch["labels"],
            actions.position_order,
            keep_count=keep_counts,
            mask_token_id=mask_token_id,
        )
        self_aware_rewards.append(self_aware_reward)
        for metric_name in self_aware_metric_rows:
            self_aware_metric_rows[metric_name].append(
                self_aware_metrics[metric_name]
            )
        next_grid = apply_position_action(
            predictions,
            actions.position_order,
            keep_count=keep_counts,
            mask_token_id=mask_token_id,
        )
        retained_reward, retained_metrics = retained_cell_correctness_reward(
            next_grid,
            rollout_batch["labels"],
            mask_token_id=mask_token_id,
        )
        boundary_rewards.append(retained_reward)
        for metric_name in boundary_metric_rows:
            boundary_metric_rows[metric_name].append(retained_metrics[metric_name])
        outer_timestep, mask_fraction = _rollout_clocks(
            next_grid,
            timestep=int(timestep),
            num_train_timesteps=train_timesteps,
            mask_token_id=mask_token_id,
        )
        full_embedding = base.core._embed_labels(next_grid, carry.task_prefix)
        decode_latent = torch.cat(
            [puzzle_prefix, full_embedding[:, base.core.puzzle_emb_len :]],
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

    if final_predictions is None:
        raise RuntimeError("frozen DRM produced no scheduler rollout")
    return (
        rollout_batch,
        final_predictions,
        records,
        torch.stack(boundary_rewards),
        {metric_name: torch.stack(metric_rows) for metric_name, metric_rows in boundary_metric_rows.items()},
        torch.stack(self_aware_rewards),
        {
            metric_name: torch.stack(metric_rows)
            for metric_name, metric_rows in self_aware_metric_rows.items()
        },
    )


def scheduler_ppo_loss(
    scheduler: RevocableSchedulerHead,
    records: list[dict[str, torch.Tensor]],
    advantages: torch.Tensor,
    *,
    clip_width: float,
    entropy_coefficient: float,
    reference_kl_coefficient: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Terminal GRPO credit replayed over each revocable scheduler boundary."""

    if not math.isfinite(reference_kl_coefficient) or reference_kl_coefficient < 0:
        raise ValueError("scheduler reference KL coefficient must be nonnegative")
    if not records or advantages.ndim not in (1, 2):
        raise ValueError("scheduler PPO requires records and vector/matrix advantages")
    if advantages.ndim == 1:
        if advantages.shape[0] != records[0]["features"].shape[0]:
            raise ValueError("scheduler advantage batch does not match records")
        per_boundary_advantages = advantages.unsqueeze(0).expand(len(records), -1)
    else:
        expected = (len(records), records[0]["features"].shape[0])
        if tuple(advantages.shape) != expected:
            raise ValueError(f"scheduler boundary advantages must have shape {expected}")
        per_boundary_advantages = advantages
    surrogates = []
    entropies = []
    ratios = []
    clipped = []
    active_boundaries = []
    current_trajectory_log_probs = []
    old_trajectory_log_probs = []
    reference_trajectory_log_probs = []
    for boundary_index, record in enumerate(records):
        scores = scheduler(record["features"], record["eligible"])
        log_prob = scheduler_position_log_prob(
            scores,
            record["position_order"],
            record["eligible"],
            keep_count=record["keep_counts"],
        )
        if reference_kl_coefficient > 0:
            missing = {
                "old_trajectory_log_prob",
                "reference_trajectory_log_prob",
            } - record.keys()
            if missing:
                raise ValueError("confidence-reference KL record is missing " + ", ".join(sorted(missing)))
            current_trajectory_log_probs.append(
                scheduler_position_log_prob(
                    scores,
                    record["position_order"],
                    record["eligible"],
                    keep_count=record["keep_counts"],
                    normalize_by_keep_count=False,
                )
            )
            old_trajectory_log_probs.append(record["old_trajectory_log_prob"])
            reference_trajectory_log_probs.append(record["reference_trajectory_log_prob"])
        ratio = torch.exp(log_prob - record["old_log_prob"])
        clipped_ratio = ratio.clamp(1 - clip_width, 1 + clip_width)
        surrogates.append(
            torch.minimum(
                ratio * per_boundary_advantages[boundary_index],
                clipped_ratio * per_boundary_advantages[boundary_index],
            )
        )
        ratios.append(ratio)
        clipped.append(ratio.ne(clipped_ratio))

        eligible_counts = record["eligible"].sum(dim=1)
        active = record["keep_counts"].gt(0) & record["keep_counts"].lt(eligible_counts)
        active_boundaries.append(active)
        finite_scores = scores.masked_fill(~record["eligible"], -1e9)
        probabilities = torch.softmax(finite_scores, dim=1)
        log_probabilities = torch.log_softmax(finite_scores, dim=1)
        entropy = -(probabilities * log_probabilities).sum(dim=1)
        entropies.append(torch.where(active, entropy, torch.zeros_like(entropy)))

    surrogate = torch.stack(surrogates)
    entropy_values = torch.stack(entropies)
    active = torch.stack(active_boundaries)
    entropy = entropy_values.sum() / active.sum().clamp_min(1)
    reference_kl_surrogate = surrogate.new_zeros(())
    reference_log_ratio = surrogate.new_zeros(surrogate.shape[1])
    reference_importance_ratio = surrogate.new_ones(surrogate.shape[1])
    if reference_kl_coefficient > 0:
        current_trajectory = torch.stack(current_trajectory_log_probs).sum(dim=0)
        old_trajectory = torch.stack(old_trajectory_log_probs).sum(dim=0)
        reference_trajectory = torch.stack(reference_trajectory_log_probs).sum(dim=0)
        reference_log_ratio = current_trajectory - reference_trajectory
        log_importance_ratio = current_trajectory - old_trajectory
        reference_importance_ratio = torch.exp(log_importance_ratio.clamp(-20, 20))
        # Eq. 26 of UPO: stop-gradient trajectory importance weighting times
        # (1 + log p_phi/p_ref), followed by the current trajectory score.
        kappa = (reference_importance_ratio * (1 + reference_log_ratio)).detach()
        reference_kl_surrogate = (kappa * current_trajectory).mean()
    loss = -surrogate.mean() + float(reference_kl_coefficient) * reference_kl_surrogate - entropy_coefficient * entropy
    return loss, {
        "policy_loss": -surrogate.mean().detach(),
        "entropy": entropy.detach(),
        "ratio": torch.stack(ratios).detach(),
        "clip_fraction": torch.stack(clipped).to(torch.float32).mean().detach(),
        "active_boundary_fraction": active.to(torch.float32).mean().detach(),
        "reference_kl_surrogate": reference_kl_surrogate.detach(),
        "reference_trajectory_log_ratio": reference_log_ratio.detach(),
        "reference_importance_ratio": reference_importance_ratio.detach(),
    }


def _learning_rate(args: argparse.Namespace, step: int) -> float:
    if step <= args.warmup_steps and args.warmup_steps:
        return args.learning_rate * step / args.warmup_steps
    denominator = max(args.steps - args.warmup_steps, 1)
    progress = min(max((step - args.warmup_steps) / denominator, 0.0), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return args.learning_rate * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)


def _scheduler_advantages(
    rewards: torch.Tensor,
    *,
    group_size: int,
    normalization: str,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build scheduler advantages and identify non-tied prompt groups."""

    if normalization == "standardize":
        return group_relative_advantages(
            rewards,
            group_size=group_size,
            epsilon=epsilon,
        )
    if normalization != "center":
        raise ValueError(f"unknown scheduler advantage normalization: {normalization}")
    advantages = group_centered_rewards(rewards, group_size=group_size)
    grouped = rewards.reshape(-1, group_size)
    active = grouped.std(dim=1, correction=0) > epsilon
    return advantages, active


def _has_scheduler_signal(
    advantages: torch.Tensor,
    *,
    epsilon: float = 1e-6,
) -> bool:
    """Return whether a rollout batch contains finite policy-gradient credit."""

    if advantages.numel() == 0 or not bool(torch.isfinite(advantages).all()):
        return False
    return bool(advantages.abs().amax() >= epsilon)


def save_scheduler_checkpoint(
    scheduler: RevocableSchedulerHead,
    optimizer: torch.optim.Optimizer,
    *,
    output_dir: str | Path,
    step: int,
    keep: int,
    source_checkpoint: str | Path,
    source_checkpoint_sha256: str,
    scheduler_config: dict[str, int | float],
    training_config: dict,
    feature_schema: list[str] = FEATURE_SCHEMA,
    policy_semantics: str = POLICY_SEMANTICS,
    quality_head_checkpoint_sha256: str | None = None,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"revocable_scheduler_step_{step}.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(
        {
            "schema_version": 1,
            "feature_schema": feature_schema,
            "policy_semantics": policy_semantics,
            "source_checkpoint": str(Path(source_checkpoint).resolve()),
            "source_checkpoint_sha256": source_checkpoint_sha256,
            "scheduler_config": scheduler_config,
            "scheduler_state_dict": scheduler.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_step": step,
            "training_config": training_config,
            **(
                {"quality_head_checkpoint_sha256": (quality_head_checkpoint_sha256)}
                if quality_head_checkpoint_sha256 is not None
                else {}
            ),
        },
        temporary,
    )
    os.replace(temporary, destination)
    latest = output / "latest_revocable_scheduler.json"
    latest_tmp = latest.with_suffix(".json.tmp")
    latest_tmp.write_text(
        json.dumps(
            {
                "checkpoint": str(destination.resolve()),
                "step": step,
                "source_checkpoint_sha256": source_checkpoint_sha256,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(latest_tmp, latest)
    checkpoints = sorted(
        output.glob("revocable_scheduler_step_*.pt"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    for stale in checkpoints[:-keep]:
        stale.unlink()
    return destination


def _validate_args(args: argparse.Namespace) -> None:
    positive = (
        args.steps,
        args.prompt_batch_size,
        args.group_size,
        args.hidden_size,
        args.num_heads,
        args.num_layers,
        args.feedforward_size,
        args.policy_epochs,
        args.checkpoint_interval,
        args.checkpoint_keep,
    )
    if any(value <= 0 for value in positive) or args.group_size <= 1:
        raise ValueError("scheduler counts must be positive and group size > 1")
    if args.hidden_size % args.num_heads:
        raise ValueError("scheduler hidden size must be divisible by head count")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("scheduler learning rate must be positive")
    if args.warmup_steps < 0 or not 0 <= args.min_lr_ratio <= 1:
        raise ValueError("scheduler warmup and minimum LR ratio are invalid")
    if not 0 <= args.ppo_clip < 1:
        raise ValueError("scheduler PPO clip width must be in [0, 1)")
    if (
        args.entropy_coef < 0
        or args.boundary_reward_coef < 0
        or not math.isfinite(args.terminal_reward_coef)
        or args.terminal_reward_coef < 0
        or not math.isfinite(args.self_aware_reward_coef)
        or args.self_aware_reward_coef < 0
        or not math.isfinite(args.reference_kl_coef)
        or args.reference_kl_coef < 0
        or not 0 < args.adam_beta2 < 1
        or args.weight_decay < 0
        or args.max_grad_norm <= 0
    ):
        raise ValueError("scheduler entropy and gradient settings are invalid")
    if args.confidence_reference_temperature is not None and (
        not math.isfinite(args.confidence_reference_temperature) or args.confidence_reference_temperature <= 0
    ):
        raise ValueError("confidence-reference temperature must be positive")
    if args.reference_kl_coef > 0 and args.confidence_reference_temperature is None:
        raise ValueError("reference KL requires a confidence reference")
    if (
        args.terminal_reward_coef == 0
        and args.boundary_reward_coef == 0
        and args.self_aware_reward_coef == 0
        and args.reference_kl_coef == 0
    ):
        raise ValueError("scheduler training requires at least one active objective")
    if not Path(args.load_checkpoint).is_file():
        raise ValueError("scheduler source checkpoint must be one regular file")
    if args.quality_head_checkpoint is not None and not Path(args.quality_head_checkpoint).is_file():
        raise ValueError("scheduler quality-head checkpoint must be one regular file")
    if args.quality_head_checkpoint is not None and args.feature_mode != "summary":
        raise ValueError("RemeDi confidence and latent scheduler modes are exclusive")
    if args.confidence_reference_temperature is not None and (
        args.quality_head_checkpoint is not None or args.feature_mode != "summary"
    ):
        raise ValueError("confidence reference is exclusive with RemeDi and latent UPM modes")


def main() -> int:
    args = parse_args()
    _validate_args(args)
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    config = _load_config(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = _sha256(args.load_checkpoint)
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
    train_state.model.eval()
    train_state.model.requires_grad_(False)

    feature_schema = FEATURE_SCHEMA
    policy_semantics = POLICY_SEMANTICS
    quality_head_checkpoint_sha256 = None
    quality_target = None
    if args.quality_head_checkpoint is not None:
        quality_head_path = Path(args.quality_head_checkpoint).resolve()
        quality_head, quality_payload = load_prism_quality_head_checkpoint(
            quality_head_path,
            map_location="cpu",
        )
        if quality_payload["source_checkpoint_sha256"] != source_sha256:
            raise ValueError("RemeDi quality head source SHA-256 does not match scheduler DRM")
        quality_target = str(quality_payload["quality_target"])
        if not quality_target.startswith("RemeDi UPS:"):
            raise ValueError("quality-prior scheduler requires the dense RemeDi UPS target")
        quality_head_checkpoint_sha256 = _sha256(quality_head_path)
        base_model = _base_model(train_state.model)
        base_model.set_prism_quality_head(quality_head.cuda())
        feature_schema = REMEDI_FEATURE_SCHEMA
        policy_semantics = REMEDI_POLICY_SEMANTICS

    if args.feature_mode == "latent_upm":
        feature_schema = LATENT_UPM_FEATURE_SCHEMA
        policy_semantics = LATENT_UPM_POLICY_SEMANTICS
    elif args.confidence_reference_temperature is not None:
        policy_semantics = CONFIDENCE_REFERENCE_POLICY_SEMANTICS

    scheduler_config = {
        "input_dim": len(feature_schema),
        "hidden_dim": args.hidden_size,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "feedforward_dim": args.feedforward_size,
    }
    if quality_head_checkpoint_sha256 is not None:
        scheduler_config.update(
            {
                "prior_feature_index": len(REMEDI_FEATURE_SCHEMA) - 1,
                "prior_logit_scale": 1.0,
            }
        )
    elif args.feature_mode == "latent_upm":
        latent_hidden_dim = int(config.arch.hidden_size)
        scheduler_config.update(
            {
                "input_dim": latent_hidden_dim + 4,
                "feature_mode": "latent_upm",
                "latent_hidden_dim": latent_hidden_dim,
            }
        )
    elif args.confidence_reference_temperature is not None:
        scheduler_config.update(
            {
                "prior_feature_index": 0,
                "prior_logit_scale": 1.0 / args.confidence_reference_temperature,
                "prior_transform": "identity",
            }
        )
    scheduler = RevocableSchedulerHead(**scheduler_config).cuda()
    optimizer = torch.optim.AdamW(
        scheduler.parameters(),
        lr=args.learning_rate,
        betas=(0.9, args.adam_beta2),
        weight_decay=args.weight_decay,
    )
    run_name = config.run_name
    training_config = {
        **vars(args),
        "algorithm": (
            "frozen_drm_remedi_prior_residual_scheduler_grpo"
            if quality_head_checkpoint_sha256 is not None
            else (
                "frozen_drm_latent_upm_scheduler_grpo"
                if args.feature_mode == "latent_upm"
                else "frozen_drm_revocable_scheduler_grpo"
            )
        ),
        "token_policy": "greedy",
        "zero_advantage_behavior": (
            "reference_kl_only_update" if args.reference_kl_coef > 0 else "skip_optimizer_update"
        ),
        "reward": (
            "weighted_group_relative_terminal_boundary_and_self_aware_path"
        ),
        "exact_reward_semantics": (
            "evaluator_maximum_color_rectangle_at_augmented_output_origin"
        ),
        "exact_reward_mode": "decoded",
        "self_aware_reward_semantics": (
            "sum_of_boundary_mean_frozen_target_log_prob_replayed_over_trajectory"
            if args.self_aware_reward_coef > 0
            else "disabled"
        ),
        "source_checkpoint_sha256": source_sha256,
        "feature_schema": feature_schema,
        "policy_semantics": policy_semantics,
        "quality_head_checkpoint_sha256": quality_head_checkpoint_sha256,
        "quality_target": quality_target,
        "quality_head_updates": 0,
        "reference_policy": (
            "stochastic_top_token_confidence_plackett_luce"
            if args.confidence_reference_temperature is not None
            else "uniform"
        ),
        "reference_kl_estimator": (
            "upo_trajectory_importance_weighted_score_gradient" if args.reference_kl_coef > 0 else "none"
        ),
    }
    (output_dir / "scheduler_run.json").write_text(
        json.dumps(training_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    run = wandb.init(
        project=args.wandb_project,
        name=run_name,
        config={"scheduler": training_config, "drm": config.model_dump()},
        settings=wandb.Settings(_disable_stats=True),
    )
    generator = torch.Generator(device="cuda").manual_seed(args.seed + 1_000_003)
    stream = _batch_stream(train_loader)
    started = time.monotonic()
    effective_updates = 0

    if args.save_initial_checkpoint:
        save_scheduler_checkpoint(
            scheduler,
            optimizer,
            output_dir=output_dir,
            step=0,
            keep=args.checkpoint_keep,
            source_checkpoint=args.load_checkpoint,
            source_checkpoint_sha256=source_sha256,
            scheduler_config=scheduler_config,
            training_config=training_config,
            feature_schema=feature_schema,
            policy_semantics=policy_semantics,
            quality_head_checkpoint_sha256=quality_head_checkpoint_sha256,
        )

    print(
        "[scheduler-rl] frozen DRM revocable scheduler | "
        f"steps={args.steps} prompts={args.prompt_batch_size} "
        f"group={args.group_size} policy_epochs={args.policy_epochs}",
        flush=True,
    )
    for step in range(1, args.steps + 1):
        set_name, cpu_batch, effective_batch = next(stream)
        prompt_batch = _to_device(cpu_batch)
        train_state.step = step
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        (
            rollout_batch,
            predictions,
            records,
            boundary_rewards,
            boundary_reward_metrics,
            self_aware_rewards,
            self_aware_reward_metrics,
        ) = generate_scheduler_rollouts(
            train_state.model,
            scheduler,
            prompt_batch,
            group_size=args.group_size,
            generator=generator,
            use_quality_prior=quality_head_checkpoint_sha256 is not None,
            use_latent_features=args.feature_mode == "latent_upm",
            confidence_reference_temperature=(args.confidence_reference_temperature),
        )
        rewards, reward_metrics = arc_verifier_reward(
            predictions,
            rollout_batch["labels"],
        )
        advantages, active_groups = _scheduler_advantages(
            rewards,
            group_size=args.group_size,
            normalization=args.advantage_normalization,
        )
        boundary_advantage_rows = []
        boundary_active_rows = []
        for boundary_reward in boundary_rewards:
            boundary_advantage, boundary_active = _scheduler_advantages(
                boundary_reward,
                group_size=args.group_size,
                normalization=args.advantage_normalization,
            )
            boundary_advantage_rows.append(boundary_advantage)
            boundary_active_rows.append(boundary_active)
        boundary_advantages = torch.stack(boundary_advantage_rows)
        boundary_active = torch.stack(boundary_active_rows)
        self_aware_trajectory_return = self_aware_rewards.sum(dim=0)
        self_aware_advantages, self_aware_active = _scheduler_advantages(
            self_aware_trajectory_return,
            group_size=args.group_size,
            normalization=args.advantage_normalization,
        )
        policy_advantages = (
            float(args.terminal_reward_coef) * advantages.unsqueeze(0)
            + float(args.boundary_reward_coef) * boundary_advantages
            + float(args.self_aware_reward_coef)
            * self_aware_advantages.unsqueeze(0)
        )
        lr = _learning_rate(args, step)
        policy_rows = []
        grad_norms = []
        effective_update = _has_scheduler_signal(policy_advantages) or (args.reference_kl_coef > 0)
        if effective_update:
            effective_updates += 1
            for _ in range(args.policy_epochs):
                optimizer.zero_grad(set_to_none=True)
                scheduler.train()
                loss, policy_metrics = scheduler_ppo_loss(
                    scheduler,
                    records,
                    policy_advantages,
                    clip_width=args.ppo_clip,
                    entropy_coefficient=args.entropy_coef,
                    reference_kl_coefficient=args.reference_kl_coef,
                )
                loss.backward()
                grad_norms.append(float(torch.nn.utils.clip_grad_norm_(scheduler.parameters(), args.max_grad_norm)))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.step()
                policy_rows.append(policy_metrics)
        else:
            # Match the released learned-unmasking trainer: tied groups do not
            # become entropy-only optimizer updates. We still compute detached
            # diagnostics so skipped batches remain visible.
            scheduler.eval()
            with torch.no_grad():
                _, policy_metrics = scheduler_ppo_loss(
                    scheduler,
                    records,
                    policy_advantages,
                    clip_width=args.ppo_clip,
                    entropy_coefficient=0.0,
                    reference_kl_coefficient=args.reference_kl_coef,
                )
            policy_rows.append(policy_metrics)
            grad_norms.append(0.0)
        scheduler.eval()

        metrics = {
            "rl/reward": float(rewards.mean()),
            "rl/reward_std": float(rewards.std(correction=0)),
            "rl/exact": float(reward_metrics["exact"].mean()),
            "rl/dimensions": float(reward_metrics["dimensions"].mean()),
            "rl/cell_accuracy": float(reward_metrics["cell_accuracy"].mean()),
            "rl/invalid_fraction": float(reward_metrics["invalid_fraction"].mean()),
            "rl/active_group_fraction": float(active_groups.float().mean()),
            "rl/boundary_reward": float(boundary_rewards.mean()),
            "rl/boundary_reward_std": float(boundary_rewards.std(correction=0)),
            "rl/boundary_retained_correct_fraction": float(boundary_reward_metrics["correct_fraction"].mean()),
            "rl/boundary_retained_invalid_fraction": float(boundary_reward_metrics["invalid_fraction"].mean()),
            "rl/boundary_retained_count": float(boundary_reward_metrics["retained_count"].mean()),
            "rl/active_boundary_reward_group_fraction": float(boundary_active.to(torch.float32).mean()),
            "rl/self_aware_boundary_reward": float(self_aware_rewards.mean()),
            "rl/self_aware_trajectory_return": float(
                self_aware_trajectory_return.mean()
            ),
            "rl/self_aware_trajectory_return_std": float(
                self_aware_trajectory_return.std(correction=0)
            ),
            "rl/self_aware_selected_target_accuracy": float(
                self_aware_reward_metrics["selected_target_accuracy"].mean()
            ),
            "rl/self_aware_selected_count": float(
                self_aware_reward_metrics["selected_count"].mean()
            ),
            "rl/self_aware_active_group_fraction": float(
                self_aware_active.to(torch.float32).mean()
            ),
            "rl/policy_loss": float(torch.stack([row["policy_loss"] for row in policy_rows]).mean()),
            "rl/policy_entropy": float(torch.stack([row["entropy"] for row in policy_rows]).mean()),
            "rl/ratio": float(torch.cat([row["ratio"].flatten() for row in policy_rows]).mean()),
            "rl/clip_fraction": float(torch.stack([row["clip_fraction"] for row in policy_rows]).mean()),
            "rl/active_boundary_fraction": float(
                torch.stack([row["active_boundary_fraction"] for row in policy_rows]).mean()
            ),
            "rl/reference_kl_surrogate": float(
                torch.stack([row["reference_kl_surrogate"] for row in policy_rows]).mean()
            ),
            "rl/reference_trajectory_log_ratio": float(
                torch.cat([row["reference_trajectory_log_ratio"].flatten() for row in policy_rows]).mean()
            ),
            "rl/reference_importance_ratio": float(
                torch.cat([row["reference_importance_ratio"].flatten() for row in policy_rows]).mean()
            ),
            "train/grad_norm": float(np.mean(grad_norms)),
            "train/effective_update": float(effective_update),
            "train/effective_update_fraction": effective_updates / step,
            "train/lr": lr,
            "train/effective_prompt_batch": effective_batch,
            "train/set": set_name,
            "train/steps_per_second": step / max(time.monotonic() - started, 1e-6),
        }
        with (output_dir / "training_metrics.jsonl").open("a", encoding="utf-8") as stream_handle:
            stream_handle.write(json.dumps({"step": step, **metrics}, sort_keys=True) + "\n")
        wandb.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                "[scheduler-rl] "
                f"step={step}/{args.steps} reward={metrics['rl/reward']:.4f} "
                f"exact={metrics['rl/exact']:.4f} "
                f"active={metrics['rl/active_group_fraction']:.3f} "
                f"grad={metrics['train/grad_norm']:.3f}",
                flush=True,
            )
        if step % args.checkpoint_interval == 0 or step == args.steps:
            save_scheduler_checkpoint(
                scheduler,
                optimizer,
                output_dir=output_dir,
                step=step,
                keep=args.checkpoint_keep,
                source_checkpoint=args.load_checkpoint,
                source_checkpoint_sha256=source_sha256,
                scheduler_config=scheduler_config,
                training_config=training_config,
                feature_schema=feature_schema,
                policy_semantics=policy_semantics,
                quality_head_checkpoint_sha256=quality_head_checkpoint_sha256,
            )
        del (
            prompt_batch,
            rollout_batch,
            predictions,
            records,
            boundary_rewards,
            boundary_reward_metrics,
            boundary_advantages,
            self_aware_rewards,
            self_aware_reward_metrics,
            self_aware_trajectory_return,
            self_aware_advantages,
            policy_advantages,
        )

    print(
        f"[scheduler-rl] complete | elapsed={time.monotonic() - started:.1f}s",
        flush=True,
    )
    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
