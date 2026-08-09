#!/usr/bin/env python3
"""Bounded mask-aware group-relative policy-gradient post-training for DRM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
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
    action_log_probs,
    apply_position_action,
    arc_verifier_reward,
    core_logits,
    group_relative_advantages,
    generalized_view_advantages,
    repeat_batch,
    sample_actions,
)
from models.losses import IGNORE_LABEL_ID
from puzzle_dataset import augment_arc_batch
from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
from pretrain import (
    PretrainConfig,
    _attach_elastic_recurrence_controls,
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


@dataclass
class RolloutResult:
    records: list[BoundaryRecord]
    predictions: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    active_groups: torch.Tensor
    reward_metrics: Dict[str, torch.Tensor]
    rollout_token_log_prob: torch.Tensor
    rollout_position_log_prob: torch.Tensor
    rollout_entropy: torch.Tensor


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
    parser.add_argument("--generalization-minimum-weight", type=float, default=0.5)
    parser.add_argument("--generalization-consistency-weight", type=float, default=0.25)
    parser.add_argument("--generalization-advantage-coef", type=float, default=1.0)
    parser.add_argument("--local-advantage-coef", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--sft-coef", type=float, default=0.25)
    parser.add_argument("--position-coef", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=1e-3)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--gradient-boundaries", type=int, default=4)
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
    return PretrainConfig(**raw)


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


def _augment_prompt_views(
    batch: Dict[str, torch.Tensor],
    *,
    views: int,
    rng: np.random.Generator,
) -> Dict[str, torch.Tensor]:
    """Create prompt-major task-consistent D4/color/translation views."""
    if views == 1:
        return batch
    if views < 1:
        raise ValueError("augmentation views must be positive")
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
            augmented_inputs, augmented_labels = augment_arc_batch(
                np.stack(inputs),
                np.stack(labels),
                np.zeros(len(inputs), dtype=np.int32),
                rng,
                dihedral=True,
                color=True,
                translate=True,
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


@torch.no_grad()
def generate_rollouts(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    group_size: int,
    token_temperature: float,
    position_temperature: float,
    gradient_boundaries: int,
    generator: torch.Generator,
) -> tuple[
    Dict[str, torch.Tensor],
    list[BoundaryRecord],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    base = _base_model(wrapped_model)
    base.eval()
    rollout_batch = repeat_batch(prompt_batch, group_size)
    with torch.device(prompt_batch["inputs"].device):
        carry: ACTLoopState = base.initial_carry(rollout_batch)
    timesteps = base.get_drm_inference_timesteps()
    selected_boundaries = _boundary_indices(len(timesteps), gradient_boundaries)
    mask_token_id = int(base.config.mask_token_id)
    num_positions = int(base.config.seq_len)
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    puzzle_prefix = base.get_drm_eval_puzzle_prefix(carry)

    records: list[BoundaryRecord] = []
    token_log_probs = []
    position_log_probs = []
    entropies = []
    final_predictions = None

    for step_index, timestep in enumerate(timesteps):
        input_state = carry.recurrent_state
        new_carry, outputs = base(carry=carry, batch=rollout_batch)

        if step_index == len(timesteps) - 1:
            keep_count = num_positions
        else:
            target_mask_count = round(
                float(timestep) / float(train_timesteps) * num_positions
            )
            keep_count = max(0, min(num_positions, num_positions - target_mask_count))

        actions = sample_actions(
            outputs["logits"],
            keep_count=keep_count,
            mask_token_id=mask_token_id,
            token_temperature=token_temperature,
            position_temperature=position_temperature,
            generator=generator,
        )
        token_log_probs.append(actions.token_log_prob)
        position_log_probs.append(actions.position_log_prob)
        entropies.append(actions.token_entropy)
        final_predictions = actions.tokens

        if step_index in selected_boundaries:
            records.append(
                _snapshot_boundary(
                    step_index=step_index,
                    timestep=int(timestep),
                    state=input_state,
                    tokens=actions.tokens,
                    position_order=actions.position_order,
                    keep_count=keep_count,
                )
            )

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

    if final_predictions is None:
        raise RuntimeError("DRM returned no inference timesteps")
    return (
        rollout_batch,
        records,
        final_predictions,
        torch.stack(token_log_probs, dim=1),
        torch.stack(position_log_probs, dim=1),
        torch.stack(entropies, dim=1),
    )


def collect_rollout_result(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    group_size: int,
    token_temperature: float,
    position_temperature: float,
    gradient_boundaries: int,
    generator: torch.Generator,
    prompt_count: int,
    augmentation_views: int,
    generalization_minimum_weight: float,
    generalization_consistency_weight: float,
    generalization_advantage_coef: float,
    local_advantage_coef: float = 1.0,
) -> tuple[Dict[str, torch.Tensor], RolloutResult]:
    (
        rollout_batch,
        records,
        predictions,
        token_log_probs,
        position_log_probs,
        entropies,
    ) = generate_rollouts(
        wrapped_model,
        prompt_batch,
        group_size=group_size,
        token_temperature=token_temperature,
        position_temperature=position_temperature,
        gradient_boundaries=gradient_boundaries,
        generator=generator,
    )
    rewards, reward_metrics = arc_verifier_reward(
        predictions,
        rollout_batch["labels"],
    )
    if augmentation_views > 1:
        advantages, active_groups, generalization_metrics = generalized_view_advantages(
            rewards,
            prompt_count=prompt_count,
            augmentation_views=augmentation_views,
            group_size=group_size,
            minimum_weight=generalization_minimum_weight,
            consistency_weight=generalization_consistency_weight,
            generalization_coef=generalization_advantage_coef,
            local_advantage_coef=local_advantage_coef,
        )
        reward_metrics.update(generalization_metrics)
    else:
        advantages, active_groups = group_relative_advantages(
            rewards,
            group_size=group_size,
        )
    return rollout_batch, RolloutResult(
        records=records,
        predictions=predictions,
        rewards=rewards,
        advantages=advantages,
        active_groups=active_groups,
        reward_metrics=reward_metrics,
        rollout_token_log_prob=token_log_probs,
        rollout_position_log_prob=position_log_probs,
        rollout_entropy=entropies,
    )


def _policy_backward(
    wrapped_model: nn.Module,
    rollout_batch: Dict[str, torch.Tensor],
    result: RolloutResult,
    *,
    token_temperature: float,
    position_temperature: float,
    position_coef: float,
    entropy_coef: float,
) -> Dict[str, float]:
    base = _base_model(wrapped_model)
    base.train()
    num_records = len(result.records)
    if num_records == 0:
        raise RuntimeError("no gradient boundaries were recorded")
    advantages = result.advantages.detach()
    active_trajectories = advantages.abs() > 0

    total_policy_loss = 0.0
    total_token_log_prob = 0.0
    total_position_log_prob = 0.0
    total_entropy = 0.0
    replay_device = rollout_batch["inputs"].device
    replay_non_blocking = replay_device.type == "cuda"
    for record in result.records:
        state = _restore_boundary_state(
            record,
            device=replay_device,
            non_blocking=replay_non_blocking,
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
        token_log_prob, position_log_prob, entropy = action_log_probs(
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
        policy_loss = -(advantages * log_prob).mean()
        if active_trajectories.any():
            entropy_bonus = entropy[active_trajectories].mean()
        else:
            entropy_bonus = entropy.new_zeros(())
        boundary_loss = (policy_loss - entropy_coef * entropy_bonus) / num_records
        boundary_loss.backward()

        total_policy_loss += float(policy_loss.detach()) / num_records
        total_token_log_prob += float(token_log_prob.detach().mean()) / num_records
        total_position_log_prob += (
            float(position_log_prob.detach().mean()) / num_records
        )
        total_entropy += float(entropy.detach().mean()) / num_records

    return {
        "policy_loss": total_policy_loss,
        "token_log_prob": total_token_log_prob,
        "position_log_prob": total_position_log_prob,
        "token_entropy": total_entropy,
    }


def _supervised_backward(
    wrapped_model: nn.Module,
    prompt_batch: Dict[str, torch.Tensor],
    *,
    coefficient: float,
) -> Dict[str, float]:
    if coefficient <= 0:
        return {"sft_loss": 0.0}
    wrapped_model.train()
    with torch.device(prompt_batch["inputs"].device):
        carry = wrapped_model.initial_carry(prompt_batch)  # type: ignore[attr-defined]
    _, loss, metrics, _, _ = wrapped_model(
        carry=carry,
        batch=prompt_batch,
        return_keys=[],
    )
    normalized = loss / prompt_batch["inputs"].shape[0]
    (coefficient * normalized).backward()
    return {
        "sft_loss": float(normalized.detach()),
        "sft_lm_loss": float(
            metrics["lm_loss"].detach() / prompt_batch["inputs"].shape[0]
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
        "algorithm": "mask-aware group-relative REINFORCE",
        "source_config": args.source_config,
        "load_checkpoint": args.load_checkpoint,
        "data_path": args.data_path,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "group_size": args.group_size,
        "augmentation_views": args.augmentation_views,
        "generalization_minimum_weight": args.generalization_minimum_weight,
        "generalization_consistency_weight": args.generalization_consistency_weight,
        "generalization_advantage_coef": args.generalization_advantage_coef,
        "prompt_batch_size": args.prompt_batch_size,
        "token_temperature": args.token_temperature,
        "position_temperature": args.position_temperature,
        "gradient_boundaries": args.gradient_boundaries,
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


def main() -> int:
    args = parse_args()
    if args.steps <= 0 or args.prompt_batch_size <= 0 or args.group_size <= 1:
        raise ValueError("steps and prompt batch size must be positive; group size > 1")
    if args.augmentation_views <= 0:
        raise ValueError("augmentation views must be positive")
    if args.checkpoint_interval <= 0 or args.checkpoint_keep <= 0:
        raise ValueError("checkpoint interval and keep count must be positive")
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
    _write_run_metadata(args, config)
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
    view_rng = np.random.Generator(np.random.Philox(args.seed + 2_000_003))
    stream = _batch_stream(train_loader)
    started = time.monotonic()

    print(
        "[rl] Starting mask-aware DRM post-training | "
        f"steps={args.steps} prompts={args.prompt_batch_size} "
        f"group={args.group_size} boundaries={args.gradient_boundaries}"
    )
    for step in range(1, args.steps + 1):
        set_name, cpu_batch, effective_batch = next(stream)
        prompt_count = int(cpu_batch["inputs"].shape[0])
        cpu_batch = _augment_prompt_views(
            cpu_batch,
            views=args.augmentation_views,
            rng=view_rng,
        )
        prompt_batch = _to_device(cpu_batch)
        # Elastic-recurrence checkpoints require the same depth/optimizer-step
        # controls as pretraining.  RL uses a fresh stage clock, so attach the
        # controls before rollout and supervised passes.
        train_state.step = step
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        for optimizer in train_state.optimizers:
            optimizer.zero_grad(set_to_none=True)

        rollout_batch, result = collect_rollout_result(
            train_state.model,
            prompt_batch,
            group_size=args.group_size,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=args.gradient_boundaries,
            generator=generator,
            prompt_count=prompt_count,
            augmentation_views=args.augmentation_views,
            generalization_minimum_weight=args.generalization_minimum_weight,
            generalization_consistency_weight=args.generalization_consistency_weight,
            generalization_advantage_coef=args.generalization_advantage_coef,
            local_advantage_coef=args.local_advantage_coef,
        )
        policy_metrics = _policy_backward(
            train_state.model,
            rollout_batch,
            result,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            position_coef=args.position_coef,
            entropy_coef=args.entropy_coef,
        )
        sft_metrics = _supervised_backward(
            train_state.model,
            prompt_batch,
            coefficient=args.sft_coef,
        )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            train_state.model.parameters(), args.max_grad_norm
        )
        for optimizer in train_state.optimizers:
            optimizer.step()

        train_state.step = step
        elapsed = time.monotonic() - started
        group_reward_std = result.rewards.reshape(
            -1, args.group_size
        ).std(dim=1, correction=0)
        metrics = {
            "rl/reward": float(result.rewards.mean()),
            "rl/reward_std": float(result.rewards.std(correction=0)),
            "rl/group_reward_std": float(group_reward_std.mean()),
            "rl/active_group_fraction": float(
                result.active_groups.to(torch.float32).mean()
            ),
            "rl/exact": float(result.reward_metrics["exact"].mean()),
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
            "train/grad_norm": float(grad_norm),
            "train/steps_per_second": step / max(elapsed, 1e-6),
            "train/effective_prompt_batch": effective_batch,
            "train/set": set_name,
            **{f"rl/{key}": value for key, value in policy_metrics.items()},
            **{f"train/{key}": value for key, value in sft_metrics.items()},
        }
        for key in (
            "bundle_reward",
            "mean_view_reward",
            "minimum_view_reward",
            "view_consistency",
        ):
            if key in result.reward_metrics:
                metrics[f"rl/{key}"] = float(result.reward_metrics[key].mean())
        wandb.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                "[rl] "
                f"step={step}/{args.steps} reward={metrics['rl/reward']:.4f} "
                f"exact={metrics['rl/exact']:.4f} "
                f"cell={metrics['rl/cell_accuracy']:.4f} "
                f"active_groups={metrics['rl/active_group_fraction']:.3f} "
                f"unique={metrics['rl/unique_fraction']:.3f} "
                f"grad={metrics['train/grad_norm']:.3f} "
                f"steps_s={metrics['train/steps_per_second']:.4f}",
                flush=True,
            )

        if step % args.checkpoint_interval == 0 or step == args.steps:
            save_train_state(config, train_state)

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
