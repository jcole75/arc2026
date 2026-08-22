#!/usr/bin/env python3
"""Train and audit a support-only DRM path critic on held-out ARC tasks.

This is deliberately separate from actor post-training.  DRM is frozen, whole
task identifiers are withheld from critic updates, and a fixed rollout buffer
from those tasks is used to decide whether the critic is safe enough to guide
inference-time backtracking.  Query examples and query labels are never loaded.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Iterable

import numpy as np
import torch
import wandb
import yaml

from models.drm_rl import PathStateCritic
from pretrain import (
    PretrainConfig,
    _attach_elastic_recurrence_controls,
    create_dataloader,
    init_train_state,
)
from train_drm_rl import (
    _augment_prompt_views,
    _batch_stream,
    _to_device,
    collect_rollout_result,
)


def deterministic_task_split(
    identifiers: Iterable[int],
    *,
    holdout_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Return an exact-size stable train/holdout split over nonblank tasks."""

    unique = sorted({int(value) for value in identifiers if int(value) != 0})
    if len(unique) < 2:
        raise ValueError("critic calibration requires at least two ARC tasks")
    if not math.isfinite(holdout_fraction) or not 0 < holdout_fraction < 1:
        raise ValueError("holdout fraction must be finite and in (0, 1)")
    holdout_count = max(1, min(len(unique) - 1, round(len(unique) * holdout_fraction)))

    def score(identifier: int) -> tuple[bytes, int]:
        digest = hashlib.sha256(f"{seed}:{identifier}".encode()).digest()
        return digest, identifier

    held_out = sorted(sorted(unique, key=score)[:holdout_count])
    held_out_set = set(held_out)
    training = [identifier for identifier in unique if identifier not in held_out_set]
    return training, held_out


def binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Exact tie-aware binary ROC AUC without an external sklearn dependency."""

    scores = scores.detach().to(torch.float64).reshape(-1)
    labels = labels.detach().to(torch.bool).reshape(-1)
    if scores.shape != labels.shape or not torch.isfinite(scores).all():
        raise ValueError("AUC scores and labels must be matching finite vectors")
    positive = scores[labels]
    negative = scores[~labels]
    if positive.numel() == 0 or negative.numel() == 0:
        return None
    comparisons = positive[:, None] - negative[None, :]
    return float(
        (comparisons.gt(0).to(torch.float64) + 0.5 * comparisons.eq(0)).mean()
    )


def _pearson(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left = left.detach().to(torch.float64).reshape(-1)
    right = right.detach().to(torch.float64).reshape(-1)
    if left.shape != right.shape or not (
        torch.isfinite(left).all() and torch.isfinite(right).all()
    ):
        raise ValueError("Pearson inputs must be matching finite vectors")
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    if float(denominator) <= 1e-12:
        return None
    return float((left * right).sum() / denominator)


def score_calibration_metrics(
    scores: torch.Tensor,
    rewards: torch.Tensor,
    exact: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, float | int | None]:
    """Measure regression and sibling-ranking quality at retained boundaries."""

    if scores.ndim != 2:
        raise ValueError("calibration scores must have shape [boundaries, rows]")
    rewards = rewards.detach().to(torch.float64).reshape(-1)
    exact = exact.detach().to(torch.bool).reshape(-1)
    if scores.shape[1] != rewards.numel() or exact.shape != rewards.shape:
        raise ValueError("calibration targets must match rollout rows")
    if group_size <= 1 or scores.shape[1] % group_size:
        raise ValueError("rollout rows must form complete candidate groups")
    scores = scores.detach().to(torch.float64)
    repeated_rewards = rewards.unsqueeze(0).expand_as(scores)
    errors = scores - repeated_rewards
    repeated_exact = exact.unsqueeze(0).expand_as(scores)

    grouped_scores = scores.reshape(scores.shape[0], -1, group_size)
    grouped_exact = repeated_exact.reshape(scores.shape[0], -1, group_size)
    selected = grouped_scores.argmax(dim=-1)
    selected_exact = grouped_exact.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
    oracle_exact = grouped_exact.any(dim=-1)
    oracle_count = int(oracle_exact.sum())
    selected_oracle_hits = int((selected_exact & oracle_exact).sum())

    return {
        "reward_mae": float(errors.abs().mean()),
        "reward_rmse": float(errors.square().mean().sqrt()),
        "reward_pearson": _pearson(scores, repeated_rewards),
        "exact_auc": binary_auc(scores, repeated_exact),
        "exact_positive_observations": int(repeated_exact.sum()),
        "exact_negative_observations": int((~repeated_exact).sum()),
        "exact_positive_trajectories": int(exact.sum()),
        "exact_negative_trajectories": int((~exact).sum()),
        "exact_top1_rate": float(selected_exact.to(torch.float64).mean()),
        "exact_oracle_group_rate": float(oracle_exact.to(torch.float64).mean()),
        "exact_top1_recall": (
            selected_oracle_hits / oracle_count if oracle_count else None
        ),
        "exact_oracle_groups": oracle_count,
    }


def calibration_report(
    critic_scores: torch.Tensor,
    features: torch.Tensor,
    rewards: torch.Tensor,
    exact: torch.Tensor,
    *,
    hidden_size: int,
    group_size: int,
) -> dict[str, dict[str, float | int | None]]:
    """Compare critic values with four label-free scores on identical states."""

    if features.ndim != 3 or features.shape[:2] != critic_scores.shape:
        raise ValueError("critic features must match boundary score rows")
    if features.shape[-1] != hidden_size + 9:
        raise ValueError("unexpected path-critic feature width")
    baselines = {
        "confidence_mean": features[..., hidden_size + 2],
        "negative_entropy_mean": -features[..., hidden_size + 4],
        "stability": features[..., hidden_size + 6],
        "agreement": features[..., hidden_size + 7],
    }
    return {
        name: score_calibration_metrics(
            scores, rewards, exact, group_size=group_size
        )
        for name, scores in {"critic": critic_scores, **baselines}.items()
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompt-batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--augmentation-views", type=int, default=2)
    parser.add_argument("--gradient-boundaries", type=int, default=4)
    parser.add_argument("--calibration-prompts", type=int, default=32)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--critic-hidden-size", type=int, default=256)
    parser.add_argument("--critic-learning-rate", type=float, default=3e-4)
    parser.add_argument("--critic-epochs", type=int, default=1)
    parser.add_argument("--critic-polyak", type=float, default=0.995)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument(
        "--calibration-selection",
        choices=("best", "terminal"),
        default="best",
        help=(
            "Select the checkpoint used for the calibration gate. 'terminal' "
            "is a prespecified endpoint; 'best' preserves the legacy behavior."
        ),
    )
    parser.add_argument("--seed", type=int, default=820081)
    parser.add_argument("--wandb-project", default="ARC-2026-DRM-RL")
    parser.add_argument("--run-name", default="drm_path_critic_calibration")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--expected-checkpoint-sha256")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _task_identifiers(data_path: Path) -> list[int]:
    paths = sorted((data_path / "train").glob("*__puzzle_identifiers.npy"))
    if not paths:
        raise FileNotFoundError("training puzzle identifiers are missing")
    values: list[int] = []
    for path in paths:
        values.extend(int(value) for value in np.load(path).reshape(-1))
    return values


def _load_config(args: argparse.Namespace) -> PretrainConfig:
    raw = yaml.safe_load(args.source_config.read_text(encoding="utf-8"))
    raw.update(
        {
            "global_batch_size": args.prompt_batch_size,
            "epochs": max(int(raw.get("epochs", 1)), args.steps + 1),
            "max_steps": args.steps,
            "load_checkpoint": str(args.load_checkpoint),
            "resume_checkpoint_state": False,
            "checkpoint_path": str(args.output_dir / "unused_policy_checkpoints"),
            "save_optimizer_state": False,
            "run_name": args.run_name,
            "project_name": args.wandb_project,
            "seed": args.seed,
            "support_aux_loss": "none",
            "support_aux_weight": 0.0,
            "support_aux_views": False,
            "eval_interval": None,
            "evaluators": [],
            "data_paths": [str(args.data_path.resolve())],
            "data_paths_test": [str(args.data_path.resolve())],
            "data_sampling_weights": None,
            # Coupled online views below own augmentation.
            "augment_train": args.augmentation_views == 1,
        }
    )
    return PretrainConfig(**raw)


def _filter_rows(
    batch: dict[str, torch.Tensor], identifiers: set[int], limit: int | None = None
) -> dict[str, torch.Tensor] | None:
    row_ids = batch["puzzle_identifiers"].reshape(-1)
    selected = torch.tensor(
        [int(value) in identifiers for value in row_ids.tolist()],
        dtype=torch.bool,
    )
    indices = selected.nonzero(as_tuple=False).reshape(-1)
    if limit is not None:
        indices = indices[:limit]
    if indices.numel() == 0:
        return None
    batch_size = int(row_ids.numel())
    return {
        key: (value.index_select(0, indices) if value.shape[:1] == (batch_size,) else value)
        for key, value in batch.items()
    }


def elastic_recurrence_control_step(stage_step: int) -> int:
    """Map the fixed pre-update holdout pass onto the first valid schedule step.

    Elastic recurrence schedules are one-indexed because ordinary optimizer
    updates attach their controls immediately before update 1.  Critic
    calibration also collects a frozen holdout buffer before its first head
    update (stage step 0); that collection must use the same step-1 recurrence
    depth instead of passing an invalid zero into the pretrained DRM.
    """
    if stage_step < 0:
        raise ValueError("critic calibration stage step must be non-negative")
    return max(1, int(stage_step))


def _collect(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    args: argparse.Namespace,
    view_rng: np.random.Generator,
    rollout_generator: torch.Generator,
    stage_step: int,
    config: PretrainConfig,
    train_state,
    record_feature_pool_bank: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor] | None,
]:
    prompt_count = int(batch["inputs"].shape[0])
    batch = _augment_prompt_views(
        batch,
        views=args.augmentation_views,
        rng=view_rng,
        mode="full",
    )
    prompt_batch = _to_device(batch)
    train_state.step = elastic_recurrence_control_step(stage_step)
    _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
    rollout_batch, result = collect_rollout_result(
        model,
        prompt_batch,
        group_size=args.group_size,
        token_temperature=args.token_temperature,
        position_temperature=args.position_temperature,
        gradient_boundaries=args.gradient_boundaries,
        gradient_boundary_selection="uniform",
        generator=rollout_generator,
        prompt_count=prompt_count,
        augmentation_views=args.augmentation_views,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        critic_gae_coef=1.0,
        record_critic_feature_pool_bank=record_feature_pool_bank,
    )
    if any(record.critic_features is None for record in result.records):
        raise RuntimeError("critic features were not collected")
    features = torch.stack(
        [record.critic_features for record in result.records], dim=0
    ).to(torch.float32)
    feature_pool_bank = None
    if record_feature_pool_bank:
        if any(record.critic_feature_pool_bank is None for record in result.records):
            raise RuntimeError("critic feature pool bank was not collected")
        names = tuple((result.records[0].critic_feature_pool_bank or {}).keys())
        if not names:
            raise RuntimeError("critic feature pool bank is empty")
        if any(
            tuple((record.critic_feature_pool_bank or {}).keys()) != names
            for record in result.records
        ):
            raise RuntimeError("critic feature pool schemas differ across boundaries")
        feature_pool_bank = {
            name: torch.stack(
                [
                    (record.critic_feature_pool_bank or {})[name]
                    for record in result.records
                ],
                dim=0,
            ).to(torch.float32)
            for name in names
        }
    return (
        features,
        result.rewards.detach().to("cpu", dtype=torch.float32),
        result.reward_metrics["exact"].detach().to("cpu", dtype=torch.bool),
        rollout_batch["puzzle_identifiers"].detach().to("cpu"),
        feature_pool_bank,
    )


def concatenate_holdout_buffer(
    feature_rows: list[torch.Tensor],
    rewards: list[torch.Tensor],
    exact: list[torch.Tensor],
    identifiers: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Join fixed calibration blocks and fail on any row misalignment."""

    if not feature_rows or not rewards or not exact or not identifiers:
        raise ValueError("held-out calibration buffer cannot be empty")
    features = torch.cat(feature_rows, dim=1)
    reward_tensor = torch.cat(rewards)
    exact_tensor = torch.cat(exact)
    identifier_tensor = torch.cat(identifiers)
    row_count = int(features.shape[1])
    observed = {
        "rewards": int(reward_tensor.numel()),
        "exact": int(exact_tensor.numel()),
        "puzzle_identifiers": int(identifier_tensor.numel()),
    }
    if any(count != row_count for count in observed.values()):
        raise ValueError(
            "held-out calibration features, rewards, exact labels, and task "
            f"identifiers must align: features={row_count}, observed={observed}"
        )
    return {
        "features": features,
        "rewards": reward_tensor,
        "exact": exact_tensor,
        "puzzle_identifiers": identifier_tensor,
    }


def _fixed_holdout_buffer(
    model: torch.nn.Module,
    loader,
    holdout_ids: set[int],
    *,
    args: argparse.Namespace,
    config: PretrainConfig,
    train_state,
) -> dict[str, torch.Tensor]:
    stream = _batch_stream(loader)
    view_rng = np.random.Generator(np.random.Philox(args.seed + 21_000_003))
    rollout_generator = torch.Generator(device="cuda")
    rollout_generator.manual_seed(args.seed + 22_000_003)
    feature_rows: list[torch.Tensor] = []
    rewards: list[torch.Tensor] = []
    exact: list[torch.Tensor] = []
    identifiers: list[torch.Tensor] = []
    collected_prompts = 0
    attempts = 0
    while collected_prompts < args.calibration_prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect enough held-out support prompts")
        _set_name, batch, _effective = next(stream)
        remaining = args.calibration_prompts - collected_prompts
        selected = _filter_rows(batch, holdout_ids, remaining)
        if selected is None:
            continue
        count = int(selected["inputs"].shape[0])
        rows = _collect(
            model,
            selected,
            args=args,
            view_rng=view_rng,
            rollout_generator=rollout_generator,
            stage_step=0,
            config=config,
            train_state=train_state,
        )
        feature_rows.append(rows[0])
        rewards.append(rows[1])
        exact.append(rows[2])
        identifiers.append(rows[3])
        collected_prompts += count
    payload = concatenate_holdout_buffer(
        feature_rows,
        rewards,
        exact,
        identifiers,
    )
    if not set(int(value) for value in payload["puzzle_identifiers"].tolist()) <= holdout_ids:
        raise RuntimeError("held-out buffer contains a critic-training task")
    return payload


def _critic_update(
    critic: PathStateCritic,
    target_critic: PathStateCritic,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    rewards: torch.Tensor,
    *,
    epochs: int,
    polyak: float,
) -> dict[str, float]:
    device = next(critic.parameters()).device
    features = features.to(device)
    targets = rewards.to(device).unsqueeze(0).expand(features.shape[:2])
    losses: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = critic(features.detach())
        loss = torch.nn.functional.smooth_l1_loss(prediction, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        for target_parameter, parameter in zip(
            target_critic.parameters(), critic.parameters(), strict=True
        ):
            target_parameter.lerp_(parameter, 1.0 - polyak)
    return {"critic/train_loss": sum(losses) / len(losses)}


def _exact_critic_update(
    critic: PathStateCritic,
    target_critic: PathStateCritic,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    exact: torch.Tensor,
    *,
    epochs: int,
    polyak: float,
) -> dict[str, float]:
    """Train an explicit evaluator-decoded exact classifier on frozen states."""

    device = next(critic.parameters()).device
    features = features.to(device)
    labels = exact.to(device=device, dtype=torch.float32)
    targets = labels.unsqueeze(0).expand(features.shape[:2])
    positives = float(labels.sum())
    negatives = float(labels.numel() - labels.sum())
    pos_weight = negatives / positives if positives > 0 and negatives > 0 else 1.0
    losses: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = critic(features.detach())
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=torch.tensor(pos_weight, device=device),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        for target_parameter, parameter in zip(
            target_critic.parameters(), critic.parameters(), strict=True
        ):
            target_parameter.lerp_(parameter, 1.0 - polyak)
    return {
        "exact_critic/train_bce": sum(losses) / len(losses),
        "exact_critic/positive_fraction": positives / max(float(labels.numel()), 1.0),
        "exact_critic/positive_weight": pos_weight,
    }


def _evaluate(
    reward_critic: PathStateCritic,
    exact_critic: PathStateCritic,
    buffer: dict[str, torch.Tensor],
    *,
    hidden_size: int,
    group_size: int,
) -> dict[str, dict[str, float | int | None]]:
    reward_critic.eval()
    exact_critic.eval()
    device = next(reward_critic.parameters()).device
    with torch.no_grad():
        features = buffer["features"].to(device)
        reward_scores = reward_critic(features).to("cpu")
        exact_scores = exact_critic(features).to("cpu")
    report = calibration_report(
        reward_scores,
        buffer["features"],
        buffer["rewards"],
        buffer["exact"],
        hidden_size=hidden_size,
        group_size=group_size,
    )
    report["reward_critic"] = report.pop("critic")
    report["exact_critic"] = score_calibration_metrics(
        exact_scores,
        buffer["rewards"],
        buffer["exact"],
        group_size=group_size,
    )
    return {"exact_critic": report.pop("exact_critic"), **report}


def _rank(report: dict[str, dict[str, float | int | None]]) -> tuple[float, ...]:
    critic = report["exact_critic"]
    return (
        float(critic["exact_auc"] if critic["exact_auc"] is not None else -1),
        float(
            critic["exact_top1_recall"]
            if critic["exact_top1_recall"] is not None
            else -1
        ),
        float(
            critic["reward_pearson"]
            if critic["reward_pearson"] is not None
            else -1
        ),
        -float(critic["reward_mae"]),
    )


def _select_milestone(
    milestone_reports: list[dict[str, object]], mode: str
) -> dict[str, object]:
    if not milestone_reports:
        raise ValueError("cannot select from an empty milestone list")
    if mode == "terminal":
        return max(milestone_reports, key=lambda row: int(row["step"]))
    if mode == "best":
        return max(
            milestone_reports,
            key=lambda row: _rank(row["report"]),  # type: ignore[arg-type]
        )
    raise ValueError(f"unknown calibration selection mode: {mode}")


def _vgb_gate(report: dict[str, dict[str, float | int | None]]) -> dict[str, object]:
    critic = report["exact_critic"]
    reward_critic = report["reward_critic"]
    baselines = [value for key, value in report.items() if key != "exact_critic"]
    label_free_names = (
        "confidence_mean", "negative_entropy_mean", "stability", "agreement"
    )
    label_free = [report[name] for name in label_free_names]
    critic_auc = critic["exact_auc"]
    critic_recall = critic["exact_top1_recall"]
    reward_critic_pearson = reward_critic["reward_pearson"]
    baseline_aucs = [x["exact_auc"] for x in baselines if x["exact_auc"] is not None]
    baseline_recalls = [
        x["exact_top1_recall"]
        for x in baselines
        if x["exact_top1_recall"] is not None
    ]
    baseline_pearsons = [
        x["reward_pearson"] for x in label_free if x["reward_pearson"] is not None
    ]
    enough_exact = (
        int(critic["exact_positive_trajectories"]) >= 2
        and int(critic["exact_negative_trajectories"]) >= 2
    )
    passed = bool(
        enough_exact
        and critic_auc is not None
        and critic_recall is not None
        and reward_critic_pearson is not None
        and baseline_aucs
        and baseline_recalls
        and baseline_pearsons
        and float(critic_auc) >= max(float(x) for x in baseline_aucs) + 0.02
        and float(critic_recall) >= max(float(x) for x in baseline_recalls) + 0.05
        and float(reward_critic_pearson) > max(float(x) for x in baseline_pearsons)
    )
    return {
        "passed": passed,
        "criterion": (
            "at least two exact-positive and exact-negative held-out trajectories; "
            "decoded-exact classifier AUC >= best reward-critic or label-free "
            "competitor + 0.02; conditional top-1 exact recall >= best competitor "
            "+ 0.05; shaped-reward critic Pearson > best label-free baseline"
        ),
        "enough_exact_support": enough_exact,
    }


def main() -> None:
    args = _parse_args()
    if min(
        args.steps,
        args.prompt_batch_size,
        args.group_size,
        args.augmentation_views,
        args.gradient_boundaries,
        args.calibration_prompts,
        args.critic_hidden_size,
        args.critic_epochs,
        args.checkpoint_interval,
    ) <= 0:
        raise ValueError("calibration counts must be positive")
    if args.group_size <= 1:
        raise ValueError("critic calibration needs at least two sibling rollouts")
    if not 0 <= args.critic_polyak < 1:
        raise ValueError("critic Polyak coefficient must be in [0, 1)")
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _sha256(args.load_checkpoint)
    if (
        args.expected_checkpoint_sha256
        and checkpoint_sha256 != args.expected_checkpoint_sha256
    ):
        raise ValueError("source checkpoint SHA-256 does not match expectation")
    training_ids, held_out_ids = deterministic_task_split(
        _task_identifiers(args.data_path),
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
    split = {
        "training_task_identifiers": training_ids,
        "held_out_task_identifiers": held_out_ids,
        "holdout_unit": "whole puzzle identifier/task; never individual rollout",
        "query_labels_loaded": False,
    }
    (args.output_dir / "critic_task_split.json").write_text(
        json.dumps(split, indent=2, sort_keys=True) + "\n"
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = _load_config(args)
    if not config.support_context:
        raise ValueError("critic calibration requires leave-one-out support context")
    loader, metadata = create_dataloader(
        config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    calibration_config = config.model_copy(deep=True)
    calibration_config.seed = args.seed + 20_000_003
    calibration_loader, _ = create_dataloader(
        calibration_config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.model.requires_grad_(False)
    train_state.model.eval()
    hidden_size = int(config.arch.hidden_size)
    critic = PathStateCritic(
        hidden_size + 9, hidden_dim=args.critic_hidden_size
    ).to("cuda")
    target_critic = copy.deepcopy(critic).to("cuda").requires_grad_(False)
    optimizer = torch.optim.AdamW(
        critic.parameters(), lr=args.critic_learning_rate, weight_decay=1e-4
    )
    exact_critic = PathStateCritic(
        hidden_size + 9, hidden_dim=args.critic_hidden_size
    ).to("cuda")
    target_exact_critic = copy.deepcopy(exact_critic).to("cuda").requires_grad_(False)
    exact_optimizer = torch.optim.AdamW(
        exact_critic.parameters(), lr=args.critic_learning_rate, weight_decay=1e-4
    )

    holdout_buffer = _fixed_holdout_buffer(
        train_state.model,
        calibration_loader,
        set(held_out_ids),
        args=args,
        config=config,
        train_state=train_state,
    )
    torch.save(holdout_buffer, args.output_dir / "held_out_support_buffer.pt")

    protocol = {
        "algorithm": "frozen-DRM support-only path-critic calibration",
        "exact_reward_mode": "decoded",
        "exact_label_semantics": (
            "evaluator_maximum_color_rectangle_at_augmented_output_origin"
        ),
        "source_checkpoint": str(args.load_checkpoint.resolve()),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "split": split,
        "steps": args.steps,
        "prompt_batch_size": args.prompt_batch_size,
        "group_size": args.group_size,
        "augmentation_views": args.augmentation_views,
        "gradient_boundaries": args.gradient_boundaries,
        "calibration_prompts": args.calibration_prompts,
        "critic_hidden_size": args.critic_hidden_size,
        "heads": {
            "reward_critic": "smooth_l1 shaped support reward regression",
            "exact_critic": "class-balanced BCE evaluator-decoded ARC exact classification",
        },
        "critic_learning_rate": args.critic_learning_rate,
        "critic_epochs": args.critic_epochs,
        "critic_polyak": args.critic_polyak,
        "calibration_selection": args.calibration_selection,
        "calibration_selection_step": (
            args.steps if args.calibration_selection == "terminal" else None
        ),
        "drm_parameter_updates": 0,
        "critic_inference_gate_only": True,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    )
    run = wandb.init(
        project=args.wandb_project,
        name=args.run_name,
        config=protocol,
        settings=wandb.Settings(_disable_stats=True),
    )

    stream = _batch_stream(loader)
    view_rng = np.random.Generator(np.random.Philox(args.seed + 31_000_003))
    rollout_generator = torch.Generator(device="cuda")
    rollout_generator.manual_seed(args.seed + 32_000_003)
    milestone_reports: list[dict[str, object]] = []
    training_id_set = set(training_ids)
    started = time.monotonic()

    for step in range(1, args.steps + 1):
        while True:
            _set_name, batch, _effective = next(stream)
            batch = _filter_rows(batch, training_id_set)
            if batch is not None:
                break
        features, rewards, exact, identifiers, _feature_pool_bank = _collect(
            train_state.model,
            batch,
            args=args,
            view_rng=view_rng,
            rollout_generator=rollout_generator,
            stage_step=step,
            config=config,
            train_state=train_state,
        )
        if not set(int(value) for value in identifiers.tolist()) <= training_id_set:
            raise RuntimeError("critic update contains a held-out task")
        metrics = _critic_update(
            critic,
            target_critic,
            optimizer,
            features,
            rewards,
            epochs=args.critic_epochs,
            polyak=args.critic_polyak,
        )
        metrics.update(
            _exact_critic_update(
                exact_critic,
                target_exact_critic,
                exact_optimizer,
                features,
                exact,
                epochs=args.critic_epochs,
                polyak=args.critic_polyak,
            )
        )
        metrics["critic/steps_per_second"] = step / max(time.monotonic() - started, 1e-9)

        if step % args.checkpoint_interval == 0 or step == args.steps:
            report = _evaluate(
                critic,
                exact_critic,
                holdout_buffer,
                hidden_size=hidden_size,
                group_size=args.group_size,
            )
            checkpoint = args.output_dir / f"critic_step_{step}.pt"
            torch.save(
                {
                    "step": step,
                    "critic": critic.state_dict(),
                    "target_critic": target_critic.state_dict(),
                    "exact_critic": exact_critic.state_dict(),
                    "target_exact_critic": target_exact_critic.state_dict(),
                    "input_dim": hidden_size + 9,
                    "hidden_dim": args.critic_hidden_size,
                    "task_split": split,
                },
                checkpoint,
            )
            row = {"step": step, "checkpoint": str(checkpoint), "report": report}
            milestone_reports.append(row)
            (args.output_dir / f"calibration_step_{step}.json").write_text(
                json.dumps(row, indent=2, sort_keys=True) + "\n"
            )
            for scorer, values in report.items():
                for key, value in values.items():
                    if value is not None:
                        metrics[f"calibration/{scorer}/{key}"] = float(value)
        run.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                f"[critic-calibration] step={step}/{args.steps} "
                f"loss={metrics['critic/train_loss']:.5f} "
                f"exact_bce={metrics['exact_critic/train_bce']:.5f} "
                f"steps_s={metrics['critic/steps_per_second']:.3f}",
                flush=True,
            )

    winner = _select_milestone(milestone_reports, args.calibration_selection)
    gate = _vgb_gate(winner["report"])
    summary = {
        "protocol": protocol,
        "milestones": milestone_reports,
        "winner": winner,
        "vgb_gate": gate,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    marker = "VGB_GATE_PASSED" if gate["passed"] else "VGB_GATE_REJECTED"
    (args.output_dir / marker).touch()
    (args.output_dir / "PATH_CRITIC_CALIBRATION_COMPLETE").touch()
    run.finish()
    print(json.dumps({"winner": winner, "vgb_gate": gate}, indent=2))


if __name__ == "__main__":
    main()
