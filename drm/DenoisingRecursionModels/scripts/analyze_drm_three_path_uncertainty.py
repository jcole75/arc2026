#!/usr/bin/env python3
"""Gate label-free three-path selection by cumulative DRM uncertainty.

This is a frozen-model, support-only diagnostic inspired by LookUM.  It draws
three stochastic denoising trajectories for every held-out support prompt and
selects the path with the lowest sum of mean-grid token entropy.  ARC labels
are consulted only after selection to measure whether that label-free rule
beats a random path and how much of the oracle-of-three headroom it captures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from models.drm_rl import arc_verifier_reward
from pretrain import PretrainConfig, create_dataloader, init_train_state
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    binary_auc,
    deterministic_task_split,
)
import torch
from train_drm_rl import _batch_stream, generate_rollouts
import yaml


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=96)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--token-temperature", type=float, default=0.05)
    parser.add_argument("--uncertainty-temperature", type=float, default=1.0)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--minimum-global-exact-gain", type=float, default=0.02)
    parser.add_argument("--minimum-mixed-exact-gain", type=float, default=0.10)
    parser.add_argument("--minimum-mixed-groups", type=int, default=10)
    parser.add_argument("--minimum-exact-auc", type=float, default=0.55)
    parser.add_argument("--minimum-held-out-tasks", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-confidence", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=826103)
    parser.add_argument("--expected-checkpoint-sha256")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config(args: argparse.Namespace) -> PretrainConfig:
    raw = yaml.safe_load(args.source_config.read_text(encoding="utf-8"))
    raw.update(
        {
            "global_batch_size": args.prompt_batch_size,
            "epochs": max(int(raw.get("epochs", 1)), args.prompts + 1),
            "max_steps": 1,
            "load_checkpoint": str(args.load_checkpoint),
            "resume_checkpoint_state": False,
            "checkpoint_path": str(args.output_dir / "unused_checkpoints"),
            "save_optimizer_state": False,
            "run_name": "drm_three_path_uncertainty_gate",
            "project_name": "ARC-2026-DRM-RL",
            "seed": args.seed,
            "support_aux_loss": "none",
            "support_aux_weight": 0.0,
            "support_aux_views": False,
            "eval_interval": None,
            "evaluators": [],
            "data_paths": [str(args.data_path.resolve())],
            "data_paths_test": [str(args.data_path.resolve())],
            "data_sampling_weights": None,
            # Draw a fresh complete ARC transform whenever a support row is read.
            "augment_train": True,
        }
    )
    return PretrainConfig(**raw)


def _selected_mean(values: torch.Tensor, indices: torch.Tensor) -> float:
    return float(values.gather(1, indices[:, None]).mean())


def task_cluster_bootstrap_interval(
    per_prompt_values: torch.Tensor,
    task_ids: torch.Tensor,
    *,
    samples: int,
    confidence: float,
    seed: int,
) -> dict[str, float | int] | None:
    """Bootstrap an equally task-weighted mean without treating views as IID."""

    values = per_prompt_values.detach().to(torch.float64).reshape(-1)
    task_ids = task_ids.detach().to(torch.long).reshape(-1)
    if values.shape != task_ids.shape or not bool(torch.isfinite(values).all()):
        raise ValueError("cluster-bootstrap values and task IDs must align")
    if samples <= 0 or not 0 < confidence < 1:
        raise ValueError("bootstrap samples/confidence are invalid")
    unique = torch.unique(task_ids, sorted=True)
    if unique.numel() < 2:
        return None
    task_means = torch.stack([values[task_ids == identifier].mean() for identifier in unique])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draws = torch.randint(
        task_means.numel(),
        (samples, task_means.numel()),
        generator=generator,
    )
    bootstrap_means = task_means[draws].mean(dim=1)
    alpha = (1.0 - confidence) / 2.0
    return {
        "task_count": int(unique.numel()),
        "task_balanced_mean": float(task_means.mean()),
        "confidence": confidence,
        "samples": samples,
        "lower": float(torch.quantile(bootstrap_means, alpha)),
        "upper": float(torch.quantile(bootstrap_means, 1.0 - alpha)),
    }


def summarize_three_path_selection(  # noqa: PLR0913
    exact: torch.Tensor,
    cell_accuracy: torch.Tensor,
    uncertainty: torch.Tensor,
    behavior_log_probability: torch.Tensor,
    task_ids: torch.Tensor,
    *,
    minimum_global_exact_gain: float,
    minimum_mixed_exact_gain: float,
    minimum_mixed_groups: int,
    minimum_exact_auc: float,
    minimum_held_out_tasks: int,
    bootstrap_samples: int,
    bootstrap_confidence: float,
    bootstrap_seed: int,
) -> dict[str, object]:
    """Summarize label-free path selection against random and oracle baselines."""

    tensors = (exact, cell_accuracy, uncertainty, behavior_log_probability)
    if any(value.ndim != 2 for value in tensors):
        raise ValueError("three-path metrics must be matrices")
    if any(value.shape != exact.shape for value in tensors[1:]):
        raise ValueError("three-path metric matrices must have identical shapes")
    if exact.shape[0] == 0 or exact.shape[1] != 3:
        raise ValueError("the uncertainty gate requires nonempty groups of three")
    task_ids = task_ids.detach().to(torch.long).reshape(-1)
    if task_ids.shape != (exact.shape[0],):
        raise ValueError("one task identifier is required for every prompt")
    if any(not bool(torch.isfinite(value).all()) for value in tensors):
        raise ValueError("three-path metrics must be finite")
    if minimum_mixed_groups < 0 or minimum_held_out_tasks < 2:
        raise ValueError("minimum group/task counts are invalid")
    for threshold in (
        minimum_global_exact_gain,
        minimum_mixed_exact_gain,
        minimum_exact_auc,
    ):
        if not math.isfinite(threshold):
            raise ValueError("gate thresholds must be finite")

    exact = exact.to(torch.float64)
    cell_accuracy = cell_accuracy.to(torch.float64)
    uncertainty = uncertainty.to(torch.float64)
    behavior_log_probability = behavior_log_probability.to(torch.float64)
    uncertainty_choice = uncertainty.argmin(dim=1)
    likelihood_choice = behavior_log_probability.argmax(dim=1)
    random_exact = float(exact.mean())
    random_cell = float(cell_accuracy.mean())
    selected_exact = _selected_mean(exact, uncertainty_choice)
    selected_cell = _selected_mean(cell_accuracy, uncertainty_choice)
    likelihood_exact = _selected_mean(exact, likelihood_choice)
    likelihood_cell = _selected_mean(cell_accuracy, likelihood_choice)
    oracle_exact = float(exact.amax(dim=1).mean())
    oracle_cell = float(cell_accuracy.amax(dim=1).mean())

    exact_counts = exact.sum(dim=1)
    mixed = (exact_counts > 0) & (exact_counts < exact.shape[1])
    mixed_groups = int(mixed.sum())
    if mixed_groups:
        mixed_random_exact = float(exact[mixed].mean())
        mixed_selected_exact = _selected_mean(exact[mixed], uncertainty_choice[mixed])
        mixed_likelihood_exact = _selected_mean(exact[mixed], likelihood_choice[mixed])
    else:
        mixed_random_exact = None
        mixed_selected_exact = None
        mixed_likelihood_exact = None

    exact_auc = binary_auc(-uncertainty.reshape(-1), exact.bool().reshape(-1))
    global_gain = selected_exact - random_exact
    mixed_gain = None if mixed_selected_exact is None else mixed_selected_exact - mixed_random_exact
    prompt_gain = exact.gather(1, uncertainty_choice[:, None]).squeeze(1) - exact.mean(dim=1)
    global_bootstrap = task_cluster_bootstrap_interval(
        prompt_gain,
        task_ids,
        samples=bootstrap_samples,
        confidence=bootstrap_confidence,
        seed=bootstrap_seed,
    )
    mixed_bootstrap = (
        task_cluster_bootstrap_interval(
            prompt_gain[mixed],
            task_ids[mixed],
            samples=bootstrap_samples,
            confidence=bootstrap_confidence,
            seed=bootstrap_seed + 1,
        )
        if mixed_groups
        else None
    )
    gate_checks = {
        "global_exact_gain": global_gain >= minimum_global_exact_gain,
        "mixed_group_count": mixed_groups >= minimum_mixed_groups,
        "mixed_exact_gain": (mixed_gain is not None and mixed_gain >= minimum_mixed_exact_gain),
        "exact_auc": exact_auc is not None and exact_auc >= minimum_exact_auc,
        "held_out_task_count": int(torch.unique(task_ids).numel()) >= minimum_held_out_tasks,
        "cluster_bootstrap_global_lower_positive": (global_bootstrap is not None and global_bootstrap["lower"] > 0),
        "cluster_bootstrap_mixed_lower_positive": (mixed_bootstrap is not None and mixed_bootstrap["lower"] > 0),
    }
    return {
        "groups": int(exact.shape[0]),
        "trajectories": int(exact.numel()),
        "mixed_groups": mixed_groups,
        "trajectory_exact_positives": int(exact.sum()),
        "trajectory_exact_negatives": int(exact.numel() - exact.sum()),
        "random_path_expected_exact": random_exact,
        "lowest_uncertainty_exact": selected_exact,
        "lowest_uncertainty_minus_random_exact": global_gain,
        "highest_likelihood_exact": likelihood_exact,
        "oracle_three_exact": oracle_exact,
        "random_path_expected_cell_accuracy": random_cell,
        "lowest_uncertainty_cell_accuracy": selected_cell,
        "lowest_uncertainty_minus_random_cell_accuracy": selected_cell - random_cell,
        "highest_likelihood_cell_accuracy": likelihood_cell,
        "oracle_three_cell_accuracy": oracle_cell,
        "mixed_random_path_expected_exact": mixed_random_exact,
        "mixed_lowest_uncertainty_exact": mixed_selected_exact,
        "mixed_lowest_uncertainty_minus_random_exact": mixed_gain,
        "mixed_highest_likelihood_exact": mixed_likelihood_exact,
        "negative_cumulative_entropy_exact_auc": exact_auc,
        "task_cluster_bootstrap_global_exact_gain": global_bootstrap,
        "task_cluster_bootstrap_mixed_exact_gain": mixed_bootstrap,
        "mean_cumulative_entropy": float(uncertainty.mean()),
        "mean_cumulative_behavior_token_log_probability": float(behavior_log_probability.mean()),
        "gate_thresholds": {
            "minimum_global_exact_gain": minimum_global_exact_gain,
            "minimum_mixed_exact_gain": minimum_mixed_exact_gain,
            "minimum_mixed_groups": minimum_mixed_groups,
            "minimum_exact_auc": minimum_exact_auc,
            "minimum_held_out_tasks": minimum_held_out_tasks,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_confidence": bootstrap_confidence,
        },
        "gate_checks": gate_checks,
        "gate_passed": all(gate_checks.values()),
    }


def main() -> None:
    args = _parse_args()
    if args.group_size != 3:
        raise ValueError("LookUM gate is prespecified to exactly three paths")
    if args.prompt_batch_size <= 0 or args.prompts <= 0:
        raise ValueError("batch and prompt counts must be positive")
    if args.token_temperature <= 0 or args.uncertainty_temperature <= 0 or args.position_temperature <= 0:
        raise ValueError("rollout temperatures must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _sha256(args.load_checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha256 != args.expected_checkpoint_sha256:
        raise ValueError("three-path source checkpoint SHA-256 mismatch")

    training_ids, held_out_ids = deterministic_task_split(
        _task_identifiers(args.data_path),
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
    held_out = set(held_out_ids)
    config = _load_config(args)
    loader, metadata = create_dataloader(
        config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.model.requires_grad_(False).eval()
    stream = _batch_stream(loader)
    generator = torch.Generator(device="cuda").manual_seed(args.seed + 10_000_019)

    exact_rows: list[torch.Tensor] = []
    cell_rows: list[torch.Tensor] = []
    uncertainty_rows: list[torch.Tensor] = []
    likelihood_rows: list[torch.Tensor] = []
    task_id_rows: list[torch.Tensor] = []
    prompts = 0
    attempts = 0
    while prompts < args.prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect held-out support prompts")
        _set_name, batch, _effective = next(stream)
        batch = _filter_rows(batch, held_out, args.prompts - prompts)
        if batch is None:
            continue
        batch = {key: value.cuda() for key, value in batch.items()}
        task_id_rows.append(batch["puzzle_identifiers"].reshape(-1).cpu())
        rollout = generate_rollouts(
            train_state.model,
            batch,
            group_size=args.group_size,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=1,
            generator=generator,
            uncertainty_temperature=args.uncertainty_temperature,
        )
        rollout_batch, predictions = rollout[0], rollout[2]
        token_log_probs, entropies = rollout[3], rollout[5]
        _reward, components = arc_verifier_reward(predictions, rollout_batch["labels"])
        batch_prompts = int(batch["inputs"].shape[0])
        shape = (batch_prompts, args.group_size)
        exact_rows.append(components["exact"].reshape(shape).cpu())
        cell_rows.append(components["cell_accuracy"].reshape(shape).cpu())
        # Each boundary value is mean token-distribution entropy over the full
        # 30x30 canvas, so summing boundaries gives a length-matched trajectory
        # uncertainty without a hidden output-size preference.
        uncertainty_rows.append(entropies.sum(dim=1).reshape(shape).cpu())
        likelihood_rows.append(token_log_probs.sum(dim=1).reshape(shape).cpu())
        prompts += batch_prompts
        print(f"collected {prompts}/{args.prompts} held-out prompts", flush=True)

    metrics = summarize_three_path_selection(
        torch.cat(exact_rows),
        torch.cat(cell_rows),
        torch.cat(uncertainty_rows),
        torch.cat(likelihood_rows),
        torch.cat(task_id_rows),
        minimum_global_exact_gain=args.minimum_global_exact_gain,
        minimum_mixed_exact_gain=args.minimum_mixed_exact_gain,
        minimum_mixed_groups=args.minimum_mixed_groups,
        minimum_exact_auc=args.minimum_exact_auc,
        minimum_held_out_tasks=args.minimum_held_out_tasks,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_confidence=args.bootstrap_confidence,
        bootstrap_seed=args.seed + 20_000_033,
    )
    summary = {
        "status": "complete",
        "method": "frozen_three_path_lowest_cumulative_entropy",
        "model_updates": 0,
        "query_labels_loaded": False,
        "selection_uses_labels": False,
        "scoring_uses_held_out_support_labels": True,
        "dynamic_online_complete_augmentations": True,
        "checkpoint": str(args.load_checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "task_split": {
            "method": "deterministic_whole_task_holdout",
            "training_task_count": len(training_ids),
            "held_out_task_count": len(held_out_ids),
            "held_out_task_ids": held_out_ids,
            "holdout_fraction": args.holdout_fraction,
        },
        "rollout": {
            "paths_per_prompt": args.group_size,
            "token_temperature": args.token_temperature,
            "uncertainty_temperature": args.uncertainty_temperature,
            "position_temperature": args.position_temperature,
            "uncertainty": "sum_over_boundaries_of_mean_grid_token_entropy",
            "likelihood_baseline": "sum_over_boundaries_of_mean_committed_token_log_probability",
            "seed": args.seed,
        },
        "metrics": metrics,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "THREE_PATH_UNCERTAINTY_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
