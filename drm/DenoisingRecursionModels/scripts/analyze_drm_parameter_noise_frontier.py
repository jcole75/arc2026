#!/usr/bin/env python3
"""Screen coherent parameter-space rollout noise on held-out ARC support.

The model is frozen and receives no optimizer updates.  Each rollout batch uses
one RMS-scaled Gaussian draw on recurrent attention/MLP matrices, held fixed
across the complete denoising trajectory.  Rollout randomness and Gaussian
directions are common across scales so the screen isolates noise magnitude.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import yaml

from models.drm_rl import arc_verifier_reward
from models.layers import CastedLinear
from pretrain import PretrainConfig, create_dataloader, init_train_state
from scripts.analyze_drm_rollout_temperature_frontier import (
    summarize_temperature_arm,
)
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    deterministic_task_split,
)
from train_drm_rl import _batch_stream, generate_rollouts


RELATIVE_STD_KEY = "coherent_recurrent_weight_noise_relative_std"
SEED_KEY = "coherent_recurrent_weight_noise_seed"
SCOPE_KEY = "coherent_recurrent_weight_noise_scope"
SCOPE_CODES = {"all": 0, "mlp": 1}


def _parse_arm(value: str) -> tuple[str, float, str]:
    fields = value.split(":")
    if len(fields) not in {2, 3} or not fields[0]:
        raise argparse.ArgumentTypeError("arm must be NAME:RELATIVE_STD[:SCOPE]")
    try:
        relative_std = float(fields[1])
    except ValueError as error:
        raise argparse.ArgumentTypeError("relative std must be numeric") from error
    if not math.isfinite(relative_std) or relative_std < 0:
        raise argparse.ArgumentTypeError(
            "relative std must be finite and nonnegative"
        )
    scope = fields[2] if len(fields) == 3 else "all"
    if scope not in SCOPE_CODES:
        raise argparse.ArgumentTypeError("scope must be all or mlp")
    return fields[0], relative_std, scope


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", action="append", type=_parse_arm, required=True)
    parser.add_argument("--baseline-arm", required=True)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=48)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--maximum-exact-regression", type=float, default=0.02)
    parser.add_argument("--maximum-cell-regression", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=826811)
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
            "run_name": "drm_parameter_noise_frontier",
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
            "augment_train": True,
        }
    )
    # This diagnostic owns the explicit rollout perturbation.  A checkpoint
    # config with scheduled training noise must not add a second perturbation.
    raw["arch"]["training_recurrent_weight_noise_relative_std"] = 0.0
    return PretrainConfig(**raw)


def summarize_cached_parameter_noise(model: torch.nn.Module) -> dict[str, float | int]:
    """Report the realized coherent perturbation currently cached in the block."""

    parameter_square_sum = 0.0
    noise_square_sum = 0.0
    tensor_count = 0
    parameter_count = 0
    for name, module in model.named_modules():
        if not isinstance(module, CastedLinear):
            continue
        if "recurrent_block.layers." not in name:
            continue
        noise = module._training_weight_noise
        if noise.numel() == 0:
            continue
        weight = module.weight.detach().to(torch.float32)
        parameter_square_sum += float(weight.square().sum().item())
        noise_square_sum += float(noise.to(torch.float32).square().sum().item())
        tensor_count += 1
        parameter_count += weight.numel()
    return {
        "tensor_count": tensor_count,
        "parameter_count": parameter_count,
        "realized_relative_rms": (
            math.sqrt(noise_square_sum / parameter_square_sum)
            if parameter_square_sum > 0
            else 0.0
        ),
    }


def select_parameter_noise_arm(
    arms: list[dict[str, object]],
    *,
    baseline_name: str,
    maximum_exact_regression: float,
    maximum_cell_regression: float,
) -> dict[str, object]:
    """Prefer mixed exact groups subject to frozen-policy quality guards."""

    by_name = {str(row["name"]): row for row in arms}
    if len(by_name) != len(arms) or baseline_name not in by_name:
        raise ValueError("noise arm names must be unique and include baseline")
    baseline_metrics = by_name[baseline_name]["metrics"]
    assert isinstance(baseline_metrics, dict)
    eligible = []
    for row in arms:
        metrics = row["metrics"]
        assert isinstance(metrics, dict)
        deltas = {
            key: float(metrics[key]) - float(baseline_metrics[key])
            for key in (
                "trajectory_exact",
                "mean_cell_accuracy",
                "exact_mixed_group_fraction",
                "oracle_group_exact",
                "mean_unique_completions_per_group",
            )
        }
        row["versus_baseline"] = deltas
        guarded = (
            deltas["trajectory_exact"] >= -maximum_exact_regression
            and deltas["mean_cell_accuracy"] >= -maximum_cell_regression
        )
        row["quality_guard_passed"] = guarded
        if guarded:
            eligible.append(row)
    if not eligible:
        eligible = [by_name[baseline_name]]
    selected = max(
        eligible,
        key=lambda row: (
            float(row["metrics"]["exact_mixed_group_fraction"]),
            float(row["metrics"]["oracle_group_exact"]),
            float(row["metrics"]["mean_unique_completions_per_group"]),
            float(row["metrics"]["mean_group_reward_std"]),
            float(row["metrics"]["trajectory_exact"]),
            -float(row["relative_std"]),
        ),
    )
    return {
        "name": selected["name"],
        "relative_std": selected["relative_std"],
        "noise_scope": selected.get("noise_scope", "all"),
        "quality_guard_passed": selected["quality_guard_passed"],
        "selection_order": [
            "exact_mixed_group_fraction",
            "oracle_group_exact",
            "mean_unique_completions_per_group",
            "mean_group_reward_std",
            "trajectory_exact",
            "smallest_relative_std",
        ],
    }


def main() -> None:
    args = _parse_args()
    if args.prompt_batch_size <= 0 or args.prompts <= 0 or args.group_size <= 1:
        raise ValueError("prompt counts and group size are invalid")
    if not 0 < args.holdout_fraction < 1:
        raise ValueError("holdout fraction must be in (0,1)")
    if args.maximum_exact_regression < 0 or args.maximum_cell_regression < 0:
        raise ValueError("quality regression limits must be nonnegative")
    if (
        not math.isfinite(args.token_temperature)
        or not math.isfinite(args.position_temperature)
        or args.token_temperature <= 0
        or args.position_temperature <= 0
    ):
        raise ValueError("rollout temperatures must be finite and positive")
    if len({name for name, _std, _scope in args.arm}) != len(args.arm):
        raise ValueError("noise arm names must be unique")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    arm_dir = args.output_dir / "arms"
    arm_dir.mkdir(exist_ok=True)
    checkpoint_sha256 = _sha256(args.load_checkpoint)
    if (
        args.expected_checkpoint_sha256
        and checkpoint_sha256 != args.expected_checkpoint_sha256
    ):
        raise ValueError("parameter-noise source checkpoint SHA-256 mismatch")

    training_ids, held_out_ids = deterministic_task_split(
        _task_identifiers(args.data_path),
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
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
    state = init_train_state(config, metadata, rank=0, world_size=1)
    state.model.requires_grad_(False).eval()

    stream = _batch_stream(loader)
    held_out = set(held_out_ids)
    cached_batches: list[dict[str, torch.Tensor]] = []
    prompts = 0
    attempts = 0
    while prompts < args.prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect held-out parameter-noise prompts")
        _set_name, batch, _effective = next(stream)
        batch = _filter_rows(batch, held_out, args.prompts - prompts)
        if batch is None:
            continue
        cached_batches.append({key: value.cpu() for key, value in batch.items()})
        prompts += int(batch["inputs"].shape[0])
    print(f"cached {prompts} common held-out prompts", flush=True)

    rows: list[dict[str, object]] = []
    for name, relative_std, noise_scope in args.arm:
        path = arm_dir / f"{name}.json"
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if (
                existing.get("checkpoint_sha256") == checkpoint_sha256
                and existing.get("seed") == args.seed
                and existing.get("prompts") == args.prompts
                and existing.get("group_size") == args.group_size
                and existing.get("relative_std") == relative_std
                and existing.get("noise_scope") == noise_scope
                and int(existing.get("peak_cuda_memory_bytes", 0)) > 0
            ):
                rows.append(existing)
                print(f"reused parameter-noise arm {name}", flush=True)
                continue

        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator(device="cuda").manual_seed(
            args.seed + 10_000_019
        )
        prediction_rows = []
        reward_rows = []
        entropy_rows = []
        likelihood_rows = []
        component_rows: dict[str, list[torch.Tensor]] = {}
        realized_rows = []
        seen = 0
        for batch_index, cached in enumerate(cached_batches):
            batch = {key: value.cuda() for key, value in cached.items()}
            batch_rows = int(batch["inputs"].shape[0])
            batch[RELATIVE_STD_KEY] = torch.full(
                (batch_rows,), relative_std, device="cuda", dtype=torch.float32
            )
            batch[SEED_KEY] = torch.full(
                (batch_rows,),
                args.seed + 20_000_033 + batch_index,
                device="cuda",
                dtype=torch.long,
            )
            batch[SCOPE_KEY] = torch.full(
                (batch_rows,),
                SCOPE_CODES[noise_scope],
                device="cuda",
                dtype=torch.long,
            )
            rollout = generate_rollouts(
                state.model,
                batch,
                group_size=args.group_size,
                token_temperature=args.token_temperature,
                position_temperature=args.position_temperature,
                gradient_boundaries=1,
                generator=generator,
                uncertainty_temperature=1.0,
            )
            rollout_batch, predictions = rollout[0], rollout[2]
            rewards, components = arc_verifier_reward(
                predictions, rollout_batch["labels"]
            )
            prediction_rows.append(predictions.cpu())
            reward_rows.append(rewards.cpu())
            entropy_rows.append(rollout[5].sum(dim=1).cpu())
            likelihood_rows.append(rollout[3].sum(dim=1).cpu())
            for key, values in components.items():
                component_rows.setdefault(key, []).append(values.cpu())
            realized_rows.append(summarize_cached_parameter_noise(state.model))
            seen += batch_rows
            print(f"arm={name} prompts={seen}/{args.prompts}", flush=True)

        metrics = summarize_temperature_arm(
            torch.cat(prediction_rows),
            {key: torch.cat(values) for key, values in component_rows.items()},
            torch.cat(reward_rows),
            torch.cat(entropy_rows),
            torch.cat(likelihood_rows),
            group_size=args.group_size,
        )
        row = {
            "name": name,
            "relative_std": relative_std,
            "checkpoint_sha256": checkpoint_sha256,
            "seed": args.seed,
            "prompts": args.prompts,
            "group_size": args.group_size,
            "token_temperature": args.token_temperature,
            "position_temperature": args.position_temperature,
            "noise_scope": noise_scope,
            "noise_lifecycle": "one_draw_per_rollout_batch_fixed_across_boundaries",
            "runtime_seconds": time.monotonic() - started,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "realized_noise": realized_rows,
            "metrics": metrics,
        }
        path.write_text(
            json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        rows.append(row)

    selected = select_parameter_noise_arm(
        rows,
        baseline_name=args.baseline_arm,
        maximum_exact_regression=args.maximum_exact_regression,
        maximum_cell_regression=args.maximum_cell_regression,
    )
    summary = {
        "status": "complete",
        "method": "frozen_support_coherent_parameter_noise_frontier",
        "model_updates": 0,
        "query_labels_loaded": False,
        "selection_uses_labels": True,
        "selection_scope": "held_out_official_support_reconstruction_only",
        "dynamic_online_complete_augmentations": True,
        "checkpoint": str(args.load_checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "prompts": args.prompts,
        "group_size": args.group_size,
        "seed": args.seed,
        "training_task_count": len(training_ids),
        "held_out_task_count": len(held_out_ids),
        "held_out_task_ids": held_out_ids,
        "quality_guards": {
            "baseline_arm": args.baseline_arm,
            "maximum_trajectory_exact_regression": args.maximum_exact_regression,
            "maximum_cell_accuracy_regression": args.maximum_cell_regression,
        },
        "arms": rows,
        "selected": selected,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "PARAMETER_NOISE_FRONTIER_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
