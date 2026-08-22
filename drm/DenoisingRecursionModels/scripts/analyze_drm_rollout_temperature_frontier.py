#!/usr/bin/env python3
"""Screen rollout sampling controls on held-out ARC support prompts.

The frozen-model diagnostic keeps dynamically augmented prompts and random
seeds common across arms. It measures the exact-reward activity needed by
group-relative RL, alongside trajectory quality and within-group diversity.
Query labels are never opened and the model receives no updates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import yaml

from models.drm_rl import arc_verifier_reward, repeat_batch
from pretrain import PretrainConfig, create_dataloader, init_train_state
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    deterministic_task_split,
)
from train_drm_rl import _base_model, _batch_stream, generate_rollouts


def _parse_arm(value: str) -> tuple[str, float, float, float, str, float]:
    fields = value.split(":")
    if len(fields) not in {3, 4, 5, 6} or not fields[0]:
        raise argparse.ArgumentTypeError(
            "arm must be NAME:TOKEN_TEMP:POSITION_TEMP"
            "[:ODD_ALPHA[:ODD_FEATURE[:TIMESTEP_SKEW]]]"
        )
    try:
        token_temperature = float(fields[1])
        position_temperature = float(fields[2])
        odd_alpha = float(fields[3]) if len(fields) == 4 else 0.0
        if len(fields) >= 5:
            odd_alpha = float(fields[3])
        timestep_skew = float(fields[5]) if len(fields) == 6 else 2.0
    except ValueError as error:
        raise argparse.ArgumentTypeError("arm controls must be numeric") from error
    if (
        not math.isfinite(token_temperature)
        or not math.isfinite(position_temperature)
        or not math.isfinite(odd_alpha)
        or not math.isfinite(timestep_skew)
        or token_temperature <= 0
        or position_temperature <= 0
        or odd_alpha < 0
        or timestep_skew <= 0
    ):
        raise argparse.ArgumentTypeError(
            "temperatures must be positive and ODD alpha nonnegative"
        )
    feature_mode = fields[4] if len(fields) >= 5 else "vocab_max"
    if feature_mode not in {"vocab_max", "spatial_flat"}:
        raise argparse.ArgumentTypeError("unknown ODD feature mode")
    return (
        fields[0], token_temperature, position_temperature, odd_alpha,
        feature_mode, timestep_skew,
    )


def _parse_schedule_arm(
    value: str,
) -> tuple[str, tuple[float, ...], tuple[float, ...]]:
    """Parse a heterogeneous within-group temperature schedule.

    The format is NAME:TOKEN_1,TOKEN_2,...:POSITION_1,POSITION_2,... .  A
    singleton position temperature is broadcast over all token temperatures.
    """

    fields = value.split(":")
    if len(fields) != 3 or not fields[0]:
        raise argparse.ArgumentTypeError(
            "schedule arm must be NAME:TOKEN_TEMP,...:POSITION_TEMP,..."
        )
    try:
        token_temperatures = tuple(float(item) for item in fields[1].split(","))
        position_temperatures = tuple(
            float(item) for item in fields[2].split(",")
        )
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "schedule temperatures must be numeric"
        ) from error
    if not token_temperatures or not position_temperatures:
        raise argparse.ArgumentTypeError("temperature schedules cannot be empty")
    if len(position_temperatures) == 1:
        position_temperatures *= len(token_temperatures)
    if len(position_temperatures) != len(token_temperatures):
        raise argparse.ArgumentTypeError(
            "token and position schedules must have equal lengths"
        )
    if any(
        not math.isfinite(value) or value <= 0
        for value in (*token_temperatures, *position_temperatures)
    ):
        raise argparse.ArgumentTypeError(
            "schedule temperatures must be finite and positive"
        )
    return fields[0], token_temperatures, position_temperatures


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", action="append", type=_parse_arm, default=[])
    parser.add_argument(
        "--schedule-arm",
        action="append",
        type=_parse_schedule_arm,
        default=[],
        help=(
            "Heterogeneous group sampler as "
            "NAME:TOKEN_TEMP,...:POSITION_TEMP,...; each temperature receives "
            "an equal number of rollouts within every prompt group."
        ),
    )
    parser.add_argument("--baseline-arm", required=True)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument(
        "--throughput-screen-batches",
        default="",
        help=(
            "Optional comma-separated prompt batch sizes to benchmark once "
            "with baseline and ODD before the formal common-prompt arms."
        ),
    )
    parser.add_argument("--throughput-screen-odd-alpha", type=float, default=16.0)
    parser.add_argument(
        "--throughput-screen-odd-feature-mode",
        choices=("vocab_max", "spatial_flat"),
        default="vocab_max",
    )
    parser.add_argument("--prompts", type=int, default=48)
    parser.add_argument(
        "--prompt-group-quotas",
        default="",
        help="Optional comma-separated TASK_GROUP=COUNT exact prompt quotas.",
    )
    parser.add_argument(
        "--max-prompts-per-task",
        type=int,
        default=0,
        help="Optional positive cap on selected support examples per ARC task.",
    )
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--maximum-exact-regression", type=float, default=0.02)
    parser.add_argument("--maximum-cell-regression", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=826105)
    parser.add_argument("--expected-checkpoint-sha256")
    return parser.parse_args()


def _parse_group_quotas(specification: str) -> dict[str, int]:
    quotas: dict[str, int] = {}
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError("prompt group quotas must use GROUP=COUNT")
        group, raw_count = (field.strip() for field in item.split("=", 1))
        if not group or group in quotas:
            raise ValueError("prompt group quota names must be nonempty and unique")
        count = int(raw_count)
        if count <= 0:
            raise ValueError("prompt group quotas must be positive")
        quotas[group] = count
    return quotas


def _identifier_groups(data_path: Path) -> dict[int, str]:
    identifiers = json.loads(
        (data_path / "identifiers.json").read_text(encoding="utf-8")
    )
    groups: dict[int, str] = {}
    for identifier, name in enumerate(identifiers):
        if identifier == 0:
            continue
        if not isinstance(name, str) or "::" not in name:
            raise ValueError(f"ARC identifier lacks a task-group prefix: {name!r}")
        groups[identifier] = name.split("::", 1)[0]
    return groups


def _parse_batch_sizes(specification: str) -> list[int]:
    if not specification.strip():
        return []
    sizes = [int(field.strip()) for field in specification.split(",")]
    if any(size <= 0 for size in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("throughput batch sizes must be positive and unique")
    return sizes


def select_throughput_batch(rows: list[dict[str, object]]) -> int:
    """Select maximum worst-arm trajectory throughput among successful rows."""

    successful = [row for row in rows if row.get("status") == "complete"]
    if not successful:
        raise RuntimeError("every ODD throughput-screen batch failed")
    selected = max(
        successful,
        key=lambda row: (
            min(
                float(row["baseline_trajectories_per_second"]),
                float(row["odd_trajectories_per_second"]),
            ),
            int(row["prompt_batch_size"]),
        ),
    )
    return int(selected["prompt_batch_size"])


def _chunk_cached_batch(
    batch: dict[str, torch.Tensor], batch_size: int
) -> list[dict[str, torch.Tensor]]:
    rows = int(batch["inputs"].shape[0])
    return [
        {key: value[start : start + batch_size] for key, value in batch.items()}
        for start in range(0, rows, batch_size)
    ]


def prompt_batch_fingerprint(batch: dict[str, torch.Tensor]) -> str:
    """Hash the exact common support examples used by every sampler arm."""

    digest = hashlib.sha256()
    for key in ("puzzle_identifiers", "inputs", "labels"):
        if key not in batch:
            raise ValueError(f"prompt fingerprint is missing {key}")
        value = batch[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def interleave_temperature_chunks(
    chunks: list[torch.Tensor],
    *,
    prompts: int,
) -> torch.Tensor:
    """Restore prompt-major groups after separate temperature rollouts."""

    if not chunks or prompts <= 0:
        raise ValueError("temperature chunks and prompt count must be nonempty")
    tail = chunks[0].shape[1:]
    reshaped = []
    for chunk in chunks:
        if chunk.shape[1:] != tail or chunk.shape[0] % prompts:
            raise ValueError("temperature chunks must have compatible prompt groups")
        reshaped.append(chunk.reshape(prompts, chunk.shape[0] // prompts, *tail))
    combined = torch.cat(reshaped, dim=1)
    return combined.reshape(-1, *tail)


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
            "run_name": "drm_rollout_temperature_frontier",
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
    return PretrainConfig(**raw)


def summarize_temperature_arm(
    predictions: torch.Tensor,
    reward_components: dict[str, torch.Tensor],
    rewards: torch.Tensor,
    cumulative_entropy: torch.Tensor,
    cumulative_token_log_probability: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, float | int]:
    """Measure exploration and verifier quality for one temperature arm."""

    if predictions.ndim != 2 or predictions.shape[0] % group_size:
        raise ValueError("predictions must form complete rollout groups")
    rows = predictions.shape[0]
    for name, values in {
        **reward_components,
        "reward": rewards,
        "cumulative_entropy": cumulative_entropy,
        "cumulative_token_log_probability": cumulative_token_log_probability,
    }.items():
        if values.shape != (rows,) or not bool(torch.isfinite(values).all()):
            raise ValueError(f"invalid temperature metric vector: {name}")

    exact = reward_components["exact"].to(torch.float32).reshape(-1, group_size)
    grouped_rewards = rewards.to(torch.float32).reshape(-1, group_size)
    exact_counts = exact.sum(dim=1)
    unique_counts = torch.tensor(
        [
            torch.unique(group, dim=0).shape[0]
            for group in predictions.reshape(-1, group_size, predictions.shape[1])
        ],
        dtype=torch.float32,
    )
    return {
        "groups": int(exact.shape[0]),
        "trajectories": rows,
        "trajectory_exact": float(exact.mean()),
        "oracle_group_exact": float((exact_counts > 0).to(torch.float32).mean()),
        "exact_all_wrong_group_fraction": float((exact_counts == 0).to(torch.float32).mean()),
        "exact_mixed_group_fraction": float(
            ((exact_counts > 0) & (exact_counts < group_size)).to(torch.float32).mean()
        ),
        "exact_all_correct_group_fraction": float(
            (exact_counts == group_size).to(torch.float32).mean()
        ),
        "mean_cell_accuracy": float(reward_components["cell_accuracy"].mean()),
        "mean_dimension_accuracy": float(reward_components["dimensions"].mean()),
        "mean_invalid_fraction": float(reward_components["invalid_fraction"].mean()),
        "mean_group_reward_std": float(grouped_rewards.std(dim=1, correction=0).mean()),
        "active_shaped_reward_group_fraction": float(
            (grouped_rewards.std(dim=1, correction=0) > 1e-6).to(torch.float32).mean()
        ),
        "mean_unique_completions_per_group": float(unique_counts.mean()),
        "fully_unique_group_fraction": float(
            (unique_counts == group_size).to(torch.float32).mean()
        ),
        "mean_cumulative_entropy": float(cumulative_entropy.mean()),
        "mean_cumulative_token_log_probability": float(
            cumulative_token_log_probability.mean()
        ),
    }


def select_temperature_arm(
    arms: list[dict[str, object]],
    *,
    baseline_name: str,
    maximum_exact_regression: float,
    maximum_cell_regression: float,
) -> dict[str, object]:
    """Select exploration subject to frozen-policy quality guards."""

    by_name = {str(row["name"]): row for row in arms}
    if len(by_name) != len(arms) or baseline_name not in by_name:
        raise ValueError("temperature arm names must be unique and include baseline")
    baseline = by_name[baseline_name]
    base_metrics = baseline["metrics"]
    assert isinstance(base_metrics, dict)
    eligible = []
    for row in arms:
        metrics = row["metrics"]
        assert isinstance(metrics, dict)
        exact_delta = float(metrics["trajectory_exact"]) - float(
            base_metrics["trajectory_exact"]
        )
        cell_delta = float(metrics["mean_cell_accuracy"]) - float(
            base_metrics["mean_cell_accuracy"]
        )
        row["versus_baseline"] = {
            "trajectory_exact": exact_delta,
            "mean_cell_accuracy": cell_delta,
            "exact_mixed_group_fraction": float(
                metrics["exact_mixed_group_fraction"]
            )
            - float(base_metrics["exact_mixed_group_fraction"]),
            "oracle_group_exact": float(metrics["oracle_group_exact"])
            - float(base_metrics["oracle_group_exact"]),
        }
        guarded = (
            exact_delta >= -maximum_exact_regression
            and cell_delta >= -maximum_cell_regression
        )
        row["quality_guard_passed"] = guarded
        if guarded:
            eligible.append(row)
    if not eligible:
        eligible = [baseline]
    selected = max(
        eligible,
        key=lambda row: (
            float(row["metrics"]["exact_mixed_group_fraction"]),
            float(row["metrics"]["oracle_group_exact"]),
            float(row["metrics"]["mean_group_reward_std"]),
            float(row["metrics"]["trajectory_exact"]),
            -abs(float(row["token_temperature"]) - float(baseline["token_temperature"])),
            -abs(
                float(row["position_temperature"])
                - float(baseline["position_temperature"])
            ),
            -abs(
                float(row.get("odd_alpha", 0.0))
                - float(baseline.get("odd_alpha", 0.0))
            ),
            -abs(
                float(row.get("timestep_skew_exponent", 2.0))
                - float(baseline.get("timestep_skew_exponent", 2.0))
            ),
        ),
    )
    return {
        "name": selected["name"],
        "token_temperature": selected["token_temperature"],
        "position_temperature": selected["position_temperature"],
        "odd_alpha": selected.get("odd_alpha", 0.0),
        "odd_feature_mode": selected.get("odd_feature_mode", "vocab_max"),
        "timestep_skew_exponent": selected.get("timestep_skew_exponent", 2.0),
        "quality_guard_passed": selected["quality_guard_passed"],
        "selection_order": [
            "exact_mixed_group_fraction",
            "oracle_group_exact",
            "mean_group_reward_std",
            "trajectory_exact",
            "distance_from_baseline",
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
    if not args.arm and not args.schedule_arm:
        raise ValueError("at least one scalar or scheduled temperature arm is required")
    arm_names = [name for name, *_controls in args.arm] + [
        name for name, *_controls in args.schedule_arm
    ]
    if len(set(arm_names)) != len(arm_names):
        raise ValueError("temperature arm names must be unique")
    for name, token_schedule, _position_schedule in args.schedule_arm:
        if args.group_size % len(token_schedule):
            raise ValueError(
                f"group size must be divisible by schedule length for {name}"
            )
    requested_quotas = _parse_group_quotas(args.prompt_group_quotas)
    if requested_quotas and sum(requested_quotas.values()) != args.prompts:
        raise ValueError("prompt group quotas must sum to --prompts")
    if args.max_prompts_per_task < 0:
        raise ValueError("maximum prompts per task must be nonnegative")
    throughput_batches = _parse_batch_sizes(args.throughput_screen_batches)
    if throughput_batches and max(throughput_batches) > args.prompt_batch_size:
        raise ValueError(
            "--prompt-batch-size must be at least the largest throughput screen batch"
        )
    if (
        not math.isfinite(args.throughput_screen_odd_alpha)
        or args.throughput_screen_odd_alpha <= 0
    ):
        raise ValueError("throughput-screen ODD alpha must be finite and positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    arm_dir = args.output_dir / "arms"
    arm_dir.mkdir(exist_ok=True)
    checkpoint_sha256 = _sha256(args.load_checkpoint)
    if (
        args.expected_checkpoint_sha256
        and checkpoint_sha256 != args.expected_checkpoint_sha256
    ):
        raise ValueError("temperature source checkpoint SHA-256 mismatch")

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
    identifier_groups = _identifier_groups(args.data_path)
    remaining_quotas = dict(requested_quotas)
    selected_groups: Counter[str] = Counter()
    selected_tasks: Counter[int] = Counter()
    cached_batches: list[dict[str, torch.Tensor]] = []
    prompts = 0
    attempts = 0
    while prompts < args.prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect held-out temperature prompts")
        _set_name, batch, _effective = next(stream)
        batch = _filter_rows(batch, held_out, args.prompts - prompts)
        if batch is None:
            continue
        if requested_quotas or args.max_prompts_per_task:
            selected_indices = []
            for row, identifier in enumerate(batch["puzzle_identifiers"].tolist()):
                identifier = int(identifier)
                group = identifier_groups[identifier]
                if requested_quotas and remaining_quotas.get(group, 0) <= 0:
                    continue
                if (
                    args.max_prompts_per_task
                    and selected_tasks[identifier] >= args.max_prompts_per_task
                ):
                    continue
                selected_indices.append(row)
                if requested_quotas:
                    remaining_quotas[group] -= 1
                selected_groups[group] += 1
                selected_tasks[identifier] += 1
            if not selected_indices:
                continue
            indices = torch.tensor(selected_indices, dtype=torch.long)
            batch = {
                key: value.index_select(0, indices)
                for key, value in batch.items()
            }
        else:
            selected_groups.update(
                identifier_groups[int(identifier)]
                for identifier in batch["puzzle_identifiers"].tolist()
            )
            selected_tasks.update(
                int(identifier)
                for identifier in batch["puzzle_identifiers"].tolist()
            )
        cached_batches.append({key: value.cpu() for key, value in batch.items()})
        prompts += int(batch["inputs"].shape[0])
    print(f"cached {prompts} common held-out prompts", flush=True)

    combined_cached = {
        key: torch.cat([batch[key] for batch in cached_batches], dim=0)
        for key in cached_batches[0]
    }
    prompt_fingerprint = prompt_batch_fingerprint(combined_cached)
    throughput_screen: dict[str, object] | None = None
    if throughput_batches:
        # One warm-up removes checkpoint/lazy-kernel startup from the batch
        # comparison. Model compilation remains disabled for this diagnostic.
        warm_batch = {
            key: value[:1].cuda() for key, value in combined_cached.items()
        }
        for warm_index, warm_odd_alpha in enumerate(
            (0.0, args.throughput_screen_odd_alpha)
        ):
            warm_generator = torch.Generator(device="cuda").manual_seed(
                args.seed + 91 + warm_index
            )
            generate_rollouts(
                state.model,
                warm_batch,
                group_size=args.group_size,
                token_temperature=0.9,
                position_temperature=0.5,
                gradient_boundaries=1,
                generator=warm_generator,
                rollout_odd_alpha=warm_odd_alpha,
                rollout_odd_feature_mode=args.throughput_screen_odd_feature_mode,
            )
        torch.cuda.synchronize()
        del warm_batch

        throughput_rows: list[dict[str, object]] = []
        for screen_batch_size in throughput_batches:
            row: dict[str, object] = {
                "prompt_batch_size": screen_batch_size,
                "rollout_batch_size": screen_batch_size * args.group_size,
            }
            try:
                rates: dict[str, float] = {}
                peaks: dict[str, float] = {}
                for label, odd_alpha in (
                    ("baseline", 0.0),
                    ("odd", args.throughput_screen_odd_alpha),
                ):
                    screen_batch = {
                        key: value[:screen_batch_size].cuda()
                        for key, value in combined_cached.items()
                    }
                    screen_generator = torch.Generator(device="cuda").manual_seed(
                        args.seed + 101
                    )
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    generate_rollouts(
                        state.model,
                        screen_batch,
                        group_size=args.group_size,
                        token_temperature=0.9,
                        position_temperature=0.5,
                        gradient_boundaries=1,
                        generator=screen_generator,
                        rollout_odd_alpha=odd_alpha,
                        rollout_odd_feature_mode=(
                            args.throughput_screen_odd_feature_mode
                        ),
                    )
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - started
                    rates[label] = (
                        screen_batch_size * args.group_size / elapsed
                    )
                    peaks[label] = torch.cuda.max_memory_allocated() / (1024**3)
                    del screen_batch
                row.update(
                    {
                        "status": "complete",
                        "baseline_trajectories_per_second": rates["baseline"],
                        "odd_trajectories_per_second": rates["odd"],
                        "odd_over_baseline_throughput": (
                            rates["odd"] / rates["baseline"]
                        ),
                        "baseline_peak_allocated_gib": peaks["baseline"],
                        "odd_peak_allocated_gib": peaks["odd"],
                    }
                )
            except torch.cuda.OutOfMemoryError as error:
                row.update({"status": "oom", "error": str(error)})
                torch.cuda.empty_cache()
            throughput_rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        selected_prompt_batch = select_throughput_batch(throughput_rows)
        throughput_screen = {
            "status": "complete",
            "odd_alpha": args.throughput_screen_odd_alpha,
            "odd_feature_mode": args.throughput_screen_odd_feature_mode,
            "rows": throughput_rows,
            "selected_prompt_batch_size": selected_prompt_batch,
            "selection_metric": "maximum worst-arm trajectories per second",
        }
        cached_batches = _chunk_cached_batch(combined_cached, selected_prompt_batch)

    rows: list[dict[str, object]] = []
    for arm_index, (
        name,
        token_temperature,
        position_temperature,
        odd_alpha,
        odd_feature_mode,
        timestep_skew_exponent,
    ) in enumerate(
        args.arm
    ):
        path = arm_dir / f"{name}.json"
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if (
                existing.get("checkpoint_sha256") == checkpoint_sha256
                and existing.get("seed") == args.seed
                and existing.get("prompts") == args.prompts
                and existing.get("group_size") == args.group_size
                and existing.get("token_temperature") == token_temperature
                and existing.get("position_temperature") == position_temperature
                and existing.get("odd_alpha", 0.0) == odd_alpha
                and existing.get("odd_feature_mode", "vocab_max")
                == odd_feature_mode
                and existing.get("timestep_skew_exponent", 2.0)
                == timestep_skew_exponent
                and existing.get("prompt_fingerprint") == prompt_fingerprint
            ):
                rows.append(existing)
                print(f"reused temperature arm {name}", flush=True)
                continue

        started = time.monotonic()
        _base_model(state.model).core.masking_scheduler.inference_skew_exponent = (
            timestep_skew_exponent
        )
        generator = torch.Generator(device="cuda").manual_seed(
            args.seed + 10_000_019
        )
        prediction_rows = []
        reward_rows = []
        entropy_rows = []
        likelihood_rows = []
        component_rows: dict[str, list[torch.Tensor]] = {}
        seen = 0
        for cached in cached_batches:
            batch = {key: value.cuda() for key, value in cached.items()}
            rollout = generate_rollouts(
                state.model,
                batch,
                group_size=args.group_size,
                token_temperature=token_temperature,
                position_temperature=position_temperature,
                gradient_boundaries=1,
                generator=generator,
                uncertainty_temperature=1.0,
                rollout_odd_alpha=odd_alpha,
                rollout_odd_feature_mode=odd_feature_mode,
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
            seen += int(cached["inputs"].shape[0])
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
            "token_temperature": token_temperature,
            "position_temperature": position_temperature,
            "odd_alpha": odd_alpha,
            "odd_feature_mode": odd_feature_mode,
            "timestep_skew_exponent": timestep_skew_exponent,
            "prompt_fingerprint": prompt_fingerprint,
            "checkpoint_sha256": checkpoint_sha256,
            "seed": args.seed,
            "prompts": args.prompts,
            "group_size": args.group_size,
            "runtime_seconds": time.monotonic() - started,
            "metrics": metrics,
        }
        path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rows.append(row)

    for schedule_index, (
        name,
        token_temperature_schedule,
        position_temperature_schedule,
    ) in enumerate(args.schedule_arm):
        path = arm_dir / f"{name}.json"
        schedule_replicas = args.group_size // len(token_temperature_schedule)
        representative_token_temperature = math.exp(
            sum(math.log(value) for value in token_temperature_schedule)
            / len(token_temperature_schedule)
        )
        representative_position_temperature = math.exp(
            sum(math.log(value) for value in position_temperature_schedule)
            / len(position_temperature_schedule)
        )
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if (
                existing.get("checkpoint_sha256") == checkpoint_sha256
                and existing.get("seed") == args.seed
                and existing.get("prompts") == args.prompts
                and existing.get("group_size") == args.group_size
                and existing.get("token_temperature_schedule")
                == list(token_temperature_schedule)
                and existing.get("position_temperature_schedule")
                == list(position_temperature_schedule)
                and existing.get("prompt_fingerprint") == prompt_fingerprint
            ):
                rows.append(existing)
                print(f"reused temperature schedule arm {name}", flush=True)
                continue

        started = time.monotonic()
        prediction_rows = []
        reward_rows = []
        entropy_rows = []
        likelihood_rows = []
        component_rows: dict[str, list[torch.Tensor]] = {}
        seen = 0
        for cached in cached_batches:
            batch = {key: value.cuda() for key, value in cached.items()}
            prompt_count = int(batch["inputs"].shape[0])
            temperature_predictions = []
            temperature_entropies = []
            temperature_likelihoods = []
            for temperature_index, (
                token_temperature,
                position_temperature,
            ) in enumerate(
                zip(token_temperature_schedule, position_temperature_schedule)
            ):
                generator = torch.Generator(device="cuda").manual_seed(
                    args.seed
                    + 20_000_033
                    + schedule_index * 1_000_003
                    + seen * 101
                    + temperature_index
                )
                rollout = generate_rollouts(
                    state.model,
                    batch,
                    group_size=schedule_replicas,
                    token_temperature=token_temperature,
                    position_temperature=position_temperature,
                    gradient_boundaries=1,
                    generator=generator,
                    uncertainty_temperature=1.0,
                )
                temperature_predictions.append(rollout[2].cpu())
                temperature_likelihoods.append(rollout[3].sum(dim=1).cpu())
                temperature_entropies.append(rollout[5].sum(dim=1).cpu())

            predictions = interleave_temperature_chunks(
                temperature_predictions,
                prompts=prompt_count,
            )
            cumulative_entropy = interleave_temperature_chunks(
                temperature_entropies,
                prompts=prompt_count,
            )
            cumulative_likelihood = interleave_temperature_chunks(
                temperature_likelihoods,
                prompts=prompt_count,
            )
            scheduled_batch = repeat_batch(batch, args.group_size)
            rewards, components = arc_verifier_reward(
                predictions.to(batch["labels"].device),
                scheduled_batch["labels"],
            )
            prediction_rows.append(predictions)
            reward_rows.append(rewards.cpu())
            entropy_rows.append(cumulative_entropy)
            likelihood_rows.append(cumulative_likelihood)
            for key, values in components.items():
                component_rows.setdefault(key, []).append(values.cpu())
            seen += prompt_count
            print(f"schedule_arm={name} prompts={seen}/{args.prompts}", flush=True)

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
            "sampling_mode": "heterogeneous_group_temperature",
            "token_temperature": representative_token_temperature,
            "position_temperature": representative_position_temperature,
            "token_temperature_schedule": list(token_temperature_schedule),
            "position_temperature_schedule": list(position_temperature_schedule),
            "replicas_per_temperature": schedule_replicas,
            "odd_alpha": 0.0,
            "odd_feature_mode": "vocab_max",
            "timestep_skew_exponent": 2.0,
            "prompt_fingerprint": prompt_fingerprint,
            "checkpoint_sha256": checkpoint_sha256,
            "seed": args.seed,
            "prompts": args.prompts,
            "group_size": args.group_size,
            "runtime_seconds": time.monotonic() - started,
            "metrics": metrics,
        }
        path.write_text(
            json.dumps(row, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rows.append(row)

    selected = select_temperature_arm(
        rows,
        baseline_name=args.baseline_arm,
        maximum_exact_regression=args.maximum_exact_regression,
        maximum_cell_regression=args.maximum_cell_regression,
    )
    summary = {
        "status": "complete",
        "method": "frozen_support_rollout_temperature_frontier",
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
        "prompt_group_quotas": requested_quotas,
        "selected_prompt_groups": dict(sorted(selected_groups.items())),
        "selected_task_count": len(selected_tasks),
        "maximum_selected_prompts_per_task": (
            max(selected_tasks.values()) if selected_tasks else None
        ),
        "prompt_fingerprint": prompt_fingerprint,
        "group_size": args.group_size,
        "formal_prompt_batch_size": (
            throughput_screen["selected_prompt_batch_size"]
            if throughput_screen is not None
            else args.prompt_batch_size
        ),
        "throughput_screen": throughput_screen,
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
    (args.output_dir / "ROLLOUT_TEMPERATURE_FRONTIER_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
