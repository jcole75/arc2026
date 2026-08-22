#!/usr/bin/env python3
"""Measure whether partial support-output hints rescue all-wrong DRM groups.

This is a frozen-model, support-only diagnostic inspired by IGPO.  It first
draws an ordinary rollout group, identifies prompts whose entire group is
wrong, and compares an independent extra-rollout control against groups that
receive spatially contiguous ground-truth cell hints at a random denoising
boundary.  It never loads query labels and performs no parameter updates.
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
from models.losses import IGNORE_LABEL_ID
from pretrain import PretrainConfig, create_dataloader, init_train_state
from scripts.analyze_drm_rollout_temperature_frontier import (
    _identifier_groups,
    _parse_group_quotas,
    _sha256,
    prompt_batch_fingerprint,
    summarize_temperature_arm,
)
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    deterministic_task_split,
)
from train_drm_rl import _base_model, _batch_stream, generate_rollouts


def sample_spatial_hint_mask(
    labels: torch.Tensor,
    *,
    fraction: float,
    grid_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample an exact-size union of four-connected target-cell chunks."""

    if labels.ndim != 2 or labels.shape[1] != grid_size * grid_size:
        raise ValueError("hint labels must be flattened square canvases")
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("hint fraction must be finite and in (0, 1]")
    labels_cpu = labels.detach().to("cpu")
    # ARC color cells are encoded as 2..11.  Padding/ignored cells and any
    # structural sentinel are intentionally ineligible for revelation.
    eligible = (labels_cpu >= 2) & (labels_cpu <= 11)
    selected = torch.zeros_like(eligible)
    neighbours = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for row in range(labels_cpu.shape[0]):
        available = torch.nonzero(eligible[row], as_tuple=False).flatten().tolist()
        if not available:
            continue
        target = max(1, min(len(available), int(round(fraction * len(available)))))
        available_set = set(int(index) for index in available)
        chosen: set[int] = set()
        frontier: list[int] = []
        while len(chosen) < target:
            if not frontier:
                remaining = sorted(available_set - chosen)
                seed_offset = int(
                    torch.randint(len(remaining), (), generator=generator).item()
                )
                frontier.append(remaining[seed_offset])
            offset = int(torch.randint(len(frontier), (), generator=generator).item())
            index = frontier.pop(offset)
            if index in chosen or index not in available_set:
                continue
            chosen.add(index)
            grid_row, grid_column = divmod(index, grid_size)
            candidate_neighbours = []
            for delta_row, delta_column in neighbours:
                next_row = grid_row + delta_row
                next_column = grid_column + delta_column
                if 0 <= next_row < grid_size and 0 <= next_column < grid_size:
                    neighbour = next_row * grid_size + next_column
                    if neighbour in available_set and neighbour not in chosen:
                        candidate_neighbours.append(neighbour)
            if candidate_neighbours:
                order = torch.randperm(
                    len(candidate_neighbours), generator=generator
                ).tolist()
                frontier.extend(candidate_neighbours[position] for position in order)
        selected[row, torch.tensor(sorted(chosen), dtype=torch.long)] = True
    return selected.to(labels.device)


def sample_hint_activation_steps(
    rows: int,
    *,
    rollout_steps: int,
    boundary_fractions: tuple[float, ...],
    generator: torch.Generator,
) -> torch.Tensor:
    if rows <= 0 or rollout_steps <= 0 or not boundary_fractions:
        raise ValueError("hint activation sampling requires rows, steps, and boundaries")
    choices = []
    for fraction in boundary_fractions:
        if not math.isfinite(fraction) or not 0 <= fraction < 1:
            raise ValueError("hint boundary fractions must be in [0, 1)")
        choices.append(min(rollout_steps - 1, int(round(fraction * (rollout_steps - 1)))))
    if len(set(choices)) != len(choices):
        raise ValueError("hint boundary fractions collapse to duplicate rollout steps")
    offsets = torch.randint(len(choices), (rows,), generator=generator)
    return torch.tensor(choices, dtype=torch.long)[offsets]


def summarize_all_wrong_rescue(
    exact: torch.Tensor,
    cell_accuracy: torch.Tensor,
    baseline_all_wrong: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, float | int]:
    """Summarize treatment outcomes on groups inactive in the base draw."""

    if group_size <= 1 or exact.ndim != 1 or exact.numel() % group_size:
        raise ValueError("rescue outcomes must form complete rollout groups")
    if cell_accuracy.shape != exact.shape:
        raise ValueError("rescue exact and cell vectors must match")
    groups = exact.numel() // group_size
    if baseline_all_wrong.shape != (groups,) or baseline_all_wrong.dtype != torch.bool:
        raise ValueError("baseline all-wrong mask must be boolean with one value per group")
    exact_groups = exact.to(torch.float32).reshape(groups, group_size) > 0.5
    cell_groups = cell_accuracy.to(torch.float32).reshape(groups, group_size)
    inactive_count = int(baseline_all_wrong.sum())
    if inactive_count == 0:
        return {
            "baseline_all_wrong_groups": 0,
            "rescue_fraction_among_baseline_all_wrong": 0.0,
            "trajectory_exact_among_baseline_all_wrong": 0.0,
            "cell_accuracy_among_baseline_all_wrong": 0.0,
        }
    return {
        "baseline_all_wrong_groups": inactive_count,
        "rescue_fraction_among_baseline_all_wrong": float(
            exact_groups[baseline_all_wrong].any(dim=1).float().mean()
        ),
        "trajectory_exact_among_baseline_all_wrong": float(
            exact_groups[baseline_all_wrong].float().mean()
        ),
        "cell_accuracy_among_baseline_all_wrong": float(
            cell_groups[baseline_all_wrong].mean()
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hint-fractions", default="0.05,0.10,0.20,0.40")
    parser.add_argument("--hint-boundary-fractions", default="0.25,0.50,0.75")
    parser.add_argument("--prompts", type=int, default=94)
    parser.add_argument("--prompt-batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prompt-group-quotas", default="")
    parser.add_argument("--max-prompts-per-task", type=int, default=3)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=826111)
    parser.add_argument("--expected-checkpoint-sha256")
    return parser.parse_args()


def _parse_fractions(specification: str, *, allow_zero: bool) -> tuple[float, ...]:
    values = tuple(float(field.strip()) for field in specification.split(","))
    lower = 0.0 if allow_zero else torch.finfo(torch.float32).tiny
    if (
        not values
        or len(set(values)) != len(values)
        or any(not math.isfinite(value) or value < lower or value > 1 for value in values)
    ):
        raise ValueError("fractions must be unique finite values in the allowed range")
    return values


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
            "run_name": "drm_inpainting_guided_exploration",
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


def _collect_prompts(
    args: argparse.Namespace,
    loader: object,
    held_out_ids: list[int],
) -> tuple[list[dict[str, torch.Tensor]], dict[str, object]]:
    quotas = _parse_group_quotas(args.prompt_group_quotas)
    if quotas and sum(quotas.values()) != args.prompts:
        raise ValueError("prompt group quotas must sum to --prompts")
    groups = _identifier_groups(args.data_path)
    remaining = dict(quotas)
    selected_groups: Counter[str] = Counter()
    selected_tasks: Counter[int] = Counter()
    held_out = set(held_out_ids)
    stream = _batch_stream(loader)
    batches: list[dict[str, torch.Tensor]] = []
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
        selected_indices = []
        for index, identifier_value in enumerate(batch["puzzle_identifiers"].tolist()):
            identifier = int(identifier_value)
            group = groups[identifier]
            if quotas and remaining.get(group, 0) <= 0:
                continue
            if args.max_prompts_per_task and selected_tasks[identifier] >= args.max_prompts_per_task:
                continue
            selected_indices.append(index)
            selected_tasks[identifier] += 1
            selected_groups[group] += 1
            if quotas:
                remaining[group] -= 1
        if not selected_indices:
            continue
        indices = torch.tensor(selected_indices, dtype=torch.long)
        filtered = {key: value.index_select(0, indices) for key, value in batch.items()}
        batches.append({key: value.cpu() for key, value in filtered.items()})
        prompts += int(filtered["inputs"].shape[0])
    combined = {
        key: torch.cat([batch[key] for batch in batches], dim=0)
        for key in batches[0]
    }
    return batches, {
        "prompt_fingerprint": prompt_batch_fingerprint(combined),
        "selected_prompt_groups": dict(sorted(selected_groups.items())),
        "selected_task_count": len(selected_tasks),
    }


def _run_arm(
    state: object,
    cached_batches: list[dict[str, torch.Tensor]],
    *,
    args: argparse.Namespace,
    seed: int,
    baseline_all_wrong: list[torch.Tensor] | None,
    hint_fraction: float | None,
    boundary_fractions: tuple[float, ...],
) -> tuple[dict[str, object], list[torch.Tensor]]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hint_generator = torch.Generator(device="cpu").manual_seed(seed + 7_919)
    predictions_rows: list[torch.Tensor] = []
    rewards_rows: list[torch.Tensor] = []
    entropy_rows: list[torch.Tensor] = []
    likelihood_rows: list[torch.Tensor] = []
    component_rows: dict[str, list[torch.Tensor]] = {}
    all_wrong_rows: list[torch.Tensor] = []
    revealed_counts = 0
    eligible_counts = 0
    started = time.monotonic()
    for batch_index, cached in enumerate(cached_batches):
        batch = {key: value.cuda() for key, value in cached.items()}
        hint_kwargs: dict[str, torch.Tensor] = {}
        if hint_fraction is not None:
            if baseline_all_wrong is None:
                raise ValueError("hint arms require baseline all-wrong groups")
            repeated = repeat_batch(batch, args.group_size)
            hint_mask = sample_spatial_hint_mask(
                repeated["labels"],
                fraction=hint_fraction,
                grid_size=30,
                generator=hint_generator,
            )
            rescue_rows = baseline_all_wrong[batch_index].repeat_interleave(
                args.group_size
            ).to(hint_mask.device)
            hint_mask &= rescue_rows.unsqueeze(1)
            eligible = (
                (repeated["labels"] >= 2)
                & (repeated["labels"] <= 11)
                & rescue_rows.unsqueeze(1)
            )
            revealed_counts += int(hint_mask.sum())
            eligible_counts += int(eligible.sum())
            rollout_steps = len(_base_model(state.model).get_drm_inference_timesteps())
            hint_kwargs = {
                "fixed_output_hints": repeated["labels"],
                "fixed_output_hint_mask": hint_mask,
                "fixed_output_hint_steps": sample_hint_activation_steps(
                    repeated["labels"].shape[0],
                    rollout_steps=rollout_steps,
                    boundary_fractions=boundary_fractions,
                    generator=hint_generator,
                ).to(repeated["labels"].device),
            }
        rollout = generate_rollouts(
            state.model,
            batch,
            group_size=args.group_size,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=1,
            generator=generator,
            uncertainty_temperature=1.0,
            **hint_kwargs,
        )
        rollout_batch, predictions = rollout[0], rollout[2]
        rewards, components = arc_verifier_reward(predictions, rollout_batch["labels"])
        exact_groups = components["exact"].reshape(-1, args.group_size) > 0.5
        all_wrong_rows.append(~exact_groups.any(dim=1).cpu())
        predictions_rows.append(predictions.cpu())
        rewards_rows.append(rewards.cpu())
        entropy_rows.append(rollout[5].sum(dim=1).cpu())
        likelihood_rows.append(rollout[3].sum(dim=1).cpu())
        for key, values in components.items():
            component_rows.setdefault(key, []).append(values.cpu())
    predictions = torch.cat(predictions_rows)
    components = {key: torch.cat(values) for key, values in component_rows.items()}
    metrics = summarize_temperature_arm(
        predictions,
        components,
        torch.cat(rewards_rows),
        torch.cat(entropy_rows),
        torch.cat(likelihood_rows),
        group_size=args.group_size,
    )
    if baseline_all_wrong is not None:
        baseline_mask = torch.cat(baseline_all_wrong)
        metrics.update(
            summarize_all_wrong_rescue(
                components["exact"],
                components["cell_accuracy"],
                baseline_mask,
                group_size=args.group_size,
            )
        )
    return {
        "hint_fraction": hint_fraction,
        "runtime_seconds": time.monotonic() - started,
        "revealed_cell_fraction": (
            revealed_counts / eligible_counts if eligible_counts else 0.0
        ),
        "metrics": metrics,
    }, all_wrong_rows


def main() -> None:
    args = _parse_args()
    hint_fractions = _parse_fractions(args.hint_fractions, allow_zero=False)
    boundary_fractions = _parse_fractions(
        args.hint_boundary_fractions, allow_zero=True
    )
    if (
        args.prompts <= 0
        or args.prompt_batch_size <= 0
        or args.group_size <= 1
        or args.max_prompts_per_task < 0
    ):
        raise ValueError("prompt and group controls are invalid")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _sha256(args.load_checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha256 != args.expected_checkpoint_sha256:
        raise ValueError("checkpoint SHA-256 mismatch")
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
    cached_batches, prompt_metadata = _collect_prompts(args, loader, held_out_ids)
    torch.cuda.reset_peak_memory_stats()

    baseline, baseline_all_wrong = _run_arm(
        state,
        cached_batches,
        args=args,
        seed=args.seed + 10_000_019,
        baseline_all_wrong=None,
        hint_fraction=None,
        boundary_fractions=boundary_fractions,
    )
    baseline["name"] = "ordinary_base"
    extra, _ = _run_arm(
        state,
        cached_batches,
        args=args,
        seed=args.seed + 20_000_033,
        baseline_all_wrong=baseline_all_wrong,
        hint_fraction=None,
        boundary_fractions=boundary_fractions,
    )
    extra["name"] = "ordinary_extra_compute_control"
    arms = [baseline, extra]
    for fraction in hint_fractions:
        arm, _ = _run_arm(
            state,
            cached_batches,
            args=args,
            seed=args.seed + 20_000_033,
            baseline_all_wrong=baseline_all_wrong,
            hint_fraction=fraction,
            boundary_fractions=boundary_fractions,
        )
        arm["name"] = f"spatial_hint_{fraction:g}"
        arms.append(arm)
    extra_rescue = float(
        extra["metrics"].get("rescue_fraction_among_baseline_all_wrong", 0.0)
    )
    for arm in arms[2:]:
        arm["incremental_rescue_over_extra_control"] = float(
            arm["metrics"].get("rescue_fraction_among_baseline_all_wrong", 0.0)
        ) - extra_rescue
    selected = max(
        arms[2:],
        key=lambda arm: (
            float(arm["incremental_rescue_over_extra_control"]),
            float(arm["metrics"].get("cell_accuracy_among_baseline_all_wrong", 0.0)),
            -float(arm["revealed_cell_fraction"]),
        ),
    )
    summary = {
        "status": "complete",
        "method": "frozen_support_only_inpainting_guided_exploration",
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
        "token_temperature": args.token_temperature,
        "position_temperature": args.position_temperature,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "hint_boundary_fractions": boundary_fractions,
        "training_task_count": len(training_ids),
        "held_out_task_count": len(held_out_ids),
        **prompt_metadata,
        "arms": arms,
        "selected": {
            "name": selected["name"],
            "diagnostic_only": True,
            "promotion_gate": "positive rescue over the compute-matched extra-rollout control",
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
