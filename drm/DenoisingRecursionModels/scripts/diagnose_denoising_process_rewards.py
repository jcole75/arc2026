#!/usr/bin/env python3
"""Support-only, zero-update denoising-process-reward diagnostic for DRM."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from models.drm_rl import arc_verifier_reward
import numpy as np
from pretrain import (
    _attach_elastic_recurrence_controls,
    create_dataloader,
    init_train_state,
)
import torch
from train_drm_rl import (
    _augment_prompt_views,
    _base_model,
    _load_config,
    _to_device,
    generate_rollouts,
    generate_suffix_rollouts_from_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=94)
    parser.add_argument(
        "--prompt-group-quotas",
        default="arc15_hard100=47,arc2_full120=47",
        help=(
            "Comma-separated exact support-prompt quotas by task-group prefix. "
            "An empty value disables stratification."
        ),
    )
    parser.add_argument(
        "--max-prompts-per-task",
        type=int,
        default=1,
        help="Maximum selected support prompts from any one ARC task.",
    )
    parser.add_argument("--prompt-batch-size", type=int, default=2)
    parser.add_argument("--augmentation-views", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--suffix-branches", type=int, default=2)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--rollout-inference-steps", type=int)
    parser.add_argument("--seed", type=int, default=820197)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def parse_prompt_group_quotas(specification: str) -> dict[str, int]:
    """Parse and validate exact task-group support-prompt quotas."""

    quotas: dict[str, int] = {}
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError("prompt-group quotas must use GROUP=COUNT entries")
        group, raw_count = (part.strip() for part in item.split("=", 1))
        if not group or group in quotas:
            raise ValueError("prompt-group quota names must be nonempty and unique")
        count = int(raw_count)
        if count <= 0:
            raise ValueError("prompt-group quota counts must be positive")
        quotas[group] = count
    return quotas


def load_identifier_groups(data_path: Path) -> tuple[list[str], dict[int, str]]:
    """Load the auditable numeric-ID to ARC task/group mapping."""

    identifier_path = data_path / "identifiers.json"
    identifiers = json.loads(identifier_path.read_text(encoding="utf-8"))
    if not isinstance(identifiers, list) or not identifiers:
        raise ValueError("identifiers.json must contain a nonempty ID list")
    groups: dict[int, str] = {}
    for numeric_id, name in enumerate(identifiers):
        if numeric_id == 0:
            continue
        if not isinstance(name, str) or "::" not in name:
            raise ValueError(f"support identifier lacks task-group prefix: {name!r}")
        groups[numeric_id] = name.split("::", 1)[0]
    return identifiers, groups


def select_prompt_rows(
    puzzle_identifiers: torch.Tensor,
    *,
    identifier_groups: dict[int, str],
    remaining_quotas: dict[str, int],
    remaining_total: int,
    selected_identifier_counts: dict[int, int] | None = None,
    max_prompts_per_task: int | None = None,
) -> torch.Tensor:
    """Select rows while preserving loader order and exact group quotas."""

    selected: list[int] = []
    for row, numeric_id in enumerate(puzzle_identifiers.tolist()):
        numeric_id = int(numeric_id)
        if len(selected) >= remaining_total:
            break
        if (
            selected_identifier_counts is not None
            and max_prompts_per_task is not None
            and selected_identifier_counts.get(numeric_id, 0) >= max_prompts_per_task
        ):
            continue
        group = identifier_groups.get(numeric_id)
        if remaining_quotas:
            if group is None or remaining_quotas.get(group, 0) <= 0:
                continue
            remaining_quotas[group] -= 1
        if selected_identifier_counts is not None:
            selected_identifier_counts[numeric_id] = (
                selected_identifier_counts.get(numeric_id, 0) + 1
            )
        selected.append(row)
    return torch.tensor(selected, dtype=torch.long)


def _diagnostic_config(args: argparse.Namespace):
    shim = SimpleNamespace(
        source_config=args.source_config,
        run_name="drm_denoising_process_reward_diagnostic",
        prompt_batch_size=args.prompt_batch_size,
        steps=1,
        learning_rate=1e-6,
        load_checkpoint=args.load_checkpoint,
        output_dir=args.output_dir,
        checkpoint_interval=1,
        checkpoint_keep=1,
        wandb_project="ARC-2026-DRM-RL-Diagnostics",
        seed=args.seed,
        optimizer=None,
        augmentation_views=args.augmentation_views,
        data_path=args.data_path,
        rollout_inference_steps=args.rollout_inference_steps,
    )
    config = _load_config(shim)
    # The explicit coupled-view builder owns all augmentation.  Each view is a
    # fresh complete task-consistent D4/color/translation transform.
    config.augment_train = False
    config.augment_dihedral = False
    config.augment_color = False
    config.augment_translate = False
    return config


def _exact(predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    flat_predictions = predictions.reshape(-1, predictions.shape[-1])
    flat_labels = labels.reshape(-1, labels.shape[-1])
    _, metrics = arc_verifier_reward(flat_predictions, flat_labels)
    return metrics["exact"].bool().reshape(predictions.shape[:-1])


def _pearson(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left = left.to(torch.float64).flatten()
    right = right.to(torch.float64).flatten()
    if left.numel() < 2 or float(left.std(unbiased=False)) == 0.0:
        return None
    if float(right.std(unbiased=False)) == 0.0:
        return None
    return float(torch.corrcoef(torch.stack([left, right]))[0, 1])


def summarize_denoising_process_rewards(
    base_exact: torch.Tensor,
    suffix_exact: torch.Tensor,
    *,
    augmentation_views: int,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Construct DPR and the paper's positive-outcome-gated advantage.

    ``base_exact`` is [prompt-view, rollout] and ``suffix_exact`` is
    [prompt-view, rollout, branch].  The group mean of full-rollout exactness is
    the baseline.  A cached intermediate state's process score is the success
    rate of fresh suffix branches from that state minus this baseline.
    """

    if base_exact.ndim != 2 or suffix_exact.ndim != 3:
        raise ValueError("DPR tensors must be [prompt,rollout] and [prompt,rollout,branch]")
    if suffix_exact.shape[:2] != base_exact.shape:
        raise ValueError("base and suffix DPR tensors do not align")
    if augmentation_views <= 0 or base_exact.shape[0] % augmentation_views:
        raise ValueError("prompt-view count must be divisible by augmentation views")

    base_float = base_exact.to(torch.float32)
    suffix_float = suffix_exact.to(torch.float32)
    baseline = base_float.mean(dim=1, keepdim=True)
    process_success = suffix_float.mean(dim=2)
    process_reward = process_success - baseline
    outcome_advantage = base_float - baseline
    positive_outcome = outcome_advantage > 0
    gated_process_reward = torch.where(
        positive_outcome, process_reward, torch.zeros_like(process_reward)
    )
    total_advantage = outcome_advantage + gated_process_reward
    mixed = base_exact.any(dim=1) & ~base_exact.all(dim=1)

    correct_dpr = process_reward[positive_outcome]
    view_shape = (
        base_exact.shape[0] // augmentation_views,
        augmentation_views,
        base_exact.shape[1],
    )
    dpr_by_view = process_reward.reshape(view_shape)
    view_correlations = []
    for left_index in range(augmentation_views):
        for right_index in range(left_index + 1, augmentation_views):
            correlation = _pearson(
                dpr_by_view[:, left_index], dpr_by_view[:, right_index]
            )
            if correlation is not None:
                view_correlations.append(correlation)

    summary: dict[str, object] = {
        "prompt_view_count": int(base_exact.shape[0]),
        "original_prompt_count": int(base_exact.shape[0] // augmentation_views),
        "augmentation_views": augmentation_views,
        "group_size": int(base_exact.shape[1]),
        "suffix_branches": int(suffix_exact.shape[2]),
        "base_candidate_exact_fraction": float(base_float.mean()),
        "base_mixed_group_fraction": float(mixed.to(torch.float32).mean()),
        "suffix_candidate_exact_fraction": float(suffix_float.mean()),
        "baseline_success_mean": float(baseline.mean()),
        "process_success_mean": float(process_success.mean()),
        "process_reward_mean": float(process_reward.mean()),
        "process_reward_std": float(process_reward.std(unbiased=False)),
        "process_reward_min": float(process_reward.min()),
        "process_reward_max": float(process_reward.max()),
        "process_reward_positive_fraction": float((process_reward > 0).float().mean()),
        "process_reward_negative_fraction": float((process_reward < 0).float().mean()),
        "positive_outcome_fraction": float(positive_outcome.float().mean()),
        "positive_outcome_count": int(positive_outcome.sum()),
        "positive_outcome_process_reward_mean": (
            float(correct_dpr.mean()) if correct_dpr.numel() else None
        ),
        "positive_outcome_process_reward_positive_fraction": (
            float((correct_dpr > 0).float().mean()) if correct_dpr.numel() else None
        ),
        "process_reward_outcome_correlation": _pearson(
            process_reward, base_float
        ),
        "cross_view_process_reward_correlations": view_correlations,
        "mean_cross_view_process_reward_correlation": (
            float(np.mean(view_correlations)) if view_correlations else None
        ),
        "total_advantage_mean": float(total_advantage.mean()),
        "total_advantage_std": float(total_advantage.std(unbiased=False)),
    }
    tensors = {
        "baseline_success": baseline,
        "process_success": process_success,
        "process_reward": process_reward,
        "outcome_advantage": outcome_advantage,
        "gated_process_reward": gated_process_reward,
        "total_advantage": total_advantage,
        "mixed_groups": mixed,
    }
    return summary, tensors


def summarize_process_rewards_by_boundary(
    selected_steps: torch.Tensor,
    tensors: dict[str, torch.Tensor],
) -> dict[str, dict[str, float | int]]:
    """Report where cached-suffix process signal occurs in the trajectory."""

    selected_steps = selected_steps.flatten().to(torch.long)
    required = ("process_success", "process_reward", "outcome_advantage")
    flattened = {key: tensors[key].flatten() for key in required}
    if any(value.numel() != selected_steps.numel() for value in flattened.values()):
        raise ValueError("selected DPR boundaries do not align with rollout tensors")
    rows: dict[str, dict[str, float | int]] = {}
    for step in selected_steps.unique(sorted=True).tolist():
        mask = selected_steps == int(step)
        process_reward = flattened["process_reward"][mask]
        positive_outcome = flattened["outcome_advantage"][mask] > 0
        correct_process_reward = process_reward[positive_outcome]
        rows[str(int(step))] = {
            "rollout_count": int(mask.sum()),
            "process_success_mean": float(flattened["process_success"][mask].mean()),
            "process_reward_mean": float(process_reward.mean()),
            "process_reward_std": float(process_reward.std(unbiased=False)),
            "process_reward_positive_fraction": float(
                (process_reward > 0).to(torch.float32).mean()
            ),
            "positive_outcome_count": int(positive_outcome.sum()),
            "positive_outcome_process_reward_mean": (
                float(correct_process_reward.mean())
                if correct_process_reward.numel()
                else 0.0
            ),
        }
    return rows


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:  # noqa: PLR0912, PLR0915 - linear fail-closed diagnostic
    args = parse_args()
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if args.max_prompts <= 0 or args.prompt_batch_size <= 0:
        raise ValueError("diagnostic prompt counts must be positive")
    if args.max_prompts_per_task <= 0:
        raise ValueError("max-prompts-per-task must be positive")
    prompt_group_quotas = parse_prompt_group_quotas(args.prompt_group_quotas)
    if prompt_group_quotas and sum(prompt_group_quotas.values()) != args.max_prompts:
        raise ValueError("prompt-group quotas must sum exactly to max-prompts")
    if args.augmentation_views < 2:
        raise ValueError("DPR diagnostic requires at least two online views")
    if args.group_size < 2 or args.suffix_branches < 2:
        raise ValueError("DPR diagnostic requires multiple full and suffix rollouts")
    if not math.isfinite(args.token_temperature) or args.token_temperature <= 0:
        raise ValueError("token temperature must be finite and positive")
    if not math.isfinite(args.position_temperature) or args.position_temperature <= 0:
        raise ValueError("position temperature must be finite and positive")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 DPR diagnostic requires CUDA")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    started = time.monotonic()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(args)
    identifier_names, identifier_groups = load_identifier_groups(
        Path(args.data_path).resolve()
    )
    unknown_quota_groups = set(prompt_group_quotas) - set(identifier_groups.values())
    if unknown_quota_groups:
        raise ValueError(
            f"prompt-group quotas reference unknown groups: {sorted(unknown_quota_groups)}"
        )
    remaining_group_quotas = dict(prompt_group_quotas)
    selected_identifier_counts: dict[int, int] = {}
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
    train_state.total_steps = 1
    base = _base_model(train_state.model)
    timesteps = base.get_drm_inference_timesteps()
    if len(timesteps) < 4:
        raise ValueError("DPR diagnostic requires at least four denoising actions")

    view_rng = np.random.Generator(np.random.Philox(args.seed + 1))
    base_generator = torch.Generator(device="cuda").manual_seed(args.seed + 2)
    suffix_generator = torch.Generator(device="cuda").manual_seed(args.seed + 3)
    boundary_generator = torch.Generator(device="cpu").manual_seed(args.seed + 4)
    base_exact_parts: list[torch.Tensor] = []
    suffix_exact_parts: list[torch.Tensor] = []
    selected_steps: list[torch.Tensor] = []
    action_steps: list[torch.Tensor] = []
    sampled_numeric_identifiers: list[int] = []
    seen = 0
    for batch_index, (_set_name, cpu_batch, _effective_batch) in enumerate(loader):
        if seen >= args.max_prompts:
            break
        remaining = args.max_prompts - seen
        selected_rows = select_prompt_rows(
            cpu_batch["puzzle_identifiers"],
            identifier_groups=identifier_groups,
            remaining_quotas=remaining_group_quotas,
            remaining_total=remaining,
            selected_identifier_counts=selected_identifier_counts,
            max_prompts_per_task=args.max_prompts_per_task,
        )
        if selected_rows.numel() == 0:
            continue
        cpu_batch = {
            key: value.index_select(0, selected_rows) for key, value in cpu_batch.items()
        }
        original_count = int(cpu_batch["inputs"].shape[0])
        sampled_numeric_identifiers.extend(
            int(value) for value in cpu_batch["puzzle_identifiers"].tolist()
        )
        viewed_batch = _augment_prompt_views(
            cpu_batch,
            views=args.augmentation_views,
            rng=view_rng,
            mode="full",
        )
        prompt_batch = _to_device(viewed_batch)
        prompt_view_count = int(prompt_batch["inputs"].shape[0])
        train_state.step = batch_index + 1
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        (
            rollout_batch,
            records,
            base_predictions,
            _token_log_probs,
            _position_log_probs,
            _entropies,
            _fixed_state,
            _potentials,
            _dopsd,
        ) = generate_rollouts(
            train_state.model,
            prompt_batch,
            group_size=args.group_size,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=len(timesteps) - 1,
            gradient_boundary_selection="uniform",
            generator=base_generator,
            record_stepwise_context=True,
        )
        if len(records) < 3:
            raise RuntimeError("rollout returned too few cached DPR boundaries")
        row_count = prompt_view_count * args.group_size
        source_rows = torch.arange(row_count, dtype=torch.long)
        record_indices = torch.randint(
            1,
            len(records) - 1,
            (row_count,),
            generator=boundary_generator,
        )
        suffix_predictions, suffix_lengths = generate_suffix_rollouts_from_records(
            train_state.model,
            rollout_batch,
            records,
            source_rows=source_rows,
            record_indices=record_indices,
            branches=args.suffix_branches,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            generator=suffix_generator,
        )
        labels = rollout_batch["labels"].reshape(
            prompt_view_count, args.group_size, -1
        )
        shaped_base = base_predictions.reshape(
            prompt_view_count, args.group_size, -1
        )
        shaped_suffix = suffix_predictions.reshape(
            prompt_view_count, args.group_size, args.suffix_branches, -1
        )
        base_exact_parts.append(_exact(shaped_base, labels).cpu())
        suffix_labels = labels.unsqueeze(2).expand_as(shaped_suffix)
        suffix_exact_parts.append(_exact(shaped_suffix, suffix_labels).cpu())
        selected_steps.append(
            torch.tensor(
                [records[int(index)].step_index for index in record_indices],
                dtype=torch.long,
            )
        )
        action_steps.append(suffix_lengths.cpu())
        seen += original_count
        print(f"[dpr] prompts={seen}/{args.max_prompts} views={prompt_view_count}")

    if seen != args.max_prompts or any(remaining_group_quotas.values()):
        raise RuntimeError(
            "support dataloader did not satisfy the requested DPR prompt quotas: "
            f"seen={seen}, remaining={remaining_group_quotas}"
        )
    base_exact = torch.cat(base_exact_parts)
    suffix_exact = torch.cat(suffix_exact_parts)
    summary, tensors = summarize_denoising_process_rewards(
        base_exact,
        suffix_exact,
        augmentation_views=args.augmentation_views,
    )
    selected = torch.cat(selected_steps)
    suffix_action_steps = torch.cat(action_steps)
    summary.update(
        {
            "prompt_group_quotas": prompt_group_quotas,
            "prompt_group_counts": {
                group: prompt_group_quotas[group] - remaining_group_quotas[group]
                for group in prompt_group_quotas
            },
            "sampled_unique_task_count": len(set(sampled_numeric_identifiers)),
            "max_prompts_per_task": args.max_prompts_per_task,
            "mean_selected_boundary_step": float(selected.float().mean()),
            "selected_boundary_step_histogram": {
                str(int(step)): int(count)
                for step, count in zip(*torch.unique(selected, return_counts=True), strict=False)
            },
            "mean_suffix_action_steps": float(suffix_action_steps.float().mean()),
            "full_rollout_action_steps": len(timesteps),
            "estimated_action_compute_multiplier": float(
                1.0
                + args.suffix_branches
                * suffix_action_steps.float().mean()
                / len(timesteps)
            ),
            "by_selected_boundary_step": summarize_process_rewards_by_boundary(
                selected, tensors
            ),
        }
    )
    correlation = summary["mean_cross_view_process_reward_correlation"]
    promote = (
        float(summary["base_mixed_group_fraction"]) >= 0.10
        and float(summary["process_reward_std"]) >= 0.10
        and int(summary["positive_outcome_count"]) >= 8
        and correlation is not None
        and float(correlation) > 0.0
    )
    tensor_path = output / "dpr_tensors.pt"
    tensor_tmp = tensor_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "base_exact": base_exact,
            "suffix_exact": suffix_exact,
            "selected_boundary_steps": selected,
            "suffix_action_steps": suffix_action_steps,
            "sampled_puzzle_identifiers": torch.tensor(
                sampled_numeric_identifiers, dtype=torch.long
            ),
            **tensors,
        },
        tensor_tmp,
    )
    os.replace(tensor_tmp, tensor_path)
    source_config = Path(args.source_config).resolve()
    source_checkpoint = Path(args.load_checkpoint).resolve()
    payload = {
        "schema_version": 1,
        "status": "complete",
        "protocol": "support-only zero-update denoising process reward diagnostic",
        "paper_method": (
            "random cached intermediate state; fresh suffix exact-success rate "
            "minus full-rollout group exact-success baseline; process reward "
            "added only where outcome advantage is positive"
        ),
        "source_config": str(source_config),
        "source_config_sha256": _sha256(source_config),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": _sha256(source_checkpoint),
        "data_path": str(Path(args.data_path).resolve()),
        "data_split": "train support only",
        "query_labels_loaded": False,
        "optimizer_updates": 0,
        "dynamic_online_augmentations": "complete task-consistent D4/color/translation",
        "sample_provenance": {
            "selection": "seeded shuffled support groups with exact task-group prompt quotas",
            "prompt_group_quotas": prompt_group_quotas,
            "prompt_group_counts": summary["prompt_group_counts"],
            "max_prompts_per_task": args.max_prompts_per_task,
            "sampled_task_identifiers": [
                identifier_names[numeric_id]
                for numeric_id in sampled_numeric_identifiers
            ],
        },
        "seed": args.seed,
        "token_temperature": args.token_temperature,
        "position_temperature": args.position_temperature,
        "elapsed_seconds": time.monotonic() - started,
        "dpr_tensors_sha256": _sha256(tensor_path),
        "metrics": summary,
        "promotion_gate": {
            "promote_matched_training_arm": promote,
            "criterion": (
                "mixed groups >=0.10, DPR std >=0.10, at least eight positive "
                "outcome samples, and positive cross-view DPR correlation"
            ),
        },
    }
    _atomic_json(output / "summary.json", payload)
    (output / "DENOISING_PROCESS_REWARD_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
