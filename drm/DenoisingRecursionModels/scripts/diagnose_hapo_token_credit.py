#!/usr/bin/env python3
"""Support-only feasibility gate for HAPO-style DRM token credit."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import torch

from models.drm_rl import (
    arc_verifier_reward,
    group_relative_advantages,
    hindsight_aware_token_advantages,
)
from pretrain import _attach_elastic_recurrence_controls, init_train_state
from scripts.diagnose_delta_token_credit import _masked_mean, _pearson
from scripts.diagnose_self_rewarding_smc import (
    _canonical_support_batches,
    _diagnostic_config,
)
from train_drm_rl import _to_device, generate_rollouts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=94)
    parser.add_argument("--prompt-batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--capacity-bound", type=float, default=2.0)
    parser.add_argument("--token-temperature", type=float, default=1.0)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-inference-steps", type=int, default=16)
    parser.add_argument("--gradient-boundaries", type=int, default=4)
    parser.add_argument("--seed", type=int, default=820122)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def collect_hapo_boundary_actions(
    records: Sequence[Any],
    rollout_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Flatten retained token actions across sampled denoising boundaries.

    HAPO standardizes entropy over all token actions in one rollout group. A
    diffusion trajectory has token actions at several denoising boundaries,
    so a final-boundary-only readout would not test the intended capacity
    allocation. Records may retain different action counts; concatenation
    preserves each boundary's sampled order without using labels to build the
    coefficient.
    """

    if rollout_labels.ndim != 2:
        raise ValueError("HAPO rollout labels must have shape [trajectory, position]")
    if not records:
        raise ValueError("HAPO requires at least one retained boundary")
    labels = rollout_labels.detach().to("cpu")
    row_count, position_count = labels.shape
    entropy_parts: list[torch.Tensor] = []
    token_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    boundary_indices: list[int] = []
    action_counts: list[int] = []
    for record in records:
        entropy = record.delta_token_entropy
        if entropy is None:
            raise ValueError("HAPO retained boundary is missing token entropy")
        tokens = record.tokens
        order = record.position_order
        keep_count = int(record.keep_count)
        if tokens.shape != (row_count, position_count):
            raise ValueError("HAPO retained tokens do not match rollout labels")
        if order.shape != (row_count, position_count):
            raise ValueError("HAPO position order does not match rollout labels")
        if not 0 < keep_count <= position_count:
            raise ValueError("HAPO retained boundary has no token actions")
        if entropy.shape != (row_count, keep_count):
            raise ValueError("HAPO retained entropy does not match keep_count")
        selected = order[:, :keep_count]
        if bool((selected < 0).any()) or bool((selected >= position_count).any()):
            raise ValueError("HAPO retained position is out of range")
        entropy_parts.append(entropy.detach().to("cpu"))
        token_parts.append(tokens.gather(1, selected))
        label_parts.append(labels.gather(1, selected))
        boundary_indices.append(int(record.step_index))
        action_counts.append(keep_count)
    if boundary_indices != sorted(set(boundary_indices)):
        raise ValueError("HAPO retained boundaries must be unique and ordered")
    return (
        torch.cat(entropy_parts, dim=1),
        torch.cat(token_parts, dim=1),
        torch.cat(label_parts, dim=1),
        boundary_indices,
        action_counts,
    )


def summarize_hapo_actions(
    shaped_advantages: torch.Tensor,
    base_advantages: torch.Tensor,
    token_entropies: torch.Tensor,
    selected_tokens: torch.Tensor,
    selected_labels: torch.Tensor,
    *,
    degenerate_groups: int,
    total_groups: int,
) -> dict[str, object]:
    """Summarize stopped HAPO credit and support-only post-hoc alignment."""

    if shaped_advantages.ndim != 2 or shaped_advantages.shape[1] == 0:
        raise ValueError("HAPO shaped advantages must be [trajectory, action]")
    shape = shaped_advantages.shape
    for name, value in (
        ("base advantages", base_advantages),
        ("token entropies", token_entropies),
        ("selected tokens", selected_tokens),
        ("selected labels", selected_labels),
    ):
        if value.shape != shape:
            raise ValueError(f"HAPO {name} do not align")
    if total_groups <= 0 or not 0 <= degenerate_groups <= total_groups:
        raise ValueError("HAPO group degeneracy counts are invalid")
    if not bool(torch.isfinite(shaped_advantages).all()):
        raise ValueError("HAPO shaped advantages must be finite")
    if not bool(torch.isfinite(base_advantages).all()):
        raise ValueError("HAPO base advantages must be finite")
    if not bool(torch.isfinite(token_entropies).all()):
        raise ValueError("HAPO token entropies must be finite")
    if not torch.equal(base_advantages, base_advantages[:, :1].expand_as(base_advantages)):
        raise ValueError("HAPO base advantage must be scalar within each trajectory")

    padding = selected_labels == -100
    target_valid = ~padding
    correct = target_valid & selected_tokens.eq(selected_labels)
    incorrect = target_valid & ~correct
    nonzero = base_advantages != 0.0
    positive_rows = (base_advantages[:, 0] > 0.0)
    negative_rows = (base_advantages[:, 0] < 0.0)
    sign_violations = nonzero & shaped_advantages.sign().ne(base_advantages.sign())
    magnitude_ratio = torch.ones_like(shaped_advantages, dtype=torch.float32)
    magnitude_ratio[nonzero] = (
        shaped_advantages[nonzero].abs() / base_advantages[nonzero].abs()
    )
    magnitude_change = shaped_advantages.abs() - base_advantages.abs()
    amplified = nonzero & (magnitude_change > 1e-7)
    damped = nonzero & (magnitude_change < -1e-7)
    diagnostic_valid = target_valid & nonzero
    quantile_values = magnitude_ratio[nonzero]
    if quantile_values.numel():
        quantiles = torch.quantile(
            quantile_values.to(torch.float32), torch.tensor([0.1, 0.5, 0.9])
        )
    else:
        quantiles = torch.ones(3)

    error_rate_amplified = _masked_mean(incorrect.to(torch.float32), amplified & target_valid)
    error_rate_damped = _masked_mean(incorrect.to(torch.float32), damped & target_valid)
    error_lift = None
    if error_rate_amplified is not None and error_rate_damped is not None:
        error_lift = error_rate_amplified - error_rate_damped
    summary: dict[str, object] = {
        "action_count": shaped_advantages.numel(),
        "target_valid_action_count": int(target_valid.sum()),
        "padding_action_count": int(padding.sum()),
        "nonzero_advantage_action_count": int(nonzero.sum()),
        "positive_advantage_trajectory_count": int(positive_rows.sum()),
        "negative_advantage_trajectory_count": int(negative_rows.sum()),
        "sign_violation_count": int(sign_violations.sum()),
        "degenerate_group_count": degenerate_groups,
        "nondegenerate_group_fraction": 1.0 - degenerate_groups / total_groups,
        "base_abs_advantage_mean": float(base_advantages.abs().mean()),
        "shaped_abs_advantage_mean": float(shaped_advantages.abs().mean()),
        "magnitude_ratio_p10": float(quantiles[0]),
        "magnitude_ratio_median": float(quantiles[1]),
        "magnitude_ratio_p90": float(quantiles[2]),
        "magnitude_ratio_p90_minus_p10": float(quantiles[2] - quantiles[0]),
        "magnitude_ratio_mean_correct_target": _masked_mean(
            magnitude_ratio, correct & nonzero
        ),
        "magnitude_ratio_mean_incorrect_target": _masked_mean(
            magnitude_ratio, incorrect & nonzero
        ),
        "terminal_error_rate_amplified": error_rate_amplified,
        "terminal_error_rate_damped": error_rate_damped,
        "amplified_terminal_error_rate_lift": error_lift,
        "entropy_terminal_correctness_correlation": _pearson(
            token_entropies, correct.to(torch.float32), diagnostic_valid
        ),
        "magnitude_ratio_terminal_correctness_correlation": _pearson(
            magnitude_ratio, correct.to(torch.float32), diagnostic_valid
        ),
        "amplified_action_fraction": _masked_mean(
            amplified.to(torch.float32), nonzero
        ),
        "damped_action_fraction": _masked_mean(damped.to(torch.float32), nonzero),
    }
    summary["recommend_matched_training_arm"] = bool(
        summary["nondegenerate_group_fraction"] >= 0.75
        and summary["positive_advantage_trajectory_count"] > 0
        and summary["negative_advantage_trajectory_count"] > 0
        and summary["sign_violation_count"] == 0
        and summary["magnitude_ratio_p90_minus_p10"] >= 0.05
        and error_lift is not None
        and error_lift > 0.0
    )
    summary["promotion_criterion"] = (
        "at least 75% nondegenerate prompt groups; both advantage signs; zero "
        "sign violations; magnitude-ratio p90-p10 at least 0.05; amplified "
        "support actions have higher terminal error rate than damped actions"
    )
    return summary


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if (
        args.max_prompts <= 0
        or args.prompt_batch_size <= 0
        or args.group_size <= 1
        or args.rollout_inference_steps <= 0
        or not 1 <= args.gradient_boundaries < args.rollout_inference_steps
    ):
        raise ValueError("HAPO prompt and group sizes are invalid")
    if not (
        math.isfinite(args.token_temperature)
        and args.token_temperature > 0
        and math.isfinite(args.position_temperature)
        and args.position_temperature > 0
    ):
        raise ValueError("HAPO sampling temperatures must be finite and positive")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 HAPO diagnostic requires CUDA")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(args)
    metadata_path = Path(args.data_path) / "train" / "dataset.json"
    from dataset.common import PuzzleDatasetMetadata

    metadata = PuzzleDatasetMetadata(
        **json.loads(metadata_path.read_text(encoding="utf-8"))
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.total_steps = 1
    support_batches = _canonical_support_batches(
        Path(args.data_path),
        batch_size=args.prompt_batch_size,
        max_prompts=args.max_prompts,
        support_max_examples=int(config.support_max_examples),
    )

    collected: dict[str, list[torch.Tensor]] = {
        "shaped_advantages": [],
        "base_advantages": [],
        "token_entropies": [],
        "selected_tokens": [],
        "selected_labels": [],
        "puzzle_identifiers": [],
    }
    reward_rows: list[torch.Tensor] = []
    exact_rows: list[torch.Tensor] = []
    degenerate_groups = 0
    total_groups = 0
    model_row_forward_calls = 0
    retained_boundary_indices: list[int] | None = None
    selected_action_counts_per_boundary: list[int] | None = None
    seen = 0
    for batch_index, cpu_batch in enumerate(support_batches):
        prompt_batch = _to_device(cpu_batch)
        train_state.step = batch_index + 1
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        batch_seed = args.seed + 1000 * batch_index
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        generator = torch.Generator(device="cuda").manual_seed(batch_seed)
        (
            rollout_batch,
            records,
            predictions,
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
            gradient_boundaries=args.gradient_boundaries,
            gradient_boundary_selection="uniform",
            generator=generator,
            record_delta_context=True,
        )
        if len(records) != args.gradient_boundaries:
            raise RuntimeError("HAPO diagnostic retained an unexpected boundary count")
        rewards, reward_metrics = arc_verifier_reward(
            predictions, rollout_batch["labels"]
        )
        advantages, _active = group_relative_advantages(
            rewards, group_size=args.group_size
        )
        (
            token_entropies,
            selected_tokens,
            selected_labels,
            boundary_indices,
            action_counts,
        ) = collect_hapo_boundary_actions(records, rollout_batch["labels"])
        if retained_boundary_indices is None:
            retained_boundary_indices = boundary_indices
            selected_action_counts_per_boundary = action_counts
        elif (
            boundary_indices != retained_boundary_indices
            or action_counts != selected_action_counts_per_boundary
        ):
            raise RuntimeError("HAPO retained-boundary schedule changed across batches")
        valid_actions = torch.ones_like(token_entropies, dtype=torch.bool)
        shaped, hapo_metrics = hindsight_aware_token_advantages(
            token_entropies,
            advantages.to("cpu"),
            valid_actions,
            group_size=args.group_size,
            alpha=args.alpha,
            capacity_bound=args.capacity_bound,
        )
        group_count = shaped.shape[0] // args.group_size
        degenerate_groups += round(
            float(hapo_metrics["hapo_degenerate_group_fraction"]) * group_count
        )
        total_groups += group_count
        expanded_advantages = advantages.to("cpu").unsqueeze(1).expand_as(shaped)
        collected["shaped_advantages"].append(shaped)
        collected["base_advantages"].append(expanded_advantages)
        collected["token_entropies"].append(token_entropies)
        collected["selected_tokens"].append(selected_tokens)
        collected["selected_labels"].append(selected_labels)
        collected["puzzle_identifiers"].append(
            rollout_batch["puzzle_identifiers"].to("cpu")
        )
        reward_rows.append(rewards.to("cpu"))
        exact_rows.append(reward_metrics["exact"].to("cpu"))
        prompt_count = int(prompt_batch["inputs"].shape[0])
        model_row_forward_calls += (
            prompt_count
            * args.group_size
            * int(config.arch.diffusion_num_inference_steps)
        )
        seen += prompt_count
        del records, rollout_batch, predictions, prompt_batch
        torch.cuda.empty_cache()
        print(f"[hapo] support prompts={seen}/{args.max_prompts}", flush=True)

    if seen != args.max_prompts:
        raise RuntimeError(
            f"HAPO support coverage mismatch: expected {args.max_prompts}, got {seen}"
        )
    tensors = {key: torch.cat(values) for key, values in collected.items()}
    summary = summarize_hapo_actions(
        tensors["shaped_advantages"],
        tensors["base_advantages"],
        tensors["token_entropies"],
        tensors["selected_tokens"],
        tensors["selected_labels"],
        degenerate_groups=degenerate_groups,
        total_groups=total_groups,
    )
    rewards = torch.cat(reward_rows)
    exact = torch.cat(exact_rows).bool()
    summary.update(
        {
            "schema_version": 1,
            "status": "complete",
            "protocol": "support-only zero-update HAPO token-credit feasibility gate",
            "source_config": str(Path(args.source_config).resolve()),
            "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
            "data_path": str(Path(args.data_path).resolve()),
            "data_split": "train support only",
            "query_labels_loaded": False,
            "optimizer_updates": 0,
            "prompt_count": seen,
            "group_size": args.group_size,
            "rollout_inference_steps": int(config.arch.diffusion_num_inference_steps),
            "gradient_boundaries": args.gradient_boundaries,
            "gradient_boundary_selection": "uniform across the denoising trajectory",
            "retained_boundary_indices": retained_boundary_indices,
            "selected_action_counts_per_boundary": selected_action_counts_per_boundary,
            "selected_actions_per_trajectory": int(
                sum(selected_action_counts_per_boundary or [])
            ),
            "alpha": args.alpha,
            "capacity_bound": args.capacity_bound,
            "token_temperature": args.token_temperature,
            "position_temperature": args.position_temperature,
            "model_row_forward_calls": model_row_forward_calls,
            "mean_shaped_reward": float(rewards.mean()),
            "support_exact_count": int(exact.sum()),
            "support_exact_fraction": float(exact.float().mean()),
            "coefficient_construction_uses_terminal_cell_labels": False,
            "support_labels_used_only_posthoc": True,
            "label_informed_posthoc_diagnostics": [
                "entropy and magnitude-ratio correlation with terminal correctness",
                "terminal error rate among amplified versus damped actions",
            ],
        }
    )
    tensor_path = output / "diagnostic_tensors.pt"
    temporary = tensor_path.with_suffix(".pt.tmp")
    torch.save({**tensors, "rewards": rewards, "exact": exact}, temporary)
    os.replace(temporary, tensor_path)
    _atomic_json(output / "summary.json", summary)
    (output / "HAPO_TOKEN_CREDIT_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
