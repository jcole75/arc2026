#!/usr/bin/env python3
"""Support-only feasibility gate for DelTA-style DRM action credit."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch

from models.drm_rl import (
    arc_verifier_reward,
    discriminative_token_credit_weights,
    group_relative_advantages,
)
from pretrain import _attach_elastic_recurrence_controls, init_train_state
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
    parser.add_argument("--token-temperature", type=float, default=1.0)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-inference-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=820120)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def _pearson(left: torch.Tensor, right: torch.Tensor, mask: torch.Tensor) -> float:
    selected_left = left[mask].to(torch.float64)
    selected_right = right[mask].to(torch.float64)
    if selected_left.numel() < 2:
        return 0.0
    selected_left = selected_left - selected_left.mean()
    selected_right = selected_right - selected_right.mean()
    denominator = selected_left.square().sum().sqrt() * selected_right.square().sum().sqrt()
    if float(denominator) <= 1e-12:
        return 0.0
    return float((selected_left * selected_right).sum() / denominator)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float | None:
    if not bool(mask.any()):
        return None
    return float(values[mask].to(torch.float64).mean())


def summarize_delta_actions(
    weights: torch.Tensor,
    chosen_probabilities: torch.Tensor,
    token_entropies: torch.Tensor,
    selected_tokens: torch.Tensor,
    selected_labels: torch.Tensor,
    selected_advantages: torch.Tensor,
    *,
    degenerate_batches: int,
    total_batches: int,
) -> dict[str, object]:
    """Summarize stopped coefficients without using query examples."""

    shape = weights.shape
    for name, value in (
        ("chosen probabilities", chosen_probabilities),
        ("token entropies", token_entropies),
        ("selected tokens", selected_tokens),
        ("selected labels", selected_labels),
        ("selected advantages", selected_advantages),
    ):
        if value.shape != shape:
            raise ValueError(f"DelTA {name} do not align")
    if total_batches <= 0 or not 0 <= degenerate_batches <= total_batches:
        raise ValueError("DelTA batch degeneracy counts are invalid")
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("DelTA coefficients must be finite and nonnegative")

    padding = selected_labels == -100
    target_background = selected_labels == 1
    target_color = selected_labels >= 2
    target_valid = ~padding
    correct = target_valid & (selected_tokens == selected_labels)
    incorrect = target_valid & ~correct
    nonzero_advantage = selected_advantages != 0
    quantiles = torch.quantile(
        weights.to(torch.float32).flatten(),
        torch.tensor([0.1, 0.5, 0.9]),
    )
    summary = {
        "action_count": weights.numel(),
        "target_valid_action_count": int(target_valid.sum()),
        "padding_action_count": int(padding.sum()),
        "correct_target_action_count": int(correct.sum()),
        "nonzero_advantage_action_count": int(nonzero_advantage.sum()),
        "coefficient_mean": float(weights.mean()),
        "coefficient_std": float(weights.to(torch.float32).std(correction=0)),
        "coefficient_p10": float(quantiles[0]),
        "coefficient_median": float(quantiles[1]),
        "coefficient_p90": float(quantiles[2]),
        "coefficient_p90_minus_p10": float(quantiles[2] - quantiles[0]),
        "coefficient_mean_correct_target": _masked_mean(weights, correct),
        "coefficient_mean_incorrect_target": _masked_mean(weights, incorrect),
        "coefficient_mean_padding": _masked_mean(weights, padding),
        "coefficient_mean_target_background": _masked_mean(weights, target_background),
        "coefficient_mean_target_color": _masked_mean(weights, target_color),
        "coefficient_entropy_correlation": _pearson(
            weights, token_entropies, torch.ones_like(weights, dtype=torch.bool)
        ),
        "coefficient_chosen_probability_correlation": _pearson(
            weights,
            chosen_probabilities,
            torch.ones_like(weights, dtype=torch.bool),
        ),
        "coefficient_terminal_correctness_correlation": _pearson(
            weights, correct.to(torch.float32), target_valid
        ),
        "coefficient_advantage_correlation": _pearson(
            weights,
            selected_advantages,
            torch.ones_like(weights, dtype=torch.bool),
        ),
        "degenerate_batch_count": degenerate_batches,
        "nondegenerate_batch_fraction": 1.0 - degenerate_batches / total_batches,
    }
    summary["recommend_matched_training_arm"] = bool(
        summary["nondegenerate_batch_fraction"] >= 0.75
        and summary["coefficient_p90_minus_p10"] >= 0.05
        and abs(summary["coefficient_mean"] - 1.0) <= 1e-5
        and summary["nonzero_advantage_action_count"] > 0
    )
    summary["promotion_criterion"] = (
        "at least 75% nondegenerate rollout batches; coefficient p90-p10 at "
        "least 0.05; global coefficient mean one; nonzero scalar advantages"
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
    ):
        raise ValueError("DelTA prompt and group sizes are invalid")
    if not (
        math.isfinite(args.token_temperature)
        and args.token_temperature > 0
        and math.isfinite(args.position_temperature)
        and args.position_temperature > 0
    ):
        raise ValueError("DelTA sampling temperatures must be finite and positive")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 DelTA diagnostic requires CUDA")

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
        "weights": [],
        "chosen_probabilities": [],
        "token_entropies": [],
        "selected_tokens": [],
        "selected_labels": [],
        "selected_advantages": [],
        "puzzle_identifiers": [],
    }
    reward_rows: list[torch.Tensor] = []
    exact_rows: list[torch.Tensor] = []
    degenerate_batches = 0
    model_row_forward_calls = 0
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
            gradient_boundaries=1,
            gradient_boundary_selection="uniform",
            generator=generator,
            record_delta_context=True,
        )
        if len(records) != 1:
            raise RuntimeError("DelTA diagnostic requires exactly one replay boundary")
        record = records[0]
        if (
            record.delta_proxy_hidden is None
            or record.delta_chosen_probability is None
            or record.delta_token_entropy is None
        ):
            raise RuntimeError("DelTA behavior-boundary context was not collected")
        rewards, reward_metrics = arc_verifier_reward(
            predictions, rollout_batch["labels"]
        )
        advantages, _active = group_relative_advantages(
            rewards, group_size=args.group_size
        )
        valid_actions = torch.ones_like(
            record.delta_chosen_probability, dtype=torch.bool
        )
        weights, delta_metrics = discriminative_token_credit_weights(
            record.delta_proxy_hidden,
            record.delta_chosen_probability,
            advantages.to("cpu"),
            valid_actions,
        )
        degenerate_batches += int(delta_metrics["delta_degenerate_side"].item())
        selected_positions = record.position_order[:, : record.keep_count]
        selected_tokens = record.tokens.gather(1, selected_positions)
        selected_labels = rollout_batch["labels"].to("cpu").gather(
            1, selected_positions
        )
        expanded_advantages = advantages.to("cpu").unsqueeze(1).expand_as(weights)
        collected["weights"].append(weights)
        collected["chosen_probabilities"].append(record.delta_chosen_probability)
        collected["token_entropies"].append(record.delta_token_entropy)
        collected["selected_tokens"].append(selected_tokens)
        collected["selected_labels"].append(selected_labels)
        collected["selected_advantages"].append(expanded_advantages)
        collected["puzzle_identifiers"].append(
            rollout_batch["puzzle_identifiers"].to("cpu")
        )
        reward_rows.append(rewards.to("cpu"))
        exact_rows.append(reward_metrics["exact"].to("cpu"))
        model_row_forward_calls += (
            int(prompt_batch["inputs"].shape[0])
            * args.group_size
            * int(config.arch.diffusion_num_inference_steps)
        )
        seen += int(prompt_batch["inputs"].shape[0])
        del record, records, rollout_batch, predictions, prompt_batch
        torch.cuda.empty_cache()
        print(f"[delta] support prompts={seen}/{args.max_prompts}", flush=True)

    if seen != args.max_prompts:
        raise RuntimeError(
            f"DelTA support coverage mismatch: expected {args.max_prompts}, got {seen}"
        )
    tensors = {key: torch.cat(values) for key, values in collected.items()}
    summary = summarize_delta_actions(
        tensors["weights"],
        tensors["chosen_probabilities"],
        tensors["token_entropies"],
        tensors["selected_tokens"],
        tensors["selected_labels"],
        tensors["selected_advantages"],
        degenerate_batches=degenerate_batches,
        total_batches=len(support_batches),
    )
    rewards = torch.cat(reward_rows)
    exact = torch.cat(exact_rows).bool()
    summary.update(
        {
            "schema_version": 1,
            "status": "complete",
            "protocol": "support-only zero-update DelTA coefficient feasibility gate",
            "source_config": str(Path(args.source_config).resolve()),
            "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
            "data_path": str(Path(args.data_path).resolve()),
            "data_split": "train support only",
            "query_labels_loaded": False,
            "optimizer_updates": 0,
            "prompt_count": seen,
            "group_size": args.group_size,
            "rollout_inference_steps": int(config.arch.diffusion_num_inference_steps),
            "gradient_boundaries": 1,
            "gradient_boundary_selection": "uniform final noninitial boundary",
            "token_temperature": args.token_temperature,
            "position_temperature": args.position_temperature,
            "model_row_forward_calls": model_row_forward_calls,
            "mean_shaped_reward": float(rewards.mean()),
            "support_exact_count": int(exact.sum()),
            "support_exact_fraction": float(exact.float().mean()),
            "coefficient_construction_uses_terminal_cell_labels": False,
            "label_informed_posthoc_diagnostics": [
                "coefficient terminal correctness correlation",
                "mean coefficient by correct, incorrect, background, color, and padding cell",
            ],
        }
    )
    tensor_path = output / "diagnostic_tensors.pt"
    temporary = tensor_path.with_suffix(".pt.tmp")
    torch.save({**tensors, "rewards": rewards, "exact": exact}, temporary)
    os.replace(temporary, tensor_path)
    _atomic_json(output / "summary.json", summary)
    (output / "DELTA_TOKEN_CREDIT_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
