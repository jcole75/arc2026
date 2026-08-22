#!/usr/bin/env python3
"""Support-only zero-update variance gate for a V-GRPO-style DRM objective."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch

from dataset.common import PuzzleDatasetMetadata
from pretrain import _attach_elastic_recurrence_controls, init_train_state
from scripts.diagnose_self_rewarding_smc import (
    _canonical_support_batches,
    _diagnostic_config,
)
from train_drm_rl import (
    _completion_state_score,
    _sample_on_policy_elbo_forward_corruptions,
    _sample_vgrpo_group_shared_stratified_corruptions,
    _sample_vgrpo_group_shared_uniform_corruptions,
    _to_device,
    collect_rollout_result,
)


STRATEGIES = (
    "independent_uniform",
    "group_shared_uniform",
    "group_shared_stratified",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--source-selection", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=8)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--mc-samples", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--rollout-inference-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=820260)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def _average_ranks(values: torch.Tensor) -> torch.Tensor:
    """Return zero-based average ranks, preserving exact ties."""

    flat = values.to(torch.float64).flatten()
    order = torch.argsort(flat, stable=True)
    ranks = torch.empty_like(flat)
    start = 0
    while start < order.numel():
        stop = start + 1
        value = flat[order[start]]
        while stop < order.numel() and flat[order[stop]] == value:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2
        start = stop
    return ranks


def _spearman(left: torch.Tensor, right: torch.Tensor) -> float | None:
    if left.numel() < 2 or right.numel() != left.numel():
        return None
    left_rank = _average_ranks(left)
    right_rank = _average_ranks(right)
    left_rank -= left_rank.mean()
    right_rank -= right_rank.mean()
    denominator = left_rank.norm() * right_rank.norm()
    if float(denominator) <= 1e-12:
        return None
    return float((left_rank * right_rank).sum() / denominator)


def _coefficient_of_variation(values: torch.Tensor) -> float:
    values = values.to(torch.float64)
    mean = values.mean()
    return float(values.std(correction=0) / mean.abs().clamp_min(1e-12))


def summarize_vgrpo_strategy(
    estimates: torch.Tensor,
    gradient_norms: torch.Tensor,
    rewards: torch.Tensor,
    *,
    group_size: int,
    replay_error_abs_max: float,
) -> dict[str, float | int | None]:
    """Summarize repeated zero-update likelihood estimates.

    ``estimates`` is ``[repeat, candidate]``. The candidate layout is a
    contiguous set of complete sibling groups, matching DRM rollout layout.
    """

    if estimates.ndim != 2 or gradient_norms.shape != (estimates.shape[0],):
        raise ValueError("V-GRPO repeat estimates and gradient norms do not align")
    if rewards.shape != (estimates.shape[1],):
        raise ValueError("V-GRPO rewards do not align with candidates")
    if group_size < 2 or estimates.shape[1] % group_size:
        raise ValueError("V-GRPO summary requires complete sibling groups")
    if not bool(torch.isfinite(estimates).all()) or not bool(
        torch.isfinite(gradient_norms).all()
    ):
        raise ValueError("V-GRPO estimates must be finite")

    candidate_means = estimates.mean(dim=0)
    candidate_stds = estimates.std(dim=0, correction=0)
    candidate_cvs = candidate_stds / candidate_means.abs().clamp_min(1e-12)
    shaped = estimates.reshape(estimates.shape[0], -1, group_size)
    centered = shaped - shaped.mean(dim=2, keepdim=True)
    centered_mean = centered.mean(dim=0)
    centered_error = centered - centered_mean.unsqueeze(0)
    centered_noise_rms = centered_error.square().mean().sqrt()
    centered_signal_rms = centered_mean.square().mean().sqrt()

    correlations: list[float] = []
    reward_groups = rewards.reshape(-1, group_size)
    for repeat in range(estimates.shape[0]):
        estimate_groups = estimates[repeat].reshape(-1, group_size)
        for estimate_group, reward_group in zip(estimate_groups, reward_groups):
            correlation = _spearman(estimate_group, reward_group)
            if correlation is not None:
                correlations.append(correlation)

    return {
        "repeat_count": int(estimates.shape[0]),
        "candidate_count": int(estimates.shape[1]),
        "candidate_estimator_cv_mean": float(candidate_cvs.mean()),
        "candidate_estimator_cv_median": float(candidate_cvs.median()),
        "within_group_centered_noise_to_signal": float(
            centered_noise_rms / centered_signal_rms.clamp_min(1e-12)
        ),
        "gradient_norm_mean": float(gradient_norms.mean()),
        "gradient_norm_cv": _coefficient_of_variation(gradient_norms),
        "reward_rank_correlation_mean": (
            None if not correlations else sum(correlations) / len(correlations)
        ),
        "reward_rank_correlation_group_repeats": len(correlations),
        "behavior_current_replay_error_abs_max": replay_error_abs_max,
    }


def summarize_vgrpo_diagnostic(
    strategy_data: dict[str, dict[str, torch.Tensor | float]],
    *,
    group_size: int,
) -> dict[str, object]:
    if set(strategy_data) != set(STRATEGIES):
        raise ValueError("V-GRPO diagnostic requires all three matched strategies")
    rows: dict[str, dict[str, float | int | None]] = {}
    for strategy in STRATEGIES:
        data = strategy_data[strategy]
        rows[strategy] = summarize_vgrpo_strategy(
            data["estimates"],  # type: ignore[arg-type]
            data["gradient_norms"],  # type: ignore[arg-type]
            data["rewards"],  # type: ignore[arg-type]
            group_size=group_size,
            replay_error_abs_max=float(data["replay_error_abs_max"]),
        )
    baseline = rows["independent_uniform"]
    treatment = rows["group_shared_stratified"]
    baseline_rank = baseline["reward_rank_correlation_mean"]
    treatment_rank = treatment["reward_rank_correlation_mean"]
    recommend = bool(
        float(treatment["candidate_estimator_cv_mean"])
        <= 0.9 * float(baseline["candidate_estimator_cv_mean"])
        and float(treatment["gradient_norm_cv"])
        <= 0.9 * float(baseline["gradient_norm_cv"])
        and baseline_rank is not None
        and treatment_rank is not None
        and float(treatment_rank) >= float(baseline_rank) - 0.05
        and float(treatment["behavior_current_replay_error_abs_max"]) <= 1e-3
    )
    return {
        "strategies": rows,
        "recommend_training_arm": recommend,
        "promotion_criterion": (
            "stratified candidate-estimator and gradient-norm CV each at most "
            "90% of independent uniform; mean within-group reward rank "
            "correlation loses at most 0.05; replay error at most 1e-3"
        ),
    }


def _sample_corruptions(
    strategy: str,
    model: torch.nn.Module,
    candidates: torch.Tensor,
    *,
    group_size: int,
    samples: int,
    generator: torch.Generator,
):
    if strategy == "independent_uniform":
        return _sample_on_policy_elbo_forward_corruptions(
            model,
            candidates,
            samples=samples,
            timestep_region="uniform",
            generator=generator,
        )
    if strategy == "group_shared_uniform":
        return _sample_vgrpo_group_shared_uniform_corruptions(
            model,
            candidates,
            group_size=group_size,
            samples=samples,
            generator=generator,
        )
    if strategy == "group_shared_stratified":
        return _sample_vgrpo_group_shared_stratified_corruptions(
            model,
            candidates,
            group_size=group_size,
            samples=samples,
            generator=generator,
        )
    raise ValueError(f"unknown V-GRPO diagnostic strategy: {strategy}")


def _score_fixed_corruptions(
    model: torch.nn.Module,
    rollout_batch: dict[str, torch.Tensor],
    candidates: torch.Tensor,
    masks: torch.Tensor,
    clocks: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    scores = []
    for index in range(masks.shape[0]):
        score, active = _completion_state_score(
            model,
            rollout_batch,
            candidates,
            masks[index],
            outer_timestep=clocks[index],
            centralized=False,
        )
        scores.append(torch.where(active, score, torch.zeros_like(score)))
    return (torch.stack(scores) * weights[:, None]).sum(dim=0)


def _gradient_norm(model: torch.nn.Module) -> torch.Tensor:
    squares = [
        parameter.grad.detach().to(torch.float64).square().sum()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    if not squares:
        raise RuntimeError("V-GRPO diagnostic produced no gradients")
    return torch.stack(squares).sum().sqrt().to(torch.float32)


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if min(
        args.max_prompts,
        args.prompt_batch_size,
        args.group_size,
        args.mc_samples,
        args.repeats,
        args.rollout_inference_steps,
    ) <= 0:
        raise ValueError("V-GRPO diagnostic sizes must be positive")
    if args.group_size < 2 or args.max_prompts % args.prompt_batch_size:
        raise ValueError("V-GRPO requires complete prompt batches and sibling groups")
    if args.repeats < 2:
        raise ValueError("V-GRPO variance measurement requires at least two repeats")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 V-GRPO diagnostic requires CUDA")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source_selection = json.loads(
        Path(args.source_selection).read_text(encoding="utf-8")
    )
    if Path(source_selection["source_checkpoint"]) != Path(args.load_checkpoint):
        raise ValueError("V-GRPO source selection does not match checkpoint")
    if source_selection.get("selection_uses_query_labels") is not True:
        raise ValueError("V-GRPO source-selection provenance is incomplete")
    config = _diagnostic_config(args)
    metadata = PuzzleDatasetMetadata(
        **json.loads(
            (Path(args.data_path) / "train" / "dataset.json").read_text(
                encoding="utf-8"
            )
        )
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.total_steps = 1
    model = train_state.model
    model.eval()
    support_batches = _canonical_support_batches(
        Path(args.data_path),
        batch_size=args.prompt_batch_size,
        max_prompts=args.max_prompts,
        support_max_examples=int(config.support_max_examples),
    )
    collected: dict[str, dict[str, list[torch.Tensor] | float]] = {
        strategy: {
            "estimates": [],
            "gradient_norms": [],
            "rewards": [],
            "replay_error_abs_max": 0.0,
        }
        for strategy in STRATEGIES
    }

    for batch_index, cpu_batch in enumerate(support_batches):
        prompt_batch = _to_device(cpu_batch)
        train_state.step = batch_index + 1
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        rollout_seed = args.seed + batch_index * 10000
        rollout_batch, result = collect_rollout_result(
            model,
            prompt_batch,
            group_size=args.group_size,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=1,
            generator=torch.Generator(device="cuda").manual_seed(rollout_seed),
            prompt_count=args.prompt_batch_size,
            augmentation_views=1,
            generalization_minimum_weight=0.5,
            generalization_consistency_weight=0.25,
            generalization_advantage_coef=0.0,
            local_advantage_coef=1.0,
        )
        candidates = result.predictions.to(prompt_batch["inputs"].device)
        advantages = result.advantages.to(candidates.device).detach()
        rewards = result.rewards.detach().to("cpu")

        for strategy in STRATEGIES:
            repeat_estimates: list[torch.Tensor] = []
            repeat_gradient_norms: list[torch.Tensor] = []
            for repeat in range(args.repeats):
                seed = (
                    args.seed
                    + 10000 * batch_index
                    + repeat
                )
                generator = torch.Generator(device="cuda").manual_seed(seed)
                masks, clocks, _timesteps, weights = _sample_corruptions(
                    strategy,
                    model,
                    candidates,
                    group_size=args.group_size,
                    samples=args.mc_samples,
                    generator=generator,
                )
                model.zero_grad(set_to_none=True)
                estimate = _score_fixed_corruptions(
                    model, rollout_batch, candidates, masks, clocks, weights
                )
                loss = -(advantages * estimate).mean()
                loss.backward()
                repeat_estimates.append(estimate.detach().to("cpu"))
                repeat_gradient_norms.append(_gradient_norm(model).to("cpu"))
                if repeat == 0:
                    with torch.no_grad():
                        replay = _score_fixed_corruptions(
                            model, rollout_batch, candidates, masks, clocks, weights
                        )
                    error = float((estimate.detach() - replay).abs().max())
                    collected[strategy]["replay_error_abs_max"] = max(
                        float(collected[strategy]["replay_error_abs_max"]), error
                    )
                model.zero_grad(set_to_none=True)
            collected[strategy]["estimates"].append(  # type: ignore[union-attr]
                torch.stack(repeat_estimates, dim=0)
            )
            collected[strategy]["gradient_norms"].append(  # type: ignore[union-attr]
                torch.stack(repeat_gradient_norms)
            )
            collected[strategy]["rewards"].append(rewards)  # type: ignore[union-attr]
        print(
            f"[vgrpo] support prompts={(batch_index + 1) * args.prompt_batch_size}/"
            f"{args.max_prompts}",
            flush=True,
        )
        del result, rollout_batch, prompt_batch, candidates
        torch.cuda.empty_cache()

    merged: dict[str, dict[str, torch.Tensor | float]] = {}
    for strategy in STRATEGIES:
        # Candidate batches concatenate along candidate dimension; repeat-level
        # gradient norms concatenate because each prompt batch is an independent
        # zero-update gradient replicate.
        estimate_batches = collected[strategy]["estimates"]
        gradient_batches = collected[strategy]["gradient_norms"]
        reward_batches = collected[strategy]["rewards"]
        assert isinstance(estimate_batches, list)
        assert isinstance(gradient_batches, list)
        assert isinstance(reward_batches, list)
        merged[strategy] = {
            "estimates": torch.cat(estimate_batches, dim=1),
            # Match the repeat axis used by the concatenated candidate
            # estimators. Each repeat's norm is averaged over prompt batches;
            # treating batch-repeat pairs as extra repeats would misalign the
            # paired candidate estimates and understate covariance.
            "gradient_norms": torch.stack(gradient_batches, dim=0).mean(dim=0),
            "rewards": torch.cat(reward_batches),
            "replay_error_abs_max": float(
                collected[strategy]["replay_error_abs_max"]
            ),
        }
    summary = summarize_vgrpo_diagnostic(merged, group_size=args.group_size)
    summary.update(
        {
            "schema_version": 1,
            "status": "complete",
            "protocol": "support-only zero-update V-GRPO variance gate",
            "adaptation": "V-GRPO-inspired discrete categorical DRM; not faithful continuous x-prediction V-GRPO",
            "paper": "https://arxiv.org/abs/2604.23380",
            "source_config": str(Path(args.source_config).resolve()),
            "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
            "source_selection": str(Path(args.source_selection).resolve()),
            "source_selection_uses_query_labels": True,
            "data_path": str(Path(args.data_path).resolve()),
            "data_split": "train support only",
            "query_labels_loaded": False,
            "optimizer_updates": 0,
            "prompt_count": args.max_prompts,
            "prompt_batch_size": args.prompt_batch_size,
            "group_size": args.group_size,
            "mc_samples": args.mc_samples,
            "repeats": args.repeats,
            "paired_repeat_seeds_across_strategies": True,
            "rollout_inference_steps": int(config.arch.diffusion_num_inference_steps),
            "token_temperature": args.token_temperature,
            "position_temperature": args.position_temperature,
        }
    )
    _atomic_json(output / "summary.json", summary)
    tensor_path = output / "diagnostic_tensors.pt"
    temporary = tensor_path.with_suffix(".pt.tmp")
    torch.save(merged, temporary)
    os.replace(temporary, tensor_path)
    (output / "VGRPO_VARIANCE_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
