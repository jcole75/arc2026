#!/usr/bin/env python3
"""Support-only feasibility gate for CAPO-style DRM sequence calibration.

The diagnostic makes no model updates and never opens ARC query labels.  It
draws sibling DRM trajectories for dynamically augmented leave-one-out support
prompts, then asks whether frozen behavior-policy token likelihood contains a
useful correct-versus-incorrect ordering signal.  Ground-truth support labels
are used only after rollout to construct the proposed CAPO advantages and to
measure the available calibration headroom.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from models.drm_rl import arc_candidate_consensus_utility, arc_verifier_reward
from pretrain import _attach_elastic_recurrence_controls, init_train_state
from scripts.diagnose_self_rewarding_smc import (
    _canonical_support_batches,
    _diagnostic_config,
)
from scripts.train_drm_path_critic_calibration import binary_auc
from train_drm_rl import (
    _augment_prompt_views,
    _base_model,
    _to_device,
    generate_rollouts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=94)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--augmentation-views", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--reference-mask-quantile", type=float, default=0.25)
    parser.add_argument("--token-temperature", type=float, default=1.0)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-inference-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=820126)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scheduled_token_action_counts(
    timesteps: Sequence[int],
    *,
    num_positions: int,
    num_train_timesteps: int,
) -> torch.Tensor:
    """Return the exact selected-token count at each scheduled boundary.

    DRM's normalized boundary log probability is a mean over the positions
    selected by the Plackett--Luce action.  CAPO's response confidence is a
    mean over *all* response tokens, so boundary means must be weighted by the
    corresponding selected-action counts instead of averaged uniformly.
    """

    values = [int(value) for value in timesteps]
    if not values or num_positions <= 0 or num_train_timesteps <= 0:
        raise ValueError("scheduled action-count inputs must be positive")
    if any(value < 0 or value > num_train_timesteps for value in values):
        raise ValueError("scheduled timestep is outside the training horizon")
    counts = []
    for index, timestep in enumerate(values):
        if index == len(values) - 1:
            keep_count = num_positions
        else:
            target_mask_count = round(
                timestep / num_train_timesteps * num_positions
            )
            keep_count = max(
                0,
                min(num_positions, num_positions - target_mask_count),
            )
        counts.append(keep_count)
    if sum(counts) <= 0:
        raise ValueError("scheduled trajectory contains no token actions")
    return torch.tensor(counts, dtype=torch.float64)


def action_weighted_sequence_confidence(
    token_log_probs: torch.Tensor,
    action_counts: torch.Tensor,
) -> torch.Tensor:
    """Compute the exact mean log probability over selected token actions."""

    if token_log_probs.ndim != 2:
        raise ValueError("CAPO token log probabilities must be [trajectory,boundary]")
    counts = action_counts.detach().to(
        device=token_log_probs.device,
        dtype=torch.float64,
    ).reshape(-1)
    if counts.shape != (token_log_probs.shape[1],):
        raise ValueError("CAPO action counts must match denoising boundaries")
    if not bool(torch.isfinite(token_log_probs).all()):
        raise ValueError("CAPO token log probabilities must be finite")
    if not bool(torch.isfinite(counts).all()) or bool((counts < 0).any()):
        raise ValueError("CAPO action counts must be finite and nonnegative")
    denominator = counts.sum()
    if float(denominator) <= 0:
        raise ValueError("CAPO action counts must contain positive mass")
    return (
        token_log_probs.to(torch.float64) * counts.unsqueeze(0)
    ).sum(dim=1) / denominator


def calibration_aware_advantages(
    confidence: torch.Tensor,
    exact: torch.Tensor,
    *,
    group_size: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Equation-19 CAPO advantages and correct/wrong pair weights.

    ``confidence`` is the frozen behavior-policy mean token log likelihood of
    each diffusion trajectory.  Pair weights are ``sigmoid(-gap / tau)`` and
    therefore concentrate credit on a correct rollout that is less confident
    than its incorrect sibling.  The returned advantage is positive for exact
    trajectories and negative for incorrect trajectories; homogeneous groups
    receive zero credit.
    """

    confidence = confidence.detach().to(torch.float64).reshape(-1)
    exact = exact.detach().bool().reshape(-1)
    if confidence.shape != exact.shape or confidence.numel() == 0:
        raise ValueError("CAPO confidence and exact labels must align")
    if group_size <= 1 or confidence.numel() % group_size:
        raise ValueError("CAPO rows must form complete sibling groups")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("CAPO temperature must be finite and positive")
    if not bool(torch.isfinite(confidence).all()):
        raise ValueError("CAPO confidence must be finite")

    advantages = torch.zeros_like(confidence)
    pair_weights: list[torch.Tensor] = []
    for start in range(0, confidence.numel(), group_size):
        stop = start + group_size
        group_confidence = confidence[start:stop]
        group_exact = exact[start:stop]
        positives = torch.where(group_exact)[0]
        negatives = torch.where(~group_exact)[0]
        if not positives.numel() or not negatives.numel():
            continue
        gaps = (
            group_confidence.index_select(0, positives)[:, None]
            - group_confidence.index_select(0, negatives)[None, :]
        )
        weights = torch.sigmoid(-gaps / temperature)
        advantages[start + positives] = weights.sum(dim=1)
        advantages[start + negatives] = -weights.sum(dim=0)
        pair_weights.append(weights.reshape(-1))
    return (
        advantages,
        torch.cat(pair_weights) if pair_weights else confidence.new_empty(0),
    )


def reference_likelihood_mask(
    reference_confidence: torch.Tensor,
    exact: torch.Tensor,
    *,
    quantile: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Implement CAPO's class-conditional reference-PPL noise mask.

    PPL is monotone decreasing in log likelihood.  Excluding the upper PPL
    quartile among correct rows is therefore equivalent to excluding their
    lower confidence quartile.  Excluding the lower PPL quartile among wrong
    rows is equivalent to excluding their upper confidence quartile.
    """

    confidence = reference_confidence.detach().to(torch.float64).reshape(-1)
    exact = exact.detach().bool().reshape(-1)
    if confidence.shape != exact.shape or confidence.numel() == 0:
        raise ValueError("CAPO reference confidence and labels must align")
    if not math.isfinite(quantile) or not 0 <= quantile < 0.5:
        raise ValueError("CAPO reference-mask quantile must lie in [0, 0.5)")
    if not bool(torch.isfinite(confidence).all()):
        raise ValueError("CAPO reference confidence must be finite")
    correct = confidence[exact]
    wrong = confidence[~exact]
    if not correct.numel() or not wrong.numel():
        # A feasibility diagnostic must be able to report that CAPO has no
        # pairwise calibration signal.  Treat the mask as unavailable instead
        # of crashing after the expensive rollout pass; the promotion gate
        # below explicitly requires both classes and will therefore fail.
        return torch.ones_like(exact), {
            "quantile": quantile,
            "class_conditional_available": False,
            "correct_confidence_floor": None,
            "wrong_confidence_ceiling": None,
        }
    correct_floor = torch.quantile(correct, quantile)
    wrong_ceiling = torch.quantile(wrong, 1.0 - quantile)
    keep = torch.where(exact, confidence >= correct_floor, confidence <= wrong_ceiling)
    return keep, {
        "quantile": quantile,
        "class_conditional_available": True,
        "correct_confidence_floor": float(correct_floor),
        "wrong_confidence_ceiling": float(wrong_ceiling),
    }


def _selected_mean(values: torch.Tensor, indices: torch.Tensor) -> float:
    return float(values.gather(1, indices[:, None]).to(torch.float64).mean())


def _pearson_correlation(
    left: torch.Tensor,
    right: torch.Tensor,
) -> float | None:
    left = left.detach().to(torch.float64).reshape(-1)
    right = right.detach().to(torch.float64).reshape(-1)
    if left.shape != right.shape or left.numel() < 2:
        raise ValueError("consensus correlation tensors must align and be nontrivial")
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    if float(denominator) == 0:
        return None
    return float((left * right).sum() / denominator)


def _group_argmax_with_secondary_tiebreak(
    primary: torch.Tensor,
    secondary: torch.Tensor,
) -> torch.Tensor:
    if primary.ndim != 2 or secondary.shape != primary.shape:
        raise ValueError("group selection scores must have matching 2D shapes")
    secondary_order = torch.argsort(
        secondary,
        dim=1,
        descending=True,
        stable=True,
    )
    primary_in_secondary_order = primary.gather(1, secondary_order)
    primary_order = torch.argsort(
        primary_in_secondary_order,
        dim=1,
        descending=True,
        stable=True,
    )
    return secondary_order.gather(1, primary_order)[:, 0]


def summarize_consensus_gate(
    predictions: torch.Tensor,
    confidence: torch.Tensor,
    exact: torch.Tensor,
    cell_accuracy: torch.Tensor,
    *,
    group_size: int,
    grid_size: int = 30,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Measure whether padding-safe sibling consensus is useful before C-GRPO."""

    confidence = confidence.detach().to(torch.float64).reshape(-1)
    exact = exact.detach().bool().reshape(-1)
    cell_accuracy = cell_accuracy.detach().to(torch.float64).reshape(-1)
    if not (
        predictions.ndim == 2
        and predictions.shape[0] == confidence.numel()
        and confidence.shape == exact.shape == cell_accuracy.shape
    ):
        raise ValueError("consensus diagnostic tensors must align")
    if confidence.numel() == 0 or confidence.numel() % group_size:
        raise ValueError("consensus diagnostic requires complete nonempty groups")
    if not bool(torch.isfinite(confidence).all()) or not bool(
        torch.isfinite(cell_accuracy).all()
    ):
        raise ValueError("consensus diagnostic scores must be finite")

    utility, components = arc_candidate_consensus_utility(
        predictions,
        group_size=group_size,
        grid_size=grid_size,
    )
    utility = utility.to(torch.float64)
    sibling_count = components[
        "consensus_candidate_exact_sibling_count"
    ].to(torch.float64)
    group_utility = utility.reshape(-1, group_size)
    group_sibling_count = sibling_count.reshape(-1, group_size)
    group_confidence = confidence.reshape(-1, group_size)
    group_exact = exact.reshape(-1, group_size)
    group_cell = cell_accuracy.reshape(-1, group_size)
    varying_utility = group_utility.std(dim=1, correction=0) > 1e-12
    exact_duplicate_group = group_sibling_count.gt(0).any(dim=1)

    consensus_choice = _group_argmax_with_secondary_tiebreak(
        group_utility,
        group_confidence,
    )
    vote_choice = _group_argmax_with_secondary_tiebreak(
        group_sibling_count,
        group_confidence,
    )
    confidence_choice = group_confidence.argmax(dim=1)

    consensus_exact = _selected_mean(group_exact, consensus_choice)
    vote_exact = _selected_mean(group_exact, vote_choice)
    confidence_exact = _selected_mean(group_exact, confidence_choice)
    consensus_cell = _selected_mean(group_cell, consensus_choice)
    vote_cell = _selected_mean(group_cell, vote_choice)
    confidence_cell = _selected_mean(group_cell, confidence_choice)
    random_cell = float(group_cell.mean())
    no_duplicate = ~exact_duplicate_group
    no_duplicate_groups = int(no_duplicate.sum())
    if no_duplicate_groups:
        no_duplicate_consensus_cell = _selected_mean(
            group_cell[no_duplicate], consensus_choice[no_duplicate]
        )
        no_duplicate_confidence_cell = _selected_mean(
            group_cell[no_duplicate], confidence_choice[no_duplicate]
        )
    else:
        no_duplicate_consensus_cell = None
        no_duplicate_confidence_cell = None

    utility_exact_auc = binary_auc(utility, exact)
    vote_exact_auc = binary_auc(sibling_count, exact)
    confidence_exact_auc = binary_auc(confidence, exact)
    utility_cell_correlation = _pearson_correlation(utility, cell_accuracy)
    confidence_cell_correlation = _pearson_correlation(confidence, cell_accuracy)
    selector_floor_exact = max(vote_exact, confidence_exact)
    selector_floor_cell = max(vote_cell, confidence_cell)
    gate_checks = {
        "at_least_ten_varying_utility_groups": int(varying_utility.sum()) >= 10,
        "utility_exact_auc_at_least_0_55": (
            utility_exact_auc is not None and utility_exact_auc >= 0.55
        ),
        "utility_exact_auc_beats_existing_scores": (
            utility_exact_auc is not None
            and utility_exact_auc >= max(
                value
                for value in (vote_exact_auc, confidence_exact_auc, 0.0)
                if value is not None
            )
        ),
        "consensus_selection_not_worse_on_exact": (
            consensus_exact >= selector_floor_exact
        ),
        "consensus_selection_not_worse_on_cell": (
            consensus_cell >= selector_floor_cell
        ),
        "positive_cell_accuracy_correlation": (
            utility_cell_correlation is not None
            and utility_cell_correlation >= 0.10
        ),
        "informative_without_exact_duplicates": (
            no_duplicate_consensus_cell is not None
            and no_duplicate_confidence_cell is not None
            and no_duplicate_consensus_cell > no_duplicate_confidence_cell
        ),
    }
    summary = {
        "groups": int(group_utility.shape[0]),
        "trajectories": int(utility.numel()),
        "group_size": group_size,
        "utility_mean": float(utility.mean()),
        "utility_std": float(utility.std(correction=0)),
        "varying_utility_groups": int(varying_utility.sum()),
        "varying_utility_group_fraction": float(
            varying_utility.to(torch.float64).mean()
        ),
        "exact_duplicate_groups": int(exact_duplicate_group.sum()),
        "exact_duplicate_group_fraction": float(
            exact_duplicate_group.to(torch.float64).mean()
        ),
        "no_exact_duplicate_groups": no_duplicate_groups,
        "candidate_exact_sibling_fraction": float(
            sibling_count.gt(0).to(torch.float64).mean()
        ),
        "ordered_pair_shape_match_fraction": float(
            components["consensus_pair_shape_match"].to(torch.float64).mean()
        ),
        "ordered_pair_exact_fraction": float(
            components["consensus_pair_exact"].to(torch.float64).mean()
        ),
        "ordered_pair_cropped_cell_agreement": float(
            components["consensus_pair_cell_agreement"].to(torch.float64).mean()
        ),
        "utility_exact_auc": utility_exact_auc,
        "exact_sibling_count_exact_auc": vote_exact_auc,
        "behavior_confidence_exact_auc": confidence_exact_auc,
        "utility_cell_accuracy_correlation": utility_cell_correlation,
        "behavior_confidence_cell_accuracy_correlation": (
            confidence_cell_correlation
        ),
        "random_sibling_expected_exact": float(exact.to(torch.float64).mean()),
        "highest_consensus_exact": consensus_exact,
        "highest_exact_sibling_count_exact": vote_exact,
        "highest_behavior_confidence_exact": confidence_exact,
        "random_sibling_expected_cell_accuracy": random_cell,
        "highest_consensus_cell_accuracy": consensus_cell,
        "highest_exact_sibling_count_cell_accuracy": vote_cell,
        "highest_behavior_confidence_cell_accuracy": confidence_cell,
        "no_duplicate_highest_consensus_cell_accuracy": (
            no_duplicate_consensus_cell
        ),
        "no_duplicate_highest_behavior_confidence_cell_accuracy": (
            no_duplicate_confidence_cell
        ),
        "gate_checks": gate_checks,
        "recommend_matched_consensus_grpo_arm": all(gate_checks.values()),
        "promotion_criterion": (
            "at least 10 groups with nonconstant cropped consensus; exact AUC "
            "at least 0.55 and no worse than exact-duplicate count or behavior "
            "confidence; consensus selection no worse on exact and cell "
            "accuracy; cell correlation at least 0.10; positive cell-selection "
            "gain over confidence in groups with no exact duplicate"
        ),
    }
    tensors = {
        "utility": utility,
        "exact_sibling_count": sibling_count,
        "consensus_choice": consensus_choice,
        "vote_choice": vote_choice,
        "confidence_choice": confidence_choice,
    }
    return summary, tensors


def summarize_capo_gate(
    confidence: torch.Tensor,
    exact: torch.Tensor,
    cell_accuracy: torch.Tensor,
    *,
    group_size: int,
    temperature: float,
    reference_mask_quantile: float,
) -> dict[str, object]:
    """Summarize calibration headroom and a conservative training-arm gate."""

    confidence = confidence.detach().to(torch.float64).reshape(-1)
    exact = exact.detach().bool().reshape(-1)
    cell_accuracy = cell_accuracy.detach().to(torch.float64).reshape(-1)
    if confidence.shape != exact.shape or exact.shape != cell_accuracy.shape:
        raise ValueError("CAPO diagnostic tensors must align")
    if confidence.numel() == 0 or confidence.numel() % group_size:
        raise ValueError("CAPO diagnostic requires complete nonempty groups")
    if not bool(torch.isfinite(cell_accuracy).all()):
        raise ValueError("CAPO cell accuracy must be finite")

    advantages, pair_weights = calibration_aware_advantages(
        confidence,
        exact,
        group_size=group_size,
        temperature=temperature,
    )
    keep, mask_thresholds = reference_likelihood_mask(
        confidence,
        exact,
        quantile=reference_mask_quantile,
    )
    masked_advantages = advantages * keep.to(advantages.dtype)
    group_confidence = confidence.reshape(-1, group_size)
    group_exact = exact.reshape(-1, group_size)
    group_cell = cell_accuracy.reshape(-1, group_size)
    exact_counts = group_exact.sum(dim=1)
    mixed = (exact_counts > 0) & (exact_counts < group_size)
    top_confidence = group_confidence.argmax(dim=1)
    pair_gaps: list[torch.Tensor] = []
    for row in range(group_confidence.shape[0]):
        positives = torch.where(group_exact[row])[0]
        negatives = torch.where(~group_exact[row])[0]
        if positives.numel() and negatives.numel():
            pair_gaps.append(
                (
                    group_confidence[row, positives][:, None]
                    - group_confidence[row, negatives][None, :]
                ).reshape(-1)
            )
    gaps = torch.cat(pair_gaps) if pair_gaps else confidence.new_empty(0)
    pairwise_auc = (
        float(((gaps > 0).to(torch.float64) + 0.5 * (gaps == 0)).mean())
        if gaps.numel()
        else None
    )
    exact_auc = binary_auc(confidence, exact)
    random_exact = float(exact.to(torch.float64).mean())
    selected_exact = _selected_mean(group_exact, top_confidence)
    random_cell = float(group_cell.mean())
    selected_cell = _selected_mean(group_cell, top_confidence)
    retained_positive = int((keep & exact & (advantages != 0)).sum())
    retained_negative = int((keep & ~exact & (advantages != 0)).sum())
    mixed_groups = int(mixed.sum())
    pair_count = int(gaps.numel())
    gate_checks = {
        "both_correctness_classes_present": bool(exact.any() and (~exact).any()),
        "at_least_ten_mixed_groups": mixed_groups >= 10,
        "at_least_twenty_correct_wrong_pairs": pair_count >= 20,
        "both_masked_advantage_signs_retained": (
            retained_positive >= 5 and retained_negative >= 5
        ),
        "nontrivial_misranking_headroom": (
            bool(gaps.numel()) and float((gaps <= 0).to(torch.float64).mean()) >= 0.10
        ),
    }
    return {
        "groups": int(group_confidence.shape[0]),
        "trajectories": int(confidence.numel()),
        "group_size": group_size,
        "mixed_groups": mixed_groups,
        "mixed_group_fraction": mixed_groups / group_confidence.shape[0],
        "correct_wrong_pair_count": pair_count,
        "exact_trajectory_count": int(exact.sum()),
        "incorrect_trajectory_count": int((~exact).sum()),
        "mean_token_log_likelihood_exact": (
            float(confidence[exact].mean()) if bool(exact.any()) else None
        ),
        "mean_token_log_likelihood_wrong": (
            float(confidence[~exact].mean()) if bool((~exact).any()) else None
        ),
        "trajectory_exact_auc": exact_auc,
        "within_group_correct_wrong_auc": pairwise_auc,
        "misranked_or_tied_pair_fraction": (
            float((gaps <= 0).to(torch.float64).mean()) if gaps.numel() else None
        ),
        "random_sibling_expected_exact": random_exact,
        "highest_confidence_exact": selected_exact,
        "highest_confidence_minus_random_exact": selected_exact - random_exact,
        "oracle_sibling_exact": float(group_exact.any(dim=1).to(torch.float64).mean()),
        "random_sibling_expected_cell_accuracy": random_cell,
        "highest_confidence_cell_accuracy": selected_cell,
        "highest_confidence_minus_random_cell_accuracy": selected_cell - random_cell,
        "capo_temperature": temperature,
        "capo_pair_weight_mean": (
            float(pair_weights.mean()) if pair_weights.numel() else None
        ),
        "capo_pair_weight_misranked_mean": (
            float(pair_weights[gaps <= 0].mean())
            if pair_weights.numel() and bool((gaps <= 0).any())
            else None
        ),
        "capo_pair_weight_correctly_ranked_mean": (
            float(pair_weights[gaps > 0].mean())
            if pair_weights.numel() and bool((gaps > 0).any())
            else None
        ),
        "reference_mask": {
            **mask_thresholds,
            "retained_trajectories": int(keep.sum()),
            "retained_fraction": float(keep.to(torch.float64).mean()),
            "retained_exact_trajectories": int((keep & exact).sum()),
            "retained_incorrect_trajectories": int((keep & ~exact).sum()),
            "retained_nonzero_positive_advantages": retained_positive,
            "retained_nonzero_negative_advantages": retained_negative,
        },
        "unmasked_abs_advantage_mean": float(advantages.abs().mean()),
        "masked_abs_advantage_mean": float(masked_advantages.abs().mean()),
        "gate_checks": gate_checks,
        "recommend_matched_capo_training_arm": all(gate_checks.values()),
        "promotion_criterion": (
            "at least 10 mixed sibling groups and 20 correct/wrong pairs; at "
            "least five retained trajectories of each CAPO advantage sign; "
            "at least 10% of pairs misranked or tied"
        ),
    }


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
        or args.augmentation_views <= 0
        or args.group_size <= 1
        or args.rollout_inference_steps <= 1
    ):
        raise ValueError("CAPO prompt, view, group, and inference sizes are invalid")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 CAPO diagnostic requires CUDA")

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
    train_state.model.requires_grad_(False).eval()
    support_batches = _canonical_support_batches(
        Path(args.data_path),
        batch_size=args.prompt_batch_size,
        max_prompts=args.max_prompts,
        support_max_examples=int(config.support_max_examples),
    )
    base_model = _base_model(train_state.model)
    inference_timesteps = [
        int(value) for value in base_model.get_drm_inference_timesteps()
    ]
    action_counts = scheduled_token_action_counts(
        inference_timesteps,
        num_positions=int(base_model.config.seq_len),
        num_train_timesteps=int(
            base_model.core.masking_scheduler.num_train_timesteps
        ),
    )
    if len(inference_timesteps) != args.rollout_inference_steps:
        raise RuntimeError("CAPO configured and realized inference horizons disagree")
    augmentation_rng = np.random.default_rng(args.seed + 10_000_019)
    confidence_rows: list[torch.Tensor] = []
    exact_rows: list[torch.Tensor] = []
    cell_rows: list[torch.Tensor] = []
    prediction_rows: list[torch.Tensor] = []
    task_rows: list[torch.Tensor] = []
    seen_source_prompts = 0
    seen_augmented_prompts = 0
    for batch_index, canonical_batch in enumerate(support_batches):
        cpu_batch = _augment_prompt_views(
            canonical_batch,
            views=args.augmentation_views,
            rng=augmentation_rng,
            mode="full",
        )
        prompt_batch = _to_device(cpu_batch)
        train_state.step = batch_index + 1
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        batch_seed = args.seed + 1000 * batch_index
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        generator = torch.Generator(device="cuda").manual_seed(batch_seed)
        (
            rollout_batch,
            _records,
            predictions,
            token_log_probs,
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
            generator=generator,
        )
        _reward, components = arc_verifier_reward(
            predictions, rollout_batch["labels"]
        )
        confidence_rows.append(
            action_weighted_sequence_confidence(
                token_log_probs,
                action_counts,
            ).to("cpu")
        )
        exact_rows.append(components["exact"].to("cpu"))
        cell_rows.append(components["cell_accuracy"].to("cpu"))
        prediction_rows.append(predictions.to("cpu"))
        task_rows.append(rollout_batch["puzzle_identifiers"].to("cpu"))
        source_count = int(canonical_batch["inputs"].shape[0])
        augmented_count = int(prompt_batch["inputs"].shape[0])
        seen_source_prompts += source_count
        seen_augmented_prompts += augmented_count
        del rollout_batch, predictions, prompt_batch
        torch.cuda.empty_cache()
        print(
            f"[capo] canonical={seen_source_prompts}/{args.max_prompts} "
            f"augmented={seen_augmented_prompts}",
            flush=True,
        )

    confidence = torch.cat(confidence_rows)
    exact = torch.cat(exact_rows).bool()
    cell_accuracy = torch.cat(cell_rows)
    predictions = torch.cat(prediction_rows)
    task_ids = torch.cat(task_rows)
    expected_augmented = args.max_prompts * args.augmentation_views
    expected_trajectories = expected_augmented * args.group_size
    if seen_source_prompts != args.max_prompts:
        raise RuntimeError("CAPO canonical support coverage mismatch")
    if seen_augmented_prompts != expected_augmented:
        raise RuntimeError("CAPO augmented support coverage mismatch")
    if confidence.numel() != expected_trajectories:
        raise RuntimeError("CAPO trajectory coverage mismatch")
    grouped_task_ids = task_ids.reshape(-1, args.group_size)
    if not torch.equal(
        grouped_task_ids,
        grouped_task_ids[:, :1].expand_as(grouped_task_ids),
    ):
        raise RuntimeError("CAPO sibling groups cross puzzle identifiers")

    # Persist the expensive, label-safe rollout products before post-processing.
    # A newly added diagnostic must not force another 12,032 model-row forwards
    # merely because its summarizer rejects an unforeseen edge case.
    rollout_tensor_path = output / "rollout_tensors.pt"
    rollout_tensor_temporary = rollout_tensor_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "confidence": confidence,
            "exact": exact,
            "cell_accuracy": cell_accuracy,
            "predictions": predictions,
            "puzzle_identifiers": task_ids,
        },
        rollout_tensor_temporary,
    )
    os.replace(rollout_tensor_temporary, rollout_tensor_path)

    metrics = summarize_capo_gate(
        confidence,
        exact,
        cell_accuracy,
        group_size=args.group_size,
        temperature=args.temperature,
        reference_mask_quantile=args.reference_mask_quantile,
    )
    consensus_metrics, consensus_tensors = summarize_consensus_gate(
        predictions,
        confidence,
        exact,
        cell_accuracy,
        group_size=args.group_size,
    )
    summary = {
        "schema_version": 2,
        "status": "complete",
        "protocol": "support-only zero-update CAPO sequence-calibration feasibility gate",
        "paper": "https://arxiv.org/abs/2604.12632",
        "auxiliary_reference_free_consensus_gate": {
            "paper": "https://arxiv.org/abs/2602.03102",
            "utility": (
                "predicted-color-bounding-box crop; zero for blank or "
                "different shape; 0.5 + 0.5 * cropped cell agreement otherwise"
            ),
            "gold_references_used_by_utility": False,
            "support_labels_used_only_for_posthoc_gate_measurement": True,
        },
        "paper_reference_configuration": {
            "model_scale": "1.5B",
            "rollout_group_size": 8,
            "temperature": 0.6,
            "learning_rate": 1e-6,
            "ppo_clip": 0.2,
            "optimizer_steps": 600,
            "confidence": "autoregressive response mean token log probability",
            "reference_mask": "fixed class-conditional reference-PPL thresholds",
        },
        "drm_adaptation": {
            "rollout_group_size": args.group_size,
            "confidence": (
                "selected-action-count-weighted mean token behavior log "
                "probability across all DRM denoising boundaries"
            ),
            "position_action_likelihood_included": False,
            "reference_mask": (
                "class-conditional confidence quantiles over this complete "
                "frozen-source diagnostic"
            ),
            "diagnostic_only_no_claim_of_paper_faithful_training": True,
        },
        "source_config": str(Path(args.source_config).resolve()),
        "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
        "source_checkpoint_sha256": _sha256(Path(args.load_checkpoint)),
        "data_path": str(Path(args.data_path).resolve()),
        "data_split": "train support only",
        "query_labels_loaded": False,
        "optimizer_updates": 0,
        "canonical_support_prompts": seen_source_prompts,
        "dynamic_online_complete_augmentation_views": args.augmentation_views,
        "augmented_prompt_groups": seen_augmented_prompts,
        "group_size": args.group_size,
        "rollout_inference_steps": args.rollout_inference_steps,
        "model_row_forward_calls": expected_trajectories * args.rollout_inference_steps,
        "token_temperature": args.token_temperature,
        "position_temperature": args.position_temperature,
        "confidence_definition": (
            "exact selected-action-count-weighted mean token behavior log probability across the denoising trajectory"
        ),
        "inference_timesteps": inference_timesteps,
        "selected_token_action_counts_per_boundary": [
            int(value) for value in action_counts.tolist()
        ],
        "selected_token_actions_per_trajectory": int(action_counts.sum()),
        "reference_model": "frozen behavior/source checkpoint",
        "support_labels_used_only_posthoc": True,
        "task_identifier_count": int(torch.unique(task_ids).numel()),
        "metrics": metrics,
        "consensus_metrics": consensus_metrics,
    }
    _atomic_json(output / "summary.json", summary)
    tensor_path = output / "diagnostic_tensors.pt"
    temporary = tensor_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "confidence": confidence,
            "exact": exact,
            "cell_accuracy": cell_accuracy,
            "predictions": predictions,
            "puzzle_identifiers": task_ids,
            **{f"consensus_{key}": value for key, value in consensus_tensors.items()},
        },
        temporary,
    )
    os.replace(temporary, tensor_path)
    (output / "CAPO_SEQUENCE_CALIBRATION_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
