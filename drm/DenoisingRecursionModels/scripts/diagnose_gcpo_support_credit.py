#!/usr/bin/env python3
"""Support-only feasibility gate for GCPO-style DRM token credit."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from models.drm_rl import (
    apply_position_action,
    cyclic_support_output_negative_condition,
    guidance_contrastive_token_credit_weights,
    sample_actions,
)
from models.losses import IGNORE_LABEL_ID
from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
from pretrain import _attach_elastic_recurrence_controls, init_train_state
from scripts.diagnose_self_rewarding_smc import (
    _canonical_support_batches,
    _diagnostic_config,
)
from train_drm_rl import (
    _augment_prompt_views,
    _base_model,
    _boundary_indices,
    _drm_rollout_clocks,
    _to_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=94)
    parser.add_argument("--prompt-batch-size", type=int, default=8)
    parser.add_argument("--augmentation-views", type=int, default=2)
    parser.add_argument("--gradient-boundaries", type=int, default=4)
    parser.add_argument("--token-temperature", type=float, default=1.0)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--gcpo-top-fraction", type=float, default=0.40)
    parser.add_argument("--gcpo-target-mass", type=float, default=0.80)
    parser.add_argument("--rollout-inference-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=820121)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def _pearson(left: torch.Tensor, right: torch.Tensor, mask: torch.Tensor) -> float:
    left = left[mask].to(torch.float64)
    right = right[mask].to(torch.float64)
    if left.numel() < 2:
        return 0.0
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    if float(denominator) <= 1e-12:
        return 0.0
    return float((left * right).sum() / denominator)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float | None:
    if not bool(mask.any()):
        return None
    return float(values[mask].to(torch.float64).mean())


def _categorical_forward_kl(
    positive_logits: torch.Tensor,
    negative_logits: torch.Tensor,
) -> torch.Tensor:
    positive_log_probs = torch.log_softmax(positive_logits.to(torch.float32), dim=-1)
    negative_log_probs = torch.log_softmax(negative_logits.to(torch.float32), dim=-1)
    return (
        positive_log_probs.exp() * (positive_log_probs - negative_log_probs)
    ).sum(dim=-1).clamp_min(0.0)


def summarize_gcpo_actions(
    weights: torch.Tensor,
    forward_kl: torch.Tensor,
    selected_tokens: torch.Tensor,
    selected_inputs: torch.Tensor,
    selected_labels: torch.Tensor,
    *,
    augmentation_views: int,
) -> dict[str, object]:
    """Summarize label-free coefficients and support-only post-hoc alignment."""

    if weights.ndim != 2:
        raise ValueError("GCPO diagnostic weights must be [rows, actions]")
    for name, value in (
        ("forward KL", forward_kl),
        ("selected tokens", selected_tokens),
        ("selected inputs", selected_inputs),
        ("selected labels", selected_labels),
    ):
        if value.shape != weights.shape:
            raise ValueError(f"GCPO {name} do not align")
    if augmentation_views < 1 or weights.shape[0] % augmentation_views:
        raise ValueError("GCPO augmentation views do not partition rows")
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("GCPO weights must be finite and nonnegative")
    if not bool(torch.isfinite(forward_kl).all()) or bool((forward_kl < 0).any()):
        raise ValueError("GCPO KL values must be finite and nonnegative")

    padding = selected_labels == IGNORE_LABEL_ID
    valid_target = ~padding
    correct = valid_target & (selected_tokens == selected_labels)
    edit = valid_target & (selected_inputs != selected_labels)
    nonedit = valid_target & ~edit
    row_kl_range = forward_kl.max(dim=1).values - forward_kl.min(dim=1).values
    nondegenerate = row_kl_range > 1e-8
    counts = torch.full(
        (weights.shape[0],), weights.shape[1], dtype=torch.float32
    )
    effective_fraction = (
        weights.sum(dim=1).square()
        / weights.square().sum(dim=1).clamp_min(1e-8)
        / counts
    )

    row_edit_lift = torch.full((weights.shape[0],), torch.nan)
    for row in range(weights.shape[0]):
        if bool(edit[row].any()) and bool(nonedit[row].any()):
            row_edit_lift[row] = (
                weights[row, edit[row]].mean() - weights[row, nonedit[row]].mean()
            )
    paired_lifts = row_edit_lift.reshape(-1, augmentation_views)
    valid_pairs = torch.isfinite(paired_lifts).all(dim=1)
    if bool(valid_pairs.any()):
        same_sign = (
            torch.sign(paired_lifts[valid_pairs])
            == torch.sign(paired_lifts[valid_pairs, :1])
        ).all(dim=1)
        positive_all = (paired_lifts[valid_pairs] > 0).all(dim=1)
        view_sign_agreement = float(same_sign.to(torch.float32).mean())
        view_positive_agreement = float(positive_all.to(torch.float32).mean())
        paired_edit_lift_abs_difference = float(
            (
                paired_lifts[valid_pairs]
                - paired_lifts[valid_pairs].mean(dim=1, keepdim=True)
            ).abs().mean()
        )
    else:
        view_sign_agreement = 0.0
        view_positive_agreement = 0.0
        paired_edit_lift_abs_difference = 0.0

    quantiles = torch.quantile(
        weights.flatten().to(torch.float32), torch.tensor([0.1, 0.5, 0.9])
    )
    summary: dict[str, object] = {
        "row_count": weights.shape[0],
        "action_count": weights.numel(),
        "actions_per_row": weights.shape[1],
        "coefficient_mean": float(weights.mean()),
        "coefficient_std": float(weights.std(correction=0)),
        "coefficient_p10": float(quantiles[0]),
        "coefficient_median": float(quantiles[1]),
        "coefficient_p90": float(quantiles[2]),
        "coefficient_mean_edit": _masked_mean(weights, edit),
        "coefficient_mean_nonedit": _masked_mean(weights, nonedit),
        "coefficient_mean_correct": _masked_mean(weights, correct),
        "coefficient_mean_incorrect": _masked_mean(
            weights, valid_target & ~correct
        ),
        "coefficient_mean_padding": _masked_mean(weights, padding),
        "coefficient_edit_lift": (
            _masked_mean(weights, edit) - _masked_mean(weights, nonedit)
            if bool(edit.any()) and bool(nonedit.any())
            else None
        ),
        "coefficient_edit_correlation": _pearson(
            weights, edit.to(torch.float32), valid_target
        ),
        "coefficient_correctness_correlation": _pearson(
            weights, correct.to(torch.float32), valid_target
        ),
        "forward_kl_mean": float(forward_kl.mean()),
        "forward_kl_median": float(forward_kl.median()),
        "forward_kl_max": float(forward_kl.max()),
        "nondegenerate_row_fraction": float(nondegenerate.to(torch.float32).mean()),
        "effective_token_fraction_mean": float(effective_fraction.mean()),
        "effective_token_fraction_min": float(effective_fraction.min()),
        "paired_view_count": int(valid_pairs.sum()),
        "paired_view_edit_lift_sign_agreement": view_sign_agreement,
        "paired_view_positive_edit_lift_fraction": view_positive_agreement,
        "paired_view_edit_lift_abs_difference": paired_edit_lift_abs_difference,
        "label_informed_fields": [
            "edit/nonedit coefficient means and correlation",
            "correct/incorrect coefficient means and correlation",
            "paired augmented-view edit-lift diagnostics",
        ],
    }
    edit_lift = summary["coefficient_edit_lift"]
    summary["recommend_matched_training_arm"] = bool(
        summary["nondegenerate_row_fraction"] >= 0.75
        and summary["effective_token_fraction_mean"] >= 0.50
        and abs(summary["coefficient_mean"] - 1.0) <= 1e-5
        and summary["forward_kl_mean"] > 1e-5
        and edit_lift is not None
        and edit_lift > 0
        and summary["paired_view_positive_edit_lift_fraction"] >= 0.50
    )
    summary["promotion_criterion"] = (
        "at least 75% nondegenerate rows; mean effective-token fraction at "
        "least 0.50; exact mean-one credit; mean KL above 1e-5; positive "
        "support edit-region lift; at least half of paired augmented views "
        "positive on edit lift"
    )
    return summary


@torch.no_grad()
def _collect_batch(
    wrapped_model: torch.nn.Module,
    positive_batch: dict[str, torch.Tensor],
    *,
    token_temperature: float,
    position_temperature: float,
    gradient_boundaries: int,
    gcpo_top_fraction: float,
    gcpo_target_mass: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor | int | list[int]]:
    base = _base_model(wrapped_model)
    base.eval()
    negative_batch = cyclic_support_output_negative_condition(positive_batch)
    with torch.device(positive_batch["inputs"].device):
        positive_carry = base.initial_carry(positive_batch)
        negative_carry = base.initial_carry(negative_batch)
    timesteps = base.get_drm_inference_timesteps()
    selected_boundaries = _boundary_indices(len(timesteps), gradient_boundaries)
    mask_token_id = int(base.config.mask_token_id)
    num_positions = int(base.config.seq_len)
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    positive_prefix = base.get_drm_eval_puzzle_prefix(positive_carry)
    negative_prefix = base.get_drm_eval_puzzle_prefix(negative_carry)
    current_grid = torch.full(
        (positive_batch["inputs"].shape[0], num_positions),
        mask_token_id,
        device=positive_batch["inputs"].device,
        dtype=positive_batch["inputs"].dtype,
    )
    positive_logits: list[torch.Tensor] = []
    negative_logits: list[torch.Tensor] = []
    selected_tokens: list[torch.Tensor] = []
    selected_inputs: list[torch.Tensor] = []
    selected_labels: list[torch.Tensor] = []
    action_counts: list[int] = []
    allowed_vocab = torch.arange(
        int(base.config.vocab_size), device=current_grid.device
    ) != mask_token_id

    for step_index, timestep in enumerate(timesteps):
        positive_new_carry, positive_outputs = base(
            carry=positive_carry, batch=positive_batch
        )
        negative_new_carry, negative_outputs = base(
            carry=negative_carry, batch=negative_batch
        )
        if step_index == len(timesteps) - 1:
            keep_count = num_positions
        else:
            target_mask_count = round(
                float(timestep) / float(train_timesteps) * num_positions
            )
            keep_count = max(
                0, min(num_positions, num_positions - target_mask_count)
            )
        actions = sample_actions(
            positive_outputs["logits"],
            keep_count=keep_count,
            mask_token_id=mask_token_id,
            token_temperature=token_temperature,
            position_temperature=position_temperature,
            generator=generator,
        )
        if step_index in selected_boundaries:
            positions = actions.position_order[:, :keep_count]
            vocab_index = allowed_vocab.nonzero(as_tuple=False).flatten()
            positive_logits.append(
                positive_outputs["logits"]
                .gather(
                    1,
                    positions.unsqueeze(-1).expand(
                        -1, -1, positive_outputs["logits"].shape[-1]
                    ),
                )
                .index_select(-1, vocab_index)
                .to(torch.float32)
            )
            negative_logits.append(
                negative_outputs["logits"]
                .gather(
                    1,
                    positions.unsqueeze(-1).expand(
                        -1, -1, negative_outputs["logits"].shape[-1]
                    ),
                )
                .index_select(-1, vocab_index)
                .to(torch.float32)
            )
            selected_tokens.append(actions.tokens.gather(1, positions))
            selected_inputs.append(positive_batch["inputs"].gather(1, positions))
            selected_labels.append(positive_batch["labels"].gather(1, positions))
            action_counts.append(keep_count)

        next_grid = apply_position_action(
            actions.tokens,
            actions.position_order,
            keep_count=keep_count,
            mask_token_id=mask_token_id,
        )
        outer_timestep, mask_fraction = _drm_rollout_clocks(
            next_grid,
            timestep=int(timestep),
            num_train_timesteps=train_timesteps,
            mask_token_id=mask_token_id,
        )
        positive_embedding = base.core._embed_labels(
            next_grid, positive_carry.task_prefix
        )
        negative_embedding = base.core._embed_labels(
            next_grid, negative_carry.task_prefix
        )
        positive_carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=torch.cat(
                    [
                        positive_prefix,
                        positive_embedding[:, base.core.puzzle_emb_len :, :],
                    ],
                    dim=1,
                ),
                scratchpad_latent=positive_new_carry.recurrent_state.scratchpad_latent,
                outer_timestep=outer_timestep,
                mask_fraction=mask_fraction,
            ),
            step_count=positive_new_carry.step_count,
            is_halted=positive_new_carry.is_halted,
            active_batch=positive_batch,
            task_prefix=positive_carry.task_prefix,
        )
        negative_carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=torch.cat(
                    [
                        negative_prefix,
                        negative_embedding[:, base.core.puzzle_emb_len :, :],
                    ],
                    dim=1,
                ),
                scratchpad_latent=negative_new_carry.recurrent_state.scratchpad_latent,
                outer_timestep=outer_timestep,
                mask_fraction=mask_fraction,
            ),
            step_count=negative_new_carry.step_count,
            is_halted=negative_new_carry.is_halted,
            active_batch=negative_batch,
            task_prefix=negative_carry.task_prefix,
        )
        current_grid = next_grid

    positive = torch.cat(positive_logits, dim=1)
    negative = torch.cat(negative_logits, dim=1)
    valid = torch.ones(positive.shape[:2], device=positive.device, dtype=torch.bool)
    weights, _metrics = guidance_contrastive_token_credit_weights(
        positive,
        negative,
        valid,
        preserve_mean=True,
        top_fraction=gcpo_top_fraction,
        target_mass=gcpo_target_mass,
    )
    return {
        "weights": weights.to("cpu"),
        "forward_kl": _categorical_forward_kl(positive, negative).to("cpu"),
        "selected_tokens": torch.cat(selected_tokens, dim=1).to("cpu"),
        "selected_inputs": torch.cat(selected_inputs, dim=1).to("cpu"),
        "selected_labels": torch.cat(selected_labels, dim=1).to("cpu"),
        "boundary_indices": sorted(selected_boundaries),
        "boundary_action_counts": action_counts,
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
        or args.augmentation_views < 1
        or args.gradient_boundaries < 1
        or args.rollout_inference_steps <= 1
    ):
        raise ValueError("GCPO diagnostic sizes are invalid")
    if not (
        math.isfinite(args.token_temperature)
        and args.token_temperature > 0
        and math.isfinite(args.position_temperature)
        and args.position_temperature > 0
    ):
        raise ValueError("GCPO sampling temperatures must be finite and positive")
    if not (
        math.isfinite(args.gcpo_top_fraction)
        and 0 < args.gcpo_top_fraction < 1
        and math.isfinite(args.gcpo_target_mass)
        and args.gcpo_top_fraction <= args.gcpo_target_mass < 1
    ):
        raise ValueError("GCPO histogram mass calibration is invalid")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 GCPO diagnostic requires CUDA")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(args)
    from dataset.common import PuzzleDatasetMetadata

    metadata = PuzzleDatasetMetadata(
        **json.loads(
            (Path(args.data_path) / "train" / "dataset.json").read_text(
                encoding="utf-8"
            )
        )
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
        "forward_kl": [],
        "selected_tokens": [],
        "selected_inputs": [],
        "selected_labels": [],
    }
    canonical_seen = 0
    eligible_seen = 0
    excluded_single_support = 0
    batch_count = 0
    boundary_indices: list[int] | None = None
    boundary_action_counts: list[int] | None = None
    augmentation_rng = np.random.default_rng(args.seed + 1_000_003)
    for source_batch_index, cpu_batch in enumerate(support_batches):
        canonical_seen += int(cpu_batch["inputs"].shape[0])
        support_counts = cpu_batch["support_mask"].to(torch.bool).sum(dim=1)
        eligible = support_counts >= 2
        excluded_single_support += int((~eligible).sum())
        if not bool(eligible.any()):
            continue
        filtered = {key: value[eligible] for key, value in cpu_batch.items()}
        eligible_seen += int(filtered["inputs"].shape[0])
        augmented = _augment_prompt_views(
            filtered,
            views=args.augmentation_views,
            rng=augmentation_rng,
            mode="full",
        )
        prompt_batch = _to_device(augmented)
        train_state.step = source_batch_index + 1
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        batch_seed = args.seed + 1000 * source_batch_index
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        generator = torch.Generator(device="cuda").manual_seed(batch_seed)
        batch = _collect_batch(
            train_state.model,
            prompt_batch,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=args.gradient_boundaries,
            gcpo_top_fraction=args.gcpo_top_fraction,
            gcpo_target_mass=args.gcpo_target_mass,
            generator=generator,
        )
        for key in collected:
            collected[key].append(batch[key])  # type: ignore[arg-type]
        current_indices = batch["boundary_indices"]
        current_counts = batch["boundary_action_counts"]
        if boundary_indices is None:
            boundary_indices = list(current_indices)  # type: ignore[arg-type]
            boundary_action_counts = list(current_counts)  # type: ignore[arg-type]
        elif boundary_indices != current_indices or boundary_action_counts != current_counts:
            raise RuntimeError("GCPO boundary schedule changed across batches")
        batch_count += 1
        del prompt_batch, batch
        torch.cuda.empty_cache()
        print(
            f"[gcpo] canonical={canonical_seen}/{args.max_prompts} "
            f"eligible={eligible_seen}",
            flush=True,
        )

    if canonical_seen != args.max_prompts:
        raise RuntimeError(
            f"GCPO support coverage mismatch: expected {args.max_prompts}, got {canonical_seen}"
        )
    if eligible_seen <= 0 or boundary_indices is None or boundary_action_counts is None:
        raise RuntimeError("GCPO diagnostic found no eligible support prompts")
    tensors = {key: torch.cat(values) for key, values in collected.items()}
    summary = summarize_gcpo_actions(
        tensors["weights"],
        tensors["forward_kl"],
        tensors["selected_tokens"],
        tensors["selected_inputs"],
        tensors["selected_labels"],
        augmentation_views=args.augmentation_views,
    )
    model_row_forward_calls = (
        eligible_seen
        * args.augmentation_views
        * 2
        * int(config.arch.diffusion_num_inference_steps)
    )
    summary.update(
        {
            "schema_version": 1,
            "status": "complete",
            "protocol": "support-only zero-update GCPO coefficient feasibility gate",
            "source_config": str(Path(args.source_config).resolve()),
            "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
            "data_path": str(Path(args.data_path).resolve()),
            "data_split": "train support pseudo-queries only",
            "query_labels_loaded": False,
            "optimizer_updates": 0,
            "canonical_support_prompt_count": canonical_seen,
            "eligible_support_prompt_count": eligible_seen,
            "excluded_fewer_than_two_supports": excluded_single_support,
            "augmentation_views": args.augmentation_views,
            "augmentation_mode": "dynamic online complete D4/color/translation",
            "positive_condition": "intact within-task support input-output pairs",
            "negative_condition": "cyclic within-task support-output permutation",
            "shared_trajectory": "identical sampled and remasked discrete output grid",
            "independent_recurrent_states": True,
            "rollout_inference_steps": int(config.arch.diffusion_num_inference_steps),
            "gradient_boundaries": len(boundary_indices),
            "boundary_indices": boundary_indices,
            "boundary_action_counts": boundary_action_counts,
            "token_temperature": args.token_temperature,
            "position_temperature": args.position_temperature,
            "divergence_estimator": (
                "exact categorical forward KL over non-MASK DRM vocabulary; "
                "variance-reduced replacement for official sampled-token k3"
            ),
            "histogram_transform": "official GCPO percentile-power normalization",
            "histogram_tie_policy": "average rank",
            "gcpo_top_fraction": args.gcpo_top_fraction,
            "gcpo_target_mass": args.gcpo_target_mass,
            "model_row_forward_calls": model_row_forward_calls,
            "coefficient_construction_uses_terminal_labels": False,
            "support_labels_used_only_posthoc": True,
            "batch_count": batch_count,
        }
    )
    tensor_path = output / "diagnostic_tensors.pt"
    temporary = tensor_path.with_suffix(".pt.tmp")
    torch.save(tensors, temporary)
    os.replace(temporary, tensor_path)
    _atomic_json(output / "summary.json", summary)
    (output / "GCPO_SUPPORT_CREDIT_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
