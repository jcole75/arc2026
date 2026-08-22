#!/usr/bin/env python3
"""Gate structured leave-out quality scores for completed DRM drafts.

This is a support-only diagnostic inspired by FreeCorrection.  Unlike a
leakage-prone self-conditioned score, every evaluated draft token is hidden
from the model together with its row, column, or local block before its
likelihood is measured.  The script does not update DRM and does not inspect
official query labels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from models.losses import IGNORE_LABEL_ID
from pretrain import PretrainConfig, _get_base_model, create_dataloader, init_train_state
from scripts.analyze_drm_gt_margin_order_gap import (
    gt_margin_scores,
    select_score_prefix,
)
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
    parser.add_argument("--prompts", type=int, default=32)
    parser.add_argument(
        "--selection-fractions", type=float, nargs="+", default=(0.10, 0.25)
    )
    parser.add_argument("--drafts-per-prompt", type=int, default=2)
    parser.add_argument("--token-temperature", type=float, default=0.05)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--group-chunk-size", type=int, default=4)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--minimum-auc-gap", type=float, default=0.02)
    parser.add_argument("--minimum-precision-gap", type=float, default=0.05)
    parser.add_argument("--minimum-candidate-cells", type=int, default=200)
    parser.add_argument("--seed", type=int, default=826102)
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
            "run_name": "drm_group_leaveout_quality",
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


def structured_group_masks(
    *,
    grid_size: int = 30,
    block_size: int = 5,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Return row, column, and non-overlapping block masks over a square grid."""

    if grid_size <= 0 or block_size <= 0 or grid_size % block_size:
        raise ValueError("grid size must be positive and divisible by block size")
    cells = grid_size * grid_size
    rows = torch.zeros((grid_size, cells), dtype=torch.bool, device=device)
    columns = torch.zeros_like(rows)
    for index in range(grid_size):
        rows[index, index * grid_size : (index + 1) * grid_size] = True
        columns[index, index::grid_size] = True
    blocks = []
    for row in range(0, grid_size, block_size):
        for column in range(0, grid_size, block_size):
            mask = torch.zeros(cells, dtype=torch.bool, device=device)
            for offset in range(block_size):
                start = (row + offset) * grid_size + column
                mask[start : start + block_size] = True
            blocks.append(mask)
    return {"row": rows, "column": columns, f"block{block_size}": torch.stack(blocks)}


def _repeat_batch(
    batch: dict[str, torch.Tensor], repeats: int
) -> dict[str, torch.Tensor]:
    batch_size = int(batch["inputs"].shape[0])
    return {
        key: (
            value.repeat_interleave(repeats, dim=0)
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size
            else value
        )
        for key, value in batch.items()
    }


def token_probability(
    logits: torch.Tensor, tokens: torch.Tensor, *, mask_token_id: int
) -> torch.Tensor:
    """Probability assigned to supplied non-MASK tokens."""

    if logits.ndim != 3 or tokens.shape != logits.shape[:2]:
        raise ValueError("logits and tokens must align")
    clean_logits = logits.to(torch.float32).clone()
    clean_logits[..., mask_token_id] = -torch.inf
    safe_tokens = tokens.clamp(min=0, max=clean_logits.shape[-1] - 1)
    return torch.softmax(clean_logits, dim=-1).gather(
        -1, safe_tokens.unsqueeze(-1)
    ).squeeze(-1)


@torch.no_grad()
def _score_state(
    base_model,
    batch: dict[str, torch.Tensor],
    state_tokens: torch.Tensor,
    *,
    initial_timestep: int,
) -> torch.Tensor:
    initial = base_model.initial_carry(batch)
    carry = base_model.initialize_drm_refinement_carry(
        initial,
        state_tokens,
        initial_timestep=initial_timestep,
        mask_token_id=int(base_model.config.mask_token_id),
    )
    _carry, outputs = base_model(carry=carry, batch=batch)
    return outputs["logits"]


@torch.no_grad()
def group_leaveout_probability(
    base_model,
    batch: dict[str, torch.Tensor],
    draft_tokens: torch.Tensor,
    group_masks: torch.Tensor,
    *,
    chunk_size: int,
) -> tuple[torch.Tensor, int]:
    """Score each cell while its entire containing group is masked."""

    if group_masks.ndim != 2 or group_masks.shape[1] != draft_tokens.shape[1]:
        raise ValueError("group masks must have shape [groups,cells]")
    if chunk_size <= 0:
        raise ValueError("group chunk size must be positive")
    coverage = group_masks.to(torch.int32).sum(dim=0)
    if not torch.equal(coverage, torch.ones_like(coverage)):
        raise ValueError("leave-out groups must partition the grid exactly")
    batch_size, cells = draft_tokens.shape
    mask_token_id = int(base_model.config.mask_token_id)
    scheduler_steps = int(base_model.core.masking_scheduler.num_train_timesteps)
    scores = torch.full(
        (batch_size, cells), torch.nan, device=draft_tokens.device, dtype=torch.float32
    )
    forward_calls = 0
    for start in range(0, group_masks.shape[0], chunk_size):
        masks = group_masks[start : start + chunk_size].to(draft_tokens.device)
        count = int(masks.shape[0])
        expanded_masks = masks.repeat(batch_size, 1)
        expanded_draft = draft_tokens.repeat_interleave(count, dim=0)
        states = torch.where(
            expanded_masks,
            torch.full_like(expanded_draft, mask_token_id),
            expanded_draft,
        )
        repeated_batch = _repeat_batch(batch, count)
        masked_fraction = float(masks[0].to(torch.float32).mean())
        timestep = max(1, round(masked_fraction * scheduler_steps))
        logits = _score_state(
            base_model, repeated_batch, states, initial_timestep=timestep
        )
        probabilities = token_probability(
            logits, expanded_draft, mask_token_id=mask_token_id
        ).reshape(batch_size, count, cells)
        expanded_masks = masks.unsqueeze(0).expand(batch_size, -1, -1)
        selected = torch.where(expanded_masks, probabilities, torch.nan)
        chunk_scores = torch.nan_to_num(selected, nan=0.0).sum(dim=1)
        chunk_covered = expanded_masks.any(dim=1)
        scores[chunk_covered] = chunk_scores[chunk_covered]
        forward_calls += 1
    if torch.isnan(scores).any():
        raise RuntimeError("leave-out scoring did not cover every grid cell")
    return scores, forward_calls


def rank_error_counts(
    scores: torch.Tensor,
    correct: torch.Tensor,
    candidates: torch.Tensor,
    *,
    fraction: float,
) -> dict[str, int]:
    """Count errors among the lowest-quality candidate fraction."""

    selected = select_score_prefix(-scores, candidates, fraction=fraction)
    errors = ~correct
    return {
        "selected": int(selected.sum()),
        "errors": int((selected & errors).sum()),
        "candidate_errors": int((candidates & errors).sum()),
    }


def main() -> None:  # noqa: PLR0912, PLR0915
    args = _parse_args()
    if args.prompt_batch_size <= 0 or args.prompts <= 0:
        raise ValueError("batch and prompt counts must be positive")
    if any(not 0 < value <= 1 for value in args.selection_fractions):
        raise ValueError("selection fractions must lie in (0,1]")
    if args.drafts_per_prompt <= 0:
        raise ValueError("drafts per prompt must be positive")
    if args.token_temperature <= 0 or args.position_temperature <= 0:
        raise ValueError("draft sampling temperatures must be positive")
    if args.minimum_candidate_cells <= 0:
        raise ValueError("minimum candidate cells must be positive")
    for value in (args.minimum_auc_gap, args.minimum_precision_gap):
        if not math.isfinite(value) or value < 0:
            raise ValueError("quality gaps must be finite and nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _sha256(args.load_checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha256 != args.expected_checkpoint_sha256:
        raise ValueError("group-leaveout source checkpoint SHA-256 mismatch")

    _training_ids, held_out_ids = deterministic_task_split(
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
    base_model = _get_base_model(train_state.model)
    stream = _batch_stream(loader)
    generator = torch.Generator(device="cuda").manual_seed(args.seed + 10_000_019)
    groups = structured_group_masks(block_size=args.block_size, device="cuda")

    rank_totals: dict[tuple[str, float], dict[str, int]] = defaultdict(
        lambda: {"selected": 0, "errors": 0, "candidate_errors": 0}
    )
    auc_buffers: dict[str, dict[str, list[torch.Tensor]]] = defaultdict(
        lambda: {"scores": [], "correct": []}
    )
    candidate_cells = 0
    forward_calls = 0
    prompts = 0
    attempts = 0
    while prompts < args.prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect held-out leave-out prompts")
        _set_name, batch, _effective = next(stream)
        batch = _filter_rows(batch, held_out, args.prompts - prompts)
        if batch is None:
            continue
        prompts += int(batch["inputs"].shape[0])
        batch = {key: value.cuda() for key, value in batch.items()}
        (
            rollout_batch,
            _records,
            draft,
            _token_log_probs,
            _position_log_probs,
            _entropies,
            _fixed_state,
            _potentials,
            _dopsd,
        ) = generate_rollouts(
            base_model,
            batch,
            group_size=args.drafts_per_prompt,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=1,
            generator=generator,
        )
        forward_calls += len(base_model.get_drm_inference_timesteps())
        labels = rollout_batch["labels"]
        valid = labels != IGNORE_LABEL_ID
        structural = valid & (labels.ne(0) | draft.ne(0))
        correct = draft.eq(labels)
        candidate_cells += int(structural.sum())
        clean_logits = _score_state(
            base_model, rollout_batch, draft, initial_timestep=1
        )
        forward_calls += 1
        self_scores = gt_margin_scores(
            clean_logits,
            labels,
            mask_token_id=int(base_model.config.mask_token_id),
        )
        scores: dict[str, torch.Tensor] = {
            "completed_self_probability": token_probability(
                clean_logits,
                draft,
                mask_token_id=int(base_model.config.mask_token_id),
            ),
            "completed_top_probability": self_scores["top_probability"],
            "completed_margin": self_scores["margin"],
        }
        for name, masks in groups.items():
            values, calls = group_leaveout_probability(
                base_model,
                rollout_batch,
                draft,
                masks,
                chunk_size=args.group_chunk_size,
            )
            scores[f"{name}_leaveout_probability"] = values
            forward_calls += calls
        scores["row_column_min_probability"] = torch.minimum(
            scores["row_leaveout_probability"],
            scores["column_leaveout_probability"],
        )
        for mode, values in scores.items():
            if structural.any():
                auc_buffers[mode]["scores"].append(values[structural].cpu())
                auc_buffers[mode]["correct"].append(correct[structural].cpu())
            for fraction in args.selection_fractions:
                counts = rank_error_counts(
                    values, correct, structural, fraction=fraction
                )
                total = rank_totals[mode, float(fraction)]
                for key, value in counts.items():
                    total[key] += value
        print(
            f"[group-leaveout] prompts={prompts}/{args.prompts} "
            f"forward_calls={forward_calls}",
            flush=True,
        )

    auc_rows = []
    for mode, values in sorted(auc_buffers.items()):
        combined_scores = torch.cat(values["scores"])
        combined_correct = torch.cat(values["correct"])
        auc_rows.append(
            {
                "mode": mode,
                "candidate_cells": int(combined_correct.numel()),
                "correct_cells": int(combined_correct.sum()),
                "correctness_auc": binary_auc(combined_scores, combined_correct),
            }
        )
    rank_rows = []
    for (mode, fraction), values in sorted(rank_totals.items()):
        selected = values["selected"]
        candidate_errors = values["candidate_errors"]
        rank_rows.append(
            {
                "mode": mode,
                "selection_fraction": fraction,
                "selected_cells": selected,
                "selected_errors": values["errors"],
                "candidate_errors": candidate_errors,
                "error_precision": values["errors"] / selected if selected else None,
                "error_recall": (
                    values["errors"] / candidate_errors if candidate_errors else None
                ),
            }
        )

    baseline_modes = {
        "completed_self_probability",
        "completed_top_probability",
        "completed_margin",
    }
    leaveout_modes = {
        row["mode"]
        for row in auc_rows
        if "leaveout" in row["mode"] or row["mode"] == "row_column_min_probability"
    }
    auc_by_mode: dict[str, list[float]] = defaultdict(list)
    for row in auc_rows:
        if row["correctness_auc"] is not None:
            auc_by_mode[row["mode"]].append(row["correctness_auc"])
    mean_auc = {
        mode: sum(values) / len(values) for mode, values in auc_by_mode.items() if values
    }
    best_baseline_mode = max(baseline_modes, key=lambda mode: mean_auc.get(mode, -1.0))
    best_leaveout_mode = max(leaveout_modes, key=lambda mode: mean_auc.get(mode, -1.0))
    auc_gap = mean_auc.get(best_leaveout_mode, -1.0) - mean_auc.get(
        best_baseline_mode, -1.0
    )
    precision_gaps = []
    for fraction in args.selection_fractions:
        subset = {
            row["mode"]: row
            for row in rank_rows
            if row["selection_fraction"] == float(fraction)
        }
        if best_leaveout_mode not in subset:
            continue
        baseline_precision = max(
            subset[mode]["error_precision"]
            for mode in baseline_modes
            if mode in subset and subset[mode]["error_precision"] is not None
        )
        leaveout_precision = subset[best_leaveout_mode]["error_precision"]
        if leaveout_precision is not None:
            precision_gaps.append(leaveout_precision - baseline_precision)
    mean_precision_gap = (
        sum(precision_gaps) / len(precision_gaps) if precision_gaps else None
    )
    passed = bool(
        auc_gap >= args.minimum_auc_gap
        and mean_precision_gap is not None
        and mean_precision_gap >= args.minimum_precision_gap
        and candidate_cells >= args.minimum_candidate_cells
    )
    protocol = {
        "paper": "https://arxiv.org/abs/2602.02927",
        "diagnostic": "structured leave-out approximation to token leave-one-out quality",
        "source_checkpoint": str(args.load_checkpoint.resolve()),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "data_split": "support outputs only",
        "query_labels_loaded": False,
        "holdout_unit": "whole puzzle identifier/task",
        "held_out_task_identifiers": held_out_ids,
        "dynamic_online_augmentation": True,
        "prompt_count": prompts,
        "draft_generation": "native full DRM denoising trajectory",
        "drafts_per_prompt": args.drafts_per_prompt,
        "token_temperature": args.token_temperature,
        "position_temperature": args.position_temperature,
        "selection_fractions": list(args.selection_fractions),
        "group_shapes": {name: list(value.shape) for name, value in groups.items()},
        "model_forward_calls": forward_calls,
        "drm_parameter_updates": 0,
        "query_labels_used_for_selection": False,
        "held_out_support_labels_used_for_metrics_only": True,
        "scores_deployable_after_gate": True,
    }
    summary = {
        "protocol": protocol,
        "auc_rows": auc_rows,
        "rank_rows": rank_rows,
        "gate": {
            "passed": passed,
            "best_baseline_mode": best_baseline_mode,
            "best_leaveout_mode": best_leaveout_mode,
            "mean_baseline_auc": mean_auc.get(best_baseline_mode),
            "mean_leaveout_auc": mean_auc.get(best_leaveout_mode),
            "mean_auc_gap": auc_gap,
            "minimum_auc_gap": args.minimum_auc_gap,
            "mean_bottom_fraction_error_precision_gap": mean_precision_gap,
            "minimum_precision_gap": args.minimum_precision_gap,
            "candidate_cells": candidate_cells,
            "minimum_candidate_cells": args.minimum_candidate_cells,
            "criterion": (
                "best structured leave-out score must beat the best completed-draft "
                "confidence baseline by the AUC and bottom-fraction error-precision "
                "margins with enough held-out structural cells"
            ),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / (
        "GROUP_LEAVEOUT_QUALITY_PRESENT" if passed else "GROUP_LEAVEOUT_QUALITY_REJECTED"
    )).touch()
    (args.output_dir / "GROUP_LEAVEOUT_QUALITY_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
