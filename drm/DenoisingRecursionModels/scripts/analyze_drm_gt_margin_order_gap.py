#!/usr/bin/env python3
"""Measure whether Gt-Margin exposes useful DRM where-to-unmask headroom."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch
import yaml

from models.losses import IGNORE_LABEL_ID
from pretrain import PretrainConfig, _get_base_model, create_dataloader, init_train_state
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    binary_auc,
    deterministic_task_split,
)
from train_drm_rl import _batch_stream


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=64)
    parser.add_argument(
        "--mask-ratios", type=float, nargs="+", default=(0.25, 0.50, 0.75)
    )
    parser.add_argument(
        "--selection-fractions", type=float, nargs="+", default=(0.10, 0.25)
    )
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--minimum-oracle-gap", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=826101)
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
            "run_name": "drm_gt_margin_order_gap",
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


def gt_margin_scores(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask_token_id: int,
) -> dict[str, torch.Tensor]:
    """Return heuristic and gold-token order scores from identical logits."""

    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("order-gap logits and labels must align")
    if not 0 <= mask_token_id < logits.shape[-1]:
        raise ValueError("mask token id is outside the vocabulary")
    clean_logits = logits.to(torch.float32).clone()
    clean_logits[..., mask_token_id] = -torch.inf
    probabilities = torch.softmax(clean_logits, dim=-1)
    top2 = probabilities.topk(k=2, dim=-1).values
    top_probability = top2[..., 0]
    margin = top2[..., 0] - top2[..., 1]
    safe_labels = labels.clamp(min=0, max=probabilities.shape[-1] - 1)
    gold_probability = probabilities.gather(
        -1, safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    competitors = probabilities.clone()
    competitors.scatter_(-1, safe_labels.unsqueeze(-1), -torch.inf)
    gt_margin = gold_probability - competitors.amax(dim=-1)
    predictions = clean_logits.argmax(dim=-1)
    return {
        "top_probability": top_probability,
        "margin": margin,
        "gt_margin": gt_margin,
        "predictions": predictions,
        "correct": predictions.eq(labels),
    }


def select_score_prefix(
    scores: torch.Tensor,
    candidates: torch.Tensor,
    *,
    fraction: float,
) -> torch.Tensor:
    """Select the highest-score fraction independently in every row."""

    if scores.ndim != 2 or candidates.shape != scores.shape:
        raise ValueError("selection scores and candidates must be [batch,cells]")
    if candidates.dtype != torch.bool:
        raise ValueError("selection candidates must be boolean")
    if not 0 < fraction <= 1:
        raise ValueError("selection fraction must be in (0,1]")
    selected = torch.zeros_like(candidates)
    for row in range(scores.shape[0]):
        positions = torch.where(candidates[row])[0]
        if not positions.numel():
            continue
        count = max(1, math.ceil(fraction * int(positions.numel())))
        chosen = positions[
            torch.topk(
                scores[row, positions],
                k=count,
                largest=True,
                sorted=False,
            ).indices
        ]
        selected[row, chosen] = True
    return selected


@torch.no_grad()
def _state_scores(
    base_model,
    batch: dict[str, torch.Tensor],
    *,
    mask_ratio: float,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    labels = batch["labels"]
    valid = labels != IGNORE_LABEL_ID
    corruption = (
        torch.rand(labels.shape, device=labels.device, generator=generator)
        < mask_ratio
    ) & valid
    for row in range(labels.shape[0]):
        if valid[row].any() and not corruption[row].any():
            positions = torch.where(valid[row])[0]
            index = torch.randint(
                positions.numel(), (1,), device=labels.device, generator=generator
            )
            corruption[row, positions[index]] = True
    mask_token_id = int(base_model.config.mask_token_id)
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))
    state_tokens = torch.where(
        corruption,
        torch.full_like(safe_labels, mask_token_id),
        safe_labels,
    )
    initial = base_model.initial_carry(batch)
    train_steps = int(base_model.core.masking_scheduler.num_train_timesteps)
    carry = base_model.initialize_drm_refinement_carry(
        initial,
        state_tokens,
        initial_timestep=max(1, round(mask_ratio * train_steps)),
        mask_token_id=mask_token_id,
    )
    _carry, outputs = base_model(carry=carry, batch=batch)
    return (
        gt_margin_scores(outputs["logits"], labels, mask_token_id=mask_token_id),
        corruption,
        valid,
    )


def main() -> None:
    args = _parse_args()
    if args.prompt_batch_size <= 0 or args.prompts <= 0:
        raise ValueError("order-gap batch and prompt counts must be positive")
    if any(not 0 < value < 1 for value in args.mask_ratios):
        raise ValueError("mask ratios must lie inside (0,1)")
    if any(not 0 < value <= 1 for value in args.selection_fractions):
        raise ValueError("selection fractions must lie in (0,1]")
    if not math.isfinite(args.minimum_oracle_gap) or args.minimum_oracle_gap < 0:
        raise ValueError("minimum oracle gap must be finite and nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _sha256(args.load_checkpoint)
    if (
        args.expected_checkpoint_sha256
        and checkpoint_sha256 != args.expected_checkpoint_sha256
    ):
        raise ValueError("order-gap source checkpoint SHA-256 mismatch")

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
    generator = torch.Generator(device="cuda").manual_seed(args.seed + 10_000_003)

    counters: dict[tuple[str, float, float, str], dict[str, int]] = defaultdict(
        lambda: {"selected": 0, "correct": 0}
    )
    auc_buffers: dict[tuple[str, float, str], dict[str, list[torch.Tensor]]] = (
        defaultdict(lambda: {"scores": [], "correct": []})
    )
    prompts = 0
    attempts = 0
    while prompts < args.prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect held-out order-gap prompts")
        _set_name, batch, _effective = next(stream)
        batch = _filter_rows(batch, held_out, args.prompts - prompts)
        if batch is None:
            continue
        prompts += int(batch["inputs"].shape[0])
        batch = {key: value.cuda() for key, value in batch.items()}
        for mask_ratio in args.mask_ratios:
            scores, corruption, valid = _state_scores(
                base_model,
                batch,
                mask_ratio=mask_ratio,
                generator=generator,
            )
            labels = batch["labels"]
            structural = corruption & valid & (
                labels.ne(0) | scores["predictions"].ne(0)
            )
            strata = {"all": corruption & valid, "structural": structural}
            random_scores = torch.rand(
                labels.shape, device=labels.device, generator=generator
            )
            order_scores = {
                "random": random_scores,
                "top_probability": scores["top_probability"],
                "margin": scores["margin"],
                "gt_margin": scores["gt_margin"],
            }
            for stratum, candidates in strata.items():
                for mode, values in order_scores.items():
                    if mode != "random" and candidates.any():
                        key = (stratum, float(mask_ratio), mode)
                        auc_buffers[key]["scores"].append(values[candidates].cpu())
                        auc_buffers[key]["correct"].append(
                            scores["correct"][candidates].cpu()
                        )
                    for fraction in args.selection_fractions:
                        selected = select_score_prefix(
                            values,
                            candidates,
                            fraction=fraction,
                        )
                        key = (stratum, float(mask_ratio), float(fraction), mode)
                        counters[key]["selected"] += int(selected.sum())
                        counters[key]["correct"] += int(
                            (selected & scores["correct"]).sum()
                        )
        print(f"[gt-margin-gap] prompts={prompts}/{args.prompts}", flush=True)

    rows = []
    for (stratum, mask_ratio, fraction, mode), values in sorted(counters.items()):
        selected = values["selected"]
        rows.append(
            {
                "stratum": stratum,
                "mask_ratio": mask_ratio,
                "selection_fraction": fraction,
                "mode": mode,
                "selected_cells": selected,
                "correct_cells": values["correct"],
                "commit_precision": values["correct"] / selected if selected else None,
            }
        )
    auc_rows = []
    for (stratum, mask_ratio, mode), values in sorted(auc_buffers.items()):
        combined_scores = torch.cat(values["scores"])
        combined_correct = torch.cat(values["correct"])
        auc_rows.append(
            {
                "stratum": stratum,
                "mask_ratio": mask_ratio,
                "mode": mode,
                "cells": int(combined_correct.numel()),
                "correct_cells": int(combined_correct.sum()),
                "correctness_auc": binary_auc(combined_scores, combined_correct),
            }
        )

    early = [
        row
        for row in rows
        if row["stratum"] == "structural"
        and row["mask_ratio"] >= 0.50
        and row["selection_fraction"] <= 0.25
        and row["selected_cells"] >= 1
    ]
    gaps = []
    for mask_ratio in sorted({row["mask_ratio"] for row in early}):
        for fraction in sorted({row["selection_fraction"] for row in early}):
            group = [
                row
                for row in early
                if row["mask_ratio"] == mask_ratio
                and row["selection_fraction"] == fraction
            ]
            by_mode = {row["mode"]: row for row in group}
            if not {"top_probability", "margin", "gt_margin"} <= set(by_mode):
                continue
            heuristic = max(
                by_mode["top_probability"]["commit_precision"],
                by_mode["margin"]["commit_precision"],
            )
            gaps.append(by_mode["gt_margin"]["commit_precision"] - heuristic)
    mean_gap = sum(gaps) / len(gaps) if gaps else None
    selected_structural = sum(
        row["selected_cells"]
        for row in early
        if row["mode"] == "gt_margin"
    )
    passed = bool(
        mean_gap is not None
        and mean_gap >= args.minimum_oracle_gap
        and selected_structural >= 200
    )
    protocol = {
        "paper": "https://arxiv.org/abs/2602.09501",
        "diagnostic": "Gt-Margin oracle ordering headroom at fixed token logits",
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
        "mask_ratios": list(args.mask_ratios),
        "selection_fractions": list(args.selection_fractions),
        "drm_parameter_updates": 0,
        "oracle_scores_deployable": False,
    }
    summary = {
        "protocol": protocol,
        "rows": rows,
        "auc_rows": auc_rows,
        "oracle_gate": {
            "passed": passed,
            "mean_structural_early_commit_precision_gap": mean_gap,
            "minimum_gap": args.minimum_oracle_gap,
            "gt_margin_selected_structural_cells": selected_structural,
            "criterion": (
                "mean Gt-Margin precision advantage >= minimum gap over the "
                "best top-probability/margin heuristic on structural cells at "
                "mask ratios >=0.5 and selected fractions <=0.25, with >=200 "
                "oracle-selected cells"
            ),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / ("GT_MARGIN_ORACLE_GAP_PRESENT" if passed else "GT_MARGIN_ORACLE_GAP_REJECTED")).touch()
    (args.output_dir / "GT_MARGIN_ORDER_GAP_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
