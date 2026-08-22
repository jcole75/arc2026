#!/usr/bin/env python3
"""Test whether DRM attention predicts safe commitment on support rollouts.

This is a zero-update, support-only diagnostic. ARC query labels are never
loaded. DRM support demonstrations are compressed into task-prefix tokens;
query input and evolving output share grid positions. Accordingly the script
measures prefix/grid/self attention rather than inventing separate input and
output token regions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch
import yaml

from models.attention_diagnostics import attention_region_features
from models.layers import Attention
from models.losses import IGNORE_LABEL_ID
from pretrain import PretrainConfig, _get_base_model, create_dataloader, init_train_state
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    binary_auc,
    deterministic_task_split,
)
from train_drm_rl import _batch_stream


def boundary_bin(index: int, count: int) -> str:
    if count <= 0 or not 0 <= index < count:
        raise ValueError("boundary index is outside the trajectory")
    third = 3 * index / count
    return "early" if third < 1 else "middle" if third < 2 else "late"


class LastAttentionCollector:
    """Retain Q/K from only the final attention invocation in a forward."""

    def __init__(self) -> None:
        self.latest: tuple[torch.Tensor, torch.Tensor, int] | None = None
        self.modules: list[Attention] = []

    def attach(self, model: torch.nn.Module) -> None:
        self.modules = [module for module in model.modules() if isinstance(module, Attention)]
        if not self.modules:
            raise RuntimeError("model contains no Attention modules")
        for module in self.modules:
            module.set_attention_diagnostic_observer(self._observe)

    def _observe(self, query: torch.Tensor, key: torch.Tensor, prefix: int) -> None:
        self.latest = (query, key, prefix)

    def reset(self) -> None:
        self.latest = None

    def consume(self, *, query_chunk_size: int) -> dict[str, torch.Tensor]:
        if self.latest is None:
            raise RuntimeError("forward produced no attention observation")
        query, key, prefix = self.latest
        features = attention_region_features(
            query, key, prefix_tokens=prefix, query_chunk_size=query_chunk_size
        )
        return {name: value[:, prefix:] for name, value in features.items()}

    def close(self) -> None:
        for module in self.modules:
            module.set_attention_diagnostic_observer(None)
        self.modules.clear()
        self.latest = None


def token_features(logits: torch.Tensor, *, mask_token_id: int) -> dict[str, torch.Tensor]:
    clean = logits.to(torch.float32).clone()
    clean[..., mask_token_id] = -torch.inf
    probabilities = torch.softmax(clean, dim=-1)
    top2 = probabilities.topk(2, dim=-1).values
    entropy = -(probabilities.clamp_min(torch.finfo(torch.float32).tiny).log() * probabilities).sum(-1)
    entropy = entropy / math.log(probabilities.shape[-1] - 1)
    return {
        "top_probability": top2[..., 0],
        "margin": top2[..., 0] - top2[..., 1],
        "negative_token_entropy": -entropy,
        "predictions": clean.argmax(dim=-1),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=64)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--query-chunk-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=820248)
    parser.add_argument("--expected-checkpoint-sha256")
    return parser.parse_args()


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
            "run_name": "drm_attention_commitment_diagnostic",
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
            "disable_compile": True,
        }
    )
    arch = raw.setdefault("arch", {})
    arch["diffusion_inference_confidence_masking"] = False
    return PretrainConfig(**raw)


def _append_binary(
    buffers: dict[tuple[str, str, str], dict[str, list[torch.Tensor]]],
    *,
    target: str,
    phase: str,
    scores: dict[str, torch.Tensor],
    labels: torch.Tensor,
    candidates: torch.Tensor,
) -> None:
    if not candidates.any():
        return
    for mode, values in scores.items():
        key = (target, phase, mode)
        buffers[key]["scores"].append(values[candidates].detach().cpu())
        buffers[key]["labels"].append(labels[candidates].detach().cpu())


@torch.inference_mode()
def main() -> None:
    args = _parse_args()
    if args.prompt_batch_size <= 0 or args.prompts <= 0 or args.query_chunk_size <= 0:
        raise ValueError("batch, prompt, and chunk sizes must be positive")
    checkpoint_sha = _sha256(args.load_checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha != args.expected_checkpoint_sha256:
        raise ValueError("attention diagnostic checkpoint SHA-256 mismatch")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = _load_config(args)
    loader, metadata = create_dataloader(
        config, "train", rank=0, world_size=1, test_set_mode=False,
        epochs_per_iter=1, global_batch_size=args.prompt_batch_size,
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.model.requires_grad_(False).eval()
    base_model = _get_base_model(train_state.model)
    timesteps = base_model.get_drm_inference_timesteps()
    task_ids = _task_identifiers(args.data_path)
    _train_ids, held_out_ids = deterministic_task_split(
        task_ids, holdout_fraction=args.holdout_fraction, seed=args.seed
    )
    held_out = set(held_out_ids)
    collector = LastAttentionCollector()
    collector.attach(base_model.core.recurrent_block)
    stream = _batch_stream(loader)
    buffers = defaultdict(lambda: {"scores": [], "labels": []})
    prompts = 0
    attempts = 0
    feature_names = (
        "top_probability", "margin", "negative_token_entropy",
        "support_prefix_mass", "self_mass", "negative_attention_entropy",
    )
    try:
        while prompts < args.prompts:
            attempts += 1
            if attempts > 10_000:
                raise RuntimeError("could not collect held-out attention prompts")
            _set_name, batch, _effective = next(stream)
            batch = _filter_rows(batch, held_out, args.prompts - prompts)
            if batch is None:
                continue
            prompts += int(batch["inputs"].shape[0])
            batch = {key: value.cuda() for key, value in batch.items()}
            carry = base_model.initial_carry(batch)
            puzzle_prefix = base_model.get_drm_eval_puzzle_prefix(carry)
            mask_token_id = int(base_model.config.mask_token_id)
            current_tokens = torch.full_like(batch["inputs"], mask_token_id)
            valid = batch["labels"] != IGNORE_LABEL_ID
            previous = None
            for index, timestep in enumerate(timesteps):
                collector.reset()
                carry, outputs = base_model(carry=carry, batch=batch)
                attention = collector.consume(query_chunk_size=args.query_chunk_size)
                tokens = token_features(outputs["logits"], mask_token_id=mask_token_id)
                scores = {
                    "top_probability": tokens["top_probability"],
                    "margin": tokens["margin"],
                    "negative_token_entropy": tokens["negative_token_entropy"],
                    "support_prefix_mass": attention["support_prefix_mass"],
                    "self_mass": attention["self_mass"],
                    "negative_attention_entropy": -attention["attention_entropy"],
                }
                phase = boundary_bin(index, len(timesteps))
                candidates = valid & current_tokens.eq(mask_token_id)
                correct = tokens["predictions"].eq(batch["labels"])
                _append_binary(
                    buffers, target="correctness", phase=phase,
                    scores=scores, labels=correct, candidates=candidates,
                )
                _append_binary(
                    buffers, target="correctness", phase="all",
                    scores=scores, labels=correct, candidates=candidates,
                )
                if previous is not None:
                    stable = previous["predictions"].eq(tokens["predictions"])
                    _append_binary(
                        buffers, target="next_boundary_stability",
                        phase=previous["phase"], scores=previous["scores"],
                        labels=stable, candidates=previous["candidates"],
                    )
                    _append_binary(
                        buffers, target="next_boundary_stability", phase="all",
                        scores=previous["scores"], labels=stable,
                        candidates=previous["candidates"],
                    )
                previous = {
                    "predictions": tokens["predictions"].clone(),
                    "phase": phase,
                    "scores": scores,
                    "candidates": candidates,
                }
                update_outputs = dict(outputs)
                update_outputs["preds"] = tokens["predictions"]
                carry, current_tokens = base_model.update_drm_eval_carry(
                    carry=carry, preds=update_outputs, timestep=int(timestep),
                    mask_token_id=mask_token_id, puzzle_prefix=puzzle_prefix,
                    current_grid_tokens=current_tokens, decoder_state={},
                    return_grid_tokens=True,
                )
            print(f"[attention-commitment] prompts={prompts}/{args.prompts}", flush=True)
    finally:
        collector.close()

    rows = []
    for (target, phase, mode), values in sorted(buffers.items()):
        labels = torch.cat(values["labels"]).to(torch.bool)
        scores = torch.cat(values["scores"])
        rows.append(
            {
                "target": target,
                "phase": phase,
                "mode": mode,
                "cells": int(labels.numel()),
                "positive_cells": int(labels.sum()),
                "auc": binary_auc(scores, labels),
            }
        )
    by_key = {(r["target"], r["phase"], r["mode"]): r for r in rows}
    comparisons = []
    for target in ("correctness", "next_boundary_stability"):
        for phase in ("early", "middle", "late", "all"):
            available = [by_key.get((target, phase, name)) for name in feature_names]
            available = [row for row in available if row is not None and row["auc"] is not None]
            if not available:
                continue
            confidence = max(
                (row for row in available if row["mode"] in {
                    "top_probability", "margin", "negative_token_entropy"
                }), key=lambda row: row["auc"]
            )
            attention = max(
                (row for row in available if row["mode"] in {
                    "support_prefix_mass", "self_mass", "negative_attention_entropy"
                }), key=lambda row: row["auc"]
            )
            comparisons.append(
                {
                    "target": target, "phase": phase,
                    "best_confidence_mode": confidence["mode"],
                    "best_confidence_auc": confidence["auc"],
                    "best_attention_mode": attention["mode"],
                    "best_attention_auc": attention["auc"],
                    "attention_minus_confidence_auc": attention["auc"] - confidence["auc"],
                }
            )
    summary = {
        "status": "complete",
        "diagnostic": "zero-update support-only attention commitment signal",
        "checkpoint": str(args.load_checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "data_path": str(args.data_path.resolve()),
        "query_labels_loaded": False,
        "support_labels_used_posthoc": True,
        "dynamic_online_augmentation": True,
        "holdout_unit": "whole puzzle identifier/task",
        "held_out_task_identifiers": held_out_ids,
        "prompt_count": prompts,
        "inference_boundaries": len(timesteps),
        "attention_semantics": (
            "support demonstrations are compressed into task-prefix tokens; "
            "query input and evolving output share grid positions"
        ),
        "rows": rows,
        "comparisons": comparisons,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / "ATTENTION_COMMITMENT_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps({"status": "complete", "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
