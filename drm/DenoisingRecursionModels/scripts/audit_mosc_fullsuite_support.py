#!/usr/bin/env python3
"""Audit MOSC region/reward contracts on a materialized support-only suite."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.mosc_curriculum import (
    build_masked_output_subproblem,
    grouped_masked_subproblem_advantages,
    masked_region_rewards,
)
from models.losses import IGNORE_LABEL_ID
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


REGION_KINDS = ("cell", "patch", "row", "column", "full")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rectangle_stats(valid: torch.Tensor, grid_size: int) -> dict[str, object]:
    heights: list[int] = []
    widths: list[int] = []
    translated = 0
    for flat in valid:
        grid = flat.reshape(grid_size, grid_size)
        coordinates = torch.nonzero(grid)
        low = coordinates.amin(dim=0)
        high = coordinates.amax(dim=0)
        rectangle = torch.zeros_like(grid)
        rectangle[
            int(low[0]) : int(high[0]) + 1,
            int(low[1]) : int(high[1]) + 1,
        ] = True
        if not torch.equal(rectangle, grid):
            raise ValueError("support labels do not form one rectangular output region")
        heights.append(int(high[0] - low[0] + 1))
        widths.append(int(high[1] - low[1] + 1))
        translated += int(int(low[0]) != 0 or int(low[1]) != 0)
    return {
        "height_min": min(heights),
        "height_max": max(heights),
        "height_mean": float(np.mean(heights)),
        "width_min": min(widths),
        "width_max": max(widths),
        "width_mean": float(np.mean(widths)),
        "translated_row_count": translated,
        "translated_row_fraction": translated / len(heights),
    }


def audit_support_suite(
    dataset_root: Path,
    *,
    seed: int,
    patch_cells: int,
) -> dict[str, object]:
    train_root = dataset_root / "train"
    metadata_path = train_root / "dataset.json"
    labels_path = train_root / "all__labels.npy"
    group_indices_path = train_root / "all__group_indices.npy"
    for path in (metadata_path, labels_path, group_indices_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata = json.loads(metadata_path.read_text())
    grid_size = int(round(int(metadata["seq_len"]) ** 0.5))
    if grid_size * grid_size != int(metadata["seq_len"]):
        raise ValueError("MOSC audit requires a square flattened canvas")
    ignore_label_id = int(metadata["ignore_label_id"])
    mask_token_id = int(metadata["mask_token_id"])
    clean = torch.from_numpy(np.load(labels_path).astype(np.int64, copy=False))
    full_region = clean.ne(ignore_label_id)
    content = clean.ge(2) & clean.lt(mask_token_id)
    eos = full_region & ~content
    if not bool(content.any(dim=1).all()):
        raise ValueError("every support row must have a nonempty output")
    if not bool(clean[eos].eq(1).all()):
        raise ValueError("non-content support actions must be EOS token 1")
    group_indices = np.load(group_indices_path)
    task_count = int(len(group_indices) - 1)

    # Exercise the exact production collator, not a reimplementation of its
    # pad-to-ignore conversion. No test/query file is needed or opened.
    loader = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=seed,
            dataset_paths=[str(dataset_root)],
            global_batch_size=int(clean.shape[0]),
            test_set_mode=False,
            epochs_per_iter=1,
            rank=0,
            num_replicas=1,
        ),
        split="train",
    )
    collated = loader._collate_batch(
        {
            "inputs": clean.numpy().copy(),
            "labels": clean.numpy().copy(),
            "puzzle_identifiers": np.zeros(clean.shape[0], dtype=np.int32),
        }
    )
    collated_full = collated["labels"].ne(IGNORE_LABEL_ID)
    collated_content = collated["labels"].ge(2) & collated["labels"].lt(mask_token_id)
    if not torch.equal(collated["label_padding_mask"], clean.eq(ignore_label_id)):
        raise RuntimeError("production collator padding mask disagrees with disk labels")
    if not torch.equal(collated_full, full_region) or not torch.equal(
        collated_content, content
    ):
        raise RuntimeError("production collator changed MOSC content/EOS geometry")

    region_reports: dict[str, object] = {}
    for kind_index, kind in enumerate(REGION_KINDS):
        subproblem = build_masked_output_subproblem(
            clean,
            content,
            mask_token_id=mask_token_id,
            grid_size=grid_size,
            region_kind=kind,
            patch_cells=patch_cells,
            full_region_mask=full_region,
            generator=torch.Generator().manual_seed(seed + kind_index),
        )
        hidden_counts = subproblem.hidden_mask.sum(dim=1)
        if not bool((subproblem.input_tokens[subproblem.hidden_mask] == mask_token_id).all()):
            raise RuntimeError("hidden support cells were not masked")
        if not torch.equal(
            subproblem.input_tokens[~subproblem.hidden_mask],
            clean[~subproblem.hidden_mask],
        ):
            raise RuntimeError("MOSC changed a revealed or padded cell")
        exact, cell = masked_region_rewards(clean, clean, subproblem.hidden_mask)
        if not bool(exact.eq(1).all() and cell.eq(1).all()):
            raise RuntimeError("clean support outputs failed their own MOSC verifier")

        corrupted = clean.clone()
        first_hidden = subproblem.hidden_mask.to(torch.int64).argmax(dim=1)
        rows = torch.arange(clean.shape[0])
        corrupted[rows, first_hidden] = (corrupted[rows, first_hidden] + 1) % 10 + 1
        corrupt_exact, corrupt_cell = masked_region_rewards(
            corrupted, clean, subproblem.hidden_mask
        )
        expected_cell = 1.0 - hidden_counts.to(torch.float32).reciprocal()
        if not bool(corrupt_exact.eq(0).all()) or not torch.allclose(
            corrupt_cell, expected_cell
        ):
            raise RuntimeError("one-cell corruption failed the hidden-region verifier")

        # Exercise grouping on real masks. Each support subproblem is repeated
        # four times under the same explicit task/view/region key.
        sample_rows = min(32, clean.shape[0])
        repeated_masks = subproblem.hidden_mask[:sample_rows].repeat_interleave(4, dim=0)
        keys = torch.stack(
            [
                torch.arange(sample_rows).repeat_interleave(4),
                torch.zeros(sample_rows * 4, dtype=torch.long),
                torch.full((sample_rows * 4,), kind_index, dtype=torch.long),
                torch.full((sample_rows * 4,), seed + kind_index, dtype=torch.long),
            ],
            dim=1,
        )
        rewards = torch.tensor([0.0, 1.0, 0.0, 1.0]).repeat(sample_rows)
        advantages, active, _ = grouped_masked_subproblem_advantages(
            rewards, repeated_masks, keys, group_size=4
        )
        if not bool(active.all()) or not torch.allclose(
            advantages.reshape(-1, 4).sum(dim=1),
            torch.zeros(sample_rows),
        ):
            raise RuntimeError("real-mask rollout grouping violated centering")

        region_reports[kind] = {
            "hidden_cells_min": int(hidden_counts.min()),
            "hidden_cells_max": int(hidden_counts.max()),
            "hidden_cells_mean": float(hidden_counts.to(torch.float32).mean()),
            "clean_exact_fraction": float(exact.mean()),
            "one_cell_corruption_exact_fraction": float(corrupt_exact.mean()),
            "group_centering_audit_rows": sample_rows * 4,
        }

    return {
        "format_version": 1,
        "status": "passed",
        "dataset_root": str(dataset_root.resolve()),
        "dataset_scope": "train/support split only",
        "query_label_array_opened": False,
        "production_collator_verified": True,
        "model_ignore_label_id": IGNORE_LABEL_ID,
        "support_label_rows": int(clean.shape[0]),
        "task_count": task_count,
        "canvas_grid_size": grid_size,
        "ignore_label_id": ignore_label_id,
        "mask_token_id": mask_token_id,
        "eos_token_id": 1,
        "content_cell_count": int(content.sum()),
        "eos_action_count": int(eos.sum()),
        "seed": seed,
        "patch_cells": patch_cells,
        "source_hashes": {
            "train_dataset_json_sha256": _sha256(metadata_path),
            "train_labels_sha256": _sha256(labels_path),
            "train_group_indices_sha256": _sha256(group_indices_path),
        },
        "output_rectangle_stats": _rectangle_stats(content, grid_size),
        "regions": region_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--patch-cells", type=int, default=4)
    args = parser.parse_args()
    report = audit_support_suite(
        args.dataset_root,
        seed=args.seed,
        patch_cells=args.patch_cells,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
