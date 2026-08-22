#!/usr/bin/env python3
"""Materialize exact per-task AIRV prefixes from one maximum-budget dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _slice_split(source: Path, destination: Path, views_per_group: int) -> None:
    group_indices = np.load(source / "all__group_indices.npy")
    puzzle_indices = np.load(source / "all__puzzle_indices.npy")
    puzzle_identifiers = np.load(source / "all__puzzle_identifiers.npy")
    inputs = np.load(source / "all__inputs.npy")
    labels = np.load(source / "all__labels.npy")

    selected_puzzles: list[int] = []
    new_group_indices = [0]
    for start, stop in zip(group_indices[:-1], group_indices[1:], strict=True):
        count = min(views_per_group, int(stop - start))
        selected_puzzles.extend(range(int(start), int(start) + count))
        new_group_indices.append(len(selected_puzzles))

    selected_examples: list[int] = []
    new_puzzle_indices = [0]
    for puzzle_index in selected_puzzles:
        start = int(puzzle_indices[puzzle_index])
        stop = int(puzzle_indices[puzzle_index + 1])
        selected_examples.extend(range(start, stop))
        new_puzzle_indices.append(len(selected_examples))

    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "all__group_indices.npy", np.asarray(new_group_indices, dtype=group_indices.dtype))
    np.save(destination / "all__puzzle_indices.npy", np.asarray(new_puzzle_indices, dtype=puzzle_indices.dtype))
    np.save(destination / "all__puzzle_identifiers.npy", puzzle_identifiers[selected_puzzles])
    np.save(destination / "all__inputs.npy", inputs[selected_examples])
    np.save(destination / "all__labels.npy", labels[selected_examples])

    metadata = _read_json(source / "dataset.json")
    metadata["total_puzzles"] = len(selected_puzzles)
    metadata["mean_puzzle_examples"] = len(selected_examples) / len(selected_puzzles)
    (destination / "dataset.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def materialize_prefix(source: Path, destination: Path, budget: int) -> dict[str, Any]:
    if budget < 0:
        raise ValueError("AIRV budget must be non-negative")
    manifest = _read_json(source / "submission_dataset_manifest.json")
    maximum = int(manifest["num_aug"])
    if budget > maximum:
        raise ValueError(f"AIRV-{budget} exceeds source AIRV-{maximum}")

    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    for name in ("identifiers.json", "test_puzzles.json"):
        shutil.copy2(source / name, destination / name)
    if (source / "source").is_dir():
        shutil.copytree(source / "source", destination / "source")
    for split in ("train", "test"):
        _slice_split(source / split, destination / split, budget + 1)

    train_meta = _read_json(destination / "train" / "dataset.json")
    test_meta = _read_json(destination / "test" / "dataset.json")
    manifest.update(
        {
            "num_aug": budget,
            "requested_augmentations_per_parent": budget,
            "realized_parent_views": int(train_meta["total_puzzles"]),
            "realized_support_view_examples": round(
                float(train_meta["total_puzzles"])
                * float(train_meta["mean_puzzle_examples"])
            ),
            "realized_query_view_examples": round(
                float(test_meta["total_puzzles"])
                * float(test_meta["mean_puzzle_examples"])
            ),
            "nested_prefix_source": str(source.resolve()),
            "nested_prefix_max_num_aug": maximum,
        }
    )
    (destination / "submission_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    args = parser.parse_args()

    for budget in sorted(set(args.budgets)):
        destination = args.output_root / f"aug{budget}"
        manifest_path = destination / "submission_dataset_manifest.json"
        if manifest_path.is_file():
            existing = _read_json(manifest_path)
            if int(existing.get("num_aug", -1)) != budget:
                raise ValueError(f"existing prefix has wrong budget: {destination}")
            print(f"reusing AIRV-{budget}: {destination}")
            continue
        staging = destination.with_name(destination.name + ".partial")
        if staging.exists():
            shutil.rmtree(staging)
        materialize_prefix(args.source, staging, budget)
        staging.rename(destination)
        print(f"materialized AIRV-{budget}: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
