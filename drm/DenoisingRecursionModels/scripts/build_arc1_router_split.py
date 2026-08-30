#!/usr/bin/env python3
"""Build a query-solution-blind ARC-1 meta-train/held-out router split.

Tasks are stratified by the existing query-blind rule-class metadata, then
ranked by SHA-256 of the task id.  The held-out fraction is therefore stable
and does not depend on model outcomes.  Compiled puzzle arrays retain their
original identifiers and augmentation order; the held-out AIRV32 test rows
remain view-major so every batch-local one-row code roll crosses tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

from scripts.build_arc1_interleaved_eval import (  # noqa: E402
    validate_cross_task_batch_roll,
)


FORMAT_VERSION = 2


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _base_task(identifier: str) -> str:
    return identifier.split("|||", 1)[0].split("::", 1)[-1]


def stratified_hash_split(
    task_stats: Iterable[dict[str, Any]],
    *,
    holdout_fraction: float = 0.4,
    hash_salt: str = "",
) -> tuple[list[str], list[str]]:
    """Split task ids deterministically within query-blind rule classes."""

    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between zero and one")
    by_class: dict[int, list[str]] = {}
    seen: set[str] = set()
    for row in task_stats:
        task_id = str(row["task_id"])
        if task_id in seen:
            raise ValueError(f"duplicate task id in manifest: {task_id}")
        seen.add(task_id)
        by_class.setdefault(int(row["rule_class"]), []).append(task_id)
    if len(seen) < 2:
        raise ValueError("router split requires at least two tasks")

    held_out: set[str] = set()
    for task_ids in by_class.values():
        ranked = sorted(
            task_ids,
            key=lambda task_id: hashlib.sha256(
                f"{hash_salt}\0{task_id}".encode("utf-8")
            ).hexdigest(),
        )
        holdout_count = min(
            len(ranked) - 1,
            max(1, round(len(ranked) * holdout_fraction)),
        )
        held_out.update(ranked[:holdout_count])
    # Preserve the manifest order in both outputs so view-major evaluation and
    # human-readable cohort records remain stable.
    ordered = [str(row["task_id"]) for row in task_stats]
    return (
        [task_id for task_id in ordered if task_id not in held_out],
        [task_id for task_id in ordered if task_id in held_out],
    )


def _subset_array_split(
    source: Path,
    output: Path,
    *,
    selected_tasks: set[str],
) -> dict[str, Any]:
    metadata = _load_json(source / "dataset.json")
    identifiers = _load_json(source.parent / "identifiers.json")
    inputs = np.load(source / "all__inputs.npy", mmap_mode="r")
    labels = np.load(source / "all__labels.npy", mmap_mode="r")
    puzzle_identifiers = np.load(source / "all__puzzle_identifiers.npy")
    puzzle_indices = np.load(source / "all__puzzle_indices.npy")
    group_indices = np.load(source / "all__group_indices.npy")

    selected_inputs: list[np.ndarray] = []
    selected_labels: list[np.ndarray] = []
    selected_identifiers: list[int] = []
    new_puzzle_indices = [0]
    new_group_indices = [0]
    selected_group_tasks: list[str] = []

    for group_index in range(group_indices.size - 1):
        puzzle_start = int(group_indices[group_index])
        puzzle_end = int(group_indices[group_index + 1])
        group_tasks = {
            _base_task(str(identifiers[int(identifier)]))
            for identifier in puzzle_identifiers[puzzle_start:puzzle_end]
        }
        if len(group_tasks) != 1:
            raise ValueError(
                f"compiled group {group_index} mixes ARC tasks: {group_tasks}"
            )
        task_id = next(iter(group_tasks))
        if task_id not in selected_tasks:
            continue
        selected_group_tasks.append(task_id)
        for puzzle_index in range(puzzle_start, puzzle_end):
            example_start = int(puzzle_indices[puzzle_index])
            example_end = int(puzzle_indices[puzzle_index + 1])
            selected_inputs.append(np.asarray(inputs[example_start:example_end]))
            selected_labels.append(np.asarray(labels[example_start:example_end]))
            selected_identifiers.append(int(puzzle_identifiers[puzzle_index]))
            new_puzzle_indices.append(
                new_puzzle_indices[-1] + example_end - example_start
            )
        new_group_indices.append(len(selected_identifiers))

    found = set(selected_group_tasks)
    if found != selected_tasks:
        raise ValueError(
            f"compiled split is missing selected tasks: {sorted(selected_tasks - found)}"
        )
    if not selected_inputs:
        raise ValueError("compiled subset contains no examples")

    output.mkdir(parents=True, exist_ok=False)
    subset_inputs = np.concatenate(selected_inputs, axis=0)
    subset_labels = np.concatenate(selected_labels, axis=0)
    np.save(output / "all__inputs.npy", subset_inputs)
    np.save(output / "all__labels.npy", subset_labels)
    np.save(
        output / "all__puzzle_identifiers.npy",
        np.asarray(selected_identifiers, dtype=puzzle_identifiers.dtype),
    )
    np.save(
        output / "all__puzzle_indices.npy",
        np.asarray(new_puzzle_indices, dtype=puzzle_indices.dtype),
    )
    np.save(
        output / "all__group_indices.npy",
        np.asarray(new_group_indices, dtype=group_indices.dtype),
    )
    metadata["total_groups"] = len(new_group_indices) - 1
    metadata["total_puzzles"] = len(selected_identifiers)
    metadata["mean_puzzle_examples"] = (
        subset_inputs.shape[0] / len(selected_identifiers)
    )
    _write_json(output / "dataset.json", metadata)
    return {
        "examples": int(subset_inputs.shape[0]),
        "puzzles": len(selected_identifiers),
        "groups": len(new_group_indices) - 1,
        "tasks": len(found),
        "ordered_group_tasks": selected_group_tasks,
    }


def _filtered_easy_manifest(
    source: Path,
    selected_tasks: set[str],
) -> dict[str, Any] | None:
    path = source / "easy_suite_manifest.json"
    if not path.is_file():
        return None
    manifest = _load_json(path)
    manifest["selected_task_ids"] = [
        task_id
        for task_id in manifest.get("selected_task_ids", [])
        if task_id in selected_tasks
    ]
    manifest["selected_task_stats"] = [
        row
        for row in manifest.get("selected_task_stats", [])
        if row.get("task_id") in selected_tasks
    ]
    manifest["task_count"] = len(selected_tasks)
    if "query_outputs" in manifest:
        manifest["query_outputs"] = len(selected_tasks)
    if "support_pairs" in manifest:
        manifest["support_pairs"] = sum(
            int(row.get("support_pairs", 0))
            for row in manifest["selected_task_stats"]
        )
    return manifest


def subset_compiled_dataset(
    source: Path,
    output: Path,
    *,
    selected_tasks: Sequence[str],
) -> dict[str, Any]:
    """Copy a compiled ARC dataset while retaining only complete task groups."""

    source = source.resolve()
    output = output.resolve()
    selected = set(selected_tasks)
    if len(selected) != len(selected_tasks) or not selected:
        raise ValueError("selected_tasks must be unique and nonempty")
    if output.exists():
        raise FileExistsError(f"compiled subset output already exists: {output}")
    output.mkdir(parents=True)
    shutil.copy2(source / "identifiers.json", output / "identifiers.json")
    if (source / "source").is_dir():
        shutil.copytree(source / "source", output / "source")

    test_puzzles = _load_json(source / "test_puzzles.json")
    filtered_puzzles = {
        name: puzzle
        for name, puzzle in test_puzzles.items()
        if _base_task(str(name)) in selected
    }
    if {_base_task(name) for name in filtered_puzzles} != selected:
        raise ValueError("test_puzzles does not cover the selected task set")
    _write_json(output / "test_puzzles.json", filtered_puzzles)
    easy_manifest = _filtered_easy_manifest(source, selected)
    if easy_manifest is not None:
        _write_json(output / "easy_suite_manifest.json", easy_manifest)

    split_rows = {
        split: _subset_array_split(
            source / split,
            output / split,
            selected_tasks=selected,
        )
        for split in ("train", "test")
    }
    return {
        "source": str(source),
        "output": str(output),
        "selected_tasks": list(selected_tasks),
        "splits": split_rows,
    }


def _refresh_compiled_metadata(path: Path) -> None:
    """Recompute counts for a previously generated deterministic subset."""

    for split in ("train", "test"):
        split_path = path / split
        metadata_path = split_path / "dataset.json"
        metadata = _load_json(metadata_path)
        puzzle_indices = np.load(split_path / "all__puzzle_indices.npy")
        group_indices = np.load(split_path / "all__group_indices.npy")
        puzzle_count = int(puzzle_indices.size - 1)
        metadata["total_puzzles"] = puzzle_count
        metadata["total_groups"] = int(group_indices.size - 1)
        metadata["mean_puzzle_examples"] = (
            int(puzzle_indices[-1]) / puzzle_count
        )
        _write_json(metadata_path, metadata)


def build_router_split(
    train_source: Path,
    eval_source: Path,
    train_output: Path,
    eval_output: Path,
    *,
    holdout_fraction: float = 0.4,
    hash_salt: str = "",
    eval_batch_size: int = 64,
) -> dict[str, Any]:
    """Build meta-train and held-out compiled datasets plus an audit manifest."""

    split_manifest_path = eval_output / "router_split_manifest.json"
    if split_manifest_path.is_file():
        manifest = _load_json(split_manifest_path)
        if (
            manifest.get("train_source") == str(train_source.resolve())
            and manifest.get("eval_source") == str(eval_source.resolve())
            and float(manifest.get("holdout_fraction", -1)) == holdout_fraction
            and str(manifest.get("hash_salt", "")) == hash_salt
            and int(manifest.get("eval_batch_size", -1)) == eval_batch_size
        ):
            _refresh_compiled_metadata(train_output)
            _refresh_compiled_metadata(eval_output)
            return manifest
        raise ValueError("existing router split has a different specification")
    for output in (train_output, eval_output):
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"router split output is not empty: {output}")
        if output.exists():
            output.rmdir()

    source_manifest = _load_json(train_source / "easy_suite_manifest.json")
    train_tasks, heldout_tasks = stratified_hash_split(
        source_manifest["selected_task_stats"],
        holdout_fraction=holdout_fraction,
        hash_salt=hash_salt,
    )
    train_info = subset_compiled_dataset(
        train_source,
        train_output,
        selected_tasks=train_tasks,
    )
    eval_info = subset_compiled_dataset(
        eval_source,
        eval_output,
        selected_tasks=heldout_tasks,
    )

    identifiers = _load_json(eval_output / "identifiers.json")
    eval_puzzle_identifiers = np.load(
        eval_output / "test" / "all__puzzle_identifiers.npy"
    )
    eval_names = [
        _base_task(str(identifiers[int(identifier)]))
        for identifier in eval_puzzle_identifiers
    ]
    validate_cross_task_batch_roll(eval_names, batch_size=eval_batch_size)
    manifest = {
        "format_version": FORMAT_VERSION,
        "selection": (
            "salted SHA-256 rank stratified by query-blind rule_class"
        ),
        "holdout_fraction": holdout_fraction,
        "hash_salt": hash_salt,
        "train_source": str(train_source.resolve()),
        "eval_source": str(eval_source.resolve()),
        "train_output": str(train_output.resolve()),
        "eval_output": str(eval_output.resolve()),
        "eval_batch_size": eval_batch_size,
        "train_tasks": train_tasks,
        "heldout_tasks": heldout_tasks,
        "train": train_info,
        "heldout": eval_info,
        "heldout_cross_task_batch_roll_verified": True,
    }
    _write_json(split_manifest_path, manifest)
    # Keep the same manifest beside the training subset for discoverability.
    _write_json(train_output / "router_split_manifest.json", manifest)
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-source",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug4",
    )
    parser.add_argument(
        "--eval-source",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug32_interleaved",
    )
    parser.add_argument(
        "--train-output",
        type=Path,
        default=ROOT / "data" / "arc1_router_train12_aug4",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        default=ROOT / "data" / "arc1_router_holdout8_aug32_interleaved",
    )
    parser.add_argument("--holdout-fraction", type=float, default=0.4)
    parser.add_argument("--hash-salt", default="")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = build_router_split(
        args.train_source,
        args.eval_source,
        args.train_output,
        args.eval_output,
        holdout_fraction=args.holdout_fraction,
        hash_salt=args.hash_salt,
        eval_batch_size=args.eval_batch_size,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
