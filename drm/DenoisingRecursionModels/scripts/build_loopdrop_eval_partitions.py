#!/usr/bin/env python3
"""Partition ARC augmentation views into disjoint loop-drop ensemble folds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np


ARRAY_FIELDS = ("inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_split(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, destination / path.name)


def _partition_test_split(source: Path, destination: Path, selected: list[list[int]]) -> None:
    inputs = np.load(source / "all__inputs.npy", mmap_mode="r")
    labels = np.load(source / "all__labels.npy", mmap_mode="r")
    identifiers = np.load(source / "all__puzzle_identifiers.npy")
    puzzle_indices = np.load(source / "all__puzzle_indices.npy")

    chosen_puzzles = [puzzle for group in selected for puzzle in group]
    output_inputs = []
    output_labels = []
    output_identifiers = []
    output_puzzle_indices = [0]
    output_group_indices = [0]
    for group in selected:
        for puzzle in group:
            start = int(puzzle_indices[puzzle])
            end = int(puzzle_indices[puzzle + 1])
            output_inputs.append(np.asarray(inputs[start:end]))
            output_labels.append(np.asarray(labels[start:end]))
            output_identifiers.append(int(identifiers[puzzle]))
            output_puzzle_indices.append(output_puzzle_indices[-1] + end - start)
        output_group_indices.append(output_group_indices[-1] + len(group))

    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "all__inputs.npy", np.concatenate(output_inputs, axis=0))
    np.save(destination / "all__labels.npy", np.concatenate(output_labels, axis=0))
    np.save(
        destination / "all__puzzle_identifiers.npy",
        np.asarray(output_identifiers, dtype=identifiers.dtype),
    )
    np.save(
        destination / "all__puzzle_indices.npy",
        np.asarray(output_puzzle_indices, dtype=puzzle_indices.dtype),
    )
    source_group_indices = np.load(source / "all__group_indices.npy")
    np.save(
        destination / "all__group_indices.npy",
        np.asarray(output_group_indices, dtype=source_group_indices.dtype),
    )

    metadata = _read_json(source / "dataset.json")
    metadata["total_puzzles"] = len(chosen_puzzles)
    metadata["total_groups"] = len(selected)
    metadata["mean_puzzle_examples"] = len(output_inputs) and (
        output_puzzle_indices[-1] / len(chosen_puzzles)
    )
    (destination / "dataset.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate(root: Path, folds: int, augmented_views: int) -> bool:
    manifest_path = root / "partition_manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = _read_json(manifest_path)
    if (
        manifest.get("folds") != folds
        or manifest.get("total_views_per_task") != augmented_views + 1
    ):
        return False
    return all(
        all((root / f"fold_{fold}" / split / "dataset.json").is_file() for split in ("train", "test"))
        for fold in range(folds)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--augmented-views", type=int, default=32)
    args = parser.parse_args()
    source = args.source.resolve()
    output_root = args.output_root.resolve()
    if args.folds < 2:
        raise ValueError("--folds must be at least two")
    if not 1 <= args.augmented_views <= 32:
        raise ValueError("--augmented-views must be between 1 and 32")
    if _validate(output_root, args.folds, args.augmented_views):
        print(f"Reusing validated partitions: {output_root}")
        return 0
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite incomplete partition root: {output_root}")

    identifiers = json.loads((source / "identifiers.json").read_text(encoding="utf-8"))
    puzzle_identifiers = np.load(source / "test" / "all__puzzle_identifiers.npy")
    group_indices = np.load(source / "test" / "all__group_indices.npy")
    selections: list[list[list[int]]] = [[] for _ in range(args.folds)]
    selection_names: list[list[list[str]]] = [[] for _ in range(args.folds)]
    for group_index in range(len(group_indices) - 1):
        start = int(group_indices[group_index])
        end = int(group_indices[group_index + 1])
        puzzles = list(range(start, end))
        names = [identifiers[int(puzzle_identifiers[puzzle])] for puzzle in puzzles]
        originals = [index for index, name in enumerate(names) if "|||" not in name]
        all_augmented = [index for index, name in enumerate(names) if "|||" in name]
        if len(originals) != 1 or len(all_augmented) != 32:
            raise ValueError(
                f"group {group_index} must contain one original and 32 augmented views"
            )
        augmented = all_augmented[: args.augmented_views]
        for fold in range(args.folds):
            local_indices = [index for offset, index in enumerate(augmented) if offset % args.folds == fold]
            if fold == 0:
                local_indices.insert(0, originals[0])
            selected_puzzles = [puzzles[index] for index in local_indices]
            selections[fold].append(selected_puzzles)
            selection_names[fold].append([names[index] for index in local_indices])

    temporary_root = output_root.with_name(f".{output_root.name}.tmp-{os.getpid()}")
    temporary_root.mkdir(parents=True)
    try:
        for fold in range(args.folds):
            fold_root = temporary_root / f"fold_{fold}"
            _copy_split(source / "train", fold_root / "train")
            _partition_test_split(source / "test", fold_root / "test", selections[fold])
            for filename in ("identifiers.json", "test_puzzles.json", "easy_suite_manifest.json"):
                path = source / filename
                if path.is_file():
                    shutil.copy2(path, fold_root / filename)
        manifest = {
            "format_version": 1,
            "source": str(source),
            "folds": args.folds,
            "parent_tasks": len(group_indices) - 1,
            "total_views_per_task": args.augmented_views + 1,
            "views_per_task_by_fold": [len(selection_names[fold][0]) for fold in range(args.folds)],
            "view_names_by_fold_and_task": selection_names,
        }
        (temporary_root / "partition_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_root, output_root)
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
