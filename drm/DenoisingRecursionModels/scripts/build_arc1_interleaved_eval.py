#!/usr/bin/env python3
"""Interleave ARC augmentation views for a valid cross-task code-roll test.

The standard smallest-20 AIRV32 dataset stores all 33 views of one task
contiguously.  RMA's evaluation code roll acts within a model batch, so a
one-row roll on that layout almost always substitutes another view of the same
task.  This builder keeps every example and identifier unchanged but reorders
test rows view-major: one view from each task, then the next view from each
task.  A batch-local one-row roll therefore always supplies another task's
memory code.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _base_task(identifier: str) -> str:
    return identifier.split("|||", 1)[0]


def interleaving_permutation(
    task_names: Sequence[str],
) -> np.ndarray:
    """Return a stable view-major permutation for task-major rows."""

    if not task_names:
        raise ValueError("task_names must not be empty")
    groups: dict[str, list[int]] = {}
    for index, task_name in enumerate(task_names):
        groups.setdefault(str(task_name), []).append(index)
    view_counts = {len(indices) for indices in groups.values()}
    if len(view_counts) != 1:
        raise ValueError("every ARC task must have the same number of views")
    views = view_counts.pop()
    if views <= 1 or len(groups) <= 1:
        raise ValueError("interleaving requires multiple tasks and views")
    return np.asarray(
        [
            groups[task_name][view]
            for view in range(views)
            for task_name in groups
        ],
        dtype=np.int64,
    )


def validate_cross_task_batch_roll(
    task_names: Sequence[str],
    *,
    batch_size: int,
) -> None:
    """Require every one-row cyclic roll source to be another task."""

    if batch_size <= 1:
        raise ValueError("batch_size must exceed one")
    names = np.asarray(task_names, dtype=object)
    for start in range(0, names.size, batch_size):
        batch = names[start : start + batch_size]
        if batch.size <= 1:
            raise ValueError("a singleton final batch cannot be code-shuffled")
        same_task = batch == np.roll(batch, 1)
        if bool(same_task.any()):
            bad_rows = np.flatnonzero(same_task)[:5].tolist()
            raise ValueError(
                "batch-local code roll retains the same task at rows "
                f"{bad_rows} in batch starting at {start}"
            )


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build_interleaved_eval(
    source: Path,
    output: Path,
    *,
    batch_size: int = 64,
) -> dict:
    source = source.resolve()
    output = output.resolve()
    manifest_path = output / "interleave_manifest.json"
    if manifest_path.is_file():
        manifest = _load_json(manifest_path)
        if (
            manifest.get("source") == str(source)
            and int(manifest.get("batch_size", -1)) == batch_size
        ):
            return manifest
        raise ValueError(f"existing interleaved dataset has another spec: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")

    test_dir = source / "test"
    identifiers = _load_json(source / "identifiers.json")
    puzzle_identifiers = np.load(
        test_dir / "all__puzzle_identifiers.npy"
    )
    task_names = [
        _base_task(str(identifiers[int(identifier)]))
        for identifier in puzzle_identifiers
    ]
    permutation = interleaving_permutation(task_names)
    interleaved_names = [task_names[int(index)] for index in permutation]
    validate_cross_task_batch_roll(
        interleaved_names,
        batch_size=batch_size,
    )

    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "train", output / "train")
    if (source / "source").is_dir():
        shutil.copytree(source / "source", output / "source")
    for name in (
        "identifiers.json",
        "test_puzzles.json",
        "easy_suite_manifest.json",
    ):
        candidate = source / name
        if candidate.is_file():
            shutil.copy2(candidate, output / name)

    output_test = output / "test"
    output_test.mkdir()
    for name in ("all__inputs.npy", "all__labels.npy"):
        values = np.load(test_dir / name)
        if values.shape[0] != permutation.size:
            raise ValueError(f"{name} has the wrong row count")
        np.save(output_test / name, values[permutation])
    np.save(
        output_test / "all__puzzle_identifiers.npy",
        puzzle_identifiers[permutation].astype(np.int32, copy=False),
    )
    row_boundaries = np.arange(permutation.size + 1, dtype=np.int32)
    np.save(output_test / "all__puzzle_indices.npy", row_boundaries)
    np.save(output_test / "all__group_indices.npy", row_boundaries)

    metadata = _load_json(test_dir / "dataset.json")
    metadata["total_groups"] = int(permutation.size)
    metadata["mean_puzzle_examples"] = 1.0
    _write_json(output_test / "dataset.json", metadata)
    manifest = {
        "format_version": 1,
        "source": str(source),
        "output": str(output),
        "batch_size": batch_size,
        "tasks": len(set(task_names)),
        "views_per_task": int(permutation.size // len(set(task_names))),
        "examples": int(permutation.size),
        "order": "view-major stable task order",
        "cross_task_batch_roll_verified": True,
    }
    _write_json(manifest_path, manifest)
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug32",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug32_interleaved",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = build_interleaved_eval(
        args.source,
        args.output,
        batch_size=args.batch_size,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
