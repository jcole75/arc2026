#!/usr/bin/env python3
"""Split a grouped DRM ARC dataset into exact, one-parent-task datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


ARRAY_STEMS = (
    "group_indices",
    "puzzle_identifiers",
    "puzzle_indices",
    "inputs",
    "labels",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _task_name(identifier: str) -> str:
    parent = identifier.split("|||", 1)[0]
    return parent.split("::", 1)[-1]


def _slice_split(
    source: Path,
    destination: Path,
    *,
    start: int,
    end: int,
) -> dict[str, int | float]:
    destination.mkdir(parents=True, exist_ok=False)
    arrays = {
        stem: np.load(source / f"all__{stem}.npy", mmap_mode="r")
        for stem in ARRAY_STEMS
    }
    row_start = int(arrays["puzzle_indices"][start])
    row_end = int(arrays["puzzle_indices"][end])
    subset = {
        "group_indices": np.asarray([0, end - start], dtype=np.int32),
        "puzzle_identifiers": np.asarray(
            arrays["puzzle_identifiers"][start:end], dtype=np.int32
        ),
        "puzzle_indices": np.asarray(
            arrays["puzzle_indices"][start : end + 1] - row_start,
            dtype=np.int32,
        ),
        "inputs": np.asarray(arrays["inputs"][row_start:row_end]),
        "labels": np.asarray(arrays["labels"][row_start:row_end]),
    }
    for stem, values in subset.items():
        np.save(destination / f"all__{stem}.npy", values)

    metadata = json.loads((source / "dataset.json").read_text(encoding="utf-8"))
    metadata.update(
        total_groups=1,
        total_puzzles=end - start,
        mean_puzzle_examples=(row_end - row_start) / (end - start),
    )
    (destination / "dataset.json").write_text(
        json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "puzzles": end - start,
        "rows": row_end - row_start,
        "mean_puzzle_examples": (row_end - row_start) / (end - start),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    for split in ("train", "test"):
        if not (source / split / "dataset.json").is_file():
            raise FileNotFoundError(source / split / "dataset.json")

    identifiers = json.loads((source / "identifiers.json").read_text(encoding="utf-8"))
    test_puzzles = json.loads((source / "test_puzzles.json").read_text(encoding="utf-8"))
    train_groups = np.load(source / "train/all__group_indices.npy")
    test_groups = np.load(source / "test/all__group_indices.npy")
    if not np.array_equal(train_groups, test_groups):
        raise ValueError("train/test group boundaries differ")

    output.mkdir(parents=True, exist_ok=False)
    tasks_root = output / "tasks"
    tasks_root.mkdir()
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    train_ids = np.load(source / "train/all__puzzle_identifiers.npy")
    for group_index, (start_value, end_value) in enumerate(
        zip(train_groups[:-1], train_groups[1:], strict=True)
    ):
        start, end = int(start_value), int(end_value)
        group_identifier_ids = train_ids[start:end]
        parents = {_task_name(identifiers[int(value)]) for value in group_identifier_ids}
        if len(parents) != 1:
            raise ValueError(f"group {group_index} mixes parent tasks: {parents}")
        task_id = parents.pop()
        if task_id in seen:
            raise ValueError(f"duplicate parent task {task_id}")
        seen.add(task_id)
        puzzle_key = next(
            (key for key in test_puzzles if key.split("::", 1)[-1] == task_id),
            None,
        )
        if puzzle_key is None:
            raise KeyError(f"missing test-puzzle entry for {task_id}")

        task_root = tasks_root / f"{group_index:02d}_{task_id}"
        task_root.mkdir()
        shutil.copyfile(source / "identifiers.json", task_root / "identifiers.json")
        (task_root / "test_puzzles.json").write_text(
            json.dumps({puzzle_key: test_puzzles[puzzle_key]}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        split_stats = {
            split: _slice_split(
                source / split,
                task_root / split,
                start=start,
                end=end,
            )
            for split in ("train", "test")
        }
        records.append(
            {
                "group_index": group_index,
                "task_id": task_id,
                "puzzle_key": puzzle_key,
                "relative_path": str(task_root.relative_to(output)),
                "puzzle_family_count": end - start,
                "splits": split_stats,
            }
        )

    source_files = [
        source / "identifiers.json",
        source / "test_puzzles.json",
        *(
            source / split / f"all__{stem}.npy"
            for split in ("train", "test")
            for stem in ARRAY_STEMS
        ),
    ]
    manifest = {
        "schema_version": 1,
        "source": str(source),
        "source_sha256": {
            str(path.relative_to(source)): _sha256(path) for path in source_files
        },
        "task_count": len(records),
        "tasks": records,
    }
    (output / "itemwise_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
