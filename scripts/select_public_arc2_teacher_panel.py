#!/usr/bin/env python3
"""Select a deterministic, challenge-only public ARC-2 teacher-generation panel."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


QUOTAS = {
    "same_canvas/train2": 12,
    "same_canvas/train3": 12,
    "same_canvas/train4plus": 10,
    "shape_change/train2": 10,
    "shape_change/train3": 10,
    "shape_change/train4plus": 10,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grid_shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0])


def validate_task(task_id: str, task: dict[str, Any]) -> None:
    if not isinstance(task.get("train"), list) or len(task["train"]) < 2:
        raise ValueError(f"{task_id}: requires at least two training pairs")
    if not isinstance(task.get("test"), list) or not task["test"]:
        raise ValueError(f"{task_id}: requires test inputs")
    for index, row in enumerate(task["train"]):
        if set(row) != {"input", "output"}:
            raise ValueError(f"{task_id}: malformed train pair {index}")
    for index, row in enumerate(task["test"]):
        if set(row) != {"input"}:
            raise ValueError(f"{task_id}: test label present in challenge row {index}")


def task_features(task_id: str, task: dict[str, Any], seed: int) -> dict[str, Any]:
    validate_task(task_id, task)
    train_count = len(task["train"])
    same_canvas = all(
        grid_shape(row["input"]) == grid_shape(row["output"])
        for row in task["train"]
    )
    train_bucket = "train2" if train_count == 2 else "train3" if train_count == 3 else "train4plus"
    grids = []
    for row in task["train"]:
        grids.extend((row["input"], row["output"]))
    grids.extend(row["input"] for row in task["test"])
    total_cells = sum(len(grid) * len(grid[0]) for grid in grids)
    max_dimension = max(max(len(grid), len(grid[0])) for grid in grids)
    colors = len({cell for grid in grids for row in grid for cell in row})
    tie = hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()
    return {
        "task_id": task_id,
        "stratum": f"{'same_canvas' if same_canvas else 'shape_change'}/{train_bucket}",
        "train_pairs": train_count,
        "test_queries": len(task["test"]),
        "total_visible_cells": total_cells,
        "max_dimension": max_dimension,
        "visible_colors": colors,
        "challenge_only_rank": [
            len(task["test"]),
            max_dimension,
            total_cells,
            colors,
            tie,
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-task-id", action="append", default=[])
    parser.add_argument("--seed", type=int, default=20260831)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    challenges = json.loads(args.challenges.read_text())
    excluded = set(args.exclude_task_id)
    if not excluded <= set(challenges):
        raise SystemExit("one or more excluded IDs are absent from public training challenges")

    candidates = [
        task_features(task_id, task, args.seed)
        for task_id, task in sorted(challenges.items())
        if task_id not in excluded
    ]
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for stratum, quota in QUOTAS.items():
        rows = sorted(
            (row for row in candidates if row["stratum"] == stratum),
            key=lambda row: tuple(row["challenge_only_rank"]),
        )
        for row in rows[:quota]:
            selected.append(row)
            selected_ids.add(row["task_id"])
    target = sum(QUOTAS.values())
    if len(selected) < target:
        remaining = sorted(
            (row for row in candidates if row["task_id"] not in selected_ids),
            key=lambda row: tuple(row["challenge_only_rank"]),
        )
        selected.extend(remaining[: target - len(selected)])
    if len(selected) != target or len({row["task_id"] for row in selected}) != target:
        raise SystemExit(f"could not select {target} distinct tasks")
    selected.sort(key=lambda row: row["task_id"])
    payload = {
        "format_version": 1,
        "protocol": "arc2-label-free-paired-panels-v2",
        "role": "Teacher-corpus generation only; deliberately ease-weighted and not an unbiased evaluation panel.",
        "selection": {
            "used_solution_labels": False,
            "used_challenge_train_outputs": False,
            "features": [
                "train pair count",
                "test query count",
                "input/output shape relation on training pairs",
                "visible grid size",
                "visible color count",
            ],
            "rank": "Prefer one-query, smaller visible grids within six shape/train-count strata; SHA-256 tie break.",
            "seed": args.seed,
            "quotas": QUOTAS,
        },
        "source": {
            "path": str(args.challenges.resolve()),
            "sha256": sha256(args.challenges),
            "task_count": len(challenges),
            "public_training_task_count": len(challenges),
        },
        "excluded_task_ids": sorted(excluded),
        "task_count": len(selected),
        "query_count": sum(row["test_queries"] for row in selected),
        "strata": dict(sorted(Counter(row["stratum"] for row in selected).items())),
        "task_ids": [row["task_id"] for row in selected],
        # Runner-compatible key for --task-panel dev.  Keep task_ids as the
        # generic corpus-facing field and assert equality in the launcher.
        "dev_task_ids": [row["task_id"] for row in selected],
        "task_features": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: payload[key] for key in ("task_count", "query_count", "strata")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
