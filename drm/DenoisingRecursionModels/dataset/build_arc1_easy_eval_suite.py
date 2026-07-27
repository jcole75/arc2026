#!/usr/bin/env python3
"""Build a small, query-blind ARC-AGI-1 training-task development suite.

Tasks are selected using demonstrations and query inputs only. Query solutions
are joined only after selection, so changing held-out answers cannot influence
which tasks enter the suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset
from dataset.build_arc_eval_suite import _validate_pair


SELECTION_VERSIONS = {
    "easy": "arc1-query-blind-easy-v1",
    "smallest": "arc1-query-blind-smallest-v1",
}


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _d4_views(grid: list[list[int]]) -> list[np.ndarray]:
    array = np.asarray(grid, dtype=np.uint8)
    views: list[np.ndarray] = []
    for rotation in range(4):
        rotated = np.rot90(array, rotation)
        views.extend((rotated, np.fliplr(rotated)))
    return views


def _demo_is_exact_d4(example: dict[str, Any]) -> bool:
    output = np.asarray(example["output"], dtype=np.uint8)
    return any(np.array_equal(output, view) for view in _d4_views(example["input"]))


def query_blind_task_stats(task_id: str, challenge: dict[str, Any]) -> dict[str, Any]:
    """Return selection statistics without consulting the query output."""
    demonstrations = challenge.get("train", [])
    queries = challenge.get("test", [])
    if not demonstrations or not queries:
        raise ValueError(f"{task_id} must contain demonstrations and queries")

    grids: list[list[list[int]]] = []
    for example in demonstrations:
        grids.extend((example["input"], example["output"]))
    grids.extend(example["input"] for example in queries)

    arrays = [np.asarray(grid, dtype=np.uint8) for grid in grids]
    if any(array.ndim != 2 for array in arrays):
        raise ValueError(f"{task_id} contains a non-2D grid")
    shapes = [array.shape for array in arrays]
    colors = sorted({int(value) for array in arrays for value in array.flat})
    exact_d4 = all(_demo_is_exact_d4(example) for example in demonstrations)
    same_shape = all(
        np.asarray(example["input"]).shape == np.asarray(example["output"]).shape
        for example in demonstrations
    )
    rule_class = 0 if exact_d4 else 1 if same_shape else 2

    return {
        "task_id": task_id,
        "rule_class": rule_class,
        "all_demonstrations_exact_d4": exact_d4,
        "all_demonstrations_same_shape": same_shape,
        "max_grid_side": max(max(shape) for shape in shapes),
        "max_grid_area": max(rows * columns for rows, columns in shapes),
        "total_visible_cells": sum(rows * columns for rows, columns in shapes),
        "visible_color_count": len(colors),
        "support_pairs": len(demonstrations),
        "query_inputs": len(queries),
    }


def selection_key(
    stats: dict[str, Any],
    *,
    selection_mode: str = "easy",
) -> tuple[Any, ...]:
    if selection_mode == "easy":
        return (
            stats["rule_class"],
            stats["max_grid_side"],
            stats["max_grid_area"],
            stats["total_visible_cells"],
            stats["visible_color_count"],
            stats["support_pairs"],
            stats["task_id"],
        )
    if selection_mode == "smallest":
        # Rank only by query-blind size/complexity statistics. Rule class is a
        # late tie-breaker so this mode does not quietly turn into the D4-heavy
        # "easy" suite when it is used for tiny-model capacity screens.
        return (
            stats["max_grid_area"],
            stats["total_visible_cells"],
            stats["max_grid_side"],
            stats["visible_color_count"],
            stats["support_pairs"],
            stats["rule_class"],
            stats["task_id"],
        )
    raise ValueError(f"unknown selection mode: {selection_mode}")


def select_query_blind_easy_tasks(
    challenges: dict[str, Any],
    *,
    count: int,
    max_grid_side: int,
    single_query_only: bool,
    offset: int = 0,
    selection_mode: str = "easy",
    excluded_task_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    excluded_task_ids = excluded_task_ids or set()
    candidates = [
        query_blind_task_stats(task_id, challenge)
        for task_id, challenge in challenges.items()
        if task_id not in excluded_task_ids
    ]
    candidates = [
        item
        for item in candidates
        if item["max_grid_side"] <= max_grid_side
        and (not single_query_only or item["query_inputs"] == 1)
    ]
    candidates.sort(
        key=lambda item: selection_key(item, selection_mode=selection_mode)
    )
    if offset < 0:
        raise ValueError("selection offset must be non-negative")
    if len(candidates) < offset + count:
        raise ValueError(
            f"selection requested tasks [{offset}, {offset + count}) but only "
            f"{len(candidates)} "
            f"meet max_grid_side={max_grid_side} single_query_only={single_query_only}"
        )
    return candidates[offset:offset + count]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-count", type=_positive_int, default=24)
    parser.add_argument("--selection-offset", type=_nonnegative_int, default=0)
    parser.add_argument("--max-grid-side", type=_positive_int, default=10)
    parser.add_argument(
        "--single-query-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--cohort-prefix", default="arc1_easy")
    parser.add_argument(
        "--selection-mode",
        choices=tuple(SELECTION_VERSIONS),
        default="easy",
        help="Rank D4-like easy tasks first or rank strictly by visible grid size.",
    )
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--num-aug", type=_nonnegative_int, default=32)
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="Exclude task IDs selected by a prior query-blind suite manifest.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    challenge_path = args.challenges.resolve()
    solution_path = args.solutions.resolve()
    challenges = _read_json(challenge_path)
    exclusion_manifests = [path.resolve() for path in args.exclude_manifest]
    excluded_task_ids: set[str] = set()
    for manifest_path in exclusion_manifests:
        manifest = _read_json(manifest_path)
        if manifest.get("selection_is_query_solution_blind") is not True:
            raise ValueError(
                f"exclusion manifest is not query-solution-blind: {manifest_path}"
            )
        selected = manifest.get("selected_task_ids")
        if not isinstance(selected, list) or not all(
            isinstance(task_id, str) for task_id in selected
        ):
            raise ValueError(
                f"exclusion manifest has invalid selected_task_ids: {manifest_path}"
            )
        excluded_task_ids.update(selected)

    selected_stats = select_query_blind_easy_tasks(
        challenges,
        count=args.task_count,
        max_grid_side=args.max_grid_side,
        single_query_only=args.single_query_only,
        offset=args.selection_offset,
        selection_mode=args.selection_mode,
        excluded_task_ids=excluded_task_ids,
    )
    selected_ids = [item["task_id"] for item in selected_stats]

    # Solutions are intentionally loaded only after task selection is final.
    solutions = _read_json(solution_path)
    _validate_pair(challenges, solutions, "arc1_training")
    selected_challenges = {task_id: challenges[task_id] for task_id in selected_ids}
    selected_solutions = {task_id: solutions[task_id] for task_id in selected_ids}
    _validate_pair(selected_challenges, selected_solutions, "arc1_easy")

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists; pass --overwrite to rebuild")
        shutil.rmtree(output_dir)
    source_dir = output_dir / "source"
    source_dir.mkdir(parents=True)

    raw_challenges_path = source_dir / "selected_arc1_training_challenges.json"
    raw_solutions_path = source_dir / "selected_arc1_training_solutions.json"
    raw_challenges_path.write_text(
        json.dumps(selected_challenges, sort_keys=True) + "\n", encoding="utf-8"
    )
    raw_solutions_path.write_text(
        json.dumps(selected_solutions, sort_keys=True) + "\n", encoding="utf-8"
    )

    prefixed_challenges = {
        f"{args.cohort_prefix}::{task_id}": value
        for task_id, value in selected_challenges.items()
    }
    prefixed_solutions = {
        f"{args.cohort_prefix}::{task_id}": value
        for task_id, value in selected_solutions.items()
    }
    conversion_prefix = source_dir / "arc1_easy"
    Path(f"{conversion_prefix}_evaluation_challenges.json").write_text(
        json.dumps(prefixed_challenges, sort_keys=True) + "\n", encoding="utf-8"
    )
    Path(f"{conversion_prefix}_evaluation_solutions.json").write_text(
        json.dumps(prefixed_solutions, sort_keys=True) + "\n", encoding="utf-8"
    )

    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(conversion_prefix),
            output_dir=str(output_dir),
            subsets=["evaluation"],
            test_set_name="evaluation",
            seed=args.seed,
            num_aug=args.num_aug,
        )
    )

    manifest = {
        "version": SELECTION_VERSIONS[args.selection_mode],
        "selection_mode": args.selection_mode,
        "selection_is_query_solution_blind": True,
        "selection_features": [
            "demonstration input/output grids",
            "query input grids",
        ],
        "selection_excludes": ["query output grids"],
        "seed": args.seed,
        "num_aug": args.num_aug,
        "cohort_prefix": args.cohort_prefix,
        "task_count": len(selected_ids),
        "selection_offset": args.selection_offset,
        "selection_exclusion_manifests": [
            str(path) for path in exclusion_manifests
        ],
        "excluded_task_ids": sorted(excluded_task_ids),
        "max_grid_side": args.max_grid_side,
        "single_query_only": args.single_query_only,
        "selected_task_ids": selected_ids,
        "selected_task_stats": selected_stats,
        "support_pairs": sum(
            len(selected_challenges[task_id]["train"]) for task_id in selected_ids
        ),
        "query_outputs": sum(
            len(selected_challenges[task_id]["test"]) for task_id in selected_ids
        ),
        "sources": {
            "challenges": {
                "path": str(challenge_path),
                "sha256": _sha256(challenge_path),
            },
            "solutions": {
                "path": str(solution_path),
                "sha256": _sha256(solution_path),
                "used_for_selection": False,
            },
        },
    }
    (output_dir / "easy_suite_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
