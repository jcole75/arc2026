#!/usr/bin/env python3
"""Create deterministic, label-free paired ARC evaluation panels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


BALANCE_WEIGHTS = {
    "test_queries": 3.0,
    "visible_cells": 2.0,
    "train_pairs": 1.0,
    "distinct_colors": 0.5,
    "max_grid_cells": 0.5,
}


def _grid_stats(grid: Any) -> tuple[int, int, int, set[int]]:
    if not isinstance(grid, list) or not grid:
        return 0, 0, 0, set()
    rows = [row for row in grid if isinstance(row, list)]
    height = len(rows)
    width = max((len(row) for row in rows), default=0)
    cells = sum(len(row) for row in rows)
    colors = {int(value) for row in rows for value in row if isinstance(value, int)}
    return height, width, cells, colors


def task_features(task_id: str, challenge: dict[str, Any]) -> dict[str, int | str]:
    train = challenge.get("train") or []
    test = challenge.get("test") or []
    for index, row in enumerate(test):
        if isinstance(row, dict) and "output" in row:
            raise ValueError(f"{task_id} test[{index}] exposes an output label")

    grids: list[Any] = []
    for pair in train:
        if isinstance(pair, dict):
            grids.extend((pair.get("input"), pair.get("output")))
    for query in test:
        if isinstance(query, dict):
            grids.append(query.get("input"))

    visible_cells = 0
    max_grid_cells = 0
    colors: set[int] = set()
    for grid in grids:
        _height, _width, cells, grid_colors = _grid_stats(grid)
        visible_cells += cells
        max_grid_cells = max(max_grid_cells, cells)
        colors.update(grid_colors)
    return {
        "task_id": task_id,
        "train_pairs": len(train),
        "test_queries": len(test),
        "visible_cells": visible_cells,
        "max_grid_cells": max_grid_cells,
        "distinct_colors": len(colors),
    }


def _feature_totals(rows: list[dict[str, int | str]]) -> dict[str, int]:
    return {
        key: sum(int(row[key]) for row in rows)
        for key in BALANCE_WEIGHTS
    }


def _balance_loss(
    dev_rows: list[dict[str, int | str]],
    confirm_rows: list[dict[str, int | str]],
    full_totals: dict[str, int],
) -> float:
    dev_totals = _feature_totals(dev_rows)
    confirm_totals = _feature_totals(confirm_rows)
    return sum(
        BALANCE_WEIGHTS[key]
        * abs(dev_totals[key] - confirm_totals[key])
        / max(1, full_totals[key])
        for key in BALANCE_WEIGHTS
    )


def split_panels(
    challenges: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str], list[dict[str, Any]], dict[str, dict[str, int | str]]]:
    if not challenges or len(challenges) % 2:
        raise ValueError("paired panels require a non-empty even task count")
    features = {
        task_id: task_features(task_id, challenge)
        for task_id, challenge in challenges.items()
    }
    ranked = sorted(
        features.values(),
        key=lambda row: (
            -int(row["visible_cells"]),
            -int(row["test_queries"]),
            -int(row["train_pairs"]),
            -int(row["distinct_colors"]),
            -int(row["max_grid_cells"]),
            str(row["task_id"]),
        ),
    )
    full_totals = _feature_totals(ranked)
    dev_rows: list[dict[str, int | str]] = []
    confirm_rows: list[dict[str, int | str]] = []
    pair_rows: list[dict[str, Any]] = []
    for offset in range(0, len(ranked), 2):
        first, second = ranked[offset : offset + 2]
        forward_loss = _balance_loss(
            [*dev_rows, first], [*confirm_rows, second], full_totals
        )
        reverse_loss = _balance_loss(
            [*dev_rows, second], [*confirm_rows, first], full_totals
        )
        if forward_loss < reverse_loss or (
            forward_loss == reverse_loss
            and str(first["task_id"]) < str(second["task_id"])
        ):
            dev_row, confirm_row = first, second
        else:
            dev_row, confirm_row = second, first
        dev_rows.append(dev_row)
        confirm_rows.append(confirm_row)
        pair_rows.append(
            {
                "rank_pair": offset // 2 + 1,
                "dev_task_id": dev_row["task_id"],
                "confirm_task_id": confirm_row["task_id"],
                "pair_task_ids": sorted((str(first["task_id"]), str(second["task_id"]))),
            }
        )
    return (
        sorted(str(row["task_id"]) for row in dev_rows),
        sorted(str(row["task_id"]) for row in confirm_rows),
        pair_rows,
        features,
    )


def build_manifest(challenges_path: Path) -> dict[str, Any]:
    raw = challenges_path.read_bytes()
    challenges = json.loads(raw)
    if not isinstance(challenges, dict):
        raise ValueError("challenges must be a task mapping")
    dev_ids, confirm_ids, rank_pairs, features = split_panels(challenges)

    def panel_totals(task_ids: list[str]) -> dict[str, int]:
        totals = _feature_totals([features[task_id] for task_id in task_ids])
        return {"tasks": len(task_ids), **totals}

    return {
        "format_version": 1,
        "protocol": "arc2-label-free-paired-panels-v1",
        "selection_contract": (
            "Deterministic paired split using only training grids and test inputs. "
            "No test output or solution file is read. Tune on dev15, validate a "
            "promising single-factor change on confirm15, then run full holdout30."
        ),
        "source": {
            "path": str(challenges_path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "task_count": len(challenges),
        },
        "balance_weights": BALANCE_WEIGHTS,
        "dev_task_ids": dev_ids,
        "confirm_task_ids": confirm_ids,
        "panel_totals": {
            "dev": panel_totals(dev_ids),
            "confirm": panel_totals(confirm_ids),
        },
        "rank_pairs": rank_pairs,
        "task_features": {task_id: features[task_id] for task_id in sorted(features)},
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--challenges",
        type=Path,
        default=root
        / "dist/kaggle-datasets/arc2-holdout30-drm-test"
        / "arc-agi-2_evaluation_holdout30_challenges.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "docs/experiments/arc2_holdout30_label_free_panels_v1.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_manifest(args.challenges)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"wrote {args.output}: "
        f"dev={len(manifest['dev_task_ids'])} "
        f"confirm={len(manifest['confirm_task_ids'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
