#!/usr/bin/env python3
"""Audit whether visible ARC task features predict 27B success and runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def area(grid: list[list[int]]) -> int:
    return len(grid) * len(grid[0]) if grid and grid[0] else 0


def components(grid: list[list[int]]) -> int:
    if not grid or not grid[0]:
        return 0
    height, width = len(grid), len(grid[0])
    seen: set[tuple[int, int]] = set()
    count = 0
    for row in range(height):
        for col in range(width):
            if (row, col) in seen:
                continue
            count += 1
            color = grid[row][col]
            stack = [(row, col)]
            seen.add((row, col))
            while stack:
                current_row, current_col = stack.pop()
                for next_row, next_col in (
                    (current_row - 1, current_col),
                    (current_row + 1, current_col),
                    (current_row, current_col - 1),
                    (current_row, current_col + 1),
                ):
                    if not (0 <= next_row < height and 0 <= next_col < width):
                        continue
                    if (next_row, next_col) in seen or grid[next_row][next_col] != color:
                        continue
                    seen.add((next_row, next_col))
                    stack.append((next_row, next_col))
    return count


def task_features(task: dict[str, Any]) -> dict[str, float]:
    train = task["train"]
    test = task["test"]
    train_inputs = [row["input"] for row in train]
    train_outputs = [row["output"] for row in train]
    test_inputs = [row["input"] for row in test]
    visible = train_inputs + train_outputs + test_inputs
    input_grids = train_inputs + test_inputs
    input_areas = [area(grid) for grid in input_grids]
    output_areas = [area(grid) for grid in train_outputs]
    colors = {cell for grid in visible for row in grid for cell in row}
    compact = json.dumps(task, separators=(",", ":"), sort_keys=True)
    ratios = [
        output_area / input_area
        for input_area, output_area in zip(
            [area(grid) for grid in train_inputs], output_areas, strict=True
        )
        if input_area
    ]
    shape_changes = sum(
        (len(row["input"]), len(row["input"][0]))
        != (len(row["output"]), len(row["output"][0]))
        for row in train
    )
    return {
        "compact_json_chars": float(len(compact)),
        "train_pairs": float(len(train)),
        "test_queries": float(len(test)),
        "visible_cells": float(sum(area(grid) for grid in visible)),
        "mean_input_area": statistics.fmean(input_areas),
        "max_input_area": float(max(input_areas)),
        "mean_train_output_area": statistics.fmean(output_areas),
        "max_train_output_area": float(max(output_areas)),
        "mean_train_output_input_area_ratio": statistics.fmean(ratios),
        "train_shape_change_fraction": shape_changes / len(train),
        "distinct_colors": float(len(colors)),
        "mean_input_color_components": statistics.fmean(components(grid) for grid in input_grids),
    }


def task_seconds(root: Path, task_id: str) -> float:
    payload = load(root / task_id / "records.json")
    rows = payload.get("records", payload) if isinstance(payload, dict) else payload
    return max((float(row.get("seconds") or 0.0) for row in rows), default=0.0)


def ordering_utility(task_ids: list[str], scores: dict[str, float], feature: dict[str, float], reverse: bool) -> float:
    ordered = sorted(task_ids, key=lambda task_id: (feature[task_id], task_id), reverse=reverse)
    total = sum(scores[task_id] for task_id in ordered)
    if total <= 0:
        return 0.0
    cumulative = 0.0
    area_sum = 0.0
    for task_id in ordered:
        cumulative += scores[task_id]
        area_sum += cumulative
    return area_sum / (len(ordered) * total)


def finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def ridge_ordering_audit(
    *,
    dev_ids: list[str],
    confirm_ids: list[str],
    feature_rows: dict[str, dict[str, float]],
    feature_names: list[str],
    scores: dict[str, float],
) -> dict[str, Any]:
    def matrix(task_ids: list[str]) -> list[list[float]]:
        return [[feature_rows[task_id][name] for name in feature_names] for task_id in task_ids]

    x_dev = matrix(dev_ids)
    y_dev = [scores[task_id] for task_id in dev_ids]
    alphas = (0.1, 1.0, 10.0, 100.0, 1000.0)
    candidates = []
    for alpha in alphas:
        predictions = []
        for held_out in range(len(dev_ids)):
            train_x = [row for index, row in enumerate(x_dev) if index != held_out]
            train_y = [value for index, value in enumerate(y_dev) if index != held_out]
            scaler = StandardScaler().fit(train_x)
            model = Ridge(alpha=alpha).fit(scaler.transform(train_x), train_y)
            predictions.append(float(model.predict(scaler.transform([x_dev[held_out]]))[0]))
        mse = statistics.fmean((actual - predicted) ** 2 for actual, predicted in zip(y_dev, predictions, strict=True))
        candidates.append((mse, alpha, predictions))
    mse, alpha, dev_predictions = min(candidates, key=lambda row: (row[0], row[1]))
    scaler = StandardScaler().fit(x_dev)
    model = Ridge(alpha=alpha).fit(scaler.transform(x_dev), y_dev)
    confirm_predictions = model.predict(scaler.transform(matrix(confirm_ids)))
    dev_prediction_map = dict(zip(dev_ids, dev_predictions, strict=True))
    confirm_prediction_map = {
        task_id: float(value) for task_id, value in zip(confirm_ids, confirm_predictions, strict=True)
    }
    return {
        "model": "standardized_ridge",
        "selected_alpha_by_dev_leave_one_out_mse": alpha,
        "dev_leave_one_out_mse": mse,
        "dev_leave_one_out_ordering_utility": ordering_utility(
            dev_ids, scores, dev_prediction_map, True
        ),
        "confirm_ordering_utility": ordering_utility(
            confirm_ids, scores, confirm_prediction_map, True
        ),
        "dev_predictions": dev_prediction_map,
        "confirm_predictions": confirm_prediction_map,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--full30-report", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--production-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    challenges = load(args.challenges)
    report = load(args.full30_report)
    split = load(args.split)
    feature_rows = {task_id: task_features(task) for task_id, task in challenges.items()}
    qwen_rows = {row["task_id"]: row for row in report["production_top2_baseline"]["tasks"]}
    qwen_scores = {task_id: float(row["top2_points"]) for task_id, row in qwen_rows.items()}
    qwen_exact = {task_id: float(row["query_hits_top2"] == row["query_count"]) for task_id, row in qwen_rows.items()}
    llada16_rows = {row["task_id"]: row for row in report["checkpoints"]["16"]["tasks"]}
    llada16_additive = {
        task_id: max(0.0, float(llada16_rows[task_id]["top2_points"]) - qwen_scores[task_id])
        for task_id in qwen_rows
    }
    seconds = {task_id: task_seconds(args.production_root, task_id) for task_id in challenges}
    feature_names = sorted(next(iter(feature_rows.values())))
    all_ids = sorted(challenges)

    correlations: dict[str, Any] = {}
    for name in feature_names:
        values = [feature_rows[task_id][name] for task_id in all_ids]
        correlations[name] = {}
        for target_name, target in (
            ("qwen_points", qwen_scores),
            ("qwen_exact", qwen_exact),
            ("qwen_seconds", seconds),
            ("llada16_additive_points", llada16_additive),
        ):
            result = spearmanr(values, [target[task_id] for task_id in all_ids])
            correlations[name][target_name] = {
                "rho": finite(float(result.statistic)),
                "pvalue": finite(float(result.pvalue)),
            }

    dev_ids = [str(value) for value in split["dev_task_ids"]]
    confirm_ids = [str(value) for value in split["confirm_task_ids"]]
    candidates = []
    for name in feature_names:
        values = {task_id: feature_rows[task_id][name] for task_id in all_ids}
        for reverse in (False, True):
            candidates.append(
                {
                    "feature": name,
                    "direction": "descending" if reverse else "ascending",
                    "dev_ordering_utility": ordering_utility(dev_ids, qwen_scores, values, reverse),
                    "confirm_ordering_utility": ordering_utility(confirm_ids, qwen_scores, values, reverse),
                }
            )
    selected = max(candidates, key=lambda row: (row["dev_ordering_utility"], row["feature"], row["direction"]))
    visible_sjf = next(
        row for row in candidates if row["feature"] == "visible_cells" and row["direction"] == "ascending"
    )
    ridge_audit = ridge_ordering_audit(
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        feature_rows=feature_rows,
        feature_names=feature_names,
        scores=qwen_scores,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "format_version": 1,
        "protocol": "arc2-visible-task-feature-predictability-v1",
        "warning": (
            "Retrospective labels are used only for scoring. Select on dev15 and judge once on "
            "confirm15; do not route hidden tasks from holdout labels."
        ),
        "inputs": {
            "challenges_sha256": sha256(args.challenges),
            "full30_report_sha256": sha256(args.full30_report),
            "split_sha256": sha256(args.split),
        },
        "task_count": len(all_ids),
        "features_are_label_free": True,
        "feature_rows": feature_rows,
        "targets": {
            "qwen_points": qwen_scores,
            "qwen_exact": qwen_exact,
            "qwen_seconds": seconds,
            "llada16_additive_points": llada16_additive,
        },
        "correlations_full30_retrospective": correlations,
        "ordering": {
            "selection_panel": "dev15",
            "confirmation_panel": "confirm15",
            "selected_univariate_rule": selected,
            "visible_sjf_reference": visible_sjf,
            "trained_multifeature_qwen_ordering": ridge_audit,
            "all_candidates": sorted(candidates, key=lambda row: row["dev_ordering_utility"], reverse=True),
        },
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
