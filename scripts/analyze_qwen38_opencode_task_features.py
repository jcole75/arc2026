#!/usr/bin/env python3
"""Analyze label-free task features against historical OpenCode time and accuracy."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def cells(grid: list[list[int]]) -> int:
    return len(grid) * (len(grid[0]) if grid else 0)


def colors(grid: list[list[int]]) -> set[int]:
    return {value for row in grid for value in row}


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        value = (cursor + 1 + end) / 2
        for index, _ in ordered[cursor:end]:
            result[index] = value
        cursor = end
    return result


def spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    a = ranks(left)
    b = ranks(right)
    mean_a = statistics.mean(a)
    mean_b = statistics.mean(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    denominator = math.sqrt(
        sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)
    )
    return None if denominator == 0 else numerator / denominator


def feature_rows(challenges: dict[str, Any], token_analysis: dict[str, Any]) -> dict[str, dict[str, Any]]:
    token_rows = {row["task_id"]: row for row in token_analysis["tasks"]}
    output: dict[str, dict[str, Any]] = {}
    for task_id, task in challenges.items():
        visible_grids = []
        train_output_cells = []
        for pair in task["train"]:
            visible_grids.extend((pair["input"], pair["output"]))
            train_output_cells.append(cells(pair["output"]))
        visible_grids.extend(row["input"] for row in task["test"])
        output[task_id] = {
            "task_id": task_id,
            "prompt_tokens": int(token_rows[task_id]["task_dependent_prompt_tokens"]),
            "prompt_chars": int(token_rows[task_id]["task_dependent_prompt_chars"]),
            "train_pairs": len(task["train"]),
            "test_queries": len(task["test"]),
            "visible_grid_cells": sum(cells(grid) for grid in visible_grids),
            "mean_train_output_cells": statistics.mean(train_output_cells),
            "visible_color_count": len(set().union(*(colors(grid) for grid in visible_grids))),
            "max_grid_cells": max(cells(grid) for grid in visible_grids),
        }
    return output


def record_candidate(record: dict[str, Any], attempt: str) -> Any:
    value = record.get(attempt)
    if value is not None:
        return value
    if attempt == "attempt_1":
        return record.get("pred")
    return None


def load_run(
    label: str,
    path: Path,
    solutions: dict[str, Any],
    features: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = load(path)
    records = payload.get("records") or []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["task_id"])].append(record)
    if len(grouped) != 30:
        raise ValueError(f"{label}: expected 30 tasks, found {len(grouped)}")
    rows = []
    for task_id, task_records in grouped.items():
        task_records.sort(key=lambda row: int(row["test_index"]))
        gold = solutions[task_id]
        if len(task_records) != len(gold):
            raise ValueError(f"{label}/{task_id}: query-count mismatch")
        hits = []
        for record, answer in zip(task_records, gold, strict=True):
            hits.append(
                record_candidate(record, "attempt_1") == answer
                or record_candidate(record, "attempt_2") == answer
            )
        row = dict(features[task_id])
        row.update(
            {
                "run": label,
                "seconds": float(task_records[0]["seconds"]),
                "official_top2_points": sum(hits) / len(hits),
                "exact_top2": all(hits),
                "query_hits_top2": sum(hits),
                "error_queries": sum(bool(record.get("error")) for record in task_records),
            }
        )
        rows.append(row)
    median_log = statistics.median(math.log(row["seconds"]) for row in rows)
    for row in rows:
        row["within_run_log_seconds"] = math.log(row["seconds"]) - median_log
    metadata = payload.get("metadata") or {}
    return {
        "label": label,
        "path": str(path),
        "task_count": len(rows),
        "query_count": len(records),
        "elapsed_seconds": metadata.get("elapsed_seconds"),
        "output_limit": metadata.get("output_limit"),
        "concurrency": metadata.get("concurrency"),
        "official_top2_points": sum(row["official_top2_points"] for row in rows),
        "exact_tasks": sum(row["exact_top2"] for row in rows),
    }, rows


def summarize_binary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups = {}
    for value in sorted({row[key] for row in rows}):
        selected = [row for row in rows if row[key] == value]
        groups[str(value)] = {
            "count": len(selected),
            "median_seconds": statistics.median(row["seconds"] for row in selected),
            "mean_seconds": statistics.mean(row["seconds"] for row in selected),
            "exact_solve_rate": statistics.mean(float(row["exact_top2"]) for row in selected),
            "official_points_mean": statistics.mean(row["official_top2_points"] for row in selected),
        }
    return groups


def fixed_effect_projection(
    rows: list[dict[str, Any]],
    features: dict[str, dict[str, Any]],
    panel_ids: list[str],
    reference_run: str,
) -> dict[str, Any]:
    run_labels = sorted({row["run"] for row in rows})
    matrix = []
    target = []
    for row in rows:
        matrix.append(
            [1.0]
            + [float(row["run"] == label) for label in run_labels[1:]]
            + [math.log(float(row["prompt_tokens"])), float(row["test_queries"]),
               float(row["train_pairs"]), float(row["visible_color_count"])]
        )
        target.append(math.log(float(row["seconds"])))
    coefficients, *_ = np.linalg.lstsq(np.asarray(matrix), np.asarray(target), rcond=None)
    reference_dummies = [float(reference_run == label) for label in run_labels[1:]]
    predictions = []
    for task_id in panel_ids:
        row = features[task_id]
        vector = [
            1.0,
            *reference_dummies,
            math.log(float(row["prompt_tokens"])),
            float(row["test_queries"]),
            float(row["train_pairs"]),
            float(row["visible_color_count"]),
        ]
        predictions.append((task_id, math.exp(float(np.dot(coefficients, vector)))))
    workers = [0.0] * 8
    for _task_id, seconds in sorted(
        predictions, key=lambda item: (features[item[0]]["prompt_tokens"], item[0])
    ):
        index = min(range(len(workers)), key=workers.__getitem__)
        workers[index] += seconds
    return {
        "reference_run": reference_run,
        "model": (
            "log(seconds) with run fixed effects plus log(prompt_tokens), test_queries, "
            "train_pairs, visible_color_count"
        ),
        "projected_task_seconds_mean": statistics.mean(value for _, value in predictions),
        "projected_task_seconds_median": statistics.median(value for _, value in predictions),
        "projected_c8_greedy_wall_seconds": max(workers),
    }


def fit_ridge(train_x: np.ndarray, train_y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a small standardized ridge model with an unpenalized intercept."""
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1.0
    normalized = (train_x - mean) / scale
    design = np.column_stack((np.ones(len(normalized)), normalized))
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ train_y)
    return weights, mean, scale


def predict_ridge(
    weights: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    values: np.ndarray,
) -> float:
    vector = np.concatenate(([1.0], (values - mean) / scale))
    return float(np.dot(weights, vector))


def nested_loo_router(task_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Test whether visible features predict task score without in-sample claims."""
    keys = (
        "prompt_tokens",
        "test_queries",
        "train_pairs",
        "visible_color_count",
        "visible_grid_cells",
        "mean_train_output_cells",
    )
    matrix = np.asarray(
        [
            [
                math.log(float(row[key])) if key in {"prompt_tokens", "visible_grid_cells", "mean_train_output_cells"}
                else float(row[key])
                for key in keys
            ]
            for row in task_rows
        ],
        dtype=float,
    )
    target = np.asarray([float(row["official_points_mean"]) for row in task_rows])
    alphas = (0.01, 0.1, 1.0, 10.0, 100.0)
    predictions = []
    selected_alphas = []
    baseline_predictions = []
    for outer in range(len(task_rows)):
        train_indices = [index for index in range(len(task_rows)) if index != outer]
        train_x = matrix[train_indices]
        train_y = target[train_indices]
        inner_losses = {}
        for alpha in alphas:
            errors = []
            for inner in range(len(train_indices)):
                inner_train = [index for index in range(len(train_indices)) if index != inner]
                weights, mean, scale = fit_ridge(
                    train_x[inner_train], train_y[inner_train], alpha
                )
                predicted = predict_ridge(weights, mean, scale, train_x[inner])
                errors.append((predicted - train_y[inner]) ** 2)
            inner_losses[alpha] = statistics.mean(errors)
        alpha = min(alphas, key=lambda value: (inner_losses[value], value))
        weights, mean, scale = fit_ridge(train_x, train_y, alpha)
        predictions.append(predict_ridge(weights, mean, scale, matrix[outer]))
        selected_alphas.append(alpha)
        baseline_predictions.append(float(train_y.mean()))
    observed = target.tolist()
    ordering = sorted(
        range(len(task_rows)),
        key=lambda index: (-predictions[index], task_rows[index]["task_id"]),
    )

    def ranked_subset(count: int) -> dict[str, Any]:
        chosen = ordering[:count]
        return {
            "count": count,
            "official_points_mean": statistics.mean(observed[index] for index in chosen),
            "exact_solve_rate": statistics.mean(
                float(task_rows[index]["exact_solve_rate"] >= 0.5) for index in chosen
            ),
            "task_ids": [task_rows[index]["task_id"] for index in chosen],
        }
    return {
        "protocol": "nested-leave-one-task-out ridge; inner LOO chooses alpha",
        "features": list(keys),
        "task_count": len(task_rows),
        "oof_spearman": spearman(predictions, observed),
        "oof_mae": statistics.mean(abs(a - b) for a, b in zip(predictions, observed, strict=True)),
        "mean_only_oof_mae": statistics.mean(
            abs(a - b) for a, b in zip(baseline_predictions, observed, strict=True)
        ),
        "selected_alpha_counts": {
            str(alpha): selected_alphas.count(alpha) for alpha in alphas
        },
        "top10": ranked_subset(10),
        "top15": ranked_subset(15),
        "bottom15_official_points_mean": statistics.mean(
            observed[index] for index in ordering[-15:]
        ),
        "rows": [
            {
                "task_id": task_rows[index]["task_id"],
                "observed_official_points_mean": observed[index],
                "oof_predicted_official_points": predictions[index],
            }
            for index in range(len(task_rows))
        ],
        "decision_rule": (
            "Promote a trained visible-feature router only if OOF Spearman is positive and "
            "OOF MAE improves over the train-mean baseline."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--token-analysis", type=Path, required=True)
    parser.add_argument("--record", action="append", required=True, help="label=path")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    challenges = load(args.challenges)
    solutions = load(args.solutions)
    token_analysis = load(args.token_analysis)
    features = feature_rows(challenges, token_analysis)
    run_summaries = []
    rows = []
    for spec in args.record:
        label, raw_path = spec.split("=", 1)
        summary, run_rows = load_run(label, Path(raw_path), solutions, features)
        run_summaries.append(summary)
        rows.extend(run_rows)

    feature_keys = [
        "prompt_tokens", "prompt_chars", "train_pairs", "test_queries",
        "visible_grid_cells", "mean_train_output_cells", "visible_color_count", "max_grid_cells",
    ]
    timing_correlations = {
        key: spearman(
            [float(row[key]) for row in rows],
            [float(row["within_run_log_seconds"]) for row in rows],
        )
        for key in feature_keys
    }
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row)
    task_rows = []
    for task_id, observed in by_task.items():
        row = dict(features[task_id])
        row.update(
            {
                "median_within_run_log_seconds": statistics.median(
                    item["within_run_log_seconds"] for item in observed
                ),
                "exact_solve_rate": statistics.mean(float(item["exact_top2"]) for item in observed),
                "official_points_mean": statistics.mean(
                    item["official_top2_points"] for item in observed
                ),
                "error_query_rate": sum(item["error_queries"] for item in observed)
                / sum(item["test_queries"] for item in observed),
            }
        )
        task_rows.append(row)
    accuracy_correlations = {
        key: spearman(
            [float(row[key]) for row in task_rows],
            [float(row["exact_solve_rate"]) for row in task_rows],
        )
        for key in feature_keys
    }
    overall_ids = token_analysis["shortest30_overall"]["task_ids"]
    single_ids = token_analysis["shortest30_single_query"]["task_ids"]
    reference_run = run_summaries[0]["label"]
    projections = {
        "shortest30_overall": fixed_effect_projection(rows, features, overall_ids, reference_run),
        "shortest30_single_query": fixed_effect_projection(rows, features, single_ids, reference_run),
    }
    payload = {
        "format_version": 1,
        "status": "complete_historical_analysis",
        "run_count": len(run_summaries),
        "run_task_observations": len(rows),
        "distinct_tasks": len(task_rows),
        "runs": run_summaries,
        "within_run_timing_spearman": timing_correlations,
        "task_exact_solve_rate_spearman": accuracy_correlations,
        "pooled_single_vs_multi": summarize_binary(
            [{**row, "single_query": row["test_queries"] == 1} for row in rows],
            "single_query",
        ),
        "single_vs_multi_by_run": {
            label: summarize_binary(
                [
                    {**row, "single_query": row["test_queries"] == 1}
                    for row in rows
                    if row["run"] == label
                ],
                "single_query",
            )
            for label in sorted({row["run"] for row in rows})
        },
        "visible_feature_router_oof": nested_loo_router(task_rows),
        "full120_panel_projections": projections,
        "projection_caveat": (
            "Absolute projections extrapolate feature effects learned on the fixed holdout30; "
            "queued full120 timing arms are authoritative."
        ),
        "task_rows": sorted(task_rows, key=lambda row: row["task_id"]),
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"timing": timing_correlations, "accuracy": accuracy_correlations}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
