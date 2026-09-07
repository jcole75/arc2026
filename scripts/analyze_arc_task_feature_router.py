#!/usr/bin/env python3
"""Post-generation task-feature analysis for ARC solver ordering and routing."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROUTER_FEATURES = (
    "visible_cells",
    "json_chars",
    "train_pairs",
    "test_queries",
    "mean_input_area",
    "mean_output_area",
    "max_grid_area",
    "unique_colors",
    "shape_change_fraction",
    "mean_input_components",
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and row for row in value)
        and len({len(row) for row in value}) == 1
        and all(isinstance(cell, int) and 0 <= cell <= 9 for row in value for cell in row)
    )


def grid_area(grid: list[list[int]]) -> int:
    return len(grid) * len(grid[0])


def component_count(grid: list[list[int]]) -> int:
    counts = Counter(cell for row in grid for cell in row)
    background = counts.most_common(1)[0][0]
    active = {(r, c) for r, row in enumerate(grid) for c, cell in enumerate(row) if cell != background}
    count = 0
    while active:
        count += 1
        queue = deque([active.pop()])
        while queue:
            r, c = queue.popleft()
            for neighbor in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if neighbor in active:
                    active.remove(neighbor)
                    queue.append(neighbor)
    return count


def task_features(task: dict[str, Any]) -> dict[str, float]:
    train = task["train"]
    tests = task["test"]
    input_grids = [row["input"] for row in train + tests]
    output_grids = [row["output"] for row in train]
    if not all(is_grid(grid) for grid in input_grids + output_grids):
        raise ValueError("invalid ARC grid")
    all_grids = input_grids + output_grids
    input_areas = [grid_area(grid) for grid in input_grids]
    output_areas = [grid_area(grid) for grid in output_grids]
    colors = {cell for grid in all_grids for row in grid for cell in row}
    shape_changes = [
        len(row["input"]) != len(row["output"])
        or len(row["input"][0]) != len(row["output"][0])
        for row in train
    ]
    visible_cells = sum(grid_area(grid) for grid in all_grids)
    return {
        "visible_cells": float(visible_cells),
        "json_chars": float(len(json.dumps(task, separators=(",", ":")))),
        "train_pairs": float(len(train)),
        "test_queries": float(len(tests)),
        "mean_input_area": float(np.mean(input_areas)),
        "mean_output_area": float(np.mean(output_areas)),
        "max_grid_area": float(max(map(grid_area, all_grids))),
        "max_grid_dimension": float(max(max(len(grid), len(grid[0])) for grid in all_grids)),
        "unique_colors": float(len(colors)),
        "shape_change_fraction": float(np.mean(shape_changes)),
        "mean_output_input_area_ratio": float(
            np.mean(
                [grid_area(row["output"]) / grid_area(row["input"]) for row in train]
            )
        ),
        "mean_input_components": float(np.mean([component_count(grid) for grid in input_grids])),
        "mean_nonbackground_fraction": float(
            np.mean(
                [
                    1.0
                    - max(Counter(cell for row in grid for cell in row).values())
                    / grid_area(grid)
                    for grid in input_grids
                ]
            )
        ),
    }


def score_task(predictions: list[dict[str, Any]], answers: list[list[list[int]]]) -> dict[str, Any]:
    if len(predictions) != len(answers):
        raise ValueError("prediction/query count mismatch")
    top1 = [row.get("attempt_1") == answer for row, answer in zip(predictions, answers, strict=True)]
    top2 = [
        row.get("attempt_1") == answer or row.get("attempt_2") == answer
        for row, answer in zip(predictions, answers, strict=True)
    ]
    return {
        "query_hits_top1": sum(top1),
        "query_hits_top2": sum(top2),
        "top1_points": sum(top1) / len(top1),
        "top2_points": sum(top2) / len(top2),
        "exact_top1": all(top1),
        "exact_top2": all(top2),
    }


def load_solver_task(root: Path, task_id: str) -> tuple[list[dict[str, Any]], float]:
    submission = load(root / task_id / "submission.json")[task_id]
    records_path = root / task_id / "records.json"
    elapsed = math.nan
    if records_path.is_file():
        elapsed = float(load(records_path).get("metadata", {}).get("elapsed_seconds", math.nan))
    return submission, elapsed


def bh_adjust(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(enumerate(rows), key=lambda pair: pair[1]["p_value"])
    total = len(rows)
    running = 1.0
    for rank, (index, row) in reversed(list(enumerate(ordered, start=1))):
        running = min(running, row["p_value"] * total / rank)
        rows[index]["p_value_bh"] = running


def loo_predictions(matrix: np.ndarray, exact: np.ndarray, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.zeros(len(exact), dtype=float)
    predicted_seconds = np.zeros(len(exact), dtype=float)
    for held_out in range(len(exact)):
        train = np.arange(len(exact)) != held_out
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.25, class_weight="balanced", max_iter=5000),
        )
        classifier.fit(matrix[train], exact[train])
        probabilities[held_out] = classifier.predict_proba(matrix[[held_out]])[0, 1]
        valid_time = train & np.isfinite(seconds) & (seconds > 0)
        time_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        time_model.fit(matrix[valid_time], np.log(seconds[valid_time]))
        predicted_seconds[held_out] = float(np.exp(time_model.predict(matrix[[held_out]])[0]))
    return probabilities, predicted_seconds


def ordering_summary(rows: list[dict[str, Any]], order: list[int], name: str) -> dict[str, Any]:
    output: dict[str, Any] = {"name": name, "task_ids": [rows[index]["task_id"] for index in order]}
    for count in (5, 10, 15, 30):
        selected = [rows[index] for index in order[:count]]
        seconds = sum(row["elapsed_seconds"] for row in selected if math.isfinite(row["elapsed_seconds"]))
        output[f"top_{count}"] = {
            "official_top2_points": sum(row["top2_points"] for row in selected),
            "exact_top2_tasks": sum(row["exact_top2"] for row in selected),
            "query_hits_top2": sum(row["query_hits_top2"] for row in selected),
            "observed_wall_seconds_sum": seconds,
            "points_per_hour": sum(row["top2_points"] for row in selected) * 3600 / seconds if seconds else None,
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--solver-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    challenges = load(args.challenges)
    solutions = load(args.solutions)
    task_ids = list(challenges)
    rows = []
    for task_id in task_ids:
        prediction, elapsed = load_solver_task(args.solver_root, task_id)
        row: dict[str, Any] = {"task_id": task_id, **task_features(challenges[task_id])}
        row.update(score_task(prediction, solutions[task_id]))
        row["elapsed_seconds"] = elapsed
        rows.append(row)

    outcome_names = {
        "task_id",
        "query_hits_top1",
        "query_hits_top2",
        "top1_points",
        "top2_points",
        "exact_top1",
        "exact_top2",
        "elapsed_seconds",
    }
    feature_names = [key for key in rows[0] if key not in outcome_names]
    correlations = []
    for feature in feature_names:
        values = [row[feature] for row in rows]
        result = spearmanr(values, [row["top2_points"] for row in rows])
        correlations.append(
            {
                "feature": feature,
                "spearman_rho_vs_top2_points": float(result.statistic),
                "p_value": float(result.pvalue),
            }
        )
    bh_adjust(correlations)
    correlations.sort(key=lambda row: (row["p_value_bh"], -abs(row["spearman_rho_vs_top2_points"])))

    matrix = np.asarray([[row[name] for name in ROUTER_FEATURES] for row in rows], dtype=float)
    exact = np.asarray([row["exact_top2"] for row in rows], dtype=int)
    seconds = np.asarray([row["elapsed_seconds"] for row in rows], dtype=float)
    probabilities, predicted_seconds = loo_predictions(matrix, exact, seconds)
    for row, probability, estimate in zip(rows, probabilities, predicted_seconds, strict=True):
        row["loo_exact_probability"] = float(probability)
        row["loo_predicted_seconds"] = float(estimate)
        row["loo_priority_probability_per_second"] = float(probability / max(estimate, 1.0))

    orderings = [
        ordering_summary(rows, list(range(len(rows))), "challenge_order"),
        ordering_summary(
            rows,
            sorted(range(len(rows)), key=lambda i: rows[i]["visible_cells"]),
            "visible_cells_ascending",
        ),
        ordering_summary(
            rows,
            sorted(range(len(rows)), key=lambda i: -rows[i]["loo_exact_probability"]),
            "loo_probability_descending",
        ),
        ordering_summary(
            rows,
            sorted(
                range(len(rows)),
                key=lambda i: -rows[i]["loo_priority_probability_per_second"],
            ),
            "loo_probability_per_predicted_second",
        ),
    ]
    router = {
        "protocol": "arc-task-feature-router-post-generation-v1",
        "label_usage": "solutions used only by this offline analysis; never exposed to generation",
        "provenance": {
            "analysis_script_sha256": sha256(Path(__file__).resolve()),
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
            "solver_root": str(args.solver_root.resolve()),
        },
        "panel_size": len(rows),
        "router_features": list(ROUTER_FEATURES),
        "leave_one_out": True,
        "roc_auc": float(roc_auc_score(exact, probabilities)),
        "average_precision": float(average_precision_score(exact, probabilities)),
        "brier_score": float(brier_score_loss(exact, probabilities)),
        "exact_task_prevalence": float(exact.mean()),
        "correlations": correlations,
        "orderings": orderings,
        "rows": rows,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "report.json").write_text(json.dumps(router, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / "task_features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "AUDIT_COMPLETE").write_text("complete\n", encoding="utf-8")
    files = sorted(path for path in args.output_dir.iterdir() if path.name != "SHA256SUMS")
    manifest = "".join(f"{sha256(path)}  {path.name}\n" for path in files)
    (args.output_dir / "SHA256SUMS").write_text(manifest, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
