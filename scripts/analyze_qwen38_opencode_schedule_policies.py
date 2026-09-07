#!/usr/bin/env python3
"""Retrospectively compare label-free c8 task-ordering policies for OpenCode."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

import numpy as np


FEATURES = (
    "prompt_tokens",
    "visible_grid_cells",
    "test_queries",
    "train_pairs",
    "visible_color_count",
    "max_grid_cells",
)
BUDGETS = (3600.0, 7200.0, 14400.0, 21600.0)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate(record: dict[str, Any], attempt: str) -> Any:
    value = record.get(attempt)
    if value is not None:
        return value
    return record.get("pred") if attempt == "attempt_1" else None


def load_observations(
    result: dict[str, Any], solutions: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    features = {row["task_id"]: row for row in result["task_rows"]}
    output: dict[str, list[dict[str, Any]]] = {}
    for run in result["runs"]:
        payload = load(Path(run["path"]))
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in payload["records"]:
            grouped[str(record["task_id"])].append(record)
        rows = []
        for task_id, records in grouped.items():
            records.sort(key=lambda row: int(row["test_index"]))
            answers = solutions[task_id]
            hits = [
                candidate(record, "attempt_1") == answer
                or candidate(record, "attempt_2") == answer
                for record, answer in zip(records, answers, strict=True)
            ]
            rows.append(
                {
                    **{key: features[task_id][key] for key in FEATURES},
                    "task_id": task_id,
                    "seconds": float(records[0]["seconds"]),
                    "official_points": sum(hits) / len(hits),
                    "exact_tasks": int(all(hits)),
                    "query_hits": sum(hits),
                }
            )
        output[str(run["label"])] = rows
    return output


def schedule(rows: list[dict[str, Any]], order: list[str], workers: int = 8) -> dict[str, Any]:
    by_id = {row["task_id"]: row for row in rows}
    free_at = [0.0] * workers
    completions = []
    for task_id in order:
        worker = min(range(workers), key=free_at.__getitem__)
        finish = free_at[worker] + by_id[task_id]["seconds"]
        free_at[worker] = finish
        completions.append({**by_id[task_id], "finish_seconds": finish})
    result: dict[str, Any] = {"full_wall_seconds": max(free_at)}
    for budget in BUDGETS:
        completed = [row for row in completions if row["finish_seconds"] <= budget]
        result[f"budget_{int(budget)}"] = {
            "tasks_completed": len(completed),
            "official_points": sum(row["official_points"] for row in completed),
            "exact_tasks": sum(row["exact_tasks"] for row in completed),
            "query_hits": sum(row["query_hits"] for row in completed),
        }
    return result


def runtime_predictions(
    held_out: str, observations: dict[str, list[dict[str, Any]]]
) -> dict[str, float]:
    train = [row for label, rows in observations.items() if label != held_out for row in rows]
    task_ids = [row["task_id"] for row in observations[held_out]]
    matrix = np.asarray(
        [
            [
                math.log(float(row["prompt_tokens"])),
                math.log(float(row["visible_grid_cells"])),
                float(row["test_queries"]),
                float(row["train_pairs"]),
                float(row["visible_color_count"]),
                math.log(float(row["max_grid_cells"])),
            ]
            for row in train
        ]
    )
    target = np.log(np.asarray([float(row["seconds"]) for row in train]))
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.column_stack((np.ones(len(matrix)), (matrix - mean) / scale))
    penalty = np.eye(design.shape[1]) * 10.0
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    predictions = {}
    by_id = {row["task_id"]: row for row in observations[held_out]}
    for task_id in task_ids:
        row = by_id[task_id]
        values = np.asarray(
            [
                math.log(float(row["prompt_tokens"])),
                math.log(float(row["visible_grid_cells"])),
                float(row["test_queries"]),
                float(row["train_pairs"]),
                float(row["visible_color_count"]),
                math.log(float(row["max_grid_cells"])),
            ]
        )
        predictions[task_id] = float(np.exp(np.dot(np.r_[1.0, (values - mean) / scale], weights)))
    return predictions


def aggregate(per_run: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {
        "mean_full_wall_seconds": statistics.mean(row["full_wall_seconds"] for row in per_run.values())
    }
    for budget in BUDGETS:
        key = f"budget_{int(budget)}"
        output[key] = {
            metric: statistics.mean(row[key][metric] for row in per_run.values())
            for metric in ("tasks_completed", "official_points", "exact_tasks", "query_hits")
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-result", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = load(args.historical_result)
    observations = load_observations(result, load(args.solutions))
    run_results: dict[str, dict[str, Any]] = {}
    for label, rows in observations.items():
        ids = [row["task_id"] for row in rows]
        by_id = {row["task_id"]: row for row in rows}
        predicted = runtime_predictions(label, observations)
        policies = {
            "prompt_tokens_ascending": sorted(ids, key=lambda task: (by_id[task]["prompt_tokens"], task)),
            "visible_cells_ascending": sorted(ids, key=lambda task: (by_id[task]["visible_grid_cells"], task)),
            "single_query_then_tokens": sorted(
                ids,
                key=lambda task: (
                    by_id[task]["test_queries"] != 1,
                    by_id[task]["prompt_tokens"],
                    task,
                ),
            ),
            "cross_run_predicted_runtime": sorted(ids, key=lambda task: (predicted[task], task)),
            "oracle_runtime": sorted(ids, key=lambda task: (by_id[task]["seconds"], task)),
            "oracle_points_per_second": sorted(
                ids,
                key=lambda task: (
                    -by_id[task]["official_points"] / by_id[task]["seconds"],
                    by_id[task]["seconds"],
                    task,
                ),
            ),
        }
        policy_results = {name: schedule(rows, order) for name, order in policies.items()}
        random_results = []
        for seed in range(1000):
            order = ids.copy()
            random.Random(seed).shuffle(order)
            random_results.append(schedule(rows, order))
        random_median = {
            "full_wall_seconds": statistics.median(row["full_wall_seconds"] for row in random_results)
        }
        for budget in BUDGETS:
            key = f"budget_{int(budget)}"
            random_median[key] = {
                metric: statistics.median(row[key][metric] for row in random_results)
                for metric in ("tasks_completed", "official_points", "exact_tasks", "query_hits")
            }
        policy_results["random_1000_median"] = random_median
        run_results[label] = policy_results
    policy_names = list(next(iter(run_results.values())))
    payload = {
        "format_version": 1,
        "protocol": "post-hoc c8 list-scheduling simulation over three frozen full30 runs",
        "label_safe_policies": [
            "prompt_tokens_ascending",
            "visible_cells_ascending",
            "single_query_then_tokens",
            "cross_run_predicted_runtime",
            "random_1000_median",
        ],
        "oracle_policies_are_non_deployable_upper_bounds": [
            "oracle_runtime",
            "oracle_points_per_second",
        ],
        "warning": (
            "Task labels are used only for retrospective scoring. Results compare ordering on GH200 "
            "durations and do not estimate absolute L4 runtime. The same fixed 30 tasks recur across runs."
        ),
        "inputs": {
            "historical_result": str(args.historical_result),
            "historical_result_sha256": sha256(args.historical_result),
            "solutions_sha256": sha256(args.solutions),
        },
        "runs": run_results,
        "aggregate": {
            policy: aggregate({label: policies[policy] for label, policies in run_results.items()})
            for policy in policy_names
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["aggregate"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
