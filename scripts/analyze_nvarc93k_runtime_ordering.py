#!/usr/bin/env python3
"""Audit label-safe NVARC task-size ordering on a frozen completed run."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
from typing import Any


FINISHED = re.compile(r"finished group \[(task_\d+)\] in ([0-9.]+)s")
BUDGETS = (900.0, 1200.0, 1500.0, 1800.0, 2400.0)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def area(grid: list[list[int]]) -> int:
    return len(grid) * len(grid[0])


def components(grid: list[list[int]]) -> int:
    background = Counter(cell for row in grid for cell in row).most_common(1)[0][0]
    active = {
        (row_index, column_index)
        for row_index, row in enumerate(grid)
        for column_index, cell in enumerate(row)
        if cell != background
    }
    count = 0
    while active:
        count += 1
        stack = [active.pop()]
        while stack:
            row, column = stack.pop()
            for neighbor in (
                (row - 1, column),
                (row + 1, column),
                (row, column - 1),
                (row, column + 1),
            ):
                if neighbor in active:
                    active.remove(neighbor)
                    stack.append(neighbor)
    return count


def features(task: dict[str, Any]) -> dict[str, float]:
    inputs = [row["input"] for row in task["train"] + task["test"]]
    outputs = [row["output"] for row in task["train"]]
    grids = inputs + outputs
    return {
        "visible_cells": float(sum(area(grid) for grid in grids)),
        "json_chars": float(len(json.dumps(task, separators=(",", ":")))),
        "mean_input_area": statistics.mean(map(area, inputs)),
        "mean_output_area": statistics.mean(map(area, outputs)),
        "max_grid_area": float(max(map(area, grids))),
        "unique_colors": float(len({cell for grid in grids for row in grid for cell in row})),
        "mean_input_components": statistics.mean(map(components, inputs)),
    }


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        rank = (cursor + 1 + end) / 2
        for index, _ in ordered[cursor:end]:
            result[index] = rank
        cursor = end
    return result


def spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    a, b = ranks(left), ranks(right)
    mean_a, mean_b = statistics.mean(a), statistics.mean(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    denominator = math.sqrt(
        sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)
    )
    return None if denominator == 0 else numerator / denominator


def schedule(rows: list[dict[str, Any]], order: list[str]) -> dict[str, Any]:
    by_id = {row["task_id"]: row for row in rows}
    workers = [0.0] * 4
    completed = []
    for task_id in order:
        worker = min(range(4), key=workers.__getitem__)
        workers[worker] += by_id[task_id]["seconds"]
        completed.append((workers[worker], by_id[task_id]["official_top2_points"]))
    output: dict[str, Any] = {"full_wall_seconds": max(workers), "worker_seconds": workers}
    for budget in BUDGETS:
        done = [(finish, points) for finish, points in completed if finish <= budget]
        output[f"budget_{int(budget)}"] = {
            "tasks_completed": len(done),
            "official_top2_points": sum(points for _, points in done),
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--run-log", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    challenge = load(args.challenge)
    score = load(args.score)
    seconds = {
        match.group(1): float(match.group(2))
        for match in FINISHED.finditer(args.run_log.read_text(encoding="utf-8"))
    }
    points = {row["task_id"]: float(row["top2_points"]) for row in score["tasks"]}
    task_ids = [row["task_id"] for row in score["tasks"]]
    if set(task_ids) != set(seconds):
        raise ValueError("score and run-log task sets differ")
    rows = []
    for task_id in task_ids:
        rows.append(
            {
                "task_id": task_id,
                **features(challenge[task_id]),
                "seconds": seconds[task_id],
                "official_top2_points": points[task_id],
            }
        )
    by_id = {row["task_id"]: row for row in rows}
    orders = {
        "natural": task_ids,
        "visible_size_spt": sorted(task_ids, key=lambda task: (by_id[task]["visible_cells"], task)),
        "visible_size_lpt": sorted(task_ids, key=lambda task: (-by_id[task]["visible_cells"], task)),
        "oracle_runtime_spt": sorted(task_ids, key=lambda task: (by_id[task]["seconds"], task)),
        "oracle_runtime_lpt": sorted(task_ids, key=lambda task: (-by_id[task]["seconds"], task)),
        "oracle_points_per_second": sorted(
            task_ids,
            key=lambda task: (
                -by_id[task]["official_top2_points"] / by_id[task]["seconds"],
                by_id[task]["seconds"],
                task,
            ),
        ),
    }
    schedules = {name: schedule(rows, order) for name, order in orders.items()}
    random_schedules = []
    for seed in range(1000):
        order = task_ids.copy()
        random.Random(seed).shuffle(order)
        random_schedules.append(schedule(rows, order))
    random_median: dict[str, Any] = {
        "full_wall_seconds": statistics.median(row["full_wall_seconds"] for row in random_schedules)
    }
    for budget in BUDGETS:
        key = f"budget_{int(budget)}"
        random_median[key] = {
            metric: statistics.median(row[key][metric] for row in random_schedules)
            for metric in ("tasks_completed", "official_top2_points")
        }
    schedules["random_1000_median"] = random_median
    feature_names = [
        "visible_cells",
        "json_chars",
        "mean_input_area",
        "mean_output_area",
        "max_grid_area",
        "unique_colors",
        "mean_input_components",
    ]
    summary = load(args.summary)
    payload = {
        "format_version": 1,
        "protocol": "nvarc93k-label-safe-visible-runtime-ordering-retrospective-v1",
        "task_count": len(rows),
        "official_top2_points": sum(points.values()),
        "observed_single_gpu_task_seconds": sum(seconds.values()),
        "observed_single_gpu_wall_seconds": float(summary["elapsed_seconds"]),
        "correlations": {
            feature: {
                "runtime_spearman": spearman(
                    [row[feature] for row in rows], [row["seconds"] for row in rows]
                ),
                "correctness_spearman": spearman(
                    [row[feature] for row in rows],
                    [row["official_top2_points"] for row in rows],
                ),
            }
            for feature in feature_names
        },
        "schedules": schedules,
        "decision": {
            "deadline_cutoff_policy": "visible_size_spt",
            "finish_all_then_secondary_policy": "visible_size_lpt",
            "reason": (
                "SPT maximizes early completions; LPT balances four workers and minimizes the "
                "tail when every primary task should finish before a secondary solver starts."
            ),
        },
        "warning": (
            "Offline labels score frozen predictions only. Ordering uses visible challenge "
            "features. Absolute timings are one RTX3090 run and are not L4 estimates."
        ),
        "inputs": {
            "challenge_sha256": sha256(args.challenge),
            "run_log_sha256": sha256(args.run_log),
            "score_sha256": sha256(args.score),
            "summary_sha256": sha256(args.summary),
        },
        "task_rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": payload["decision"], "schedules": schedules}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
