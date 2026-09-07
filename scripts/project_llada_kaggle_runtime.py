#!/usr/bin/env python3
"""Project four-L4 LLaDA wall time from an observed task-time schedule."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def grid_cells(value: Any) -> int:
    if not isinstance(value, list) or not all(isinstance(row, list) for row in value):
        return 0
    return sum(len(row) for row in value)


def visible_cost(task: dict[str, Any]) -> tuple[int, int, int]:
    train = task.get("train", [])
    test = task.get("test", [])
    cells = sum(
        grid_cells(pair.get("input")) + grid_cells(pair.get("output"))
        for pair in train
    ) + sum(grid_cells(pair.get("input")) for pair in test)
    return cells, len(train) + len(test), len(test)


def rr_sjf(task_ids: list[str], challenges: dict[str, Any], workers: int) -> list[list[str]]:
    ordered = sorted(task_ids, key=lambda task_id: (*visible_cost(challenges[task_id]), task_id))
    return [ordered[index::workers] for index in range(workers)]


def balanced_sjf(task_ids: list[str], challenges: dict[str, Any], workers: int) -> list[list[str]]:
    shards = [[] for _ in range(workers)]
    loads = [0] * workers
    for task_id in sorted(
        task_ids, key=lambda value: (*visible_cost(challenges[value]), value), reverse=True
    ):
        worker = min(range(workers), key=lambda index: (loads[index], index))
        shards[worker].append(task_id)
        loads[worker] += visible_cost(challenges[task_id])[0]
    for shard in shards:
        shard.sort(key=lambda value: (*visible_cost(challenges[value]), value))
    return shards


def schedule_metrics(
    shards: list[list[str]], task_seconds: dict[str, float], budgets: list[float]
) -> dict[str, Any]:
    worker_seconds = [sum(task_seconds[task_id] for task_id in shard) for shard in shards]
    completed_by_budget: dict[str, int] = {}
    for budget in budgets:
        completed = 0
        for shard in shards:
            elapsed = 0.0
            for task_id in shard:
                elapsed += task_seconds[task_id]
                if elapsed <= budget:
                    completed += 1
        completed_by_budget[str(int(budget))] = completed
    return {
        "worker_seconds": worker_seconds,
        "makespan_seconds": max(worker_seconds, default=0.0),
        "completed_by_budget": completed_by_budget,
        "shards": shards,
    }


def project(
    challenges: dict[str, Any],
    schedule: dict[str, Any],
    *,
    workers: int,
    hidden_tasks: int,
    speed_multipliers: list[float],
    setup_seconds: float,
) -> dict[str, Any]:
    task_seconds = {str(row["task_id"]): float(row["seconds"]) for row in schedule["tasks"]}
    if set(task_seconds) != set(challenges):
        raise ValueError("challenge and observed schedule task sets differ")
    reference_tasks = len(task_seconds)
    scaling = hidden_tasks / reference_tasks / workers
    single_gpu_seconds = sum(task_seconds.values())
    scenarios = []
    for multiplier in speed_multipliers:
        wall = single_gpu_seconds * scaling * multiplier + setup_seconds
        scenarios.append(
            {
                "slowdown_vs_observed": multiplier,
                "projected_wall_seconds": wall,
                "projected_wall_hours": wall / 3600,
                "interactive_four_gpu_quota_hours": wall / 3600 * workers,
            }
        )
    conservative = max(scenarios, key=lambda row: row["slowdown_vs_observed"])
    return {
        "protocol": "llada-four-l4-runtime-projection-v1",
        "checkpoint": int(schedule["checkpoint"]),
        "reference_task_count": reference_tasks,
        "hidden_task_count": hidden_tasks,
        "worker_count": workers,
        "single_gpu_reference_seconds": single_gpu_seconds,
        "setup_seconds": setup_seconds,
        "scenarios": scenarios,
        "conservative_reserve_seconds_rounded_15m": math.ceil(
            conservative["projected_wall_seconds"] / 900
        )
        * 900,
        "retrospective_reference_schedule": {
            "round_robin_sjf": schedule_metrics(
                rr_sjf(list(task_seconds), challenges, workers),
                task_seconds,
                [900, 1800, 3600],
            ),
            "balanced_visible_cells_sjf": schedule_metrics(
                balanced_sjf(list(task_seconds), challenges, workers),
                task_seconds,
                [900, 1800, 3600],
            ),
        },
        "caveats": [
            "Observed timings combine RTX3090 and GH200 runs; no actual-L4 timing exists.",
            "The hidden-task projection assumes the holdout30 task-time distribution repeats.",
            "NVARC-specific marginal coverage and displaced NVARC solves are separate gates.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hidden-tasks", type=int, default=120)
    parser.add_argument("--speed-multipliers", default="1.5,2.0,2.5")
    parser.add_argument("--setup-seconds", type=float, default=900)
    args = parser.parse_args()
    if args.workers < 1 or args.hidden_tasks < 1 or args.setup_seconds < 0:
        raise SystemExit("workers/hidden-tasks must be positive and setup nonnegative")
    multipliers = [float(value) for value in args.speed_multipliers.split(",")]
    if not multipliers or any(value <= 0 for value in multipliers):
        raise SystemExit("speed multipliers must be positive")
    result = project(
        load(args.challenges),
        load(args.schedule),
        workers=args.workers,
        hidden_tasks=args.hidden_tasks,
        speed_multipliers=multipliers,
        setup_seconds=args.setup_seconds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
