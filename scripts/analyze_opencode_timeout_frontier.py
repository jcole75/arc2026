#!/usr/bin/env python3
"""Retrospectively estimate OpenCode score/runtime tradeoffs at shorter solver caps.

The input is a terminal task-group dashboard, whose per-task ``stages`` retain
the measured solver duration and whose task score is already official
task-macro top-2.  A shorter cap keeps a task's observed score only when that
task's solver completed within the cap.  This is deliberately a retrospective
lower-bound model: it does not claim that rerunning a stochastic model will
produce the same candidate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_labeled_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not label or not raw_path:
        raise argparse.ArgumentTypeError("expected non-empty LABEL=PATH")
    return label, Path(raw_path)


def _solver_seconds(task: dict[str, Any]) -> float:
    values = [
        float(stage["seconds"])
        for stage in task.get("stages", [])
        if stage.get("name") == "solver" and stage.get("seconds") is not None
    ]
    if len(values) != 1:
        raise ValueError(
            f"task {task.get('task_id')} has {len(values)} measured solver stages; expected one"
        )
    return values[0]


def analyze_dashboard(
    label: str,
    path: Path,
    caps: list[float],
    *,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    data = json.loads(path.read_text())
    state = data.get("state") or {}
    if not allow_incomplete and not state.get("final"):
        raise ValueError(f"dashboard is not terminal: {path}")
    tasks = data.get("tasks") or []
    if not tasks:
        raise ValueError(f"dashboard has no tasks: {path}")
    expected_tasks = int((data.get("metrics") or {}).get("expected_tasks") or len(tasks))
    if not allow_incomplete and len(tasks) != expected_tasks:
        raise ValueError(
            f"dashboard has {len(tasks)}/{expected_tasks} tasks: {path}"
        )

    task_rows = []
    for task in tasks:
        solver_seconds = _solver_seconds(task)
        total_seconds = float(task.get("seconds") or solver_seconds)
        non_solver_seconds = max(0.0, total_seconds - solver_seconds)
        official_points = float(task.get("top2_points") or 0.0)
        strict_points = 0.0 if task.get("solver_output_inspection") else official_points
        task_rows.append(
            {
                "task_id": task.get("task_id"),
                "solver_seconds": solver_seconds,
                "non_solver_seconds": non_solver_seconds,
                "observed_total_seconds": total_seconds,
                "official_points": official_points,
                "strict_points": strict_points,
                "official_exact": int(official_points == 1.0),
                "strict_exact": int(strict_points == 1.0),
            }
        )

    protocol = data.get("protocol") or {}
    concurrency = int(protocol.get("concurrency") or 1)
    baseline = {
        "official_points": sum(row["official_points"] for row in task_rows),
        "strict_points": sum(row["strict_points"] for row in task_rows),
        "official_exact": sum(row["official_exact"] for row in task_rows),
        "strict_exact": sum(row["strict_exact"] for row in task_rows),
        "worker_seconds": sum(row["observed_total_seconds"] for row in task_rows),
        "observed_wall_seconds": float(state.get("wall_seconds") or 0.0),
    }

    frontier = []
    for cap in caps:
        kept = [row for row in task_rows if row["solver_seconds"] <= cap]
        worker_seconds = sum(
            row["non_solver_seconds"] + min(row["solver_seconds"], cap)
            for row in task_rows
        )
        idealized_wall_seconds = worker_seconds / concurrency
        official_points = sum(row["official_points"] for row in kept)
        strict_points = sum(row["strict_points"] for row in kept)
        official_exact = sum(row["official_exact"] for row in kept)
        strict_exact = sum(row["strict_exact"] for row in kept)
        frontier.append(
            {
                "solver_cap_seconds": cap,
                "official_points": official_points,
                "strict_points": strict_points,
                "official_exact": official_exact,
                "strict_exact": strict_exact,
                "retained_task_ids": [row["task_id"] for row in kept],
                "cut_positive_task_ids": [
                    row["task_id"]
                    for row in task_rows
                    if row["solver_seconds"] > cap and row["official_points"] > 0
                ],
                "worker_seconds": worker_seconds,
                "idealized_wall_seconds_at_concurrency": idealized_wall_seconds,
                "idealized_official_points_per_hour": (
                    official_points * 3600.0 / idealized_wall_seconds
                    if idealized_wall_seconds
                    else 0.0
                ),
                "official_point_retention": (
                    official_points / baseline["official_points"]
                    if baseline["official_points"]
                    else 1.0
                ),
                "official_exact_retention": (
                    official_exact / baseline["official_exact"]
                    if baseline["official_exact"]
                    else 1.0
                ),
            }
        )

    return {
        "label": label,
        "dashboard": str(path),
        "dashboard_updated_at": data.get("updated_at"),
        "retrospective": True,
        "caveat": (
            "A retained score means only that the observed solver finished within the cap; "
            "a stochastic rerun can differ. Idealized wall time is worker-seconds/concurrency."
        ),
        "task_count": len(task_rows),
        "concurrency": concurrency,
        "baseline": baseline,
        "frontier": frontier,
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dashboard",
        action="append",
        required=True,
        type=_parse_labeled_path,
        metavar="LABEL=PATH",
    )
    parser.add_argument("--caps", default="900,1200,1500,1800,2400,3000,3600")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    caps = sorted({float(value) for value in args.caps.split(",") if value.strip()})
    if not caps or any(value <= 0 for value in caps):
        raise SystemExit("caps must be positive")
    runs = [
        analyze_dashboard(label, path, caps, allow_incomplete=args.allow_incomplete)
        for label, path in args.dashboard
    ]
    payload = {
        "schema_version": 1,
        "caps_seconds": caps,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
