#!/usr/bin/env python3
"""Build matched-panel OpenCode quality/speed Pareto frontiers from dashboards."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def task_panel_sha(task_ids: list[str]) -> str:
    payload = json.dumps(sorted(task_ids), separators=(",", ":")).encode()
    return sha256_bytes(payload)


def load_candidate(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    state = data.get("state") or {}
    metrics = data.get("metrics") or {}
    protocol = data.get("protocol_metrics") or {}
    if not isinstance(state, dict) or not isinstance(metrics, dict):
        return None
    if not isinstance(protocol, dict):
        protocol = {}
    task_ids = data.get("selected_task_ids") or []
    expected = int(metrics.get("expected_tasks") or 0)
    completed = int(metrics.get("completed_tasks") or 0)
    wall = float(state.get("wall_seconds") or 0)
    if not (
        state.get("final") is True
        and expected == completed == len(task_ids) == 15
        and wall > 0
        and metrics.get("official_top2_points") is not None
        and metrics.get("fully_solved_tasks_top2") is not None
    ):
        return None
    if protocol.get("runtime_tool_clean") is False:
        return None
    points = float(metrics["official_top2_points"])
    exact = int(metrics["fully_solved_tasks_top2"])
    tasks = data.get("tasks") or []
    exact_task_ids = sorted(
        str(task["task_id"])
        for task in tasks
        if isinstance(task, dict) and float(task.get("top2_points") or 0) == 1.0
    )
    if len(exact_task_ids) != exact:
        return None
    return {
        "run": path.stem,
        "source": str(path),
        "source_sha256": sha256_bytes(path.read_bytes()),
        "panel_sha256": task_panel_sha([str(value) for value in task_ids]),
        "task_ids": task_ids,
        "wall_seconds": wall,
        "official_top2_points": points,
        "fully_solved_tasks_top2": exact,
        "exact_top2_task_ids": exact_task_ids,
        "query_hits_top2": int(metrics.get("query_top2") or 0),
        "errors": int(metrics.get("errors") or 0),
        "points_per_hour": points * 3600 / wall,
        "solves_per_hour": exact * 3600 / wall,
        "strict_top2_points": metrics.get("strict_no_test_execution_top2_points"),
        "protocol_clean_tasks": protocol.get("protocol_clean_tasks"),
    }


def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    quality = left["official_top2_points"] >= right["official_top2_points"]
    speed = left["solves_per_hour"] >= right["solves_per_hour"]
    strictly_better = (
        left["official_top2_points"] > right["official_top2_points"]
        or left["solves_per_hour"] > right["solves_per_hour"]
    )
    return quality and speed and strictly_better


def pair_dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    quality = left["union_exact_tasks"] >= right["union_exact_tasks"]
    speed = left["union_solves_per_hour"] >= right["union_solves_per_hour"]
    strictly_better = (
        left["union_exact_tasks"] > right["union_exact_tasks"]
        or left["union_solves_per_hour"] > right["union_solves_per_hour"]
    )
    return quality and speed and strictly_better


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [
        row
        for path in sorted(args.dashboard_dir.glob("grouped-*.json"))
        if (row := load_candidate(path)) is not None
    ]
    panels: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        panels.setdefault(row["panel_sha256"], []).append(row)

    panel_results: dict[str, Any] = {}
    for panel_sha, panel_rows in sorted(panels.items()):
        frontier = [
            row
            for row in panel_rows
            if not any(dominates(other, row) for other in panel_rows if other is not row)
        ]
        ordered_rows = sorted(
            panel_rows,
            key=lambda row: (
                -row["official_top2_points"],
                -row["solves_per_hour"],
                row["wall_seconds"],
                row["run"],
            ),
        )
        pairs: list[dict[str, Any]] = []
        for left_index, left in enumerate(panel_rows):
            for right in panel_rows[left_index + 1 :]:
                left_exact = set(left["exact_top2_task_ids"])
                right_exact = set(right["exact_top2_task_ids"])
                union = left_exact | right_exact
                wall = left["wall_seconds"] + right["wall_seconds"]
                left_only = left_exact - right_exact
                right_only = right_exact - left_exact
                if not left_only or not right_only:
                    continue
                pairs.append(
                    {
                        "runs": sorted([left["run"], right["run"]]),
                        "combined_wall_seconds": wall,
                        "union_exact_tasks": len(union),
                        "union_exact_task_ids": sorted(union),
                        "union_solves_per_hour": len(union) * 3600 / wall,
                        "left_only_exact_tasks": len(left_only),
                        "right_only_exact_tasks": len(right_only),
                    }
                )
        pair_frontier = [
            pair
            for pair in pairs
            if not any(pair_dominates(other, pair) for other in pairs if other is not pair)
        ]
        panel_results[panel_sha] = {
            "task_ids": sorted(str(value) for value in panel_rows[0]["task_ids"]),
            "run_count": len(panel_rows),
            "frontier_runs": sorted(
                (row["run"] for row in frontier),
            ),
            "pair_frontier": sorted(
                pair_frontier,
                key=lambda pair: (
                    -pair["union_exact_tasks"],
                    -pair["union_solves_per_hour"],
                    pair["runs"],
                ),
            ),
            "runs": ordered_rows,
        }

    result = {
        "format_version": 1,
        "status": "complete_retrospective",
        "selection": (
            "Top-level grouped dashboards only; terminal complete 15/15 runs; "
            "runtime-tool-clean where explicitly reported."
        ),
        "objective_axes": ["official_top2_points", "fully_solved_tasks_top2_per_hour"],
        "frontier_definition": (
            "A run is dominated when another matched-panel run has at least as many "
            "official top2 points and at least as many fully solved tasks per hour, "
            "with one strict improvement."
        ),
        "pair_frontier_definition": (
            "For two complete matched-panel runs executed serially, maximize the union "
            "of exact top2 tasks and union exact tasks per combined wall hour; require "
            "each run to contribute at least one unique exact task."
        ),
        "caveats": [
            "Retrospective dashboard evidence includes stochastic and host variation.",
            "Only comparisons within an identical task-ID panel are valid.",
            "Filename-derived run labels describe historical configurations but are not a full settings audit.",
            "A Pareto frontier is descriptive and does not authorize hidden-label routing.",
        ],
        "dashboard_dir": str(args.dashboard_dir),
        "eligible_run_count": len(rows),
        "panel_count": len(panels),
        "panels": panel_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"eligible_runs": len(rows), "panels": len(panels)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
