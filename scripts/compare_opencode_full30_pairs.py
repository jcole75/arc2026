#!/usr/bin/env python3
"""Compare disjoint first15+second15 OpenCode pairs as full holdout30 arms."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        action="append",
        nargs=7,
        metavar=(
            "LABEL",
            "HOST",
            "OUTPUT_LIMIT",
            "STAGE_TIMEOUT",
            "FIRST15_SCORE",
            "SECOND15_SCORE",
            "NOTES",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    return parser.parse_args()


def _load_panel(label: str, path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    score = json.loads(raw)
    for key, value in {
        "task_count": 15,
        "query_count": 25,
        "successful_forbidden_executions": 0,
    }.items():
        if score.get(key) != value:
            raise SystemExit(
                f"{label}: {path}: {key}={score.get(key)!r}, expected {value!r}"
            )
    tasks = score.get("tasks") or []
    if len(tasks) != 15:
        raise SystemExit(f"{label}: {path}: expected 15 task rows, found {len(tasks)}")
    task_ids = [str(task["task_id"]) for task in tasks]
    if len(set(task_ids)) != 15:
        raise SystemExit(f"{label}: {path}: task IDs are not unique")
    exact_ids = sorted(
        str(task["task_id"])
        for task in tasks
        if int(task.get("queries") or 0) > 0
        and int(task.get("top2_hits") or 0) == int(task.get("queries") or 0)
    )
    if int(score["fully_solved_tasks_top2"]) != len(exact_ids):
        raise SystemExit(f"{label}: {path}: exact-task total does not match task rows")
    wall = float(score["orchestrator_wall_seconds"])
    if wall <= 0:
        raise SystemExit(f"{label}: {path}: invalid wall time {wall}")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "task_ids": task_ids,
        "query_count": int(score["query_count"]),
        "protocol_clean_tasks": int(score["protocol_clean_tasks"]),
        "successful_forbidden_executions": int(
            score["successful_forbidden_executions"]
        ),
        "official_top1_points": float(score["official_top1_points"]),
        "official_top2_points": float(score["official_top2_points"]),
        "strict_top1_points": float(score["strict_top1_points"]),
        "strict_top2_points": float(score["strict_top2_points"]),
        "fully_solved_tasks_top1": int(score["fully_solved_tasks_top1"]),
        "fully_solved_tasks_top2": int(score["fully_solved_tasks_top2"]),
        "strict_fully_solved_tasks_top2": int(
            score["strict_fully_solved_tasks_top2"]
        ),
        "error_queries": int(score["error_queries"]),
        "wall_seconds": wall,
        "exact_task_ids": exact_ids,
        "task_points": {
            str(task["task_id"]): float(task["top2_points"]) for task in tasks
        },
    }


def load_config(spec: list[str]) -> dict[str, Any]:
    (
        label,
        host,
        output_limit_raw,
        timeout_raw,
        first_raw,
        second_raw,
        notes,
    ) = spec
    panels = [
        _load_panel(label, Path(first_raw)),
        _load_panel(label, Path(second_raw)),
    ]
    first_ids = set(panels[0]["task_ids"])
    second_ids = set(panels[1]["task_ids"])
    overlap = sorted(first_ids & second_ids)
    if overlap:
        raise SystemExit(f"{label}: panels overlap: {overlap}")
    task_ids = panels[0]["task_ids"] + panels[1]["task_ids"]
    if len(set(task_ids)) != 30:
        raise SystemExit(f"{label}: panels do not form 30 unique tasks")
    wall = sum(panel["wall_seconds"] for panel in panels)
    official_top2 = sum(panel["official_top2_points"] for panel in panels)
    exact_top2 = sum(panel["fully_solved_tasks_top2"] for panel in panels)
    return {
        "label": label,
        "host": host,
        "output_limit": int(output_limit_raw),
        "stage_timeout": int(timeout_raw),
        "notes": notes,
        "panels": panels,
        "task_ids": task_ids,
        "task_count": 30,
        "query_count": sum(panel["query_count"] for panel in panels),
        "protocol_clean_tasks": sum(
            panel["protocol_clean_tasks"] for panel in panels
        ),
        "successful_forbidden_executions": sum(
            panel["successful_forbidden_executions"] for panel in panels
        ),
        "integrity_eligible": all(
            panel["protocol_clean_tasks"] == 15
            and panel["successful_forbidden_executions"] == 0
            for panel in panels
        ),
        "official_top1_points": sum(
            panel["official_top1_points"] for panel in panels
        ),
        "official_top2_points": official_top2,
        "official_task_macro_top2": official_top2 / 30.0,
        "strict_top1_points": sum(
            panel["strict_top1_points"] for panel in panels
        ),
        "strict_top2_points": sum(
            panel["strict_top2_points"] for panel in panels
        ),
        "fully_solved_tasks_top1": sum(
            panel["fully_solved_tasks_top1"] for panel in panels
        ),
        "fully_solved_tasks_top2": exact_top2,
        "strict_fully_solved_tasks_top2": sum(
            panel["strict_fully_solved_tasks_top2"] for panel in panels
        ),
        "error_queries": sum(panel["error_queries"] for panel in panels),
        "wall_seconds": wall,
        "official_top2_points_per_hour": official_top2 * 3600.0 / wall,
        "exact_solves_per_hour": exact_top2 * 3600.0 / wall,
        "completed_tasks_per_hour": 30 * 3600.0 / wall,
        "exact_task_ids": sorted(
            task_id for panel in panels for task_id in panel["exact_task_ids"]
        ),
        "task_points": {
            task_id: point
            for panel in panels
            for task_id, point in panel["task_points"].items()
        },
    }


def select(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [row for row in rows if row["integrity_eligible"]]
    if not clean:
        raise SystemExit("selection has no fully protocol-clean full30 arms")
    maximum = max(row["official_top2_points"] for row in clean)
    eligible = [
        row for row in clean if row["official_top2_points"] >= maximum - 1.0
    ]
    selected = max(
        eligible,
        key=lambda row: (
            row["official_top2_points_per_hour"],
            row["official_top2_points"],
            row["strict_top2_points"],
            row["exact_solves_per_hour"],
            row["fully_solved_tasks_top2"],
            -row["output_limit"],
        ),
    )
    return {
        "maximum_official_top2_points": maximum,
        "quality_floor": maximum - 1.0,
        "eligible_labels": [row["label"] for row in eligible],
        "selected_label": selected["label"],
    }


def pairwise(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    if set(left["task_ids"]) != set(right["task_ids"]):
        raise SystemExit("full30 configurations do not cover the same task set")
    left_exact = set(left["exact_task_ids"])
    right_exact = set(right["exact_task_ids"])
    union = left_exact | right_exact
    shared = left_exact & right_exact
    return {
        "left": left["label"],
        "right": right["label"],
        "shared_exact_task_ids": sorted(shared),
        "left_only_exact_task_ids": sorted(left_exact - right_exact),
        "right_only_exact_task_ids": sorted(right_exact - left_exact),
        "union_exact_task_ids": sorted(union),
        "exact_jaccard": len(shared) / len(union) if union else 1.0,
        "oracle_taskwise_top2_points": sum(
            max(left["task_points"][task_id], right["task_points"][task_id])
            for task_id in left["task_ids"]
        ),
    }


def main() -> int:
    args = parse_args()
    if len(args.config) < 2:
        raise SystemExit("at least two --config entries are required")
    rows = [load_config(spec) for spec in args.config]
    labels = [row["label"] for row in rows]
    if len(set(labels)) != len(labels):
        raise SystemExit("configuration labels must be unique")
    task_sets = {frozenset(row["task_ids"]) for row in rows}
    if len(task_sets) != 1:
        raise SystemExit("full30 configurations do not cover the same task set")
    pairs = [
        pairwise(rows[left], rows[right])
        for left in range(len(rows))
        for right in range(left + 1, len(rows))
    ]
    payload = {
        "status": "complete",
        "protocol": "opencode-phase2-disjoint-panels-full30-comparison-v1",
        "selection_rule": (
            "require 30 protocol-clean tasks and zero successful forbidden "
            "executions; retain configurations within one official top-2 task "
            "point of the maximum; then official points/hour, official points, "
            "strict points, exact solves/hour, exact solves, smaller output limit"
        ),
        "task_panel": "ARC-2 holdout30, 50 queries, two disjoint 15-task runs",
        "rows": rows,
        "selection": select(rows),
        "pairwise_exact_coverage": pairs,
        "oracle_caveat": (
            "Taskwise maxima and exact-task unions use holdout labels and are "
            "diagnostic only; they are not a deployable routing policy."
        ),
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        "# Qwen3.8 Phase-2 full-holdout30 comparison",
        "",
        f"Selected **{payload['selection']['selected_label']}** by the frozen "
        "quality-floor and throughput rule.",
        "",
        (
            "| Configuration | Clean | Official top-1 | Official top-2 | "
            "Strict top-2 | Exact | Errors | Wall h | Official/h | Exact/h |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['protocol_clean_tasks']}/30 | "
            f"{row['official_top1_points']:.3f} | "
            f"{row['official_top2_points']:.3f} | "
            f"{row['strict_top2_points']:.3f} | "
            f"{row['fully_solved_tasks_top2']} | {row['error_queries']} | "
            f"{row['wall_seconds'] / 3600.0:.3f} | "
            f"{row['official_top2_points_per_hour']:.3f} | "
            f"{row['exact_solves_per_hour']:.3f} |"
        )
    for pair in pairs:
        lines.extend(
            [
                "",
                f"Exact-task union for {pair['left']} + {pair['right']}: "
                f"**{len(pair['union_exact_task_ids'])}/30**.",
            ]
        )
    lines.extend(
        [
            "",
            "Exact-task unions and taskwise maxima are diagnostic only and must "
            "not be used for label-aware routing.",
        ]
    )
    args.markdown.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
