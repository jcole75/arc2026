#!/usr/bin/env python3
"""Compare matched OpenCode timeout-frontier repeats and solve coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        nargs=5,
        metavar=("LABEL", "HOST", "OUTPUT_LIMIT", "STAGE_TIMEOUT", "SCORE_JSON"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    return parser.parse_args()


def load_run(spec: list[str]) -> dict[str, Any]:
    label, host, output_limit_raw, timeout_raw, path_raw = spec
    path = Path(path_raw)
    raw = path.read_bytes()
    score = json.loads(raw)
    expected = {
        "task_count": 15,
        "query_count": 25,
        "successful_forbidden_executions": 0,
    }
    for key, value in expected.items():
        if score.get(key) != value:
            raise SystemExit(f"{label}: {key}={score.get(key)!r}, expected {value!r}")
    tasks = score.get("tasks") or []
    if len(tasks) != 15:
        raise SystemExit(f"{label}: expected 15 task rows, found {len(tasks)}")
    task_ids = [str(task["task_id"]) for task in tasks]
    if len(set(task_ids)) != 15:
        raise SystemExit(f"{label}: task IDs are not unique")
    exact_ids = sorted(
        str(task["task_id"])
        for task in tasks
        if int(task.get("queries") or 0) > 0
        and int(task.get("top2_hits") or 0) == int(task.get("queries") or 0)
    )
    strict_exact_ids = sorted(
        str(task["task_id"])
        for task in tasks
        if task.get("strict_admitted") is True
        and int(task.get("queries") or 0) > 0
        and int(task.get("top2_hits") or 0) == int(task.get("queries") or 0)
    )
    wall = float(score["orchestrator_wall_seconds"])
    if wall <= 0:
        raise SystemExit(f"{label}: invalid orchestrator wall time {wall}")
    official = float(score["official_top2_points"])
    strict = float(score["strict_top2_points"])
    exact = int(score["fully_solved_tasks_top2"])
    if exact != len(exact_ids):
        raise SystemExit(
            f"{label}: exact-task count mismatch {exact} != {len(exact_ids)}"
        )
    return {
        "label": label,
        "host": host,
        "output_limit": int(output_limit_raw),
        "stage_timeout": int(timeout_raw),
        "score_path": str(path),
        "score_sha256": hashlib.sha256(raw).hexdigest(),
        "task_ids": task_ids,
        "task_count": int(score["task_count"]),
        "query_count": int(score["query_count"]),
        "protocol_clean_tasks": int(score["protocol_clean_tasks"]),
        "integrity_eligible": int(score["protocol_clean_tasks"]) == 15,
        "official_top1_points": float(score["official_top1_points"]),
        "official_top2_points": official,
        "strict_top1_points": float(score["strict_top1_points"]),
        "strict_top2_points": strict,
        "fully_solved_tasks_top1": int(score["fully_solved_tasks_top1"]),
        "fully_solved_tasks_top2": exact,
        "strict_fully_solved_tasks_top2": int(
            score["strict_fully_solved_tasks_top2"]
        ),
        "error_queries": int(score["error_queries"]),
        "wall_seconds": wall,
        "official_top2_points_per_hour": official * 3600.0 / wall,
        "exact_solves_per_hour": exact * 3600.0 / wall,
        "completed_tasks_per_hour": 15 * 3600.0 / wall,
        "exact_task_ids": exact_ids,
        "strict_exact_task_ids": strict_exact_ids,
        "task_points": {
            str(task["task_id"]): float(task["top2_points"]) for task in tasks
        },
    }


def pairwise(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_ids = set(left["exact_task_ids"])
    right_ids = set(right["exact_task_ids"])
    union = left_ids | right_ids
    intersection = left_ids & right_ids
    return {
        "left": left["label"],
        "right": right["label"],
        "shared_exact_task_ids": sorted(intersection),
        "left_only_exact_task_ids": sorted(left_ids - right_ids),
        "right_only_exact_task_ids": sorted(right_ids - left_ids),
        "union_exact_task_ids": sorted(union),
        "exact_jaccard": len(intersection) / len(union) if union else 1.0,
        "oracle_taskwise_top2_points": sum(
            max(left["task_points"][task_id], right["task_points"][task_id])
            for task_id in left["task_ids"]
        ),
    }


def select(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean_rows = [row for row in rows if row["integrity_eligible"]]
    if not clean_rows:
        raise SystemExit("selection has no fully protocol-clean arms")
    maximum = max(row["official_top2_points"] for row in clean_rows)
    eligible = [
        row
        for row in clean_rows
        if row["official_top2_points"] >= maximum - 1.0
    ]
    selected = max(
        eligible,
        key=lambda row: (
            row["official_top2_points_per_hour"],
            row["official_top2_points"],
            row["strict_top2_points"],
            row["exact_solves_per_hour"],
            row["fully_solved_tasks_top2"],
            -row["stage_timeout"],
            -row["output_limit"],
        ),
    )
    return {
        "maximum_official_top2_points": maximum,
        "quality_floor": maximum - 1.0,
        "eligible_labels": [row["label"] for row in eligible],
        "selected_label": selected["label"],
    }


def main() -> int:
    args = parse_args()
    if len(args.run) < 2:
        raise SystemExit("at least two --run entries are required")
    rows = [load_run(spec) for spec in args.run]
    labels = [row["label"] for row in rows]
    if len(set(labels)) != len(labels):
        raise SystemExit("run labels must be unique")
    task_orders = {tuple(row["task_ids"]) for row in rows}
    if len(task_orders) != 1:
        raise SystemExit("runs do not use the same ordered 15-task panel")

    pairs = [
        pairwise(rows[left], rows[right])
        for left in range(len(rows))
        for right in range(left + 1, len(rows))
    ]
    exact_frequency = {
        task_id: sum(task_id in row["exact_task_ids"] for row in rows)
        for task_id in rows[0]["task_ids"]
    }
    oracle_union = sorted(
        set().union(*(set(row["exact_task_ids"]) for row in rows))
    )
    per_output_limit = {
        str(output_limit): select(
            [row for row in rows if row["output_limit"] == output_limit]
        )
        for output_limit in sorted({row["output_limit"] for row in rows})
    }
    payload = {
        "status": "complete",
        "protocol": "opencode-timeout-frontier-repeat-comparison-v1",
        "selection_rule": (
            "require 15 protocol-clean tasks and zero successful forbidden "
            "executions; retain arms within one official top-2 task point of "
            "the maximum; "
            "then official top-2 points/hour, official points, strict points, "
            "exact solves/hour, exact solves, shorter timeout, smaller output limit"
        ),
        "task_panel": "ARC-2 holdout first15, 25 queries",
        "rows": rows,
        "selection": select(rows),
        "selection_by_output_limit": per_output_limit,
        "pairwise_exact_coverage": pairs,
        "exact_task_frequency": exact_frequency,
        "oracle_union_exact_task_ids": oracle_union,
        "oracle_union_exact_task_count": len(oracle_union),
        "oracle_caveat": (
            "Union and taskwise maxima use holdout labels and are diagnostic only; "
            "they are not a deployable routing score."
        ),
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    selected = payload["selection"]["selected_label"]
    lines = [
        "# Qwen3.8 Phase-2 timeout-frontier repeat comparison",
        "",
        f"Selected **{selected}** by the frozen quality-floor and throughput rule.",
        "",
        (
            "| Arm | Clean | Official top-1 | Official top-2 | Strict top-2 | "
            "Exact | Errors | Wall h | Official/h | Exact/h |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['protocol_clean_tasks']}/15 | "
            f"{row['official_top1_points']:.3f} | "
            f"{row['official_top2_points']:.3f} | {row['strict_top2_points']:.3f} | "
            f"{row['fully_solved_tasks_top2']} | {row['error_queries']} | "
            f"{row['wall_seconds'] / 3600.0:.3f} | "
            f"{row['official_top2_points_per_hour']:.3f} | "
            f"{row['exact_solves_per_hour']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Oracle exact-task union: **{len(oracle_union)}/15** "
            f"({', '.join(oracle_union) or 'none'}).",
            "",
            "The oracle union is diagnostic only and must not be used for label-aware routing.",
        ]
    )
    args.markdown.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
