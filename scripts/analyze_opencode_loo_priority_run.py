#!/usr/bin/env python3
"""Summarize a terminal charged LOO-priority OpenCode run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def summarize(root: Path, run_id: str) -> dict[str, Any]:
    budget = read(root / "BUDGET_RESULT.json")
    score = read(root / "HOST_SCORE.json")
    records = read(root / "text/pilot/records.json")
    screen = read(root / "text/loo_priority_screen/SCREEN_RECEIPT.json")
    manifest_path = root / "text/loo_priority_screen/task_order_manifest.json"
    manifest = read(manifest_path)
    rows = manifest.get("rows") or []
    if len(rows) != 120 or len({row["task_id"] for row in rows}) != 120:
        raise ValueError("runtime priority manifest must cover 120 unique tasks")
    ranked = sorted(rows, key=lambda row: (-float(row["mean_pixel_accuracy"]), row["task_id"]))
    quintile = {
        row["task_id"]: min(5, math.floor(index * 5 / len(ranked)) + 1)
        for index, row in enumerate(ranked)
    }
    route = {row["task_id"]: row for row in rows}
    score_rows = {str(row["task_id"]): row for row in score.get("task_rows") or []}
    record_rows: dict[str, list[dict[str, Any]]] = {}
    for row in records.get("records") or []:
        record_rows.setdefault(str(row.get("task_id")), []).append(row)

    cells: dict[str, dict[str, Any]] = {}
    for task_id, routing in route.items():
        scored = score_rows.get(task_id) or {}
        complete = bool(scored.get("complete"))
        training_perfect = any(
            row.get("training_ok_final") is True for row in record_rows.get(task_id, [])
        )
        role = str(routing["admission_role"])
        key = f"q{quintile[task_id]}:{role}"
        cell = cells.setdefault(key, {
            "priority_quintile": quintile[task_id],
            "admission_role": role,
            "tasks": 0,
            "completed_tasks": 0,
            "training_perfect_tasks": 0,
            "top2_exact_outputs": 0,
            "official_top2_points": 0.0,
        })
        cell["tasks"] += 1
        cell["completed_tasks"] += int(complete)
        cell["training_perfect_tasks"] += int(training_perfect)
        if complete:
            hits = int(scored.get("top2_hits") or 0)
            queries = int(scored.get("query_count") or routing["visible_query_count"])
            cell["top2_exact_outputs"] += hits
            cell["official_top2_points"] += hits / queries

    sample_usage = []
    for index in (1, 2):
        attempts = root / f"text/loo_priority_screen/sample{index}/scored_attempts.jsonl"
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "requests": 0}
        for line in attempts.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            item = row.get("usage") or {}
            usage["prompt_tokens"] += int(item.get("prompt_tokens") or 0)
            usage["completion_tokens"] += int(item.get("completion_tokens") or 0)
            usage["total_tokens"] += int(item.get("total_tokens") or 0)
            usage["requests"] += 1
        sample_usage.append(usage)
    screen_tokens = {
        key: sum(sample[key] for sample in sample_usage)
        for key in sample_usage[0]
    }
    charged = float(budget["actual_elapsed_seconds"])
    outputs = int(score["top2_hits"])
    scored_rows = score.get("task_rows") or []
    official_top1 = score.get("official_top1_points")
    official_top2 = score.get("official_top2_points")
    if official_top1 is None:
        official_top1 = sum(
            float(row.get("top1_hits") or 0) / int(row["query_count"])
            for row in scored_rows if int(row.get("query_count") or 0) > 0
        )
    if official_top2 is None:
        official_top2 = sum(
            float(row.get("top2_hits") or 0) / int(row["query_count"])
            for row in scored_rows if int(row.get("query_count") or 0) > 0
        )
    return {
        "schema": "opencode-loo-priority-full120-result-v1",
        "status": "complete",
        "run_id": run_id,
        "runtime_policy": "taskcap1200" if "taskcap1200" in run_id else "uncapped",
        "startup_through_cleanup_seconds": charged,
        "screen_wall_seconds": float(screen["wall_seconds"]),
        "screen_tokens": screen_tokens,
        "returned_task_groups": int(score["complete_tasks"]),
        "task_count": int(score["task_count"]),
        "query_count": int(score["query_count"]),
        "top1_exact_outputs": int(score["top1_hits"]),
        "top2_exact_outputs": outputs,
        "top2_exact_outputs_per_hour": outputs * 3600.0 / charged,
        "official_top1_points": float(official_top1),
        "official_top2_points": float(official_top2),
        "priority_breakdown": sorted(
            cells.values(), key=lambda cell: (cell["priority_quintile"], cell["admission_role"])
        ),
        "exploration_tasks": sum(row["admission_role"] == "exploration" for row in rows),
        "query_labels_deployed": False,
        "evidence_sha256": {
            "BUDGET_RESULT.json": sha(root / "BUDGET_RESULT.json"),
            "HOST_SCORE.json": sha(root / "HOST_SCORE.json"),
            "records.json": sha(root / "text/pilot/records.json"),
            "submission.json": sha(root / "text/pilot/submission.json"),
            "SCREEN_RECEIPT.json": sha(root / "text/loo_priority_screen/SCREEN_RECEIPT.json"),
            "task_order_manifest.json": sha(manifest_path),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run_root, args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
