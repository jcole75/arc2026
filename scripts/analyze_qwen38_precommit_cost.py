#!/usr/bin/env python3
"""Audit candidate yield and resource cost of frozen Qwen3.8 precommit stages."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_task_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    by_task: dict[str, dict[str, Any]] = {}
    for record in payload["records"]:
        task_id = str(record["task_id"])
        previous = by_task.setdefault(task_id, record)
        for key in ("stages", "seconds"):
            if previous.get(key) != record.get(key):
                raise ValueError(f"task-group record drift for {task_id}: {key}")
    return [by_task[task_id] for task_id in sorted(by_task)]


def stage(record: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [row for row in record["stages"] if row.get("name") == name]
    if len(matches) != 1:
        raise ValueError(
            f"expected one {name} stage for {record['task_id']}, got {len(matches)}"
        )
    return matches[0]


def numeric_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty list")
    ordered = sorted(values)
    return {
        "count": len(values),
        "total": sum(values),
        "mean": sum(values) / len(values),
        "min": ordered[0],
        "median": ordered[len(ordered) // 2],
        "max": ordered[-1],
    }


def summarize_source(
    *,
    name: str,
    path: Path,
    expected_tasks: int,
    precommit_name: str,
    solver_name: str,
) -> dict[str, Any]:
    payload = load(path)
    query_records = payload["records"]
    records = unique_task_records(payload)
    if len(records) != expected_tasks:
        raise ValueError(f"{name}: expected {expected_tasks} tasks, got {len(records)}")

    precommit_rows = [stage(record, precommit_name) for record in records]
    solver_rows = [stage(record, solver_name) for record in records]
    precommit_seconds = [float(row["seconds"]) for row in precommit_rows]
    solver_seconds = [float(row["seconds"]) for row in solver_rows]
    precommit_completion_tokens = [
        int(row.get("model_result", {}).get("usage", {}).get("completion_tokens", 0))
        for row in precommit_rows
    ]
    attempt2_present = [record.get("attempt_2") is not None for record in query_records]
    precommit_failures = [
        bool(record.get("audit", {}).get("precommit_parse_failed"))
        for record in records
    ]
    finish_reasons = Counter(
        str(row.get("model_result", {}).get("finish_reason"))
        for row in precommit_rows
    )

    return {
        "name": name,
        "records_path": str(path),
        "records_sha256": sha256(path),
        "task_count": len(records),
        "query_record_count": len(query_records),
        "attempt_1_sources": dict(
            sorted(
                Counter(str(row.get("attempt_1_source")) for row in query_records).items()
            )
        ),
        "attempt_2_sources": dict(
            sorted(
                Counter(str(row.get("attempt_2_source")) for row in query_records).items()
            )
        ),
        "precommit_parse_failed_tasks": sum(precommit_failures),
        "attempt_2_candidate_present_query_records": sum(attempt2_present),
        "precommit_finish_reasons": dict(sorted(finish_reasons.items())),
        "precommit_seconds": numeric_summary(precommit_seconds),
        "precommit_completion_tokens": numeric_summary(
            [float(value) for value in precommit_completion_tokens]
        ),
        "solver_seconds": numeric_summary(solver_seconds),
        "precommit_share_of_stage_seconds": sum(precommit_seconds)
        / (sum(precommit_seconds) + sum(solver_seconds)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    reporting = plan["reporting"]
    rows = [
        summarize_source(
            name=str(source["name"]),
            path=Path(source["records"]),
            expected_tasks=int(reporting["required_task_count_per_source"]),
            precommit_name=str(reporting["precommit_stage_name"]),
            solver_name=str(reporting["solver_stage_name"]),
        )
        for source in plan["sources"]
    ]
    total_tasks = sum(int(row["task_count"]) for row in rows)
    total_precommit_seconds = sum(
        float(row["precommit_seconds"]["total"]) for row in rows
    )
    total_solver_seconds = sum(float(row["solver_seconds"]["total"]) for row in rows)
    total_precommit_tokens = sum(
        int(row["precommit_completion_tokens"]["total"]) for row in rows
    )
    total_attempt2 = sum(
        int(row["attempt_2_candidate_present_query_records"]) for row in rows
    )
    total_failures = sum(int(row["precommit_parse_failed_tasks"]) for row in rows)
    payload = {
        "format_version": 1,
        "protocol": plan["protocol"],
        "plan_sha256": sha256(args.plan),
        "selection_used_solution_labels": False,
        "analysis_uses_solution_labels": False,
        "sources": rows,
        "aggregate": {
            "task_count": total_tasks,
            "precommit_parse_failed_tasks": total_failures,
            "attempt_2_candidate_present_query_records": total_attempt2,
            "precommit_seconds": total_precommit_seconds,
            "precommit_hours": total_precommit_seconds / 3600.0,
            "precommit_completion_tokens": total_precommit_tokens,
            "solver_seconds": total_solver_seconds,
            "precommit_share_of_stage_seconds": total_precommit_seconds
            / (total_precommit_seconds + total_solver_seconds),
        },
        "decision": {
            "candidate_yield": "zero" if total_attempt2 == 0 else "nonzero",
            "requires_matched_generation_gate": True,
            "allowed_inference": (
                "The frozen precommit outputs supplied no active submission candidate. "
                "Removing precommit would recover its measured compute cost, but solver "
                "quality must be checked with the solver budget and all other settings fixed."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
