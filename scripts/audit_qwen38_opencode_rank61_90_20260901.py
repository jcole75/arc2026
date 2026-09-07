#!/usr/bin/env python3
"""Independently score one frozen OpenCode visible-SJF rank tranche."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comparison(result: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    points = float(result["official_top2_points"])
    wall = float(result["wall_seconds"])
    rate = points * 3600 / wall
    ref_points = float(reference["official_top2_points"])
    ref_wall = float(reference["wall_seconds"])
    ref_rate = float(reference["official_top2_points_per_wall_hour"])
    return {
        "official_top2_points_delta": points - ref_points,
        "exact_top2_tasks_delta": len(result["exact_top2_task_ids"])
        - len(reference["exact_top2_task_ids"]),
        "wall_ratio": wall / ref_wall,
        "points_per_hour_ratio": rate / ref_rate,
        "reference_official_top2_points": ref_points,
        "reference_exact_top2_tasks": len(reference["exact_top2_task_ids"]),
        "reference_wall_seconds": ref_wall,
        "reference_points_per_hour": ref_rate,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--reference-ranks1-audit", type=Path, required=True)
    parser.add_argument("--reference-ranks31-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        default="qwen38-opencode-prompt-ranks61-90-independent-audit-v1",
    )
    parser.add_argument("--expected-stage-timeout", type=float, default=1200.0)
    parser.add_argument("--expected-no-write-rescue", type=float, default=600.0)
    args = parser.parse_args()

    panel = load(args.panel)
    task_ids = [str(value) for value in panel["task_ids"]]
    solutions = load(args.solutions)
    submission = load(args.root / "submission.json")
    records_payload = load(args.root / "final.records.json")
    timing = load(args.root / "ARM_TIMING.json")
    ranks1 = load(args.reference_ranks1_audit)["arms"]["shortest30_overall"]
    ranks31 = load(args.reference_ranks31_audit)
    records = records_payload.get("records") or []
    metadata = records_payload.get("metadata") or {}

    failures: list[str] = []
    if not set(task_ids).issubset(submission):
        failures.append("selected submission task coverage mismatch")
    if {str(row["task_id"]) for row in records} != set(task_ids):
        failures.append("record task coverage mismatch")
    selected_jobs = (metadata.get("resume_manifest") or {}).get("selected_jobs") or []
    if {str(row["task_id"]) for row in selected_jobs} != set(task_ids):
        failures.append("resume-manifest selected-job mismatch")
    expected_settings = {
        "model_id": "qwen38-nvfp4",
        "opencode_variant": "xhigh",
        "concurrency": 8,
        "context_size": 65536,
        "output_limit": 32768,
        "stage_timeout": args.expected_stage_timeout,
        "no_write_rescue_timeout": args.expected_no_write_rescue,
        "max_unmodified_solver_steps": 6,
        "job_order": "visible-sjf",
        "prompt_only_test_inputs": True,
        "sandboxed": True,
        "sandbox_network_mode": "isolated",
        "single_code_only": True,
        "code_only_phase2_prompt": True,
    }
    for key, expected in expected_settings.items():
        if metadata.get(key) != expected:
            failures.append(f"setting mismatch: {key}")

    tasks = []
    for task_id in task_ids:
        predicted = submission[task_id]
        gold = solutions[task_id]
        if len(predicted) != len(gold):
            failures.append(f"query-count mismatch: {task_id}")
            continue
        hits1 = [row.get("attempt_1") == answer for row, answer in zip(predicted, gold, strict=True)]
        hits2 = [
            hit or row.get("attempt_2") == answer
            for row, answer, hit in zip(predicted, gold, hits1, strict=True)
        ]
        tasks.append(
            {
                "task_id": task_id,
                "query_count": len(gold),
                "query_hits_top1": sum(hits1),
                "query_hits_top2": sum(hits2),
                "top1_points": sum(hits1) / len(gold),
                "top2_points": sum(hits2) / len(gold),
                "exact_top1": all(hits1),
                "exact_top2": all(hits2),
            }
        )

    wall = float(timing["wall_seconds"])
    official1 = sum(row["top1_points"] for row in tasks)
    official2 = sum(row["top2_points"] for row in tasks)
    exact1 = [row["task_id"] for row in tasks if row["exact_top1"]]
    exact2 = [row["task_id"] for row in tasks if row["exact_top2"]]
    seconds_by_task: dict[str, float] = {}
    for row in records:
        seconds_by_task.setdefault(str(row["task_id"]), float(row["seconds"]))
    result: dict[str, Any] = {
        "format_version": 1,
        "protocol": args.protocol,
        "status": "passed" if not failures else "failed",
        "query_labels_available_to_generation": False,
        "panel_sha256": sha256(args.panel),
        "task_count": len(task_ids),
        "query_count": sum(row["query_count"] for row in tasks),
        "official_top1_points": official1,
        "official_top2_points": official2,
        "exact_top1_task_ids": exact1,
        "exact_top2_task_ids": exact2,
        "query_hits_top1": sum(row["query_hits_top1"] for row in tasks),
        "query_hits_top2": sum(row["query_hits_top2"] for row in tasks),
        "wall_seconds": wall,
        "official_top2_points_per_wall_hour": official2 * 3600 / wall,
        "exact_top2_tasks_per_wall_hour": len(exact2) * 3600 / wall,
        "tasks_per_wall_hour": len(task_ids) * 3600 / wall,
        "task_seconds_mean": statistics.mean(seconds_by_task.values()),
        "task_seconds_median": statistics.median(seconds_by_task.values()),
        "error_query_count": sum(bool(row.get("error")) for row in records),
        "training_pass_query_count": sum(row.get("training_ok_final") is True for row in records),
        "protocol_failures": failures,
        "protocol_clean": not failures,
        "tasks": tasks,
    }
    result["comparison_to_ranks1_30"] = comparison(result, ranks1)
    result["comparison_to_ranks31_60"] = comparison(result, ranks31)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "official_top2_points",
                    "exact_top2_task_ids",
                    "wall_seconds",
                    "official_top2_points_per_wall_hour",
                    "comparison_to_ranks1_30",
                    "comparison_to_ranks31_60",
                )
            },
            indent=2,
        )
    )
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
