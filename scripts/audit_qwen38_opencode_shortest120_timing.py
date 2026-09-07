#!/usr/bin/env python3
"""Independently score and compare the two shortest-task OpenCode timing arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


ARMS = {"shortest30_overall": "dev", "shortest30_single_query": "confirm"}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    task_ids: list[str],
) -> dict[str, Any]:
    tasks = []
    for task_id in task_ids:
        predicted = submission[task_id]
        gold = solutions[task_id]
        if len(predicted) != len(gold):
            raise ValueError(f"{task_id}: query-count mismatch")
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
    return {
        "official_top1_points": sum(row["top1_points"] for row in tasks),
        "official_top2_points": sum(row["top2_points"] for row in tasks),
        "exact_top1_task_ids": [row["task_id"] for row in tasks if row["exact_top1"]],
        "exact_top2_task_ids": [row["task_id"] for row in tasks if row["exact_top2"]],
        "query_hits_top1": sum(row["query_hits_top1"] for row in tasks),
        "query_hits_top2": sum(row["query_hits_top2"] for row in tasks),
        "query_count": sum(row["query_count"] for row in tasks),
        "tasks": tasks,
    }


def usage_output_tokens(record: dict[str, Any]) -> int:
    usage = record.get("usage") or {}
    for key in ("completion_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def audit_arm(
    root: Path,
    arm: str,
    panel_key: str,
    manifest: dict[str, Any],
    solutions: dict[str, Any],
) -> dict[str, Any]:
    arm_root = root / arm
    submission = load(arm_root / "submission.json")
    records_payload = load(arm_root / "final.records.json")
    timing = load(arm_root / "ARM_TIMING.json")
    task_ids = [str(value) for value in manifest[f"{panel_key}_task_ids"]]
    records = records_payload.get("records") or []
    metadata = records_payload.get("metadata") or {}
    record_task_ids = {str(row["task_id"]) for row in records}
    failures: list[str] = []
    if record_task_ids != set(task_ids):
        failures.append("record task coverage mismatch")
    panel_metadata = metadata.get("task_panel") or {}
    if panel_metadata.get("panel") != panel_key:
        failures.append("record panel name mismatch")
    if [str(value) for value in panel_metadata.get("task_ids") or []] != task_ids:
        failures.append("record panel binding mismatch")
    settings = (metadata.get("resume_manifest") or {}).get("settings") or {}
    if settings.get("prompt_only_test_inputs") is not True:
        failures.append("prompt-only test-input contract missing")
    if settings.get("opencode_sandbox") is not True:
        failures.append("OpenCode sandbox contract missing")
    if settings.get("sandbox_network_mode") != "isolated":
        failures.append("isolated-network contract missing")

    seconds_by_task: dict[str, float] = {}
    for row in records:
        seconds_by_task.setdefault(str(row["task_id"]), float(row["seconds"]))
    task_seconds = list(seconds_by_task.values())
    wall_seconds = float(timing["wall_seconds"])
    scored = score(submission, solutions, task_ids)
    scored.update(
        {
            "arm": arm,
            "panel_key": panel_key,
            "task_count": len(task_ids),
            "wall_seconds": wall_seconds,
            "tasks_per_wall_hour": len(task_ids) * 3600 / wall_seconds,
            "queries_per_wall_hour": scored["query_count"] * 3600 / wall_seconds,
            "official_top2_points_per_wall_hour": (
                scored["official_top2_points"] * 3600 / wall_seconds
            ),
            "task_seconds_mean": statistics.mean(task_seconds),
            "task_seconds_median": statistics.median(task_seconds),
            "aggregate_output_tokens": sum(usage_output_tokens(row) for row in records),
            "error_query_count": sum(bool(row.get("error")) for row in records),
            "protocol_failures": failures,
            "protocol_clean": not failures,
        }
    )
    return scored


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load(args.manifest)
    solutions = load(args.solutions)
    results = {
        arm: audit_arm(args.root, arm, panel, manifest, solutions)
        for arm, panel in ARMS.items()
    }
    overall = results["shortest30_overall"]
    single = results["shortest30_single_query"]
    payload = {
        "format_version": 1,
        "protocol": "qwen38-opencode-shortest120-timing-independent-audit-v1",
        "status": "passed" if all(row["protocol_clean"] for row in results.values()) else "failed",
        "query_labels_available_to_generation": False,
        "arms": results,
        "comparison": {
            "single_overall_wall_ratio": single["wall_seconds"] / overall["wall_seconds"],
            "single_overall_task_seconds_mean_ratio": (
                single["task_seconds_mean"] / overall["task_seconds_mean"]
            ),
            "single_overall_task_seconds_median_ratio": (
                single["task_seconds_median"] / overall["task_seconds_median"]
            ),
            "single_minus_overall_official_top2_points": (
                single["official_top2_points"] - overall["official_top2_points"]
            ),
        },
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["comparison"], sort_keys=True))
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
