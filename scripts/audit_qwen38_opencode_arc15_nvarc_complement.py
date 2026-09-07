#!/usr/bin/env python3
"""Independently score OpenCode and deployable merges against frozen NVARC93k."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def is_fallback(grid: Any) -> bool:
    return grid == [[0]]


def hit(candidates: list[Any], answer: Any) -> bool:
    return any(candidate == answer for candidate in candidates)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--nvarc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    panel = load(args.panel)
    task_ids = [str(value) for value in panel["dev_task_ids"]]
    solutions = load(args.solutions)
    nvarc = load(args.nvarc)
    opencode = load(args.root / "submission.json")
    records_payload = load(args.root / "final.records.json")
    records = records_payload.get("records") or []
    metadata = records_payload.get("metadata") or {}
    failures: list[str] = []
    if {str(row["task_id"]) for row in records} != set(task_ids):
        failures.append("record task coverage mismatch")
    if len(records) != 30:
        failures.append("record query coverage mismatch")
    panel_metadata = metadata.get("task_panel") or {}
    if panel_metadata.get("panel") != "dev":
        failures.append("record panel name mismatch")
    if [str(value) for value in panel_metadata.get("task_ids") or []] != task_ids:
        failures.append("record panel binding mismatch")
    settings = (metadata.get("resume_manifest") or {}).get("settings") or {}
    if settings.get("prompt_only_test_inputs") is not True:
        failures.append("prompt-only contract missing")
    if settings.get("opencode_sandbox") is not True:
        failures.append("sandbox contract missing")
    if settings.get("sandbox_network_mode") != "isolated":
        failures.append("isolated-network contract missing")

    policy_names = (
        "nvarc_top2",
        "opencode_top2",
        "nvarc1_opencode1",
        "nvarc1_opencode2",
        "nvarc_fallback_only",
        "four_candidate_union",
    )
    task_rows = []
    for task_id in task_ids:
        gold_rows = solutions[task_id]
        left_rows = nvarc[task_id]
        right_rows = opencode[task_id]
        if not (len(gold_rows) == len(left_rows) == len(right_rows) == 1):
            raise ValueError(f"{task_id}: expected one query")
        answer = gold_rows[0]
        left = left_rows[0]
        right = right_rows[0]
        candidates = {
            "nvarc_top2": [left["attempt_1"], left["attempt_2"]],
            "opencode_top2": [right["attempt_1"], right["attempt_2"]],
            "nvarc1_opencode1": [left["attempt_1"], right["attempt_1"]],
            "nvarc1_opencode2": [left["attempt_1"], right["attempt_2"]],
            "nvarc_fallback_only": [
                left["attempt_1"],
                right["attempt_1"] if is_fallback(left["attempt_2"]) else left["attempt_2"],
            ],
            "four_candidate_union": [
                left["attempt_1"], left["attempt_2"], right["attempt_1"], right["attempt_2"]
            ],
        }
        task_rows.append(
            {
                "task_id": task_id,
                "nvarc_attempt2_is_fallback": is_fallback(left["attempt_2"]),
                "hits": {name: hit(values, answer) for name, values in candidates.items()},
            }
        )

    policies = {}
    baseline_hits = {row["task_id"] for row in task_rows if row["hits"]["nvarc_top2"]}
    for name in policy_names:
        solved = {row["task_id"] for row in task_rows if row["hits"][name]}
        policies[name] = {
            "official_top2_points": float(len(solved)),
            "exact_tasks": len(solved),
            "query_hits": len(solved),
            "gained_over_nvarc": sorted(solved - baseline_hits),
            "lost_from_nvarc": sorted(baseline_hits - solved),
        }
    timing = load(args.root / "ARM_TIMING.json")
    wall = float(timing["wall_seconds"])
    policies["opencode_top2"]["points_per_wall_hour"] = (
        policies["opencode_top2"]["official_top2_points"] * 3600 / wall
    )
    deployable = ("nvarc1_opencode1", "nvarc1_opencode2", "nvarc_fallback_only")
    best = max(deployable, key=lambda name: policies[name]["official_top2_points"])
    payload = {
        "format_version": 1,
        "protocol": "qwen38-opencode-arc15-nvarc93k-complement-independent-audit-v1",
        "status": "passed" if not failures else "failed",
        "generation_used_solution_labels": False,
        "offline_scorer_used_solution_labels": True,
        "task_count": len(task_ids),
        "query_count": len(task_ids),
        "wall_seconds": wall,
        "error_query_count": sum(bool(row.get("error")) for row in records),
        "policies": policies,
        "best_deployable_policy": best,
        "promotion": {
            "approved": bool(
                not failures
                and policies[best]["official_top2_points"] > policies["nvarc_top2"]["official_top2_points"]
                and not policies[best]["lost_from_nvarc"]
            ),
            "requires_positive_delta": True,
            "requires_zero_losses": True,
        },
        "protocol_failures": failures,
        "tasks": task_rows,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"best": best, "promotion": payload["promotion"]}, sort_keys=True))
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
