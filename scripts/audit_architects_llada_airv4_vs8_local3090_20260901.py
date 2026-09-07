#!/usr/bin/env python3
"""Score matched local LLaDA AIRV4/AIRV8 runs after generation is terminal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def score(submission: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    tasks = []
    for task_id in ("task_82", "task_100"):
        row = submission[task_id][0]
        gold = solutions[task_id][0]
        hit1 = row["attempt_1"] == gold
        hit2 = hit1 or row["attempt_2"] == gold
        tasks.append(
            {
                "task_id": task_id,
                "top1": hit1,
                "top2": hit2,
                "attempt2_exact": row["attempt_2"] == gold,
            }
        )
    return {
        "official_top1_points": sum(row["top1"] for row in tasks),
        "official_top2_points": sum(row["top2"] for row in tasks),
        "exact_top2_task_ids": [row["task_id"] for row in tasks if row["top2"]],
        "tasks": tasks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solutions = load(args.solutions)
    arms = {}
    failures = []
    for name in ("airv8", "airv4"):
        run = load(args.root / name / "run.json")
        submission = load(args.root / name / "submission_step_16.json")
        if run.get("status") != "complete" or run.get("task_ids") != ["task_82", "task_100"]:
            failures.append(f"{name} terminal task coverage mismatch")
        reports = {row["task_id"]: row for row in run["task_reports"]}
        if any(len(reports[task_id].get("training") or []) != 16 for task_id in reports):
            failures.append(f"{name} did not execute TTT16 for both disagreements")
        arms[name] = {
            **score(submission, solutions),
            "wall_seconds": float(run["wall_seconds"]),
            "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
            "early_stopped_task_ids": run.get("early_stopped_task_ids") or [],
        }
    a8 = arms["airv8"]
    a4 = arms["airv4"]
    task100_a4 = next(row for row in a4["tasks"] if row["task_id"] == "task_100")
    task82_a4 = next(row for row in a4["tasks"] if row["task_id"] == "task_82")
    promotion = {
        "task100_attempt2_exact": task100_a4["attempt2_exact"],
        "task82_not_top2": not task82_a4["top2"],
        "official_top2_preserved": a4["official_top2_points"] >= a8["official_top2_points"],
        "wall_reduced": a4["wall_seconds"] < a8["wall_seconds"],
    }
    payload = {
        "format_version": 1,
        "protocol": "architects-llada-airv4-vs8-matched2-local3090-audit-v1",
        "status": "passed" if not failures else "failed",
        "query_labels_available_to_generation": False,
        "arms": arms,
        "comparison": {
            "airv4_minus_airv8_official_top2": (
                a4["official_top2_points"] - a8["official_top2_points"]
            ),
            "airv4_wall_fraction": a4["wall_seconds"] / a8["wall_seconds"],
            "airv4_wall_seconds_saved": a8["wall_seconds"] - a4["wall_seconds"],
            "airv4_speedup": a8["wall_seconds"] / a4["wall_seconds"],
        },
        "promotion_checks": promotion,
        "promotion_pass": not failures and all(promotion.values()),
        "protocol_failures": failures,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
