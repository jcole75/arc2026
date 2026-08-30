#!/usr/bin/env python3
"""Audit a label-safe second-attempt run against its frozen primary submission."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def score_submission(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    task_ids: list[str],
) -> dict[str, Any]:
    task_rows: list[dict[str, Any]] = []
    points1 = points2 = 0.0
    query1 = query2 = 0
    exact1: list[str] = []
    exact2: list[str] = []
    query_count = 0
    for task_id in task_ids:
        truth = solutions[task_id]
        predicted = submission[task_id]
        if len(predicted) != len(truth):
            raise ValueError(f"query count drift for {task_id}")
        hits1: list[bool] = []
        hits2: list[bool] = []
        for row, expected in zip(predicted, truth, strict=True):
            hit1 = row.get("attempt_1") == expected
            hit2 = hit1 or row.get("attempt_2") == expected
            hits1.append(hit1)
            hits2.append(hit2)
        p1 = sum(hits1) / len(hits1)
        p2 = sum(hits2) / len(hits2)
        points1 += p1
        points2 += p2
        query1 += sum(hits1)
        query2 += sum(hits2)
        query_count += len(hits1)
        if all(hits1):
            exact1.append(task_id)
        if all(hits2):
            exact2.append(task_id)
        task_rows.append(
            {
                "task_id": task_id,
                "top1_points": p1,
                "top2_points": p2,
                "query_top1": sum(hits1),
                "query_top2": sum(hits2),
            }
        )
    return {
        "official_top1_points": points1,
        "official_top2_points": points2,
        "official_task_macro_top1": points1 / len(task_ids),
        "official_task_macro_top2": points2 / len(task_ids),
        "query_top1": query1,
        "query_top2": query2,
        "query_count": query_count,
        "fully_solved_tasks_top1": len(exact1),
        "fully_solved_tasks_top2": len(exact2),
        "exact_top1_task_ids": exact1,
        "exact_top2_task_ids": exact2,
        "tasks": task_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--independent-score", type=Path, required=True)
    parser.add_argument("--sandbox-audit", type=Path, required=True)
    parser.add_argument("--static-audit", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-key", default="dev_task_ids")
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--stage-timeout", type=float, required=True)
    parser.add_argument("--matched-control-wall", type=float)
    parser.add_argument("--matched-control-delta", type=float)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline = load(args.baseline)
    final = load(args.final)
    manifest = load(args.baseline_manifest)
    records_payload = load(args.records)
    score = load(args.independent_score)
    sandbox = load(args.sandbox_audit)
    static = load(args.static_audit)
    panel = load(args.panel)
    solutions = load(args.solutions)
    task_ids = [str(value) for value in panel[args.panel_key]]
    expected_queries = sum(len(solutions[task_id]) for task_id in task_ids)

    primary_changes: list[dict[str, Any]] = []
    for task_id in task_ids:
        before_rows = baseline[task_id]
        after_rows = final[task_id]
        if len(before_rows) != len(after_rows):
            raise ValueError(f"final query count drift for {task_id}")
        for test_index, (before, after) in enumerate(
            zip(before_rows, after_rows, strict=True)
        ):
            if before.get("attempt_1") != after.get("attempt_1"):
                primary_changes.append(
                    {"task_id": task_id, "test_index": test_index}
                )

    before = score_submission(baseline, solutions, task_ids)
    after = score_submission(final, solutions, task_ids)
    lost = sorted(
        set(before["exact_top2_task_ids"]) - set(after["exact_top2_task_ids"])
    )
    gained = sorted(
        set(after["exact_top2_task_ids"]) - set(before["exact_top2_task_ids"])
    )
    record_tasks = {
        str(row.get("task_id")) for row in records_payload.get("records") or []
    }
    checks = {
        "task_count": score.get("task_count") == len(task_ids),
        "query_count": score.get("query_count") == expected_queries,
        "record_tasks_match_panel": record_tasks == set(task_ids),
        "protocol_clean_tasks": score.get("protocol_clean_tasks") == len(task_ids),
        "zero_successful_forbidden_executions": score.get(
            "successful_forbidden_executions"
        )
        == 0,
        "complete_task_timing": score.get("task_time_complete") is True,
        "sandbox_clean": sandbox.get("clean") is True,
        "static_protocol_clean": static.get("clean") is True,
        "primary_preserved_byte_identically": not primary_changes,
        "no_fully_solved_primary_lost": not lost,
        "manifest_task_ids_match_panel": manifest.get("task_ids") == task_ids,
        "manifest_query_count": manifest.get("query_count") == expected_queries,
        "manifest_label_safe": manifest.get("solution_file_read") is False,
    }
    wall = float(score.get("orchestrator_wall_seconds") or 0.0)
    delta = after["official_top2_points"] - before["official_top2_points"]
    retained_control_delta = (
        delta + 1e-12 >= args.matched_control_delta
        if args.matched_control_delta is not None
        else None
    )
    faster_than_control = (
        wall > 0 and wall < args.matched_control_wall
        if args.matched_control_wall is not None
        else None
    )
    quality_and_speed_gate = bool(
        all(checks.values())
        and retained_control_delta is True
        and faster_than_control is True
    ) if args.matched_control_delta is not None and args.matched_control_wall is not None else None
    comparison = {
        "status": "audited" if all(checks.values()) else "audit_failed",
        "checks": checks,
        "baseline": before,
        "final_hybrid": after,
        "delta_official_top2_points": delta,
        "gained_fully_solved_task_ids": gained,
        "lost_fully_solved_task_ids": lost,
        "primary_changes": primary_changes,
        "generation_wall_seconds": wall,
        "stage_timeout_seconds": args.stage_timeout,
        "added_official_points_per_generation_hour": (
            delta * 3600.0 / wall if wall else None
        ),
        "added_fully_solved_tasks_per_generation_hour": (
            len(gained) * 3600.0 / wall if wall else None
        ),
        "matched_control": {
            "generation_wall_seconds": args.matched_control_wall,
            "delta_official_top2_points": args.matched_control_delta,
            "retained_control_delta": retained_control_delta,
            "faster_than_control": faster_than_control,
            "quality_and_speed_gate": quality_and_speed_gate,
        },
        "promotion_eligible": all(checks.values()) and delta > 0 and not lost,
        "label_safe_generation": True,
    }
    args.output.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
