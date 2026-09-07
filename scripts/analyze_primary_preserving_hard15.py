#!/usr/bin/env python3
"""Audit a difficulty-selected primary-preserving second-attempt run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    task_ids: list[str],
) -> dict[str, Any]:
    points1 = points2 = attempt2_points = 0.0
    query1 = query2 = attempt2_hits = 0
    exact1: list[str] = []
    exact2: list[str] = []
    attempt2_exact: list[str] = []
    tasks = []
    for task_id in task_ids:
        truth = solutions[task_id]
        rows = submission[task_id]
        if len(rows) != len(truth):
            raise ValueError(f"query count drift for {task_id}")
        hits1 = [row["attempt_1"] == gold for row, gold in zip(rows, truth, strict=True)]
        hits_attempt2 = [
            row["attempt_2"] == gold for row, gold in zip(rows, truth, strict=True)
        ]
        hits2 = [a or b for a, b in zip(hits1, hits_attempt2, strict=True)]
        p1 = sum(hits1) / len(hits1)
        p2 = sum(hits2) / len(hits2)
        p_attempt2 = sum(hits_attempt2) / len(hits_attempt2)
        points1 += p1
        points2 += p2
        attempt2_points += p_attempt2
        query1 += sum(hits1)
        query2 += sum(hits2)
        attempt2_hits += sum(hits_attempt2)
        if all(hits1):
            exact1.append(task_id)
        if all(hits2):
            exact2.append(task_id)
        if all(hits_attempt2):
            attempt2_exact.append(task_id)
        tasks.append(
            {
                "task_id": task_id,
                "query_count": len(hits1),
                "primary_hits": sum(hits1),
                "attempt2_hits": sum(hits_attempt2),
                "hybrid_hits": sum(hits2),
                "primary_points": p1,
                "attempt2_points": p_attempt2,
                "hybrid_points": p2,
            }
        )
    return {
        "official_primary_points": points1,
        "official_attempt2_alone_points": attempt2_points,
        "official_hybrid_top2_points": points2,
        "query_primary_hits": query1,
        "query_attempt2_hits": attempt2_hits,
        "query_hybrid_top2_hits": query2,
        "primary_exact_task_ids": exact1,
        "attempt2_exact_task_ids": attempt2_exact,
        "hybrid_exact_task_ids": exact2,
        "tasks": tasks,
    }


def task_usage(records_payload: dict[str, Any]) -> dict[str, Any]:
    by_task: dict[str, dict[str, int]] = {}
    for row in records_payload.get("records") or []:
        task_id = str(row["task_id"])
        if task_id in by_task:
            continue
        total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "steps": 0}
        for stage in row.get("stages") or []:
            usage = (stage.get("model_result") or {}).get("usage") or {}
            for key in total:
                total[key] += int(usage.get(key) or 0)
        by_task[task_id] = total
    aggregate = {key: sum(row[key] for row in by_task.values()) for key in next(iter(by_task.values()), {})}
    return {"by_task": by_task, "aggregate": aggregate}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--independent-score", type=Path, required=True)
    parser.add_argument("--sandbox-audit", type=Path, required=True)
    parser.add_argument("--static-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline = load(args.baseline)
    final = load(args.final)
    records = load(args.records)
    panel = load(args.panel)
    manifest = load(args.manifest)
    solutions = load(args.solutions)
    independent = load(args.independent_score)
    sandbox = load(args.sandbox_audit)
    static = load(args.static_audit)
    task_ids = [str(value) for value in panel["dev_task_ids"]]
    expected_queries = sum(len(solutions[task_id]) for task_id in task_ids)

    primary_changes = []
    for task_id in task_ids:
        for test_index, (before, after) in enumerate(
            zip(baseline[task_id], final[task_id], strict=True)
        ):
            if before["attempt_1"] != after["attempt_1"]:
                primary_changes.append({"task_id": task_id, "test_index": test_index})

    baseline_score = score(baseline, solutions, task_ids)
    final_score = score(final, solutions, task_ids)
    static_issue_kinds = sorted({str(row.get("kind")) for row in static.get("issues") or []})
    allowed_static_issues = ["panel_solution_label_selection_not_false"]
    records_tasks = {str(row["task_id"]) for row in records.get("records") or []}
    checks = {
        "difficulty_selection_declared": panel.get("selection_used_solution_labels") is True,
        "not_unbiased_declared": panel.get("unbiased_holdout_estimate") is False,
        "generation_solution_file_unavailable": panel.get("generation_solution_file_available") is False,
        "manifest_generation_solution_file_unavailable": manifest.get("solution_file_read_for_generation") is False,
        "task_count": independent.get("task_count") == len(task_ids) == 15,
        "query_count": independent.get("query_count") == expected_queries == 27,
        "records_match_panel": records_tasks == set(task_ids),
        "primary_preserved_byte_identically": not primary_changes,
        "protocol_clean_tasks": independent.get("protocol_clean_tasks") == 15,
        "zero_successful_forbidden_executions": independent.get("successful_forbidden_executions") == 0,
        "complete_task_timing": independent.get("task_time_complete") is True,
        "sandbox_clean": sandbox.get("clean") is True,
        "static_audit_has_only_declared_selection_bias": static_issue_kinds == allowed_static_issues,
    }
    wall = float(independent.get("orchestrator_wall_seconds") or 0.0)
    delta_points = final_score["official_hybrid_top2_points"] - baseline_score["official_hybrid_top2_points"]
    gained = sorted(
        set(final_score["hybrid_exact_task_ids"]) - set(baseline_score["hybrid_exact_task_ids"])
    )
    usage = task_usage(records)
    output_tokens = int(usage["aggregate"].get("output_tokens") or 0)
    result = {
        "status": "audited" if all(checks.values()) else "audit_failed",
        "interpretation": "difficulty-selected additive-coverage diagnostic; not an unbiased holdout estimate",
        "checks": checks,
        "static_audit_issue_kinds": static_issue_kinds,
        "primary_changes": primary_changes,
        "baseline": baseline_score,
        "final": final_score,
        "delta_official_hybrid_top2_points": delta_points,
        "gained_fully_solved_task_ids": gained,
        "generation_wall_seconds": wall,
        "added_official_points_per_hour": delta_points * 3600.0 / wall if wall else None,
        "added_exact_solves_per_hour": len(gained) * 3600.0 / wall if wall else None,
        "token_usage": usage,
        "aggregate_output_tokens_per_second": output_tokens / wall if wall else None,
        "independent_score": independent,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
