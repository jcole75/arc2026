#!/usr/bin/env python3
"""Audit additive coverage from a canonicalized rot90 hard11 source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SOURCE_NAMES = {"gh200a_pre32k", "gh200b_pre24k", "gh200b_pre32k"}


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def source_names(candidate: dict[str, Any]) -> set[str]:
    return {str(origin["source"]) for origin in candidate.get("origins") or []}


def metrics(rows: list[tuple[int, int]]) -> dict[str, Any]:
    points = sum(hits / count for hits, count in rows)
    return {
        "official_points": points,
        "fully_solved_tasks": sum(hits == count for hits, count in rows),
        "query_hits": sum(hits for hits, _ in rows),
        "query_count": sum(count for _, count in rows),
        "task_count": len(rows),
    }


def usage(records: dict[str, Any]) -> dict[str, int]:
    result = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "steps": 0}
    seen: set[str] = set()
    for row in records.get("records") or []:
        task_id = str(row.get("task_id"))
        if task_id in seen:
            continue
        seen.add(task_id)
        for stage in row.get("stages") or []:
            stage_usage = (stage.get("model_result") or {}).get("usage") or {}
            for key in result:
                result[key] += int(stage_usage.get(key) or 0)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--independent-score", type=Path, required=True)
    parser.add_argument("--sandbox-audit", type=Path, required=True)
    parser.add_argument("--static-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank, solutions, submission, records, panel = map(
        load,
        (args.candidate_bank, args.solutions, args.submission, args.records, args.panel),
    )
    independent, sandbox, static = map(
        load, (args.independent_score, args.sandbox_audit, args.static_audit)
    )
    task_ids = [str(value) for value in panel["dev_task_ids"]]
    baseline_rows: list[tuple[int, int]] = []
    source_rows: list[tuple[int, int]] = []
    union_rows: list[tuple[int, int]] = []
    gains: list[dict[str, Any]] = []
    for task_id in task_ids:
        before_hits = new_hits = union_hits = 0
        for test_index, query in enumerate(bank["tasks"][task_id]):
            gold = solutions[task_id][test_index]
            before = any(
                candidate["grid"] == gold
                and bool(source_names(candidate) & SOURCE_NAMES)
                for candidate in query["candidates"]
            )
            row = submission[task_id][test_index]
            new = row.get("attempt_1") == gold or row.get("attempt_2") == gold
            before_hits += int(before)
            new_hits += int(new)
            union_hits += int(before or new)
            if new and not before:
                gains.append({"task_id": task_id, "test_index": test_index})
        count = len(solutions[task_id])
        baseline_rows.append((before_hits, count))
        source_rows.append((new_hits, count))
        union_rows.append((union_hits, count))

    baseline = metrics(baseline_rows)
    source = metrics(source_rows)
    union = metrics(union_rows)
    wall = float(independent.get("orchestrator_wall_seconds") or 0.0)
    token_usage = usage(records)
    issue_kinds = sorted({str(row.get("kind")) for row in static.get("issues") or []})
    checks = {
        "difficulty_selection_declared": panel.get("selection_used_solution_labels") is True,
        "not_unbiased_declared": panel.get("unbiased_holdout_estimate") is False,
        "generation_labels_unavailable": panel.get("generation_solution_file_available") is False,
        "task_count": independent.get("task_count") == len(task_ids) == 11,
        "query_count": independent.get("query_count") == 20,
        "protocol_clean_tasks": independent.get("protocol_clean_tasks") == 11,
        "zero_successful_forbidden": independent.get("successful_forbidden_executions") == 0,
        "sandbox_clean": sandbox.get("clean") is True,
        "static_only_declared_selection_bias": issue_kinds
        in ([], ["panel_solution_label_selection_not_false"]),
        "rot90_inverse_attested": all(
            (row.get("audit") or {}).get("inverse_projection_applied_host_side") is True
            for row in records.get("records") or []
        ),
    }
    delta_points = union["official_points"] - baseline["official_points"]
    delta_exact = union["fully_solved_tasks"] - baseline["fully_solved_tasks"]
    result = {
        "status": "audited" if all(checks.values()) else "audit_failed",
        "interpretation": "difficulty-selected additive diagnostic; not an unbiased holdout estimate",
        "checks": checks,
        "static_issue_kinds": issue_kinds,
        "preexisting_three_source_oracle": baseline,
        "rot90_source_alone": source,
        "union_oracle": union,
        "additive_query_gains": gains,
        "delta_official_points": delta_points,
        "delta_fully_solved_tasks": delta_exact,
        "generation_wall_seconds": wall,
        "added_points_per_hour": delta_points * 3600 / wall if wall else None,
        "added_exact_solves_per_hour": delta_exact * 3600 / wall if wall else None,
        "token_usage": token_usage,
        "aggregate_output_tokens_per_second": (
            token_usage["output_tokens"] / wall if wall else None
        ),
        "independent_score": independent,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
