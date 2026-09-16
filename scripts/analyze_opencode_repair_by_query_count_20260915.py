#!/usr/bin/env python3
"""Describe repair cost and outcomes by visible test-input count.

This is retrospective host-side analysis.  It never feeds labels or outcomes to
an active run and does not estimate the counterfactual result of selectively
enabling repair.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FULL_RUN_ID = "opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1"
DISABLED_RUN_ID = "opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1"
OUTPUT = ROOT / "docs/experiments/opencode_repair_by_query_count_20260915.json"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def task_records(records_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collapse copied per-query records to one task-level execution record."""
    result: dict[str, dict[str, Any]] = {}
    for record in records_payload.get("records", []):
        task_id = record.get("task_id")
        if isinstance(task_id, str) and task_id not in result:
            result[task_id] = record
    return result


def task_scores(score_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        row["task_id"]: row
        for row in score_payload.get("task_rows", [])
        if isinstance(row, dict) and isinstance(row.get("task_id"), str)
    }


def repair_seconds(record: dict[str, Any]) -> float:
    return round(sum(
        float(stage.get("seconds") or stage.get("duration_seconds") or 0)
        for stage in record.get("stages", [])
        if isinstance(stage, dict) and stage.get("name") == "first_candidate_thinking_repair"
    ), 6)


def summarize(records_payload: dict[str, Any], score_payload: dict[str, Any]) -> dict[str, Any]:
    records = task_records(records_payload)
    scores = task_scores(score_payload)
    groups: dict[str, dict[str, Any]] = {}
    for task_id, row in scores.items():
        query_count = int(row.get("query_count") or 0)
        key = str(query_count)
        group = groups.setdefault(key, {
            "query_count": query_count,
            "returned_tasks": 0,
            "correct_top2_outputs": 0,
            "summed_task_seconds": 0.0,
            "summed_repair_seconds": 0.0,
            "tasks_with_repair": 0,
        })
        if not row.get("complete"):
            continue
        group["returned_tasks"] += 1
        group["correct_top2_outputs"] += int(row.get("top2_hits") or 0)
        record = records.get(task_id, {})
        group["summed_task_seconds"] += float(record.get("seconds") or 0)
        repair = repair_seconds(record)
        group["summed_repair_seconds"] += repair
        group["tasks_with_repair"] += int(repair > 0)
    for group in groups.values():
        group["summed_task_seconds"] = round(group["summed_task_seconds"], 2)
        group["summed_repair_seconds"] = round(group["summed_repair_seconds"], 2)
    return {
        "task_count": int(score_payload.get("task_count") or len(scores)),
        "query_count": int(score_payload.get("query_count") or 0),
        "returned_tasks": int(score_payload.get("complete_tasks") or 0),
        "correct_top2_outputs": int(score_payload.get("top2_hits") or 0),
        "by_query_count": dict(sorted(groups.items(), key=lambda item: int(item[0]))),
    }


def analyze(
    full_records: dict[str, Any],
    full_score: dict[str, Any],
    disabled_records: dict[str, Any],
    disabled_score: dict[str, Any],
) -> dict[str, Any]:
    full_rows = task_scores(full_score)
    disabled_rows = task_scores(disabled_score)
    matched = []
    for task_id in sorted(full_rows.keys() & disabled_rows.keys()):
        left, right = full_rows[task_id], disabled_rows[task_id]
        if not left.get("complete") or not right.get("complete"):
            continue
        matched.append({
            "task_id": task_id,
            "query_count": int(left.get("query_count") or 0),
            "full_repair_top2_outputs": int(left.get("top2_hits") or 0),
            "repair_disabled_top2_outputs": int(right.get("top2_hits") or 0),
            "difference": int(left.get("top2_hits") or 0) - int(right.get("top2_hits") or 0),
        })
    single_positive = [
        row["task_id"] for row in matched
        if row["query_count"] == 1 and row["difference"] > 0
    ]
    return {
        "schema": "opencode-repair-by-query-count-retrospective-v1",
        "scope": {
            "panel": "exposed ARC-AGI-2 public evaluation public30",
            "same_seed_and_order": True,
            "labels_used_host_side_after_runs_only": True,
            "active_scheduler_input": False,
            "interpretation_limit": (
                "The repair-disabled arm changes completion/admission and stochastic trajectories. "
                "Matched rows are descriptive, not per-task counterfactual effects."
            ),
        },
        "arms": {
            "full_repair": summarize(full_records, full_score),
            "repair_disabled": summarize(disabled_records, disabled_score),
        },
        "matched_returned_tasks": matched,
        "single_query_tasks_with_more_outputs_under_full_repair": single_positive,
        "decision": {
            "multi_query_only_repair": "reject_not_supported",
            "reason": (
                "Full repair produced additional correct outputs on multiple matched single-query "
                "tasks; query count alone is not a supported repair gate."
            ),
            "next_action": (
                "Keep repair available while the frozen allocation block runs; test the prepared "
                "multi-test-first admission order rather than removing repair from single-query tasks."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-run", default=FULL_RUN_ID)
    parser.add_argument("--disabled-run", default=DISABLED_RUN_ID)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run_root = ROOT / "eval_out"

    def payloads(run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        run = run_root / run_id
        return read_json(run / "text/pilot/records.json"), read_json(run / "HOST_SCORE.json")

    full_records, full_score = payloads(args.full_run)
    disabled_records, disabled_score = payloads(args.disabled_run)
    result = analyze(full_records, full_score, disabled_records, disabled_score)
    result["run_ids"] = {"full_repair": args.full_run, "repair_disabled": args.disabled_run}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "decision": result["decision"], "arms": result["arms"]}, indent=2))


if __name__ == "__main__":
    main()
