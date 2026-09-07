#!/usr/bin/env python3
"""Compare the queued one-turn L4 handoff gate with its frozen six-turn control."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def candidate(record: dict[str, Any], key: str) -> Any:
    value = record.get(key)
    if value is not None:
        return value
    return record.get("pred") if key == "attempt_1" else None


def score_records(
    payload: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in payload.get("records") or []:
        if str(row["task_id"]) in task_ids:
            grouped[str(row["task_id"])].append(row)
    if set(grouped) != set(task_ids):
        raise ValueError("record task coverage mismatch")
    task_rows = []
    for task_id in task_ids:
        rows = sorted(grouped[task_id], key=lambda row: int(row["test_index"]))
        gold = solutions[task_id]
        if len(rows) != len(gold):
            raise ValueError(f"{task_id}: query-count mismatch")
        hits = [
            candidate(row, "attempt_1") == answer
            or candidate(row, "attempt_2") == answer
            for row, answer in zip(rows, gold, strict=True)
        ]
        stages = rows[0].get("stages") or []
        output_tokens = sum(
            int(
                ((stage.get("model_result") or {}).get("usage") or {}).get(
                    "output_tokens"
                )
                or 0
            )
            for stage in stages
        )
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": len(gold),
                "query_hits_top2": sum(hits),
                "official_top2_points": sum(hits) / len(hits),
                "exact_top2": all(hits),
                "seconds": float(rows[0]["seconds"]),
                "output_tokens": output_tokens,
                "no_write_rescue_ran": bool(rows[0].get("no_write_rescue_ran")),
                "error_queries": sum(bool(row.get("error")) for row in rows),
            }
        )
    return {
        "official_top2_points": sum(row["official_top2_points"] for row in task_rows),
        "exact_top2_tasks": sum(row["exact_top2"] for row in task_rows),
        "query_hits_top2": sum(row["query_hits_top2"] for row in task_rows),
        "query_count": sum(row["query_count"] for row in task_rows),
        "aggregate_task_seconds": sum(row["seconds"] for row in task_rows),
        "aggregate_output_tokens": sum(row["output_tokens"] for row in task_rows),
        "no_write_rescue_tasks": sum(row["no_write_rescue_ran"] for row in task_rows),
        "error_queries": sum(row["error_queries"] for row in task_rows),
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-records", type=Path, required=True)
    parser.add_argument("--control-records", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    panel = load(args.panel)
    task_ids = [str(value) for value in panel["dev_task_ids"]]
    solutions = load(args.solutions)
    candidate_payload = load(args.candidate_records)
    control_payload = load(args.control_records)
    current = score_records(candidate_payload, solutions, task_ids)
    control = score_records(control_payload, solutions, task_ids)
    metadata = candidate_payload.get("metadata") or {}
    resume = metadata.get("resume_manifest") or {}
    settings = resume.get("settings") or {}
    failures = []
    if int(metadata.get("max_unmodified_solver_steps", settings.get("max_unmodified_solver_steps", -1))) != 1:
        failures.append("max-unmodified cutoff is not one")
    if metadata.get("prompt_only_test_inputs") is not True:
        failures.append("prompt-only test-input contract missing")
    if metadata.get("sandbox_network_mode") != "isolated":
        failures.append("isolated sandbox contract missing")
    quality_pass = current["official_top2_points"] >= 2.0 and current["exact_top2_tasks"] >= 1
    efficiency_pass = (
        current["aggregate_output_tokens"] < control["aggregate_output_tokens"]
        or current["aggregate_task_seconds"] < control["aggregate_task_seconds"]
    )
    payload = {
        "format_version": 1,
        "protocol": "qwen38-opencode-l4-early-handoff4-independent-audit-v1",
        "scope": "biased mechanism regression; not a hidden-score estimate",
        "query_labels_available_to_generation": False,
        "candidate": current,
        "control": control,
        "comparison": {
            "official_top2_delta": current["official_top2_points"] - control["official_top2_points"],
            "task_seconds_ratio": current["aggregate_task_seconds"] / control["aggregate_task_seconds"],
            "output_tokens_ratio": current["aggregate_output_tokens"] / control["aggregate_output_tokens"],
        },
        "quality_pass": quality_pass,
        "efficiency_pass": efficiency_pass,
        "protocol_failures": failures,
        "protocol_clean": not failures,
        "promote_max_unmodified_one": quality_pass and efficiency_pass and not failures,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_keys = (
        "quality_pass",
        "efficiency_pass",
        "protocol_clean",
        "promote_max_unmodified_one",
    )
    print(json.dumps({key: payload[key] for key in summary_keys}, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
