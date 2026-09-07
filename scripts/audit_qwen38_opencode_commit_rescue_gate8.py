#!/usr/bin/env python3
"""Independently score the matched OpenCode commit-rescue mechanism gate."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate(record: dict[str, Any], key: str) -> Any:
    value = record.get(key)
    if value is not None:
        return value
    return record.get("pred") if key == "attempt_1" else None


def stage_output_tokens(stage: dict[str, Any]) -> int:
    usage = (stage.get("model_result") or {}).get("usage") or {}
    return int(usage.get("output_tokens") or 0)


def audit_stage_escrow(stage: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    model_result = stage.get("model_result") or {}
    journal = model_result.get("training_snapshot_journal") or []
    passed = [row for row in journal if row.get("passed") is True]
    escrow = model_result.get("verified_solver_escrow")
    if passed:
        if not isinstance(escrow, dict):
            failures.append(f"{stage.get('name')}: passing snapshot lacks escrow")
        else:
            if escrow.get("sha256") != passed[-1].get("solver_sha256"):
                failures.append(f"{stage.get('name')}: escrow hash does not match last pass")
            if escrow.get("training_only_verified") is not True:
                failures.append(f"{stage.get('name')}: escrow lacks training-only marker")
            if escrow.get("mode") != "0444":
                failures.append(f"{stage.get('name')}: escrow is not recorded read-only")
    stop_reason = str(model_result.get("stop_reason") or "")
    if "validated" in stop_reason and not passed:
        failures.append(f"{stage.get('name')}: validated stop lacks passing journal row")
    if model_result.get("escrow_matches_workspace_at_stage_end") is False and (
        model_result.get("workspace_restored_from_escrow") is not True
    ):
        failures.append(f"{stage.get('name')}: changed workspace was not restored")
    return failures


def score_arm(  # noqa: PLR0912
    payload: dict[str, Any],
    solutions: dict[str, Any],
    task_ids: list[str],
    *,
    timing: dict[str, Any],
    expected_unmodified_steps: int,
    expected_rescue_steps: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in payload.get("records") or []:
        grouped[str(row["task_id"])].append(row)
    if set(grouped) != set(task_ids):
        raise ValueError("record task coverage mismatch")

    metadata = payload.get("metadata") or {}
    settings = (metadata.get("resume_manifest") or {}).get("settings") or {}
    failures: list[str] = []
    checks = {
        "max_unmodified_solver_steps": expected_unmodified_steps,
        "no_write_rescue_max_steps": expected_rescue_steps,
        "concurrency": 8,
        "context_size": 65536,
        "output_limit": 32768,
    }
    for key, expected in checks.items():
        actual = metadata.get(key, settings.get(key))
        if int(actual) != expected:
            failures.append(f"{key}: expected {expected}, got {actual}")
    boolean_checks = {
        "stop_on_training_pass": True,
        "prompt_only_test_inputs": True,
        "single_code_only": True,
        "code_only_phase2_prompt": True,
    }
    for key, expected in boolean_checks.items():
        actual = metadata.get(key, settings.get(key))
        if actual is not expected:
            failures.append(f"{key}: expected {expected}, got {actual}")
    network_mode = metadata.get(
        "sandbox_network_mode", settings.get("sandbox_network_mode")
    )
    if network_mode != "isolated":
        failures.append(f"sandbox_network_mode: expected isolated, got {network_mode}")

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
        first = rows[0]
        audit = first.get("audit") or {}
        if audit.get("protocol_clean") is not True:
            failures.append(f"{task_id}: protocol audit is not clean")
        if audit.get("sandbox_network_mode") != "isolated":
            failures.append(f"{task_id}: task sandbox is not isolated")
        if first.get("protected_fixture_mutations"):
            failures.append(f"{task_id}: protected fixture mutation")
        stages = first.get("stages") or []
        for stage in stages:
            failures.extend(f"{task_id}: {value}" for value in audit_stage_escrow(stage))
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": len(gold),
                "query_hits_top2": sum(hits),
                "official_top2_points": sum(hits) / len(hits),
                "exact_top2": all(hits),
                "seconds": float(first["seconds"]),
                "output_tokens": sum(stage_output_tokens(stage) for stage in stages),
                "no_write_rescue_ran": bool(first.get("no_write_rescue_ran")),
                "training_pass_stop_stages": sum(
                    bool(
                        (stage.get("model_result") or {}).get(
                            "verified_solver_escrow"
                        )
                    )
                    for stage in stages
                ),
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
        "c8_wall_seconds": float(timing["wall_seconds"]),
        "no_write_rescue_tasks": sum(row["no_write_rescue_ran"] for row in task_rows),
        "training_pass_stop_stages": sum(
            row["training_pass_stop_stages"] for row in task_rows
        ),
        "error_queries": sum(row["error_queries"] for row in task_rows),
        "protocol_failures": failures,
        "protocol_clean": not failures,
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-records", type=Path, required=True)
    parser.add_argument("--control-timing", type=Path, required=True)
    parser.add_argument("--candidate-records", type=Path, required=True)
    parser.add_argument("--candidate-timing", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    panel = load(args.panel)
    solutions = load(args.solutions)
    task_ids = [str(value) for value in panel["task_ids"]]
    if task_ids != [str(value) for value in plan["panel"]["task_ids"]]:
        raise SystemExit("plan/panel task mismatch")
    control = score_arm(
        load(args.control_records),
        solutions,
        task_ids,
        timing=load(args.control_timing),
        expected_unmodified_steps=6,
        expected_rescue_steps=8,
    )
    candidate_result = score_arm(
        load(args.candidate_records),
        solutions,
        task_ids,
        timing=load(args.candidate_timing),
        expected_unmodified_steps=4,
        expected_rescue_steps=10,
    )
    comparison = {
        "official_top2_delta": (
            candidate_result["official_top2_points"]
            - control["official_top2_points"]
        ),
        "exact_top2_delta": (
            candidate_result["exact_top2_tasks"] - control["exact_top2_tasks"]
        ),
        "query_hit_delta": (
            candidate_result["query_hits_top2"] - control["query_hits_top2"]
        ),
        "aggregate_task_seconds_ratio": (
            candidate_result["aggregate_task_seconds"]
            / max(1e-9, control["aggregate_task_seconds"])
        ),
        "aggregate_output_tokens_ratio": (
            candidate_result["aggregate_output_tokens"]
            / max(1, control["aggregate_output_tokens"])
        ),
        "c8_wall_ratio": (
            candidate_result["c8_wall_seconds"]
            / max(1e-9, control["c8_wall_seconds"])
        ),
    }
    gate = plan["promotion_gate"]
    quality_pass = (
        comparison["official_top2_delta"] >= gate["minimum_official_top2_delta"]
        and comparison["exact_top2_delta"] >= gate["minimum_exact_top2_delta"]
        and comparison["query_hit_delta"] >= -gate["maximum_query_hit_delta_loss"]
        and candidate_result["error_queries"] <= gate["maximum_error_queries"]
    )
    efficiency_pass = (
        comparison["aggregate_output_tokens_ratio"]
        <= gate["maximum_aggregate_output_tokens_ratio"]
        or comparison["c8_wall_ratio"] <= gate["or_maximum_c8_wall_ratio"]
    )
    protocol_clean = control["protocol_clean"] and candidate_result["protocol_clean"]
    payload = {
        "format_version": 1,
        "protocol": "qwen38-opencode-commit-rescue-gate8-independent-audit-v1",
        "scope": plan["scope"],
        "label_safety": {
            "solutions_used_by_generation": False,
            "solutions_used_by_post_generation_scorer": True,
            "panel_selected_with_query_or_test_labels": False,
        },
        "inputs": {
            "plan_sha256": sha256_file(args.plan),
            "panel_sha256": sha256_file(args.panel),
            "control_records_sha256": sha256_file(args.control_records),
            "candidate_records_sha256": sha256_file(args.candidate_records),
            "solutions_sha256": sha256_file(args.solutions),
            "auditor_sha256": sha256_file(Path(__file__).resolve()),
        },
        "control": control,
        "candidate": candidate_result,
        "comparison": comparison,
        "quality_pass": quality_pass,
        "efficiency_pass": efficiency_pass,
        "protocol_clean": protocol_clean,
        "promote_commit_rescue_turn4": quality_pass and efficiency_pass and protocol_clean,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "quality_pass": quality_pass,
                "efficiency_pass": efficiency_pass,
                "protocol_clean": protocol_clean,
                "promote_commit_rescue_turn4": payload[
                    "promote_commit_rescue_turn4"
                ],
            },
            sort_keys=True,
        )
    )
    return 0 if protocol_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
