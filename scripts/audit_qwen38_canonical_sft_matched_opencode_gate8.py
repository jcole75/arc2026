#!/usr/bin/env python3
"""Independently score the compact-SFT matched OpenCode crossover gate."""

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


def prediction(record: dict[str, Any], key: str) -> Any:
    value = record.get(key)
    if value is not None:
        return value
    return record.get("pred") if key == "attempt_1" else None


def stage_output_tokens(stage: dict[str, Any]) -> int:
    usage = (stage.get("model_result") or {}).get("usage") or {}
    return int(usage.get("output_tokens") or 0)


def audit_stage_escrow(stage: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    result = stage.get("model_result") or {}
    journal = result.get("training_snapshot_journal") or []
    passed = [row for row in journal if row.get("passed") is True]
    escrow = result.get("verified_solver_escrow")
    if passed:
        if not isinstance(escrow, dict):
            failures.append(f"{stage.get('name')}: passing snapshot lacks escrow")
        else:
            if escrow.get("sha256") != passed[-1].get("solver_sha256"):
                failures.append(f"{stage.get('name')}: escrow hash mismatch")
            if escrow.get("training_only_verified") is not True:
                failures.append(f"{stage.get('name')}: escrow lacks training marker")
            if escrow.get("mode") != "0444":
                failures.append(f"{stage.get('name')}: escrow is not read-only")
    if "validated" in str(result.get("stop_reason") or "") and not passed:
        failures.append(f"{stage.get('name')}: validated stop lacks passing snapshot")
    if result.get("escrow_matches_workspace_at_stage_end") is False and (
        result.get("workspace_restored_from_escrow") is not True
    ):
        failures.append(f"{stage.get('name')}: changed workspace not restored")
    return failures


def score_run(  # noqa: PLR0912
    records_path: Path,
    timing_path: Path,
    solutions: dict[str, Any],
    task_ids: list[str],
    expected_model_id: str,
) -> dict[str, Any]:
    payload = load(records_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in payload.get("records") or []:
        grouped[str(row["task_id"])].append(row)
    if set(grouped) != set(task_ids):
        raise ValueError(f"record task coverage mismatch: {sorted(grouped)}")

    metadata = payload.get("metadata") or {}
    settings = (metadata.get("resume_manifest") or {}).get("settings") or {}
    failures: list[str] = []
    exact_values = {
        "model_id": expected_model_id,
        "opencode_variant": "xhigh",
        "airv_mode": "single",
        "job_order": "visible-sjf",
        "sandbox_network_mode": "isolated",
    }
    for key, expected in exact_values.items():
        actual = metadata.get(key, settings.get(key))
        if actual != expected:
            failures.append(f"{key}: expected {expected!r}, got {actual!r}")
    integer_values = {
        "concurrency": 8,
        "context_size": 65536,
        "output_limit": 32768,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_max_steps": 8,
    }
    for key, expected in integer_values.items():
        actual = metadata.get(key, settings.get(key))
        if int(actual) != expected:
            failures.append(f"{key}: expected {expected}, got {actual}")
    float_values = {
        "stage_timeout": 1200.0,
        "no_write_rescue_timeout": 600.0,
    }
    for key, expected in float_values.items():
        actual = metadata.get(key, settings.get(key))
        if float(actual) != expected:
            failures.append(f"{key}: expected {expected}, got {actual}")
    boolean_values = {
        "stop_on_training_pass": False,
        "prompt_only_test_inputs": True,
        "single_code_only": True,
        "code_only_phase2_prompt": True,
        "structured_synthesis_prompt": True,
        "detailed_training_feedback": True,
        "sandboxed": True,
    }
    for key, expected in boolean_values.items():
        actual = metadata.get(key, settings.get(key))
        if actual is not expected:
            failures.append(f"{key}: expected {expected}, got {actual}")

    task_rows = []
    for task_id in task_ids:
        rows = sorted(grouped[task_id], key=lambda row: int(row["test_index"]))
        gold = solutions[task_id]
        if len(rows) != len(gold):
            raise ValueError(f"{task_id}: query-count mismatch")
        top1 = [prediction(row, "attempt_1") == answer for row, answer in zip(rows, gold, strict=True)]
        top2 = [
            prediction(row, "attempt_1") == answer or prediction(row, "attempt_2") == answer
            for row, answer in zip(rows, gold, strict=True)
        ]
        first = rows[0]
        audit = first.get("audit") or {}
        if audit.get("protocol_clean") is not True:
            failures.append(f"{task_id}: protocol audit is not clean")
        if audit.get("sandbox_network_mode") != "isolated":
            failures.append(f"{task_id}: sandbox is not isolated")
        if first.get("protected_fixture_mutations"):
            failures.append(f"{task_id}: protected fixture mutation")
        stages = first.get("stages") or []
        for stage in stages:
            failures.extend(f"{task_id}: {item}" for item in audit_stage_escrow(stage))
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": len(gold),
                "top1_hits": top1,
                "top2_hits": top2,
                "official_top1_points": sum(top1) / len(top1),
                "official_top2_points": sum(top2) / len(top2),
                "exact_top1": all(top1),
                "exact_top2": all(top2),
                "seconds": float(first["seconds"]),
                "output_tokens": sum(stage_output_tokens(stage) for stage in stages),
                "error_queries": sum(bool(row.get("error")) for row in rows),
            }
        )

    timing = load(timing_path)
    return {
        "official_top1_points": sum(r["official_top1_points"] for r in task_rows),
        "official_top2_points": sum(r["official_top2_points"] for r in task_rows),
        "exact_top1_tasks": sum(r["exact_top1"] for r in task_rows),
        "exact_top2_tasks": sum(r["exact_top2"] for r in task_rows),
        "query_hits_top1": sum(sum(r["top1_hits"]) for r in task_rows),
        "query_hits_top2": sum(sum(r["top2_hits"]) for r in task_rows),
        "query_count": sum(r["query_count"] for r in task_rows),
        "error_queries": sum(r["error_queries"] for r in task_rows),
        "aggregate_task_seconds": sum(r["seconds"] for r in task_rows),
        "aggregate_output_tokens": sum(r["output_tokens"] for r in task_rows),
        "c8_wall_seconds": float(timing["wall_seconds"]),
        "protocol_failures": failures,
        "protocol_clean": not failures,
        "tasks": task_rows,
    }


def pool_arm(runs: list[dict[str, Any]]) -> dict[str, Any]:
    pooled_tasks = []
    for task_index, first in enumerate(runs[0]["tasks"]):
        top1 = [
            any(run["tasks"][task_index]["top1_hits"][query_index] for run in runs)
            for query_index in range(first["query_count"])
        ]
        top2 = [
            any(run["tasks"][task_index]["top2_hits"][query_index] for run in runs)
            for query_index in range(first["query_count"])
        ]
        pooled_tasks.append(
            {
                "task_id": first["task_id"],
                "query_count": first["query_count"],
                "top1_hits": top1,
                "top2_hits": top2,
                "official_top1_points": sum(top1) / len(top1),
                "official_top2_points": sum(top2) / len(top2),
                "exact_top1": all(top1),
                "exact_top2": all(top2),
            }
        )
    wall = sum(run["c8_wall_seconds"] for run in runs)
    pooled_official = sum(row["official_top2_points"] for row in pooled_tasks)
    return {
        "replicates": runs,
        "mean_official_top2_points": sum(run["official_top2_points"] for run in runs) / len(runs),
        "pooled_official_top1_points": sum(row["official_top1_points"] for row in pooled_tasks),
        "pooled_official_top2_points": pooled_official,
        "pooled_exact_top1_tasks": sum(row["exact_top1"] for row in pooled_tasks),
        "pooled_exact_top2_tasks": sum(row["exact_top2"] for row in pooled_tasks),
        "pooled_query_hits_top1": sum(sum(row["top1_hits"]) for row in pooled_tasks),
        "pooled_query_hits_top2": sum(sum(row["top2_hits"]) for row in pooled_tasks),
        "total_error_queries": sum(run["error_queries"] for run in runs),
        "aggregate_task_seconds": sum(run["aggregate_task_seconds"] for run in runs),
        "aggregate_output_tokens": sum(run["aggregate_output_tokens"] for run in runs),
        "c8_wall_seconds": wall,
        "pooled_points_per_hour": pooled_official * 3600.0 / max(wall, 1e-9),
        "protocol_clean": all(run["protocol_clean"] for run in runs),
        "tasks": pooled_tasks,
    }


def non_regression(control: dict[str, Any], candidate: dict[str, Any]) -> bool:
    higher = (
        "official_top2_points",
        "exact_top2_tasks",
        "query_hits_top2",
    )
    for control_run, candidate_run in zip(control["replicates"], candidate["replicates"], strict=True):
        if any(candidate_run[key] < control_run[key] for key in higher):
            return False
        if candidate_run["error_queries"] > control_run["error_queries"]:
            return False
    pooled_higher = (
        "pooled_official_top2_points",
        "pooled_exact_top2_tasks",
        "pooled_query_hits_top2",
    )
    return not any(candidate[key] < control[key] for key in pooled_higher) and (
        candidate["total_error_queries"] <= control["total_error_queries"]
    )


def ratio(candidate: float, control: float) -> float:
    if control == 0:
        return 1.0 if candidate == 0 else 1e300
    return candidate / control


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for replicate in range(2):
        for arm in ("control", "candidate"):
            parser.add_argument(f"--replicate-{replicate}-{arm}-records", type=Path, required=True)
            parser.add_argument(f"--replicate-{replicate}-{arm}-timing", type=Path, required=True)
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

    control_runs = []
    candidate_runs = []
    for replicate in range(2):
        control_runs.append(
            score_run(
                getattr(args, f"replicate_{replicate}_control_records"),
                getattr(args, f"replicate_{replicate}_control_timing"),
                solutions,
                task_ids,
                plan["model"]["control_model_id"],
            )
        )
        candidate_runs.append(
            score_run(
                getattr(args, f"replicate_{replicate}_candidate_records"),
                getattr(args, f"replicate_{replicate}_candidate_timing"),
                solutions,
                task_ids,
                plan["model"]["candidate_model_id"],
            )
        )
    control = pool_arm(control_runs)
    candidate = pool_arm(candidate_runs)
    comparison = {
        "non_regression": non_regression(control, candidate),
        "pooled_official_top2_delta": candidate["pooled_official_top2_points"] - control["pooled_official_top2_points"],
        "pooled_exact_top2_delta": candidate["pooled_exact_top2_tasks"] - control["pooled_exact_top2_tasks"],
        "pooled_query_hits_top2_delta": candidate["pooled_query_hits_top2"] - control["pooled_query_hits_top2"],
        "total_error_queries_delta": candidate["total_error_queries"] - control["total_error_queries"],
        "output_tokens_ratio": ratio(candidate["aggregate_output_tokens"], control["aggregate_output_tokens"]),
        "aggregate_task_seconds_ratio": ratio(candidate["aggregate_task_seconds"], control["aggregate_task_seconds"]),
        "c8_wall_seconds_ratio": ratio(candidate["c8_wall_seconds"], control["c8_wall_seconds"]),
        "points_per_hour_ratio": ratio(candidate["pooled_points_per_hour"], control["pooled_points_per_hour"]),
    }
    thresholds = plan["decision"]["structured_thresholds"]
    tie = thresholds["quality_tie"]
    improvement = thresholds["quality_improvement"]
    direct_tie = (
        comparison["non_regression"]
        and comparison["pooled_official_top2_delta"] == 0
        and comparison["pooled_exact_top2_delta"] == 0
        and comparison["pooled_query_hits_top2_delta"] == 0
        and comparison["total_error_queries_delta"] == 0
        and comparison["output_tokens_ratio"] <= tie["maximum_output_tokens_ratio"]
        and comparison["aggregate_task_seconds_ratio"] <= tie["maximum_aggregate_task_seconds_ratio"]
        and comparison["points_per_hour_ratio"] >= tie["minimum_points_per_hour_ratio"]
    )
    strict_improvement = (
        any(
            comparison[key] > 0
            for key in (
                "pooled_official_top2_delta",
                "pooled_exact_top2_delta",
                "pooled_query_hits_top2_delta",
            )
        )
        or comparison["total_error_queries_delta"] < 0
    )
    direct_improvement = (
        comparison["non_regression"]
        and strict_improvement
        and comparison["points_per_hour_ratio"] >= improvement["minimum_points_per_hour_ratio"]
        and comparison["c8_wall_seconds_ratio"] <= improvement["maximum_c8_wall_seconds_ratio"]
    )
    protocol_clean = control["protocol_clean"] and candidate["protocol_clean"]
    advance = protocol_clean and (direct_tie or direct_improvement)
    result = {
        "format_version": 1,
        "protocol": "qwen38-canonical-sft-matched-opencode-gate8-audit-v1",
        "label_safety": {
            "solutions_used_by_generation_or_adaptation": False,
            "solutions_used_by_post_generation_scorer": True,
            "host_execution_returned_to_model": False,
            "panel_selected_with_labels_or_scores": False,
        },
        "inputs": {
            "plan_sha256": sha256_file(args.plan),
            "panel_sha256": sha256_file(args.panel),
            "solutions_sha256": sha256_file(args.solutions),
            "auditor_sha256": sha256_file(Path(__file__).resolve()),
        },
        "control": control,
        "candidate": candidate,
        "comparison": comparison,
        "direct_quality_tie_path": direct_tie,
        "direct_quality_improvement_path": direct_improvement,
        "protocol_clean": protocol_clean,
        "decision": "ADVANCE_TO_NVARC_UNION" if advance else "REJECT_COMPACT_SFT_TRANSFER",
        "promotion": False,
        "promotion_blocker": "NVARC-union gate unavailable on this frozen panel",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("decision", "promotion", "protocol_clean")}, sort_keys=True))
    return 0 if protocol_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
