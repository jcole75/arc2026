#!/usr/bin/env python3
"""Score the matched compact-SFT holdout15 confirmation and timing confounders."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any


PROM_LINE = re.compile(r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[-+0-9.eE]+)$")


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


def prometheus_totals(path: Path) -> dict[str, float]:
    wanted = {
        "vllm:generation_tokens_total",
        "vllm:prompt_tokens_total",
        "vllm:request_success_total",
        "vllm:num_preemptions_total",
    }
    totals = defaultdict(float)
    for line in path.read_text(encoding="utf-8").splitlines():
        match = PROM_LINE.fullmatch(line)
        if match and match.group("name") in wanted:
            totals[match.group("name")] += float(match.group("value"))
    return dict(totals)


def metrics_delta(before: Path, after: Path, wall_seconds: float) -> dict[str, Any]:
    start = prometheus_totals(before)
    end = prometheus_totals(after)
    delta = {name: end.get(name, 0.0) - start.get(name, 0.0) for name in sorted(set(start) | set(end))}
    generation = delta.get("vllm:generation_tokens_total", 0.0)
    return {
        "before": start,
        "after": end,
        "delta": delta,
        "generation_tokens_per_wall_second": generation / max(wall_seconds, 1e-9),
    }


def score_run(  # noqa: PLR0912
    records_path: Path,
    timing_path: Path,
    metrics_before: Path,
    metrics_after: Path,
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
    for key, expected in {"stage_timeout": 1200.0, "no_write_rescue_timeout": 600.0}.items():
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
        seconds = float(first["seconds"])
        tokens = sum(stage_output_tokens(stage) for stage in stages)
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
                "seconds": seconds,
                "output_tokens": tokens,
                "output_tokens_per_task_second": tokens / max(seconds, 1e-9),
                "error_queries": sum(bool(row.get("error")) for row in rows),
            }
        )

    timing = load(timing_path)
    wall = float(timing["wall_seconds"])
    official_top2 = sum(row["official_top2_points"] for row in task_rows)
    return {
        "official_top1_points": sum(row["official_top1_points"] for row in task_rows),
        "official_top2_points": official_top2,
        "exact_top1_tasks": sum(row["exact_top1"] for row in task_rows),
        "exact_top2_tasks": sum(row["exact_top2"] for row in task_rows),
        "query_hits_top1": sum(sum(row["top1_hits"]) for row in task_rows),
        "query_hits_top2": sum(sum(row["top2_hits"]) for row in task_rows),
        "query_count": sum(row["query_count"] for row in task_rows),
        "error_queries": sum(row["error_queries"] for row in task_rows),
        "aggregate_task_seconds": sum(row["seconds"] for row in task_rows),
        "aggregate_output_tokens": sum(row["output_tokens"] for row in task_rows),
        "c8_wall_seconds": wall,
        "points_per_hour": official_top2 * 3600.0 / max(wall, 1e-9),
        "server_metrics": metrics_delta(metrics_before, metrics_after, wall),
        "protocol_failures": failures,
        "protocol_clean": not failures,
        "tasks": task_rows,
    }


def ratio(candidate: float, control: float) -> float | None:
    if control == 0:
        return None if candidate != 0 else 1.0
    return candidate / control


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("control", "candidate"):
        parser.add_argument(f"--{arm}-records", type=Path, required=True)
        parser.add_argument(f"--{arm}-timing", type=Path, required=True)
        parser.add_argument(f"--{arm}-metrics-before", type=Path, required=True)
        parser.add_argument(f"--{arm}-metrics-after", type=Path, required=True)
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
    control = score_run(
        args.control_records,
        args.control_timing,
        args.control_metrics_before,
        args.control_metrics_after,
        solutions,
        task_ids,
        plan["model"]["control_model_id"],
    )
    candidate = score_run(
        args.candidate_records,
        args.candidate_timing,
        args.candidate_metrics_before,
        args.candidate_metrics_after,
        solutions,
        task_ids,
        plan["model"]["candidate_model_id"],
    )
    control_tasks = {row["task_id"]: row for row in control["tasks"]}
    candidate_tasks = {row["task_id"]: row for row in candidate["tasks"]}
    shared = [
        task_id
        for task_id in task_ids
        if control_tasks[task_id]["exact_top2"] and candidate_tasks[task_id]["exact_top2"]
    ]
    candidate_only = [
        task_id
        for task_id in task_ids
        if candidate_tasks[task_id]["exact_top2"] and not control_tasks[task_id]["exact_top2"]
    ]
    control_only = [
        task_id
        for task_id in task_ids
        if control_tasks[task_id]["exact_top2"] and not candidate_tasks[task_id]["exact_top2"]
    ]
    shared_control_seconds = sum(control_tasks[task_id]["seconds"] for task_id in shared)
    shared_candidate_seconds = sum(candidate_tasks[task_id]["seconds"] for task_id in shared)
    quality_non_regression = (
        candidate["official_top2_points"] >= control["official_top2_points"]
        and candidate["exact_top2_tasks"] >= control["exact_top2_tasks"]
        and candidate["query_hits_top2"] >= control["query_hits_top2"]
        and candidate["error_queries"] <= control["error_queries"]
    )
    strict_quality_gain = any(
        candidate[key] > control[key] for key in ("official_top2_points", "exact_top2_tasks", "query_hits_top2")
    )
    shared_time_ratio = ratio(shared_candidate_seconds, shared_control_seconds)
    points_per_hour_ratio = ratio(candidate["points_per_hour"], control["points_per_hour"])
    tokens_ratio = ratio(candidate["aggregate_output_tokens"], control["aggregate_output_tokens"])
    gain_path = (
        quality_non_regression
        and strict_quality_gain
        and points_per_hour_ratio is not None
        and points_per_hour_ratio >= 0.90
        and (shared_time_ratio is None or shared_time_ratio <= 1.10)
    )
    tie_path = (
        quality_non_regression
        and not strict_quality_gain
        and tokens_ratio is not None
        and tokens_ratio <= 0.90
        and (shared_time_ratio is None or shared_time_ratio <= 1.0)
    )
    protocol_clean = control["protocol_clean"] and candidate["protocol_clean"]
    confirmed = protocol_clean and (gain_path or tie_path)
    comparison = {
        "official_top2_delta": candidate["official_top2_points"] - control["official_top2_points"],
        "exact_top2_delta": candidate["exact_top2_tasks"] - control["exact_top2_tasks"],
        "query_hits_top2_delta": candidate["query_hits_top2"] - control["query_hits_top2"],
        "error_queries_delta": candidate["error_queries"] - control["error_queries"],
        "aggregate_output_tokens_ratio": tokens_ratio,
        "aggregate_task_seconds_ratio": ratio(candidate["aggregate_task_seconds"], control["aggregate_task_seconds"]),
        "c8_wall_seconds_ratio": ratio(candidate["c8_wall_seconds"], control["c8_wall_seconds"]),
        "points_per_hour_ratio": points_per_hour_ratio,
        "shared_exact_task_ids": shared,
        "shared_exact_task_count": len(shared),
        "shared_exact_control_seconds": shared_control_seconds,
        "shared_exact_candidate_seconds": shared_candidate_seconds,
        "shared_exact_task_seconds_ratio": shared_time_ratio,
        "candidate_only_exact_task_ids": candidate_only,
        "control_only_exact_task_ids": control_only,
        "quality_non_regression": quality_non_regression,
        "strict_quality_gain": strict_quality_gain,
        "quality_gain_path": gain_path,
        "efficiency_tie_path": tie_path,
    }
    result = {
        "format_version": 1,
        "protocol": "qwen38-canonical-sft-holdout15-confirm-audit-v1",
        "label_safety": {
            "solutions_used_by_generation_or_adaptation": False,
            "solutions_used_by_post_generation_scorer": True,
            "host_execution_returned_to_model": False,
            "historical_panel_reuse": True,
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
        "protocol_clean": protocol_clean,
        "decision": "CONFIRM_COMPACT_SFT_FOR_NVARC_UNION" if confirmed else "DO_NOT_PROMOTE_COMPACT_SFT",
        "promotion": False,
        "promotion_blocker": "Kaggle-deployable NVARC-union and adapter/runtime packaging remain unverified",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("decision", "promotion", "protocol_clean")}, sort_keys=True))
    return 0 if protocol_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
