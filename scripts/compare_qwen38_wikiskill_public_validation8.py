#!/usr/bin/env python3
"""Compare the frozen control and public-process WikiSkill validation8 arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_TASKS = [
    "00576224",
    "007bbfb7",
    "009d5c81",
    "00d62c1b",
    "00dbd492",
    "017c7c7b",
    "025d127b",
    "03560426",
]
ADDENDUM_SHA256 = "9dab91cc65ee4bf730fbecd1a4d3582131fe527b00a79a870e570c1f38336990"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _tasks(score: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["task_id"]): row
        for row in score.get("tasks") or []
        if isinstance(row, dict) and row.get("task_id") is not None
    }


def _solved(score: dict[str, Any], top: int = 2) -> set[str]:
    solved: set[str] = set()
    for task_id, row in _tasks(score).items():
        if int(row.get(f"top{top}_hits") or 0) == int(row.get("queries") or -1):
            solved.add(task_id)
    return solved


def _task_rows(records: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records.get("records") or []:
        if not isinstance(row, dict) or row.get("task_id") is None:
            continue
        grouped.setdefault(str(row["task_id"]), []).append(row)
    return grouped


def _process_metrics(records: dict[str, Any]) -> dict[str, Any]:
    grouped = _task_rows(records)
    untouched: list[str] = []
    training_pass: list[str] = []
    rescue: list[str] = []
    for task_id, rows in grouped.items():
        if rows and all(
            row.get("solver_source_initial") == row.get("solver_source_final")
            for row in rows
        ):
            untouched.append(task_id)
        if any(row.get("training_ok_final") is True for row in rows):
            training_pass.append(task_id)
        if any(row.get("no_write_rescue_ran") is True for row in rows):
            rescue.append(task_id)
    return {
        "untouched_stub_tasks": sorted(untouched),
        "untouched_stub_task_count": len(untouched),
        "training_pass_tasks": sorted(training_pass),
        "training_pass_task_count": len(training_pass),
        "no_write_rescue_tasks": sorted(rescue),
        "no_write_rescue_task_count": len(rescue),
    }


def _validate(
    name: str,
    score: dict[str, Any],
    records: dict[str, Any],
    expected_addendum: str | None,
) -> None:
    required = {
        "task_count": 8,
        "query_count": 8,
        "protocol_clean_tasks": 8,
        "successful_forbidden_executions": 0,
    }
    for key, expected in required.items():
        if score.get(key) != expected:
            raise ValueError(f"{name} {key} drift: {score.get(key)!r} != {expected!r}")
    if set(_tasks(score)) != set(EXPECTED_TASKS):
        raise ValueError(f"{name} score task manifest drift")
    if set(_task_rows(records)) != set(EXPECTED_TASKS):
        raise ValueError(f"{name} record task manifest drift")
    metadata = records.get("metadata") or {}
    expected_settings = {
        "structured_synthesis_prompt": True,
        "arc2_agent_skill_version": "arc2-executable-induction-v1",
        "arc2_agent_skill_sha256": "1882495ccff818371b0bf5af1b8e6d7243a47de4f7bc33f6675b2a27f1c2110b",
        "wikiskill_process_addendum_sha256": expected_addendum,
        "single_code_only": True,
        "code_only_phase2_prompt": True,
        "prompt_only_test_inputs": True,
        "sandboxed": True,
        "sandbox_network_mode": "isolated",
        "concurrency": 4,
        "context_size": 65536,
        "output_limit": 32768,
        "max_unmodified_solver_steps": 6,
        "stop_on_training_pass": False,
    }
    for key, expected in expected_settings.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"{name} metadata {key} drift: {metadata.get(key)!r} != {expected!r}"
            )
    panel = metadata.get("task_panel") or {}
    if panel.get("task_ids") != EXPECTED_TASKS:
        raise ValueError(f"{name} recorded panel order drift")
    for rows in _task_rows(records).values():
        for row in rows:
            settings = row.get("settings") or {}
            if settings.get("wikiskill_process_addendum_sha256") != expected_addendum:
                raise ValueError(f"{name} per-record addendum provenance drift")


def compare(
    control_score: dict[str, Any],
    treatment_score: dict[str, Any],
    control_records: dict[str, Any],
    treatment_records: dict[str, Any],
) -> dict[str, Any]:
    _validate("control", control_score, control_records, None)
    _validate("treatment", treatment_score, treatment_records, ADDENDUM_SHA256)
    control_solved = _solved(control_score)
    treatment_solved = _solved(treatment_score)
    losses = sorted(control_solved - treatment_solved)
    additions = sorted(treatment_solved - control_solved)
    control_points = float(control_score["official_top2_points"])
    treatment_points = float(treatment_score["official_top2_points"])
    control_worker = float(control_score["task_time_sum_seconds"])
    treatment_worker = float(treatment_score["task_time_sum_seconds"])
    worker_ratio = treatment_worker / control_worker if control_worker else None
    control_process = _process_metrics(control_records)
    treatment_process = _process_metrics(treatment_records)
    quality_additive = not losses and treatment_points >= control_points and bool(additions)
    speed_preserving = bool(
        not losses
        and treatment_points >= control_points
        and worker_ratio is not None
        and worker_ratio <= 0.80
    )
    process_gate = (
        treatment_process["untouched_stub_task_count"]
        < control_process["untouched_stub_task_count"]
    )
    promote = (quality_additive or speed_preserving) and process_gate
    score_keys = (
        "official_top1_points",
        "official_top2_points",
        "strict_top1_points",
        "strict_top2_points",
        "fully_solved_tasks_top1",
        "fully_solved_tasks_top2",
        "query_top1",
        "query_top2",
        "error_queries",
        "task_time_sum_seconds",
        "task_time_median_seconds",
        "orchestrator_wall_seconds",
    )
    return {
        "protocol": "qwen38-wikiskill-public-validation8-ab-comparison-v1",
        "status": "promote_to_separate_holdout15" if promote else "close_branch",
        "panel_role": "public_training_validation_not_holdout_score_evidence",
        "control": {key: control_score.get(key) for key in score_keys} | control_process,
        "treatment": {key: treatment_score.get(key) for key in score_keys}
        | treatment_process,
        "paired": {
            "official_top2_point_delta": treatment_points - control_points,
            "fully_solved_losses": losses,
            "fully_solved_additions": additions,
            "task_worker_seconds_ratio": worker_ratio,
        },
        "gates": {
            "no_lost_exact_top2_control_task": not losses,
            "additive_exact_top2_task": bool(additions),
            "no_top2_point_loss": treatment_points >= control_points,
            "worker_seconds_reduction_20_percent": bool(
                worker_ratio is not None and worker_ratio <= 0.80
            ),
            "untouched_stub_tasks_reduced": process_gate,
            "exact_addendum_provenance_all_records": True,
            "protocol_and_sandbox_clean": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-score", type=Path, required=True)
    parser.add_argument("--treatment-score", type=Path, required=True)
    parser.add_argument("--control-records", type=Path, required=True)
    parser.add_argument("--treatment-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        _load(args.control_score),
        _load(args.treatment_score),
        _load(args.control_records),
        _load(args.treatment_records),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
