#!/usr/bin/env python3
"""Extract label-safe allocation features and separately bound host outcomes.

The resulting rows are retrospective research data.  ``features`` contain only
task inputs, training pairs, and solver progress that was available inside the
run.  Query-label outcomes live under ``retrospective_host_only`` and must not
be supplied to a live scheduler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any


ACCURACY_RE = re.compile(r"\baccuracy=(0(?:\.\d+)?|1(?:\.0+)?)\b")
MATCH_RE = re.compile(r"\bmatched=(\d+)/(\d+)\b")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def grid_cells(grid: Any) -> int:
    if not isinstance(grid, list):
        return 0
    return sum(len(row) for row in grid if isinstance(row, list))


def grid_shape(grid: Any) -> list[int]:
    if not isinstance(grid, list):
        return [0, 0]
    return [len(grid), max((len(row) for row in grid if isinstance(row, list)), default=0)]


def colors(grids: list[Any]) -> set[int]:
    found: set[int] = set()
    for grid in grids:
        if not isinstance(grid, list):
            continue
        for row in grid:
            if not isinstance(row, list):
                continue
            found.update(value for value in row if type(value) is int)
    return found


def static_features(task: dict[str, Any]) -> dict[str, Any]:
    train = task.get("train") or []
    test = task.get("test") or []
    train_inputs = [row.get("input") for row in train if isinstance(row, dict)]
    train_outputs = [row.get("output") for row in train if isinstance(row, dict)]
    test_inputs = [row.get("input") for row in test if isinstance(row, dict)]
    all_visible = train_inputs + train_outputs + test_inputs
    input_cells = [grid_cells(grid) for grid in train_inputs + test_inputs]
    output_cells = [grid_cells(grid) for grid in train_outputs]
    shapes = [grid_shape(grid) for grid in all_visible]
    train_in_colors = colors(train_inputs)
    train_out_colors = colors(train_outputs)
    test_in_colors = colors(test_inputs)
    return {
        "training_pair_count": len(train),
        "test_query_count": len(test),
        "visible_grid_count": len(all_visible),
        "visible_total_cells": sum(grid_cells(grid) for grid in all_visible),
        "input_cell_count_min": min(input_cells, default=0),
        "input_cell_count_mean": mean(input_cells) if input_cells else 0.0,
        "input_cell_count_max": max(input_cells, default=0),
        "training_output_total_cells": sum(output_cells),
        "visible_max_rows": max((shape[0] for shape in shapes), default=0),
        "visible_max_columns": max((shape[1] for shape in shapes), default=0),
        "train_input_color_count": len(train_in_colors),
        "train_output_color_count": len(train_out_colors),
        "test_input_color_count": len(test_in_colors),
        "output_only_training_color_count": len(train_out_colors - train_in_colors),
        "test_novel_color_count": len(test_in_colors - train_in_colors),
        "training_shape_change_count": sum(
            grid_shape(row.get("input")) != grid_shape(row.get("output"))
            for row in train if isinstance(row, dict)
        ),
    }


def stage_map(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for stage in record.get("stages") or []:
        if isinstance(stage, dict) and isinstance(stage.get("name"), str):
            result.setdefault(stage["name"], stage)
    return result


def initial_feedback(record: dict[str, Any]) -> dict[str, Any] | None:
    for item in record.get("host_execution_feedback") or []:
        if isinstance(item, dict) and item.get("stage") == "initial_solver_execution":
            return item
    return None


def classify_diagnostic(text: str) -> str | None:
    if "TRAINING_ONLY_VERIFICATION=true" in text or re.search(r"\bPASSED\b", text):
        return "pass"
    if "MISMATCH" in text:
        return "mismatch"
    if "SHAPE" in text:
        return "shape_mismatch"
    match = re.search(r"\bERROR\s+([A-Za-z_][A-Za-z0-9_]*)", text)
    if match:
        return f"exception:{match.group(1)}"
    if "training verification failed" in text or "FAILED on training pairs" in text:
        return "failure_without_cell_accuracy"
    return None


def first_training_diagnostic(record: dict[str, Any]) -> dict[str, Any]:
    for index, tool in enumerate(record.get("tool_trace") or []):
        if not isinstance(tool, dict):
            continue
        arguments = tool.get("arguments") or {}
        command = arguments.get("command") if isinstance(arguments, dict) else None
        if not isinstance(command, str) or "tests.py" not in command:
            continue
        output = tool.get("output")
        if not isinstance(output, str):
            continue
        kind = classify_diagnostic(output)
        accuracies = [float(value) for value in ACCURACY_RE.findall(output)]
        matched = [[int(a), int(b)] for a, b in MATCH_RE.findall(output)]
        if kind is None and not accuracies and not matched:
            continue
        return {
            "available": True,
            "tool_trace_index": index,
            "stage": tool.get("stage"),
            "classification": kind,
            "pair_accuracy_min": min(accuracies) if accuracies else (1.0 if kind == "pass" else None),
            "pair_accuracy_mean": mean(accuracies) if accuracies else (1.0 if kind == "pass" else None),
            "matched_cell_pairs": matched,
        }
    return {
        "available": False,
        "tool_trace_index": None,
        "stage": None,
        "classification": None,
        "pair_accuracy_min": None,
        "pair_accuracy_mean": None,
        "matched_cell_pairs": [],
    }


def first_candidate_boundary(stages: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return evidence available when a host callback saw the first candidate."""
    for stage_name, stage in stages.items():
        model_result = stage.get("model_result") or {}
        stop = model_result.get("first_candidate_stop") or {}
        if not stop.get("captured"):
            continue
        source_sha = stop.get("source_sha256")
        snapshot = next(
            (
                row for row in model_result.get("source_snapshot_journal") or []
                if isinstance(row, dict) and row.get("source_sha256") == source_sha
            ),
            None,
        )
        usage = model_result.get("usage") or {}
        accounting = model_result.get("usage_accounting") or {}
        return {
            "available": True,
            "stage": stage_name,
            "elapsed_stage_seconds": (
                snapshot.get("elapsed_stage_seconds") if snapshot else stage.get("seconds")
            ),
            "source_bytes": snapshot.get("source_bytes") if snapshot else None,
            "source_sha256": source_sha,
            "training_passed": bool(stop.get("training_passed")),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "usage_lower_bound": (
                accounting.get("scope") == "completed_steps_only"
                or accounting.get("interrupted_generation_tokens_included") is False
            ),
        }
    return {
        "available": False,
        "stage": None,
        "elapsed_stage_seconds": None,
        "source_bytes": None,
        "source_sha256": None,
        "training_passed": None,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "usage_lower_bound": None,
    }


def progress_features(record: dict[str, Any] | None) -> dict[str, Any]:
    if record is None:
        return {
            "record_available": False,
            "pre_rescue_solver_stage": None,
            "first_candidate_boundary": first_candidate_boundary({}),
        }
    stages = stage_map(record)
    solver = stages.get("solver") or {}
    model_result = solver.get("model_result") or {}
    usage = model_result.get("usage") or {}
    usage_accounting = model_result.get("usage_accounting") or {}
    return {
        "record_available": True,
        "pre_rescue_solver_stage": {
            "elapsed_seconds": solver.get("seconds"),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "usage_lower_bound": (
                usage_accounting.get("scope") == "completed_steps_only"
                or usage_accounting.get("interrupted_generation_tokens_included") is False
            ),
            "stop_reason": model_result.get("stop_reason"),
        },
        "first_candidate_boundary": first_candidate_boundary(stages),
    }


def retrospective_action(record: dict[str, Any] | None) -> dict[str, Any] | None:
    """Describe work after admission; these fields are not decision features."""
    if record is None:
        return None
    stages = stage_map(record)
    feedback = initial_feedback(record)
    source = record.get("solver_source_initial")
    source = source if isinstance(source, str) else ""
    rescue = stages.get("no_write_rescue") or {}
    repair = stages.get("first_candidate_thinking_repair") or {}
    repair_result = repair.get("model_result") or {}
    repair_usage = repair_result.get("usage") or {}
    repair_accounting = repair_result.get("usage_accounting") or {}
    return {
        "rescue_ran": bool(record.get("no_write_rescue_ran")),
        "rescue_stage_seconds": rescue.get("seconds"),
        "first_candidate_repair_ran": bool(repair),
        "first_candidate_repair_seconds": repair.get("seconds"),
        "first_candidate_repair_input_tokens": repair_usage.get("input_tokens"),
        "first_candidate_repair_output_tokens": repair_usage.get("output_tokens"),
        "first_candidate_repair_total_tokens": repair_usage.get("total_tokens"),
        "first_candidate_repair_usage_lower_bound": (
            repair_accounting.get("scope") == "completed_steps_only"
            or repair_accounting.get("interrupted_generation_tokens_included") is False
        ) if repair else None,
        "post_repair_solver_source_bytes": len(source.encode("utf-8")) if source else None,
        "post_repair_host_execution": None if feedback is None else {
            "executed": feedback.get("executed"),
            "training_ok": feedback.get("training_ok"),
            "error_present": bool(feedback.get("error")),
        },
        "first_observed_training_diagnostic": first_training_diagnostic(record),
        "total_returned_task_seconds": record.get("seconds"),
    }


def deduplicate_records(records: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_task: dict[str, dict[str, Any]] = {}
    invariant_keys = (
        "seconds", "solver_source_initial", "solver_source_final",
        "training_ok_final", "no_write_rescue_ran", "stages",
    )
    for row in records.get("records") or []:
        if not isinstance(row, dict) or not isinstance(row.get("task_group_id"), str):
            raise ValueError("record lacks string task_group_id")
        task_id = row["task_group_id"]
        if task_id in by_task:
            if any(by_task[task_id].get(key) != row.get(key) for key in invariant_keys):
                raise ValueError(f"inconsistent grouped records for {task_id}")
        else:
            by_task[task_id] = row
    return by_task


def host_rows(score: dict[str, Any], task_ids: set[str]) -> dict[str, dict[str, Any]]:
    rows = score.get("task_rows") or []
    result = {row.get("task_id"): row for row in rows if isinstance(row, dict)}
    if set(result) != task_ids:
        raise ValueError("host score task IDs differ from challenge panel")
    return result


def extract(
    records: dict[str, Any], score: dict[str, Any], challenges: dict[str, Any],
    *, run_id: str, sealed: bool,
) -> dict[str, Any]:
    if not sealed:
        raise ValueError("host outcomes require a sealed run")
    if score.get("run_id") != run_id:
        raise ValueError("host score run_id mismatch")
    tasks = set(challenges)
    by_task = deduplicate_records(records)
    if not set(by_task).issubset(tasks):
        raise ValueError("records include tasks outside challenge panel")
    scored = host_rows(score, tasks)
    rows = []
    for task_id, task in challenges.items():
        if not isinstance(task, dict):
            raise ValueError(f"task is not an object: {task_id}")
        host = scored[task_id]
        record = by_task.get(task_id)
        complete = bool(host.get("complete"))
        if complete:
            status = "completed_and_scored"
        elif record is not None:
            status = "returned_but_incomplete_or_censored"
        else:
            status = "not_returned_or_not_admitted"
        rows.append({
            "task_id": task_id,
            "features": {
                "static_inference_visible": static_features(task),
                "solver_progress_training_only": progress_features(record),
            },
            "retrospective_action": retrospective_action(record),
            "retrospective_host_only": {
                "outcome_status": status,
                "complete": complete,
                "query_count": int(host.get("query_count") or len(task.get("test") or [])),
                "top1_hits": int(host.get("top1_hits") or 0),
                "top2_hits": int(host.get("top2_hits") or 0),
            },
        })
    return {
        "schema": "opencode-shadow-allocation-features-v1",
        "run_id": run_id,
        "run_sealed": True,
        "feature_policy": {
            "query_labels_in_features": False,
            "test_outputs_in_features": False,
            "training_outputs_allowed": True,
            "retrospective_host_outcomes_separated": True,
            "live_scheduler_use": False,
        },
        "panel_task_count": len(rows),
        "recorded_task_count": len(by_task),
        "completed_task_count": sum(row["retrospective_host_only"]["complete"] for row in rows),
        "censored_or_unreturned_task_count": sum(
            not row["retrospective_host_only"]["complete"] for row in rows
        ),
        "rows": rows,
        "limitations": [
            "This is retrospective host-only research data; it does not route live tasks.",
            "Completed-step token usage excludes interrupted generation tails when the capture says so.",
            "A missing record cannot distinguish an unadmitted task from one with no persisted return.",
            "Training diagnostics are present only when an observed tool response exposed them.",
            "Post-repair host execution, rescue duration, and repair diagnostics are action outcomes, not decision-boundary features.",
        ],
    }


def resolve_records(run_root: Path) -> Path:
    candidates = (
        run_root / "external_budget_snapshots/after_stop/records.json",
        run_root / "text/pilot/records.json",
        run_root / "records.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"no records.json found under {run_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("eval_out"))
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.runs_root / args.run_id
    records_path = resolve_records(run_root)
    score_path = run_root / "HOST_SCORE.json"
    terminal_path = run_root / "TERMINAL"
    if not terminal_path.is_file():
        raise SystemExit(f"run is not sealed: missing {terminal_path}")
    result = extract(
        read_object(records_path), read_object(score_path), read_object(args.challenges),
        run_id=args.run_id, sealed=True,
    )
    result["input_sha256"] = {
        "records": sha256(records_path),
        "host_score": sha256(score_path),
        "challenges": sha256(args.challenges),
        "terminal": sha256(terminal_path),
    }
    result["input_paths"] = {
        "records": str(records_path),
        "host_score": str(score_path),
        "challenges": str(args.challenges),
        "terminal": str(terminal_path),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({
        "output": str(args.output), "run_id": args.run_id,
        "panel_task_count": result["panel_task_count"],
        "recorded_task_count": result["recorded_task_count"],
        "completed_task_count": result["completed_task_count"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
