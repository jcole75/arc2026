#!/usr/bin/env python3
"""Audit a completed NVARC profile3 run without touching live processes.

The auditor is intentionally separate from the launcher.  It requires a
finished summary and exact per-task timing rows, checks label-safe coverage,
inspects an optional captured log for deadline evidence, and reports source
bindings.  Timing schema v1 has no explicit timeout field, so absence of a log
cutoff is reported as unknown rather than as proof of natural completion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any


REPO = Path("/home/jcole75/arc2026")
DEFAULT_PANEL = REPO / "eval_out/opencode_rlm_matched_public_pairs_20260908/random15/challenges.json"
DEFAULT_LAUNCHER = REPO / "work/runtime/nvarc93k-profile3-control-20260908/run.sh"
DEFAULT_SOURCE_LAUNCHER = REPO / "work/runtime/nvarc93k-profile-control-20260908/run_shortipc.sh"
DEFAULT_NOTEBOOK = REPO / "eval_out/uno_nvarc_qwen3_4b_step93000_20260908/derived_nvarc_timing/qwen-4b-step93000-timing.ipynb"
DEFAULT_CONTROLLER = REPO / "eval_out/uno_nvarc_qwen3_4b_step93000_20260908/profile3/NVARC_STAGE_PROFILE_CONTROLLER.json"
TASKS = ["8e5c0c38", "6e4f6532", "aa4ec2a5"]
TIME_FIELDS = ("group_started_unix", "group_finished_unix", "ttt_seconds", "decode_seconds", "rescore_seconds")
CUTOFF_RE = re.compile(
    r"too close to end_time|timeout(?:ed)?|budget.?exhaust|"
    r"(?:reached|exceeded|hit)[^\n]*(?:end.?time|end_seconds|deadline|budget)|"
    r"end_seconds[^\n]*(?:reached|expired|limit)",
    re.IGNORECASE,
)
BATCH_RE = re.compile(r"decoding batch\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)
EXCEPTION_RE = re.compile(r"traceback|runtimeerror|runtime error|error:|exception:", re.IGNORECASE)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def expected_keys(panel: dict[str, Any]) -> list[str]:
    result = []
    for task_id in TASKS:
        task = panel.get(task_id)
        if not isinstance(task, dict) or not isinstance(task.get("test"), list):
            raise ValueError(f"invalid task/test entry: {task_id}")
        result.extend(f"{task_id}_{i}" for i in range(len(task["test"])))
    return sorted(result)


def source_bindings(plan: dict[str, Any], plan_path: Path, input_bindings_path: Path) -> dict[str, Any]:
    bindings: dict[str, Any] = {}
    candidates = {
        "source_launcher_sha256": DEFAULT_SOURCE_LAUNCHER,
        "launcher_sha256": DEFAULT_LAUNCHER,
        "notebook_sha256": Path(plan.get("notebook_path", DEFAULT_NOTEBOOK)),
    }
    if isinstance(plan.get("source_bindings"), dict):
        for key, value in plan["source_bindings"].items():
            if isinstance(value, dict) and value.get("path"):
                candidates[key] = Path(value["path"])
    for key, path in candidates.items():
        expected = plan.get(key)
        if expected is None and isinstance(plan.get("source_bindings"), dict):
            item = plan["source_bindings"].get(key)
            expected = item.get("sha256") if isinstance(item, dict) else item
        if expected is None:
            continue
        row: dict[str, Any] = {"path": str(path), "expected_sha256": expected}
        if path.is_file():
            observed = digest(path)
            row.update({"observed_sha256": observed, "match": observed == expected})
        else:
            row.update({"observed_sha256": None, "match": False})
        bindings[key] = row
    input_info: dict[str, Any] = {"path": str(input_bindings_path), "present": input_bindings_path.is_file()}
    input_rows: dict[str, Any] = {}
    if input_bindings_path.is_file():
        raw = load_json(input_bindings_path).get("bindings")
        if not isinstance(raw, dict) or not raw:
            input_info.update({"match": False, "reason": "bindings must be a nonempty hash map"})
        else:
            for raw_path, expected in raw.items():
                path = Path(raw_path)
                row: dict[str, Any] = {"path": raw_path, "expected_sha256": expected}
                if isinstance(expected, str) and path.is_file():
                    observed = digest(path)
                    row.update({"observed_sha256": observed, "match": observed == expected})
                else:
                    row.update({"observed_sha256": None, "match": False})
                input_rows[raw_path] = row
            input_info.update({"match": all(row["match"] for row in input_rows.values()), "bindings": input_rows})
    else:
        input_info.update({"match": False, "reason": "INPUT_BINDINGS.json is missing"})
    bindings["input_bindings"] = input_info
    bindings["plan_sha256"] = {"path": str(plan_path), "observed_sha256": digest(plan_path), "match": True}
    return bindings


def finite_nonnegative(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) >= 0


def assess_censoring(
    plan: dict[str, Any],
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    timing_checks: dict[str, Any],
    log_path: Path | None,
    controller_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    log_info: dict[str, Any] = {
        "path": str(log_path) if log_path else None,
        "checked": False,
        "cutoff_matches": [],
        "batch_markers": [],
        "exception_matches": [],
    }
    log_text = ""
    if log_path is not None and log_path.is_file():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        lines = log_text.splitlines()
        log_info.update({
            "checked": True,
            "cutoff_matches": [line[:500] for line in lines if CUTOFF_RE.search(line)],
            "batch_markers": [list(match) for match in BATCH_RE.findall(log_text)],
            "exception_matches": [line[:500] for line in lines if EXCEPTION_RE.search(line)],
        })
    if log_info["cutoff_matches"]:
        return ({
            "state": "true",
            "reason": "captured log contains an explicit timeout/end-time signal",
            "evidence": log_info["cutoff_matches"],
        }, log_info)
    if any(row.get("timed_out") is True for row in rows):
        return ({"state": "true", "reason": "timing row explicitly records timed_out=true"}, log_info)

    schema_v1 = any(row.get("schema") == "nvarc-stage-timing-v1" for row in timing_checks["rows"])
    if schema_v1 or any("timed_out" not in row for row in rows):
        return ({
            "state": "unknown",
            "reason": "timing schema v1 has no explicit timed_out field and no proof of natural completion",
        }, log_info)

    expected_batches = sum(int(row.get("decode_batch_count", 0)) for row in rows)
    marker_count = len(log_info["batch_markers"])
    batch_durations: list[float] = []
    for row in rows:
        raw = row.get("batch_timings", row.get("batch_elapsed_seconds"))
        if not isinstance(raw, list):
            return ({"state": "unknown", "reason": "per-batch elapsed evidence is missing"}, log_info)
        for item in raw:
            elapsed = item.get("elapsed_seconds") if isinstance(item, dict) else item
            if not finite_nonnegative(elapsed):
                return ({"state": "unknown", "reason": "per-batch elapsed evidence is invalid"}, log_info)
            batch_durations.append(float(elapsed))
    controller_wall = None
    controller_started = None
    controller_finished = None
    if controller_path is not None and controller_path.is_file():
        controller = load_json(controller_path)
        controller_wall = controller.get("profile_wall_seconds")
        controller_started = controller.get("profile_started_unix")
        controller_finished = controller.get("profile_finished_unix")
    group_limit = min(float(plan.get("group_limit_seconds", 1320)), 1320.0)
    process_limit = min(float(plan.get("end_seconds", plan.get("runner_budget", {}).get("end_seconds", 5400))), 5400.0)
    clock_ok = all(
        finite_nonnegative(row["group_started_unix"])
        and finite_nonnegative(row["group_finished_unix"])
        and row["group_finished_unix"] >= row["group_started_unix"]
        and (
            row.get("group_elapsed_seconds") is None
            or (
                finite_nonnegative(row.get("group_elapsed_seconds"))
                and abs(float(row["group_elapsed_seconds"]) - (float(row["group_finished_unix"]) - float(row["group_started_unix"]))) <= 2.0
            )
        )
        for row in rows
    )
    group_ok = all(
        float(row["group_elapsed_seconds"] if row.get("group_elapsed_seconds") is not None else row["group_finished_unix"] - row["group_started_unix"]) < group_limit
        for row in rows
    )
    process_clock_ok = (
        finite_nonnegative(controller_started)
        and finite_nonnegative(controller_finished)
        and controller_finished >= controller_started
        and finite_nonnegative(controller_wall)
        and abs(float(controller_wall) - (float(controller_finished) - float(controller_started))) <= 2.0
    )
    process_ok = finite_nonnegative(controller_wall) and float(controller_wall) < process_limit and process_clock_ok
    no_exceptions = not summary.get("runtime_errors") and not log_info["exception_matches"]
    proof = {
        "expected_batch_logs": expected_batches,
        "observed_batch_logs": marker_count,
        "batch_elapsed_seconds": batch_durations,
        "batch_bound_ok": len(batch_durations) == expected_batches and all(value < 540 for value in batch_durations),
        "group_bound_ok": group_ok,
        "process_bound_ok": process_ok,
        "clock_consistent": clock_ok,
        "process_clock_ok": process_clock_ok,
        "no_exceptions": no_exceptions,
    }
    if (
        marker_count == expected_batches
        and proof["batch_bound_ok"]
        and group_ok
        and process_ok
        and clock_ok
        and no_exceptions
    ):
        return ({"state": "false", "reason": "v2 timing and complete bounded batch/process evidence", "proof": proof}, log_info)
    return ({"state": "unknown", "reason": "natural completion could not be proved by all required bounds", "proof": proof}, log_info)


def audit(
    output_root: Path,
    plan_path: Path,
    panel_path: Path,
    log_path: Path | None,
    input_bindings_path: Path,
    controller_path: Path | None,
) -> dict[str, Any]:
    plan = load_json(plan_path)
    if plan.get("task_ids") != TASKS:
        raise ValueError(f"plan task selection mismatch: {plan.get('task_ids')!r}")
    if plan.get("max_tasks") != 3:
        raise ValueError("plan max_tasks is not 3")
    summary_path = output_root / "summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"profile has not completed: missing {summary_path}")
    summary = load_json(summary_path)
    panel = load_json(panel_path)
    expected = expected_keys(panel)
    checks: dict[str, Any] = {}
    checks["summary_run_valid"] = summary.get("run_valid") is True
    checks["prediction_only"] = summary.get("prediction_only") is True
    checks["solutions_path_none"] = summary.get("solutions_path") is None
    checks["runtime_errors_empty"] = summary.get("runtime_errors") == []
    checks["fallback_result_keys_empty"] = summary.get("fallback_result_keys") == []
    checks["worker_queue_drained"] = summary.get("worker_queue_drained") is True
    checks["task_ids_exact"] = summary.get("task_ids") == TASKS
    checks["expected_result_keys_exact"] = sorted(summary.get("expected_result_keys", [])) == expected
    checks["decoded_result_keys_exact"] = sorted(summary.get("decoded_result_keys", [])) == expected
    checks["result_keys_exact"] = sorted(summary.get("result_keys", [])) == expected
    label = summary.get("label_safety", {})
    checks["solutions_file_not_opened"] = label.get("solutions_file_opened") is False
    checks["test_outputs_unavailable"] = label.get("test_outputs_available_to_worker") is False
    checks["not_scored_in_process"] = label.get("scored_in_prediction_process") is False
    checks["no_solution_after_worker"] = label.get("solutions_opened_after_worker_returned") is False

    timing_dir = output_root / "inference_outputs"
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    timing_paths = sorted(timing_dir.glob("timing_*.json")) if timing_dir.is_dir() else []
    timing_checks = {"file_count": len(timing_paths), "rows": []}
    for path in timing_paths:
        row = load_json(path)
        keys = row.get("group_keys")
        item = {
            "path": str(path),
            "schema": row.get("schema"),
            "status": row.get("status"),
            "group_keys": keys,
        }
        timing_checks["rows"].append(item)
        if row.get("status") != "completed" or not isinstance(keys, list) or len(keys) != 1:
            continue
        task_id = keys[0]
        if task_id not in TASKS or task_id in seen:
            continue
        if any(not finite_nonnegative(row.get(field)) for field in TIME_FIELDS):
            continue
        if row["group_finished_unix"] < row["group_started_unix"]:
            continue
        for optional_field in ("group_elapsed_seconds", "decode_batch_count", "rescore_call_count"):
            if optional_field in row and row[optional_field] is not None and not finite_nonnegative(row[optional_field]):
                break
        else:
            seen.add(task_id)
            batch_timings = row.get("batch_timings")
            if batch_timings is None:
                batch_timings = row.get("batch_elapsed_seconds")
            rows.append({
                "task_id": task_id,
                "path": str(path),
                "schema": row.get("schema"),
                "status": row.get("status"),
                "group_started_unix": row["group_started_unix"],
                "group_finished_unix": row["group_finished_unix"],
                "group_elapsed_seconds": row.get("group_elapsed_seconds"),
                "ttt_seconds": row["ttt_seconds"],
                "decode_seconds": row["decode_seconds"],
                "decode_batch_count": row.get("decode_batch_count", 0),
                "rescore_seconds": row["rescore_seconds"],
                "rescore_call_count": row.get("rescore_call_count"),
                "timed_out": row.get("timed_out"),
                "batch_timings": batch_timings,
            })
            continue
    checks["singleton_timing_rows_exact"] = len(timing_paths) == 3 and len(rows) == 3 and seen == set(TASKS)
    checks["timing_task_ids_exact"] = seen == set(TASKS)
    sources = source_bindings(plan, plan_path, input_bindings_path)
    checks["input_bindings_present"] = sources["input_bindings"].get("present") is True
    checks["input_bindings_match"] = sources["input_bindings"].get("match") is True
    checks["source_bindings_match"] = all(
        row.get("match") is True
        for key, row in sources.items()
        if key not in {"plan_sha256", "input_bindings"}
    ) and checks["input_bindings_match"]
    coverage_complete = all(checks.values())
    censoring, log_info = assess_censoring(plan, summary, rows, timing_checks, log_path, controller_path)
    if censoring["state"] == "false" and coverage_complete:
        status = "completed_valid"
        uncensored_qualified = True
    elif censoring["state"] == "true":
        status = "coverage_complete_censored" if coverage_complete else "coverage_incomplete_censored"
        uncensored_qualified = False
    else:
        status = "coverage_complete_censoring_unresolved" if coverage_complete else "coverage_incomplete_censoring_unresolved"
        uncensored_qualified = False

    stage_totals = {
        field: sum(float(row[field]) for row in rows)
        for field in ("ttt_seconds", "decode_seconds", "rescore_seconds")
    }
    return {
        "schema": "nvarc-stage-profile3-completion-audit-v1",
        "status": status,
        "coverage_complete": coverage_complete,
        "uncensored_qualified": uncensored_qualified,
        "completion_valid": uncensored_qualified,
        "output_root": str(output_root),
        "plan_path": str(plan_path),
        "summary_path": str(summary_path),
        "task_ids": TASKS,
        "runner_end_seconds": plan.get("end_seconds", plan.get("runner_budget", {}).get("end_seconds")),
        "expected_result_keys": expected,
        "checks": checks,
        "timing": {
            "rows": sorted(rows, key=lambda row: row["task_id"]),
            "raw_file_count": timing_checks["file_count"],
            "raw_files": timing_checks["rows"],
            "stage_totals_seconds": stage_totals,
        },
        "budget_censoring": censoring,
        "log": log_info,
        "controller_path": str(controller_path) if controller_path else None,
        "source_bindings": sources,
    }


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="nvarc-profile3-audit-") as temp:
        root = Path(temp)
        output = root / "out"
        timing = output / "inference_outputs"
        timing.mkdir(parents=True)
        panel = root / "panel.json"
        panel_data = {task: {"test": [{"input": [[0]]}]} for task in TASKS}
        panel.write_text(json.dumps(panel_data), encoding="utf-8")
        plan = root / "PLAN.json"
        plan.write_text(json.dumps({"task_ids": TASKS, "max_tasks": 3, "end_seconds": 5400}), encoding="utf-8")
        input_bindings = root / "INPUT_BINDINGS.json"
        input_bindings.write_text(json.dumps({"bindings": {str(panel): digest(panel)}}), encoding="utf-8")
        summary = {
            "run_valid": True, "prediction_only": True, "solutions_path": None,
            "runtime_errors": [], "fallback_result_keys": [], "worker_queue_drained": True,
            "task_ids": TASKS, "expected_result_keys": [f"{t}_0" for t in TASKS],
            "decoded_result_keys": [f"{t}_0" for t in TASKS],
            "result_keys": [f"{t}_0" for t in TASKS],
            "label_safety": {
                "solutions_file_opened": False, "test_outputs_available_to_worker": False,
                "scored_in_prediction_process": False, "solutions_opened_after_worker_returned": False,
            },
        }
        (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        for index, task in enumerate(TASKS):
            (timing / f"timing_{index}.json").write_text(json.dumps({
                "schema": "nvarc-stage-timing-v1", "status": "completed", "group_keys": [task],
                "group_started_unix": 10 + index, "group_finished_unix": 20 + index,
                "ttt_seconds": 1.0, "decode_seconds": 2.0, "rescore_seconds": 3.0,
            }), encoding="utf-8")
        clean_log = root / "clean.log"
        clean_log.write_text("all groups completed\\n", encoding="utf-8")
        result = audit(output, plan, panel, clean_log, input_bindings, None)
        assert result["coverage_complete"] is True
        assert result["completion_valid"] is False
        assert result["status"] == "coverage_complete_censoring_unresolved"
        assert result["budget_censoring"]["state"] == "unknown"
        assert result["timing"]["stage_totals_seconds"] == {
            "ttt_seconds": 3.0, "decode_seconds": 6.0, "rescore_seconds": 9.0,
        }
        (timing / "timing_extra.json").write_text(json.dumps({
            "schema": "nvarc-stage-timing-v1", "status": "completed", "group_keys": [TASKS[0]],
            "group_started_unix": 30, "group_finished_unix": 31, "ttt_seconds": 1,
            "decode_seconds": 1, "rescore_seconds": 1,
        }), encoding="utf-8")
        result = audit(output, plan, panel, clean_log, input_bindings, None)
        assert result["completion_valid"] is False
        (timing / "timing_extra.json").unlink()
        input_bindings.write_text(json.dumps({"bindings": {str(panel): "0" * 64}}), encoding="utf-8")
        result = audit(output, plan, panel, clean_log, input_bindings, None)
        assert result["checks"]["input_bindings_match"] is False
        assert result["coverage_complete"] is False
        input_bindings.write_text(json.dumps({"bindings": {str(panel): digest(panel)}}), encoding="utf-8")
        bad_log = root / "bad.log"
        bad_log.write_text("timeout before inference after end_time\\n", encoding="utf-8")
        result = audit(output, plan, panel, bad_log, input_bindings, None)
        assert result["budget_censoring"]["state"] == "true"
        controller = root / "CONTROLLER.json"
        controller.write_text(json.dumps({
            "profile_started_unix": 1, "profile_finished_unix": 101,
            "profile_wall_seconds": 100,
        }), encoding="utf-8")
        for path in sorted(timing.glob("timing_*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            row.update({
                "schema": "nvarc-stage-timing-v2", "timed_out": False,
                "decode_batch_count": 1, "batch_timings": [{"batch_index": 1, "elapsed_seconds": 10}],
            })
            path.write_text(json.dumps(row), encoding="utf-8")
        clean_log.write_text("decoding batch 1/1 elapsed_seconds=10\\n" * 3, encoding="utf-8")
        result = audit(output, plan, panel, clean_log, input_bindings, controller)
        assert result["status"] == "completed_valid"
        assert result["completion_valid"] is True
        assert result["budget_censoring"]["state"] == "false"
        for path in sorted(timing.glob("timing_*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            row.pop("timed_out", None)
            row.pop("decode_batch_count", None)
            row.pop("batch_timings", None)
            row["schema"] = "nvarc-stage-timing-v1"
            path.write_text(json.dumps(row), encoding="utf-8")
        clean_log.write_text("all groups completed\\n", encoding="utf-8")
        (timing / "timing_2.json").unlink()
        result = audit(output, plan, panel, clean_log, input_bindings, None)
        assert result["completion_valid"] is False
        assert result["checks"]["singleton_timing_rows_exact"] is False
        summary["label_safety"]["solutions_file_opened"] = True
        (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (timing / "timing_2.json").write_text(json.dumps({
            "schema": "nvarc-stage-timing-v1", "status": "completed", "group_keys": [TASKS[2]],
            "group_started_unix": 12, "group_finished_unix": 22, "ttt_seconds": 1,
            "decode_seconds": 2, "rescore_seconds": 3,
        }), encoding="utf-8")
        result = audit(output, plan, panel, clean_log, input_bindings, None)
        assert result["completion_valid"] is False
    print("self-test: passed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit completed profile3 output; never starts or stops a process.")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--input-bindings", type=Path)
    parser.add_argument("--controller", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.output_root or not args.plan:
        parser.error("--output-root and --plan are required unless --self-test is used")
    input_bindings = args.input_bindings or args.plan.parent / "INPUT_BINDINGS.json"
    controller = args.controller or DEFAULT_CONTROLLER
    if not controller.is_file():
        controller = None
    try:
        receipt = audit(args.output_root, args.plan, args.panel, args.log, input_bindings, controller)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"profile audit failed: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(args.output)
    print(text, end="")
    return 0 if receipt["completion_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
