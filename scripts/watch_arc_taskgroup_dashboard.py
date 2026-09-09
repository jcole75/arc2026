#!/usr/bin/env python3
# ruff: noqa: E501
"""Maintain a live dashboard for the grouped precommit/code/reconcile ARC run."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from eval_opencode_precommit_reconcile_arc2 import (  # noqa: E402
    tool_call_has_network_access,
)
from watch_arc_sandbox_dashboard import (  # noqa: E402
    DEFAULT_CHALLENGES,
    DEFAULT_SOLUTIONS,
    atomic_write,
    remote_json,
    remote_state,
    score_checkpoint,
    ssh_text,
)


PHASE_ORDER = {
    "queued": 0,
    "precommit": 1,
    "code": 2,
    "recovery": 3,
    "reconcile": 4,
    "finalizing": 5,
    "complete": 6,
    "recovered": 6,
    "error": 6,
}


def parse_task_ids(spec: str | None) -> list[str] | None:
    """Parse an explicit ordered whole-task subset, rejecting ambiguous duplicates."""
    if spec is None:
        return None
    values = [value.strip() for value in spec.split(",") if value.strip()]
    if not values:
        raise ValueError("--task-ids must contain at least one task ID")
    duplicates = sorted(task_id for task_id, count in Counter(values).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate --task-ids: {duplicates}")
    return values


def matched_expectation(
    data: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    """Compare completed task IDs with an authoritative reference dashboard."""
    completed_ids = set((data.get("metrics") or {}).get("completed_task_ids") or [])
    reference_tasks = {
        str(task.get("task_id")): task
        for task in reference.get("tasks") or []
        if isinstance(task, dict) and task.get("task_id") is not None
    }
    matched_ids = sorted(task_id for task_id in completed_ids if task_id in reference_tasks)
    reference_top1 = sum(
        float(reference_tasks[task_id].get("top1_points") or 0.0)
        for task_id in matched_ids
    )
    reference_top2 = sum(
        float(reference_tasks[task_id].get("top2_points") or 0.0)
        for task_id in matched_ids
    )
    metrics = data.get("metrics") or {}
    actual_top1 = float(metrics.get("official_top1_points") or 0.0)
    actual_top2 = float(metrics.get("official_top2_points") or 0.0)
    all_reference_points = sum(
        float(task.get("top1_points") or 0.0) for task in reference_tasks.values()
    )
    reference_mean = (
        all_reference_points / len(reference_tasks) if reference_tasks else 0.0
    )
    matched_mean = reference_top1 / len(matched_ids) if matched_ids else 0.0
    historical_ease = matched_mean / reference_mean if reference_mean else None
    top1_ratio = actual_top1 / reference_top1 if reference_top1 else None
    top2_ratio = actual_top2 / reference_top2 if reference_top2 else None
    enough_evidence = bool(
        len(matched_ids) >= 8
        and max(reference_top1, reference_top2) >= 2.0
        and historical_ease is not None
        and historical_ease >= 0.8
    )
    clearly_below = bool(
        enough_evidence
        and top1_ratio is not None
        and top2_ratio is not None
        and top1_ratio < 0.5
        and top2_ratio < 0.5
    )
    return {
        "matched_task_ids": matched_ids,
        "matched_tasks": len(matched_ids),
        "actual_top1_points": actual_top1,
        "actual_top2_points": actual_top2,
        "reference_top1_points": reference_top1,
        "reference_top2_points": reference_top2,
        "top1_ratio": top1_ratio,
        "top2_ratio": top2_ratio,
        "historical_ease_ratio": historical_ease,
        "enough_evidence": enough_evidence,
        "clearly_below_expectations": clearly_below,
        "reference_source": reference.get("source"),
    }


def remote_task_phases(
    host: str,
    scratch_root: str,
    *,
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Infer live task phases from files that are safe for the host dashboard to read."""
    program = r'''
import json
from pathlib import Path

root = Path(__ROOT__)
result = {}
if root.is_dir():
    task_dirs = list(root.glob("scratch_*"))
    # Adaptive two-pass runs keep phase workspaces directly under
    # ``<scratch-root>/<phase>/scratch_<task>``.  Accept that layout so one
    # dashboard can follow both the first and second pass instead of becoming
    # stale as soon as a task escalates.
    task_dirs.extend(root.glob("*/scratch_*"))
    task_dirs.extend(root.glob("views/*/*/scratch/scratch_*"))
    # Whole-task queue orchestrators isolate each child under
    # ``<arm>/<task_id>/scratch/scratch_<task_id>``.  The dashboard watches
    # the arm root, so include that layout as well as the original grouped
    # evaluator and AIRV layouts above.
    task_dirs.extend(root.glob("*/scratch/scratch_*"))
    phase_order = {"precommit": 1, "code": 2, "recovery": 3, "reconcile": 4, "finalizing": 5}
    for task_dir in sorted(task_dirs):
        task_id = task_dir.name.removeprefix("scratch_")
        sandbox = task_dir / ".sandbox"
        solver = task_dir / "solver.py"
        solver_text = solver.read_text(errors="replace") if solver.is_file() else ""
        solver_changed = bool(solver_text and "raise NotImplementedError" not in solver_text)
        generated = (task_dir / "generated_answers.json").is_file()
        solver_done = (task_dir / "solver_done.json").is_file()
        reconcile_started = (task_dir / "reconcile_started.json").is_file()
        reconcile_done = (task_dir / "reconcile_done.json").is_file()
        solver_events = sandbox / "solver.events.jsonl"
        reconcile_events = sandbox / "reconcile.events.jsonl"
        active_events = sandbox / "opencode.raw.stdout"
        # Runs launched before ``reconcile_started.json`` was introduced still
        # expose a reliable transition: the active OpenCode stream is newer
        # than the archived solver stream after the reconcile turn begins.
        legacy_reconcile_active = bool(
            generated
            and solver_done
            and solver_events.is_file()
            and active_events.is_file()
            and active_events.stat().st_mtime_ns > solver_events.stat().st_mtime_ns
        )
        runtime_recovery_active = bool(
            not generated
            and not solver_done
            and solver_events.is_file()
            and active_events.is_file()
            and active_events.stat().st_mtime_ns > solver_events.stat().st_mtime_ns
        )
        if reconcile_done:
            phase = "finalizing"
        elif reconcile_started or reconcile_events.is_file() or legacy_reconcile_active:
            phase = "reconcile"
        elif runtime_recovery_active:
            phase = "recovery"
        elif solver_done or solver_events.is_file() or sandbox.is_dir() or solver_changed:
            phase = "code"
        else:
            phase = "precommit"
        row = {
            "phase": phase,
            "solver_changed": solver_changed,
            "solver_done": solver_done,
            "generated_answers_exposed": generated,
            "reconcile_done": reconcile_done,
            "reconcile_started": reconcile_started,
            "legacy_reconcile_active": legacy_reconcile_active,
            "runtime_recovery_active": runtime_recovery_active,
            "solver_event_bytes": solver_events.stat().st_size if solver_events.is_file() else 0,
            "reconcile_event_bytes": reconcile_events.stat().st_size if reconcile_events.is_file() else 0,
            "solver_source": solver_text,
        }
        previous = result.get(task_id)
        if previous is None or phase_order.get(phase, 0) >= phase_order.get(previous["phase"], 0):
            result[task_id] = row
print(json.dumps(result, separators=(",", ":")))
'''.replace("__ROOT__", repr(scratch_root))
    ssh_options: dict[str, Any] = {"timeout": 30.0}
    if ssh_port is not None:
        ssh_options["ssh_port"] = ssh_port
    if ssh_key is not None:
        ssh_options["ssh_key"] = ssh_key
    text = ssh_text(
        host,
        f"python3 -c {shlex.quote(program)}",
        **ssh_options,
    )
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def local_task_phases(scratch_root: str) -> dict[str, dict[str, Any]]:
    """Infer live phases for a local evaluator without going through SSH.

    The evaluator's scratch layout is intentionally identical on a GH200 and
    the local 3090.  Keeping the local reader here rather than shelling out
    gives the dashboard the same phase/provenance fields while avoiding an
    unnecessary dependency on a local SSH daemon.
    """
    root = Path(scratch_root)
    result: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return result
    task_dirs = list(root.glob("scratch_*"))
    task_dirs.extend(root.glob("views/*/*/scratch/scratch_*"))
    task_dirs.extend(root.glob("*/scratch/scratch_*"))
    for task_dir in sorted(task_dirs):
        task_id = task_dir.name.removeprefix("scratch_")
        sandbox = task_dir / ".sandbox"
        solver = task_dir / "solver.py"
        solver_text = solver.read_text(errors="replace") if solver.is_file() else ""
        solver_changed = bool(solver_text and "raise NotImplementedError" not in solver_text)
        generated = (task_dir / "generated_answers.json").is_file()
        solver_done = (task_dir / "solver_done.json").is_file()
        reconcile_started = (task_dir / "reconcile_started.json").is_file()
        reconcile_done = (task_dir / "reconcile_done.json").is_file()
        solver_events = sandbox / "solver.events.jsonl"
        reconcile_events = sandbox / "reconcile.events.jsonl"
        active_events = sandbox / "opencode.raw.stdout"
        legacy_reconcile_active = bool(
            generated
            and solver_done
            and solver_events.is_file()
            and active_events.is_file()
            and active_events.stat().st_mtime_ns > solver_events.stat().st_mtime_ns
        )
        runtime_recovery_active = bool(
            not generated
            and not solver_done
            and solver_events.is_file()
            and active_events.is_file()
            and active_events.stat().st_mtime_ns > solver_events.stat().st_mtime_ns
        )
        if reconcile_done:
            phase = "finalizing"
        elif reconcile_started or reconcile_events.is_file() or legacy_reconcile_active:
            phase = "reconcile"
        elif runtime_recovery_active:
            phase = "recovery"
        elif solver_done or solver_events.is_file() or sandbox.is_dir() or solver_changed:
            phase = "code"
        else:
            phase = "precommit"
        row = {
            "phase": phase,
            "solver_changed": solver_changed,
            "solver_done": solver_done,
            "generated_answers_exposed": generated,
            "reconcile_done": reconcile_done,
            "reconcile_started": reconcile_started,
            "legacy_reconcile_active": legacy_reconcile_active,
            "runtime_recovery_active": runtime_recovery_active,
            "solver_event_bytes": solver_events.stat().st_size if solver_events.is_file() else 0,
            "reconcile_event_bytes": (
                reconcile_events.stat().st_size if reconcile_events.is_file() else 0
            ),
            "solver_source": solver_text,
        }
        previous = result.get(task_id)
        if previous is None or PHASE_ORDER.get(phase, 0) >= PHASE_ORDER.get(
            previous["phase"], 0
        ):
            result[task_id] = row
    return result


def local_json(path: str) -> dict[str, Any] | None:
    """Read a local evaluator artifact, treating incomplete writes as absent."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def local_dashboard_metadata(records_path: str) -> dict[str, Any]:
    """Read optional launch metadata beside a local evaluator result.

    Local evaluators do not create a checkpoint until their first task commits,
    so a live dashboard otherwise has no model/timeout/concurrency metadata.
    The launcher writes this small sidecar before starting the evaluator; final
    evaluator metadata still takes precedence when it becomes available.
    """
    value = local_json(str(Path(records_path).parent / "dashboard_settings.json"))
    return value if value is not None else {}


def _metric_value(metrics: str, names: tuple[str, ...]) -> float | None:
    """Return a Prometheus gauge value for the first matching metric name."""
    for line in metrics.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        if name not in names:
            continue
        try:
            return float(parts[-1])
        except ValueError:
            continue
    return None


def local_state(
    *, pid_path: str, final_path: str, metrics_url: str | None = None
) -> dict[str, Any]:
    """Collect local PID/final state and optional vLLM or llama.cpp gauges."""
    state: dict[str, Any] = {}
    try:
        pid = (
            int(pid_path.removeprefix("pid:"))
            if pid_path.startswith("pid:")
            else int(Path(pid_path).read_text().strip())
        )
        os.kill(pid, 0)
    except (OSError, ValueError):
        state["active"] = 0
    else:
        state["active"] = 1
        completed = subprocess.run(
            ["ps", "-o", "etimes=", "-p", str(pid)],
            check=False,
            capture_output=True,
            text=True,
        )
        with suppress(ValueError):
            state["wall_seconds"] = float(completed.stdout.strip())
    final = Path(final_path)
    state["final"] = int(final.is_file() and final.stat().st_size > 0)
    if not metrics_url:
        return state
    try:
        with urlopen(metrics_url, timeout=5.0) as response:
            metrics = response.read().decode("utf-8", errors="replace")
    except (OSError, URLError, ValueError):
        return state

    # vLLM names are used remotely. llama.cpp exposes the equivalent gauges
    # under ``llamacpp`` on recent builds; map both to the existing UI fields.
    running = _metric_value(
        metrics,
        (
            "vllm:num_requests_running",
            "llamacpp:requests_processing",
            "llama_cpp_requests_processing",
        ),
    )
    waiting = _metric_value(
        metrics,
        (
            "vllm:num_requests_waiting",
            "llamacpp:requests_deferred",
            "llama_cpp_requests_deferred",
        ),
    )
    preemptions = _metric_value(metrics, ("vllm:num_preemptions_total",))
    if running is not None:
        state["vllm_running"] = running
    if waiting is not None:
        state["vllm_waiting"] = waiting
    if preemptions is not None:
        state["vllm_preemptions"] = preemptions
    return state


def _stage_summary(stage: dict[str, Any]) -> dict[str, Any]:
    model_result = stage.get("model_result") or {}
    return {
        "name": stage.get("name"),
        "seconds": stage.get("seconds"),
        "reasoning": stage.get("reasoning") or "",
        "content": stage.get("content") or "",
        "tool_trace": stage.get("tool_trace") or [],
        "finish_reason": model_result.get("finish_reason"),
        "usage": model_result.get("usage") or {},
        "error": stage.get("error") or model_result.get("error"),
        "stderr": model_result.get("stderr") or "",
        "returncode": model_result.get("returncode"),
        "timed_out": model_result.get("timed_out"),
        "stopped_after_artifact": model_result.get("stopped_after_artifact"),
    }


def _host_execution_feedback(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize task-level host execution results, including legacy records."""
    raw = record.get("host_execution_feedback")
    if isinstance(raw, list):
        rows: list[dict[str, Any]] = []
        for index, value in enumerate(raw):
            if not isinstance(value, dict):
                continue
            error = value.get("error")
            rows.append(
                {
                    "stage": str(value.get("stage") or f"host_execution_{index + 1}"),
                    "label": str(value.get("label") or value.get("stage") or "Host execution"),
                    "executed": bool(value.get("executed")),
                    "training_ok": value.get("training_ok"),
                    "error": error if isinstance(error, str) else None,
                }
            )
        if rows:
            return rows
    # Older checkpoints retained only their final execution error.  Preserve
    # that view rather than treating an old record as malformed.
    error = record.get("error")
    return [
        {
            "stage": "final_execution",
            "label": "Final host execution (legacy record)",
            "executed": True,
            "training_ok": record.get("training_ok_final"),
            "error": error if isinstance(error, str) else None,
        }
    ] if isinstance(error, str) else []


def _normalized_forbidden_rows(
    audit: dict[str, Any], key: str
) -> list[dict[str, Any]]:
    """Normalize historical audit rows without hiding genuine access attempts.

    Older records used a whitespace-based shell regex that could classify an
    ``nc`` Python variable in a heredoc as a successful netcat invocation.
    Recheck only the derived network reason from the preserved raw tool call;
    every other forbidden reason remains fail-closed.
    """
    genuine_reasons = {
        "network_access",
        "host_or_label_access",
        "solver_reads_frozen_answer",
        "precommit_tool_execution",
    }
    rows: list[dict[str, Any]] = []
    for row in audit.get(key) or []:
        reasons = set(row.get("reasons") or [])
        if "network_access" in reasons and not tool_call_has_network_access(
            str(row.get("tool") or ""), row.get("arguments") or {}
        ):
            reasons.remove("network_access")
        if genuine_reasons.intersection(reasons):
            rows.append({**row, "reasons": sorted(reasons)})
    return rows


def _genuine_successful_forbidden(audit: dict[str, Any]) -> list[dict[str, Any]]:
    return _normalized_forbidden_rows(audit, "successful_forbidden_execution")


def _genuine_attempted_but_blocked(audit: dict[str, Any]) -> list[dict[str, Any]]:
    return _normalized_forbidden_rows(audit, "attempted_but_blocked")


def _runtime_tool_preflights(audit: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the effective per-workspace preflights for a task audit.

    A conventional grouped record has one top-level workspace preflight. AIRV
    aggregates retain that top-level object as a composite and put each view's
    actual helper audit under ``airv_view_preflights`` (and, on older records,
    under ``view_audits``). Treating only the composite as the helper audit
    leaves completed AIRV runs permanently "pending" even though every view
    preserves a clean helper hash.
    """
    workspace = audit.get("workspace_preflight")
    if isinstance(workspace, dict):
        view_preflights = workspace.get("airv_view_preflights")
        if isinstance(view_preflights, dict):
            rows = [row for row in view_preflights.values() if isinstance(row, dict)]
            if rows:
                return rows
        return [workspace]

    view_audits = audit.get("view_audits")
    if isinstance(view_audits, dict):
        return [
            preflight
            for value in view_audits.values()
            if isinstance(value, dict)
            and isinstance((preflight := value.get("workspace_preflight")), dict)
        ]
    return []


def build_dashboard_data(  # noqa: PLR0912, PLR0915
    *,
    payload: dict[str, Any],
    challenges: dict[str, Any],
    solutions: dict[str, list[Any]],
    phases: dict[str, dict[str, Any]],
    state: dict[str, Any],
    source: str,
    updated_at: str,
    task_ids: list[str] | None = None,
) -> dict[str, Any]:
    selected_task_ids = list(task_ids) if task_ids is not None else list(challenges)
    missing_challenges = [task_id for task_id in selected_task_ids if task_id not in challenges]
    missing_solutions = [task_id for task_id in selected_task_ids if task_id not in solutions]
    if missing_challenges or missing_solutions:
        raise ValueError(
            "dashboard task selection is incomplete: "
            f"missing_challenges={missing_challenges}, missing_solutions={missing_solutions}"
        )
    if len(selected_task_ids) != len(set(selected_task_ids)):
        raise ValueError("dashboard task selection contains duplicate task IDs")
    selected = set(selected_task_ids)
    scoped_payload = {
        **payload,
        "records": [
            record
            for record in (payload.get("records") or [])
            if str(record.get("task_id") or "") in selected
        ],
    }
    scoped_solutions = {task_id: solutions[task_id] for task_id in selected_task_ids}
    scored, raw_metrics = score_checkpoint(scoped_payload, scoped_solutions)
    records_by_task: dict[str, list[dict[str, Any]]] = {}
    for record in scored["records"]:
        records_by_task.setdefault(str(record["task_id"]), []).append(record)

    tasks: list[dict[str, Any]] = []
    for task_id in selected_task_ids:
        challenge = challenges[task_id]
        records = sorted(records_by_task.get(task_id, []), key=lambda item: int(item["test_index"]))
        expected = len(challenge.get("test") or [])
        phase_info = dict(phases.get(task_id) or {})
        if records and len(records) >= expected:
            has_error = any(record.get("error") for record in records)
            has_submission = all(
                record.get("attempt_1") is not None or record.get("attempt_2") is not None
                for record in records
            )
            phase = "recovered" if has_error and has_submission else "error" if has_error else "complete"
        else:
            phase = str(phase_info.get("phase") or "queued")
        representative = records[0] if records else {}
        audit = dict(representative.get("audit") or {})
        genuine_forbidden = _genuine_successful_forbidden(audit)
        genuine_blocked = _genuine_attempted_but_blocked(audit)
        protocol_clean = (
            not genuine_forbidden
            and not audit.get("protected_input_mutations")
            and not audit.get("protected_fixture_mutations")
            and audit.get("solver_untouched_during_precommit", True) is not False
            and not audit.get("generated_answers_modified_after_freeze")
        ) if records else None
        if records:
            audit["protocol_clean_recorded"] = audit.get("protocol_clean")
            audit["genuine_successful_forbidden_execution"] = genuine_forbidden
            audit["genuine_attempted_but_blocked"] = genuine_blocked
            audit["protocol_clean_normalized"] = protocol_clean
        stages = [_stage_summary(stage) for stage in (representative.get("stages") or [])]
        execution_feedback = _host_execution_feedback(representative) if records else []
        query_rows = []
        for test_index in range(expected):
            record = next(
                (item for item in records if int(item.get("test_index", -1)) == test_index),
                None,
            )
            query_rows.append(
                {
                    "test_index": test_index,
                    "input": challenge["test"][test_index].get("input"),
                    "gold": solutions[task_id][test_index],
                    "attempt_1": record.get("attempt_1") if record else None,
                    "attempt_2": record.get("attempt_2") if record else None,
                    "attempt_1_source": record.get("attempt_1_source") if record else None,
                    "attempt_2_source": record.get("attempt_2_source") if record else None,
                    "precommit_answer": record.get("precommit_answer") if record else None,
                    "code_final": record.get("code_candidate_final") if record else None,
                    "code_before_reconcile": (
                        (representative.get("code_candidates_before_reconcile") or [None] * expected)[
                            test_index
                        ]
                        if test_index
                        < len(representative.get("code_candidates_before_reconcile") or [])
                        else None
                    ),
                    "raw_top1_correct": bool(record and record.get("top1_correct")),
                    "raw_top2_correct": bool(record and record.get("top2_correct")),
                    "top1_correct": bool(
                        protocol_clean and record and record.get("top1_correct")
                    ),
                    "top2_correct": bool(
                        protocol_clean and record and record.get("top2_correct")
                    ),
                    "top2_only": bool(
                        protocol_clean
                        and record
                        and not record.get("top1_correct")
                        and record.get("top2_correct")
                    ),
                    "airv_ranked_candidates": (
                        record.get("airv_ranked_candidates") or [] if record else []
                    ),
                    "airv_planned_views": (
                        record.get("airv_planned_views") or [] if record else []
                    ),
                    "airv_completed_views": (
                        record.get("airv_completed_views") or [] if record else []
                    ),
                    "airv_upgrade_pending": (
                        record.get("airv_upgrade_pending") if record else None
                    ),
                    "error": record.get("error") if record else None,
                }
            )
        top1_hits = sum(row["top1_correct"] for row in query_rows)
        top2_hits = sum(row["top2_correct"] for row in query_rows)
        solver_output_inspection = bool(audit.get("solver_output_inspection_attempts"))
        tasks.append(
            {
                "task_id": task_id,
                "phase": phase,
                "phase_rank": PHASE_ORDER.get(phase, 0),
                "phase_info": phase_info,
                "test_count": expected,
                "completed_queries": len(records),
                "top1_hits": top1_hits,
                "top2_hits": top2_hits,
                "top1_points": top1_hits / expected if expected else 0.0,
                "top2_points": top2_hits / expected if expected else 0.0,
                "solver_output_inspection": solver_output_inspection,
                "reconciliation_ran": representative.get("reconciliation_ran"),
                "runtime_recovery_ran": bool(
                    representative.get("runtime_recovery_ran")
                    or representative.get("post_reconcile_runtime_recovery_ran")
                ) if records else None,
                "candidate_discrepancy": representative.get("candidate_discrepancy"),
                "training_ok_before": representative.get("training_ok_before_reconcile"),
                "training_ok_final": representative.get("training_ok_final"),
                "protocol_clean": protocol_clean,
                "seconds": representative.get("seconds"),
                "airv_planned_views": representative.get("airv_planned_views") or [],
                "airv_completed_views": representative.get("airv_completed_views") or [],
                "airv_upgrade_pending": representative.get("airv_upgrade_pending"),
                "audit": audit,
                "settings": representative.get("settings") or {},
                "precommit_sha256": representative.get("precommit_sha256"),
                "precommit_available": any(
                    record.get("precommit_answer") is not None for record in records
                ),
                "precommit_finish_reason": next(
                    (
                        (stage.get("model_result") or {}).get("finish_reason")
                        for stage in (representative.get("stages") or [])
                        if stage.get("name") == "precommit_direct_task"
                    ),
                    None,
                ),
                "final_candidate_generation": representative.get("final_candidate_generation") or {},
                "solver_source_initial": representative.get("solver_source_initial") or "",
                "solver_source_before_reconcile": (
                    representative.get("solver_source_before_reconcile") or ""
                ),
                "solver_source_final": (
                    representative.get("solver_source_final")
                    or phase_info.get("solver_source")
                    or ""
                ),
                "error": representative.get("error"),
                "host_execution_feedback": execution_feedback,
                "queries": query_rows,
                "train": challenge.get("train") or [],
                "stages": stages,
            }
        )

    phase_counts = Counter(task["phase"] for task in tasks)
    completed_task_count = sum(task["completed_queries"] == task["test_count"] for task in tasks)
    official_top1_points = sum(float(task["top1_points"]) for task in tasks)
    official_top2_points = sum(float(task["top2_points"]) for task in tasks)
    strict_tasks = [task for task in tasks if not task["solver_output_inspection"]]
    strict_top1_points = sum(float(task["top1_points"]) for task in strict_tasks)
    strict_top2_points = sum(float(task["top2_points"]) for task in strict_tasks)
    expected_task_count = len(tasks)
    metrics = {
        **raw_metrics,
        "query_top1": sum(int(task["top1_hits"]) for task in tasks),
        "query_top2": sum(int(task["top2_hits"]) for task in tasks),
        "official_top1_points": official_top1_points,
        "official_top2_points": official_top2_points,
        "strict_no_test_execution_query_top1": sum(
            int(task["top1_hits"]) for task in strict_tasks
        ),
        "strict_no_test_execution_query_top2": sum(
            int(task["top2_hits"]) for task in strict_tasks
        ),
        "strict_no_test_execution_top1_points": strict_top1_points,
        "strict_no_test_execution_top2_points": strict_top2_points,
        "strict_no_test_execution_task_macro_top1": (
            strict_top1_points / expected_task_count if expected_task_count else 0.0
        ),
        "strict_no_test_execution_task_macro_top2": (
            strict_top2_points / expected_task_count if expected_task_count else 0.0
        ),
        "solver_output_inspection_top1_points": (
            official_top1_points - strict_top1_points
        ),
        "solver_output_inspection_top2_points": (
            official_top2_points - strict_top2_points
        ),
        "official_task_macro_top1": (
            official_top1_points / expected_task_count if expected_task_count else 0.0
        ),
        "official_task_macro_top2": (
            official_top2_points / expected_task_count if expected_task_count else 0.0
        ),
        "completed_task_macro_top1": (
            official_top1_points / completed_task_count if completed_task_count else 0.0
        ),
        "completed_task_macro_top2": (
            official_top2_points / completed_task_count if completed_task_count else 0.0
        ),
    }
    workspace_preflights = {
        task["task_id"]: (task.get("audit") or {}).get("workspace_preflight")
        for task in tasks
        if isinstance((task.get("audit") or {}).get("workspace_preflight"), dict)
    }
    blocked_access_attempts = sum(
        len((task.get("audit") or {}).get("genuine_attempted_but_blocked") or [])
        for task in tasks
    )
    stale_or_label_issues = sum(
        bool(
            not ((task.get("audit") or {}).get("workspace_preflight") or {}).get("passed")
            or ((task.get("audit") or {}).get("workspace_preflight") or {}).get(
                "stale_artifacts_present"
            )
            or ((task.get("audit") or {}).get("workspace_preflight") or {}).get(
                "symlinks_present"
            )
            or ((task.get("audit") or {}).get("workspace_preflight") or {}).get(
                "test_solution_keys_present"
            )
            or not ((task.get("audit") or {}).get("workspace_preflight") or {}).get(
                "label_free_test_projection"
            )
            or (task.get("audit") or {}).get("protected_input_mutations")
            or (task.get("audit") or {}).get("protected_fixture_mutations")
            or (task.get("audit") or {}).get("generated_answers_modified_after_freeze")
        )
        for task in tasks
        if isinstance((task.get("audit") or {}).get("workspace_preflight"), dict)
    )
    runtime_tool_preflights = {
        task["task_id"]: _runtime_tool_preflights(task.get("audit") or {})
        for task in tasks
        if task["task_id"] in workspace_preflights
    }
    runtime_tools = [
        runtime_tool
        for preflights in runtime_tool_preflights.values()
        for preflight in preflights
        if isinstance((runtime_tool := preflight.get("runtime_tool")), dict)
    ]
    runtime_tool_hashes = sorted(
        {str(row.get("sha256")) for row in runtime_tools if row.get("sha256")}
    )
    runtime_tool_coverage_complete = bool(runtime_tool_preflights) and all(
        preflights
        and all(isinstance(preflight.get("runtime_tool"), dict) for preflight in preflights)
        for preflights in runtime_tool_preflights.values()
    )
    runtime_tool_clean = runtime_tool_coverage_complete and all(
        not row.get("symlink")
        and not row.get("forbidden_imports")
        and not row.get("forbidden_artifact_markers")
        for row in runtime_tools
    )
    protocol_metrics = {
        "precommit_available_tasks": sum(task["precommit_available"] for task in tasks),
        "precommit_length_tasks": sum(
            task["precommit_finish_reason"] == "length" for task in tasks
        ),
        "runtime_recovery_tasks": sum(bool(task["runtime_recovery_ran"]) for task in tasks),
        "reconciliation_tasks": sum(bool(task["reconciliation_ran"]) for task in tasks),
        "two_guess_tasks": sum(
            bool(task["final_candidate_generation"].get("two_guess_request_ran"))
            for task in tasks
        ),
        "second_candidate_tasks": sum(
            bool(task["final_candidate_generation"].get("second_candidate_request_ran"))
            for task in tasks
        ),
        "missing_attempt_1": sum(
            query["attempt_1"] is None for task in tasks for query in task["queries"]
        ),
        "missing_attempt_2": sum(
            query["attempt_2"] is None for task in tasks for query in task["queries"]
        ),
        "protocol_clean_tasks": sum(task["protocol_clean"] is True for task in tasks),
        "solver_output_inspection_tasks": sum(
            bool((task.get("audit") or {}).get("solver_output_inspection_attempts"))
            for task in tasks
        ),
        "successful_forbidden_tasks": sum(
            bool(_genuine_successful_forbidden(task.get("audit") or {}))
            for task in tasks
        ),
        "blocked_access_attempts": blocked_access_attempts,
        "workspace_preflight_tasks": len(workspace_preflights),
        "completed_task_count": completed_task_count,
        "stale_or_label_issue_tasks": stale_or_label_issues,
        "runtime_tool_clean": runtime_tool_clean,
        "runtime_tool_hashes": runtime_tool_hashes,
    }
    summary_metadata = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    records_metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    metadata = {**summary_metadata, **records_metadata}
    dashboard_state = dict(state)
    elapsed_seconds = metadata.get("elapsed_seconds")
    if (
        dashboard_state.get("wall_seconds") is None
        and isinstance(elapsed_seconds, (int, float))
        and not isinstance(elapsed_seconds, bool)
        and elapsed_seconds >= 0
    ):
        dashboard_state["wall_seconds"] = float(elapsed_seconds)
    fully_solved_top1 = sum(
        task["completed_queries"] == task["test_count"]
        and task["top1_hits"] == task["test_count"]
        for task in tasks
    )
    fully_solved_top2 = sum(
        task["completed_queries"] == task["test_count"]
        and task["top2_hits"] == task["test_count"]
        for task in tasks
    )
    wall_seconds = dashboard_state.get("wall_seconds")
    wall_hours = (
        float(wall_seconds) / 3600.0
        if isinstance(wall_seconds, (int, float))
        and not isinstance(wall_seconds, bool)
        and wall_seconds > 0
        else None
    )
    metrics.update(
        {
            "fully_solved_tasks_top1": fully_solved_top1,
            "fully_solved_tasks_top2": fully_solved_top2,
            "fully_solved_tasks_top1_per_hour": (
                fully_solved_top1 / wall_hours if wall_hours else None
            ),
            "fully_solved_tasks_top2_per_hour": (
                fully_solved_top2 / wall_hours if wall_hours else None
            ),
            "official_top1_points_per_hour": (
                official_top1_points / wall_hours if wall_hours else None
            ),
            "official_top2_points_per_hour": (
                official_top2_points / wall_hours if wall_hours else None
            ),
            "completed_tasks_per_hour": (
                completed_task_count / wall_hours if wall_hours else None
            ),
        }
    )
    first_settings = next(
        (
            task.get("settings")
            for task in tasks
            if isinstance(task.get("settings"), dict) and task.get("settings")
        ),
        {},
    )
    run_settings = {
        key: metadata.get(key, first_settings.get(key))
        for key in (
            "model_id",
            "opencode_variant",
            "context_size",
            "output_limit",
            "stage_timeout",
            "max_agent_steps",
            "max_unmodified_solver_steps",
            "precommit_timeout",
            "precommit_output_limit",
            "precommit_reasoning_budget",
            "precommit_unrestricted_reasoning",
            "precommit_format_repair",
            "recovery_timeout",
            "final_candidate_timeout",
            "direct_output_limit",
            "direct_candidate_output_limit",
            "final_candidate_reasoning_budget",
            "reconcile_timeout",
            "reconcile_valid_code_discrepancy",
            "reconcile_after_failed_runtime_recovery",
            "sandbox_network_mode",
            "code_only",
            "single_code_only",
            "post_code_second_candidate",
            "prompt_only_test_inputs",
            "stop_on_training_pass",
            "solver_tool_first",
            "solver_use_precommit_reasoning",
            "view_concurrency",
            "views",
            "plan_file_sha256",
            "plan_canonical_sha256",
            "settings_sha256",
            "nvarc_submission_sha256",
        )
        if metadata.get(key, first_settings.get(key)) is not None
    }
    if "model_id" not in run_settings and metadata.get("model") is not None:
        run_settings["model_id"] = metadata["model"]
    concurrency = metadata.get("concurrency")
    if concurrency is None:
        concurrency = metadata.get("view_concurrency")
    if concurrency is None:
        base_urls = metadata.get("base_urls")
        concurrency = len(base_urls) if isinstance(base_urls, list) and base_urls else 30
    code_only = (
        run_settings.get("code_only") is True
        or run_settings.get("single_code_only") is True
    )
    reconciliation_enabled = any(
        run_settings.get(key) is True
        for key in (
            "reconcile_valid_code_discrepancy",
            "reconcile_after_failed_runtime_recovery",
        )
    )
    protocol_id = metadata.get("protocol") or payload.get("protocol")
    is_airv = protocol_id == "opencode-true-task-airv-v1"
    protocol_name = metadata.get("protocol_name")
    if not protocol_name:
        if is_airv:
            configured_views = (
                run_settings.get("airv_views")
                or run_settings.get("views")
                or metadata.get("airv_views")
                or metadata.get("views")
                or payload.get("airv_views")
                or payload.get("views")
            )
            if configured_views == ["identity"]:
                protocol_name = (
                    "Identity-only grouped task solver "
                    "(AIRV framework; no transformed-view vote)"
                )
            else:
                protocol_name = "True AIRV: independent transformed whole-task rollouts → inverse transform → vote"
        else:
            protocol_name = (
                "Grouped shared code solver"
                if code_only
                else "Grouped direct precommit → shared code solver"
            )
            if reconciliation_enabled:
                protocol_name += " → discrepancy reconciliation"
    completed_view_jobs = payload.get("completed_view_jobs")
    planned_view_jobs = payload.get("planned_view_jobs")
    view_progress = None
    if (
        isinstance(completed_view_jobs, int)
        and not isinstance(completed_view_jobs, bool)
        and isinstance(planned_view_jobs, int)
        and not isinstance(planned_view_jobs, bool)
        and planned_view_jobs > 0
    ):
        view_progress = {
            "completed": completed_view_jobs,
            "planned": planned_view_jobs,
        }
    return {
        "updated_at": updated_at,
        "source": source,
        "state": dashboard_state,
        "selected_task_ids": selected_task_ids,
        "selection_explicit": task_ids is not None,
        "metrics": metrics,
        "raw_diagnostic_metrics": raw_metrics,
        "phase_counts": dict(phase_counts),
        "protocol_metrics": protocol_metrics,
        "cheat_path_audit": {
            "blocked_access_attempts": blocked_access_attempts,
            "successful_forbidden_tasks": protocol_metrics["successful_forbidden_tasks"],
            "workspace_preflight_tasks": len(workspace_preflights),
            "completed_task_count": completed_task_count,
            "stale_or_label_issue_tasks": stale_or_label_issues,
            "runtime_tool_clean": runtime_tool_clean,
            "runtime_tool_hashes": runtime_tool_hashes,
        },
        "tasks": tasks,
        "protocol": {
            "name": protocol_name,
            "candidate_1": metadata.get("candidate_1_label")
            or (
                "AIRV-voted first candidate"
                if is_airv
                else (
                    "Final shared solver.py output after optional reconciliation"
                    if reconciliation_enabled
                    else "Final shared solver.py output"
                )
            ),
            "candidate_2": metadata.get("candidate_2_label")
            or (
                "AIRV-voted second candidate"
                if is_airv
                else (
                    "Direct two-guess fallback when code has no valid candidate"
                    if code_only
                    else "Frozen direct answer produced before the model can see code output"
                )
            ),
            "concurrency": concurrency,
            "settings": run_settings,
            "view_progress": view_progress,
        },
    }


def render_html(data: dict[str, Any], *, refresh_seconds: int) -> str:
    embedded = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    embedded = embedded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  __REFRESH_META__
  <title>ARC grouped precommit/code/reconcile</title>
  <style>
    :root { --bg:#0b1017; --panel:#121a24; --panel2:#172230; --line:#29374a; --text:#e7eef8; --muted:#92a2b7; --accent:#67a2ff; --hit:#42d392; --miss:#ff6b7a; --warn:#f5bf5b; }
    * { box-sizing:border-box; }
    html { scroll-behavior:auto; }
    body { margin:0; color:var(--text); background:radial-gradient(circle at 20% 0,#142137 0,#0b1017 36%); font:14px/1.45 ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
    a { color:inherit; }
    .page { max-width:1600px; margin:0 auto; padding:12px 20px 60px; }
    .run-nav { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
    .run-nav a { color:var(--muted); text-decoration:none; border:1px solid var(--line); border-radius:999px; padding:7px 11px; background:#111923; font-size:13px; }
    .run-nav a:hover { color:var(--text); border-color:#466386; }
    .run-nav a.active { color:#dfeaff; border-color:var(--accent); background:#162842; }
    header { position:static; padding:18px; border:1px solid var(--line); border-radius:14px; background:linear-gradient(135deg,#172230,#101721); }
    h1 { margin:0; font-size:clamp(22px,3vw,34px); letter-spacing:-.02em; }
    h2 { margin:0 0 10px; font-size:20px; }
    h3 { margin:18px 0 8px; font-size:15px; color:#dbe7f7; }
    .sub { color:var(--muted); margin:5px 0 0; }
    .run-line { display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; margin-top:13px; color:var(--muted); }
    .status { display:inline-flex; gap:7px; align-items:center; color:var(--text); font-weight:700; }
    .status i { width:9px; height:9px; border-radius:50%; background:var(--hit); box-shadow:0 0 0 5px rgba(66,211,146,.12); }
    .status.stopped i { background:var(--miss); }
    .progress { height:7px; background:#0a1017; border-radius:999px; margin:14px 0; overflow:hidden; }
    .progress span { display:block; height:100%; background:linear-gradient(90deg,var(--accent),var(--hit)); }
    .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:9px; }
    .card { padding:11px; border:1px solid var(--line); border-radius:10px; background:rgba(7,12,18,.48); }
    .card small,.card em { display:block; color:var(--muted); font-style:normal; }
    .card strong { display:block; margin:2px 0; font-size:21px; }
    .protocol { margin:14px 0 0; padding:12px; border-left:3px solid var(--accent); color:var(--muted); background:rgba(9,15,23,.55); }
    .protocol b { color:var(--text); }
    .phase-strip { display:grid; grid-template-columns:repeat(5,1fr); gap:8px; margin:16px 0; }
    .phase { border:1px solid var(--line); border-radius:10px; padding:10px; background:var(--panel); }
    .phase strong { font-size:20px; display:block; }
    .phase span { color:var(--muted); text-transform:capitalize; }
    .panel { margin-top:16px; border:1px solid var(--line); border-radius:14px; background:var(--panel); overflow:hidden; }
    .controls { display:flex; gap:8px; flex-wrap:wrap; align-items:center; padding:12px; border-bottom:1px solid var(--line); }
    select,button { color:var(--text); background:#0e1620; border:1px solid var(--line); border-radius:8px; padding:8px 10px; }
    button { cursor:pointer; }
    .table-wrap { overflow:auto; }
    table.overview { width:100%; border-collapse:collapse; min-width:980px; }
    .overview th,.overview td { text-align:left; padding:9px 10px; border-bottom:1px solid #202c3c; white-space:nowrap; }
    .overview th { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.05em; }
    .overview tbody tr { cursor:pointer; }
    .overview tbody tr:hover,.overview tbody tr.selected { background:#1a293b; }
    .pill { display:inline-block; padding:3px 8px; border-radius:999px; border:1px solid var(--line); font-size:12px; text-transform:capitalize; }
    .pill.complete { color:var(--hit); border-color:#2e7e5b; }
    .pill.recovered { color:var(--warn); border-color:#8a682c; }
    .pill.error { color:var(--miss); border-color:#8a3b45; }
    .pill.precommit { color:#bd9cff; border-color:#634b91; }
    .pill.code { color:#7fb0ff; border-color:#3c6598; }
    .pill.recovery,.pill.reconcile,.pill.finalizing { color:var(--warn); border-color:#8a682c; }
    .hit { color:var(--hit); font-weight:700; }
    .miss { color:var(--miss); font-weight:700; }
    #detail { padding:16px; }
    .detail-head { display:flex; align-items:flex-start; justify-content:space-between; gap:15px; flex-wrap:wrap; }
    .detail-meta { color:var(--muted); }
    .query { margin:14px 0; padding:12px; border:1px solid var(--line); border-radius:10px; background:#0e151e; }
    .query-head { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
    .grids { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; align-items:start; }
    .grid-wrap { overflow:auto; padding:8px; background:#080d13; border:1px solid #202d3c; border-radius:8px; }
    .grid-title { color:var(--muted); font-size:12px; margin:0 0 6px; }
    table.grid { border-collapse:collapse; }
    .grid td { width:15px; height:15px; min-width:15px; border:1px solid rgba(255,255,255,.10); padding:0; }
    .grid td.bad { outline:2px solid #fff; outline-offset:-2px; box-shadow:inset 0 0 0 1px rgba(0,0,0,.72); }
    .c0{background:#111820}.c1{background:#2785d9}.c2{background:#e5484d}.c3{background:#47b881}.c4{background:#f2cf45}.c5{background:#9aa4b2}.c6{background:#a855f7}.c7{background:#f59e42}.c8{background:#68d7ef}.c9{background:#7a2730}
    details.trace { margin:10px 0; border:1px solid var(--line); border-radius:9px; background:#0d141d; }
    details.trace summary { cursor:pointer; padding:10px; font-weight:700; }
    details.trace > div { padding:0 10px 10px; }
    pre { max-height:560px; overflow:auto; white-space:pre-wrap; word-break:break-word; color:#cbd7e7; background:#070c12; border-radius:8px; padding:10px; }
    dl.audit { display:grid; grid-template-columns:minmax(190px,auto) 1fr; gap:5px 12px; }
    dl.audit dt { color:var(--muted); }
    dl.audit dd { margin:0; word-break:break-word; }
    .empty { color:var(--muted); padding:30px 0; text-align:center; }
    @media(max-width:700px){ .page{padding:8px 8px 40px}.phase-strip{grid-template-columns:repeat(2,1fr)}.grid td{width:11px;height:11px;min-width:11px} }
  </style>
</head>
<body>
<div class="page">
  <nav class="run-nav" aria-label="ARC evaluation dashboards">
    <a href="runs.html">All experiment runs</a>
    <a href="grouped.html">Latest experiment</a>
    <a href="grouped-slow-unbounded-20260826.html">Stopped slow run</a>
    <a data-run="earlier" href="grouped-earlier.html">Earlier completed grouped run</a>
    __RELATED_NAV__
  </nav>
  <header id="summary"></header>
  <section class="phase-strip" id="phase-strip"></section>
  <section class="panel">
    <div class="controls">
      <select id="phase-filter" aria-label="Filter tasks by phase">
        <option value="all">All tasks</option><option value="active">Active only</option><option value="complete">Complete</option><option value="recovered">Fallback completed</option><option value="error">Errors</option>
      </select>
      <button id="prev">Prev</button><button id="next">Next</button>
      <span class="sub" id="selection-count"></span>
    </div>
    <div class="table-wrap"><table class="overview"><thead><tr><th>Task</th><th>Tests</th><th>Phase</th><th>Attempt 1</th><th>Top-2</th><th>Manual add</th><th>Error repair</th><th>Reconcile</th><th>Training</th><th>Audit</th><th>Sec</th></tr></thead><tbody id="task-rows"></tbody></table></div>
    <div id="detail"></div>
  </section>
</div>
<script>
const DATA=__DATA__;
const currentPage=location.pathname.split("/").pop()||"grouped.html";
document.querySelector(`[href="${currentPage}"]`)?.classList.add('active');
const storageKey=`arc-taskgroup-dashboard-view-v1:${currentPage}`;
let filtered=[];
let active=0;
const esc=(value)=>String(value??"").replace(/[&<>"']/g,(ch)=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
const yesno=(value)=>value===true?"yes":value===false?"no":"—";
const duration=(seconds)=>{if(seconds==null)return "—";const s=Math.max(0,Math.round(Number(seconds)));return `${Math.floor(s/3600)}:${String(Math.floor((s%3600)/60)).padStart(2,"0")}:${String(s%60).padStart(2,"0")}`};
const pct=(value)=>`${(100*Number(value||0)).toFixed(2)}%`;
function gridHTML(grid,title,good,compare,compareLabel){
  if(!Array.isArray(grid)||!grid.length)return `<div class="grid-wrap"><p class="grid-title">${esc(title)}</p><div class="sub">No candidate</div></div>`;
  const rows=grid.map((row,r)=>`<tr>${(Array.isArray(row)?row:[]).map((cell,c)=>{const peer=Array.isArray(compare)&&Array.isArray(compare[r])?compare[r][c]:undefined;const mismatch=Array.isArray(compare)&&Number(peer)!==Number(cell);const diffTitle=mismatch?` · differs from ${compareLabel||'comparison'} (${peer===undefined?'missing':Number(peer)})`:"";return `<td class="c${Number(cell)}${mismatch?' bad':''}" title="row ${r+1}, col ${c+1}: ${Number(cell)}${esc(diffTitle)}"></td>`}).join("")}</tr>`).join("");
  return `<div class="grid-wrap"><p class="grid-title ${good===true?'hit':good===false?'miss':''}">${esc(title)}</p><table class="grid">${rows}</table></div>`;
}
function renderSummary(){
  const m=DATA.metrics,p=DATA.protocol_metrics||{},a=DATA.cheat_path_audit||{},s=DATA.state,activeRun=Boolean(s.active)&&!Boolean(s.final),queuedRun=!Boolean(s.active)&&!Boolean(s.final)&&Number(m.completed_tasks||0)===0&&Number(DATA.phase_counts?.queued||0)===Number(m.expected_tasks||0)&&Number(m.expected_tasks||0)>0,progress=m.completed_queries/Math.max(1,m.expected_queries);const helperHash=(a.runtime_tool_hashes||[])[0]||"pending";const runSettings=DATA.protocol?.settings||{};const model=runSettings.model_id||"Qwen3.8-27B";const subset=DATA.selection_explicit?"selected subset":"full task set";const concurrency=DATA.protocol?.concurrency??"unknown";const limits=[["context",runSettings.context_size],["output",runSettings.output_limit],["code timeout",runSettings.stage_timeout],["agent steps",runSettings.max_agent_steps],["stub steps",runSettings.max_unmodified_solver_steps]].filter(([,value])=>value!=null&&Number(value)>0).map(([label,value])=>`${label} ${value}`).join(" · ");const reconcileKnown=Object.hasOwn(runSettings,"reconcile_valid_code_discrepancy")||Object.hasOwn(runSettings,"reconcile_after_failed_runtime_recovery");const reconcileOn=runSettings.reconcile_valid_code_discrepancy===true||runSettings.reconcile_after_failed_runtime_recovery===true;const codeOnly=runSettings.code_only===true||runSettings.single_code_only===true;const mode=[codeOnly?"code-only":null,runSettings.opencode_variant?`reasoning ${runSettings.opencode_variant}`:null,reconcileKnown?`reconcile ${reconcileOn?'on':'off'}`:null,runSettings.solver_tool_first===true?"tool-first":null].filter(Boolean).join(" · ");const protocolName=DATA.protocol?.name||"Grouped task solver";const viewProgress=DATA.protocol?.view_progress;const viewProgressHTML=viewProgress?`<span>AIRV views ${esc(viewProgress.completed)}/${esc(viewProgress.planned)}</span>`:"";const serverActivityHTML=activeRun?`<span>vLLM ${Math.round(s.vllm_running||0)} running / ${Math.round(s.vllm_waiting||0)} waiting</span>`:`<span>${s.final?'Archived run · current server metrics hidden':queuedRun?'Waiting for the preceding experiment':'Server metrics hidden · run inactive'}</span>`;
  const wallHours=Math.max(Number(s.wall_seconds||0)/3600,1/3600);const fullySolved=Number(m.fully_solved_tasks_top1??DATA.tasks.filter(task=>task.completed_queries===task.test_count&&task.top1_hits===task.test_count).length);const exactPerHour=Number(m.fully_solved_tasks_top1_per_hour??fullySolved/wallHours);const pointsPerHour=Number(m.official_top1_points_per_hour??Number(m.official_top1_points||0)/wallHours);const completedPerHour=Number(m.completed_tasks_per_hour??Number(m.completed_tasks||0)/wallHours);
  const expectation=DATA.expectation||{};const raw=DATA.raw_diagnostic_metrics||{};const rawDiffers=Number(raw.official_top1_points||0)!==Number(m.official_top1_points||0)||Number(raw.official_top2_points||0)!==Number(m.official_top2_points||0);const rawCard=rawDiffers?`<div class="card"><small>Raw unmerged record score</small><strong>${Number(raw.official_top1_points||0).toFixed(2)} / ${Number(raw.official_top2_points||0).toFixed(2)}</strong><em>top-1 / top-2 diagnostic only; includes protocol-rejected rows</em></div>`:"";const inspectionTasks=Number(p.solver_output_inspection_tasks||0);const strictCard=inspectionTasks?`<div class="card"><small>Strict no-test-execution lower bound</small><strong>${Number(m.strict_no_test_execution_top1_points||0).toFixed(2)} / ${Number(m.strict_no_test_execution_top2_points||0).toFixed(2)}</strong><em>top-1 / top-2 · excludes ${inspectionTasks} whole task${inspectionTasks===1?'':'s'} that ran the solver on label-free test inputs</em></div>`:"";const expectationCard=expectation.matched_tasks?`<div class="card"><small>Matched best-run expectation</small><strong>${Number(expectation.actual_top1_points||0).toFixed(2)} / ${Number(expectation.reference_top1_points||0).toFixed(2)}</strong><em>${expectation.clearly_below_expectations?'clearly below · stop/review':expectation.enough_evidence?'within continuation gate':'collecting evidence'} · ${expectation.matched_tasks} matched tasks</em></div>`:`<div class="card"><small>Matched best-run expectation</small><strong>collecting</strong><em>wait for completed tasks</em></div>`;const expectationNote=expectation.clearly_below_expectations?`<div class="protocol"><b>Monitoring alert:</b> both top-1 and top-2 are below 50% of the matched reference after ${expectation.matched_tasks} tasks, and this subset was not historically harder. Stop and review before spending the remaining run.</div>`:"";
  document.getElementById("summary").innerHTML=`<h1>ARC-2 / grouped task solver</h1><p class="sub">${esc(model)} · ${m.expected_tasks} whole-task jobs (${subset}) · concurrency ${esc(concurrency)}${limits?` · ${esc(limits)}`:""}${mode?` · ${esc(mode)}`:""} · shared transform across every test input</p><div class="run-line"><span class="status ${activeRun?'':'stopped'}"><i></i>${s.final?'Complete':activeRun?'Running':queuedRun?'Queued':'Stopped'}</span><span>Updated ${esc(DATA.updated_at)}</span><span>Wall ${duration(s.wall_seconds)}</span>${serverActivityHTML}</div><div class="progress"><span style="width:${(100*progress).toFixed(1)}%"></span></div><div class="cards"><div class="card"><small>Completed queries</small><strong>${m.completed_queries}/${m.expected_queries}</strong><em>${m.completed_tasks}/${m.expected_tasks} complete tasks</em></div><div class="card"><small>Fully solved tasks / hour</small><strong>${exactPerHour.toFixed(2)}</strong><em>${fullySolved} exact tasks · evaluator wall</em></div><div class="card"><small>Task points / hour</small><strong>${pointsPerHour.toFixed(2)}</strong><em>${completedPerHour.toFixed(2)} completed tasks/hour</em></div><div class="card"><small>Kaggle top-1 lower bound</small><strong>${pct(m.official_task_macro_top1)}</strong><em>${m.official_top1_points.toFixed(2)}/${m.expected_tasks} task points</em></div><div class="card"><small>Kaggle top-2 lower bound</small><strong>${pct(m.official_task_macro_top2)}</strong><em>${m.official_top2_points.toFixed(2)}/${m.expected_tasks} task points</em></div><div class="card"><small>Manual pre-code available</small><strong>${p.precommit_available_tasks||0}/${m.expected_tasks}</strong><em>${p.precommit_length_tasks||0} exhausted before visible answer</em></div><div class="card"><small>Error feedback / reconcile</small><strong>${p.runtime_recovery_tasks||0} / ${p.reconciliation_tasks||0}</strong><em>task-level model follow-ups</em></div><div class="card"><small>Missing submission slots</small><strong>${p.missing_attempt_1||0} / ${p.missing_attempt_2||0}</strong><em>attempt 1 / attempt 2</em></div><div class="card"><small>Forbidden access succeeded</small><strong>${a.successful_forbidden_tasks||0}</strong><em>${a.blocked_access_attempts||0} attempts blocked</em></div><div class="card"><small>Label-free workspace preflight</small><strong>${a.workspace_preflight_tasks||0}/${a.completed_task_count||0}</strong><em>${a.stale_or_label_issue_tasks||0} stale, label, or symlink issues</em></div><div class="card"><small>Read-only helper audit</small><strong>${a.runtime_tool_clean?'clean':'pending'}</strong><em title="${esc(helperHash)}">sha256 ${esc(helperHash.slice(0,12))}</em></div></div><div class="protocol"><b>Protocol:</b> ${esc(protocolName)}. <b>Attempt 1:</b> ${esc(DATA.protocol?.candidate_1||"final shared solver.py output")}. <b>Attempt 2:</b> ${esc(DATA.protocol?.candidate_2||"second candidate")}. Errors are fed to a label-free runtime-repair turn when enabled. Scores shown are official task-macro lower bounds over exactly the displayed task set.</div><div class="protocol"><b>Cheat-path audit:</b> each completed task must prove an exact label-free <code>arc_data.json</code>, a fresh workspace without solution/checkpoint/submission artifacts or symlinks, isolated host paths and network, and a scanned read-only helper module. Blocked attempts are shown separately from successful access.</div>`;
  document.querySelector("#summary .cards").insertAdjacentHTML("beforeend",expectationCard);
  if(strictCard)document.querySelector("#summary .cards").insertAdjacentHTML("beforeend",strictCard);
  if(rawCard)document.querySelector("#summary .cards").insertAdjacentHTML("beforeend",rawCard);
  if(expectationNote)document.querySelector("#summary .cards").insertAdjacentHTML("afterend",expectationNote);
  if(viewProgressHTML)document.querySelector("#summary .run-line").insertAdjacentHTML("beforeend",viewProgressHTML);
}
function renderSettingsAddon(){
  const settings=DATA.protocol?.settings||{};
  const numeric=[
    ["reasoning variant",settings.opencode_variant],
    ["agent step cap",settings.max_agent_steps],
    ["unmodified solver cap",settings.max_unmodified_solver_steps],
    ["precommit output",settings.precommit_output_limit],
    ["precommit reasoning",settings.precommit_reasoning_budget],
    ["direct output",settings.direct_output_limit],
    ["direct candidate output",settings.direct_candidate_output_limit],
    ["final reasoning",settings.final_candidate_reasoning_budget],
  ].filter(([,value])=>value!=null).map(([label,value])=>`${label} ${value}`);
  const toggles=[
    ["code-only","code_only"],
    ["single code-only","single_code_only"],
    ["post-code second candidate","post_code_second_candidate"],
    ["prompt-only test inputs","prompt_only_test_inputs"],
    ["host training-pass stop","stop_on_training_pass"],
    ["tool-first","solver_tool_first"],
    ["precommit feed","solver_use_precommit_reasoning"],
    ["precommit unrestricted reasoning","precommit_unrestricted_reasoning"],
    ["precommit format repair","precommit_format_repair"],
    ["reconcile discrepancy","reconcile_valid_code_discrepancy"],
    ["reconcile failed-recovery","reconcile_after_failed_runtime_recovery"],
  ].filter(([,key])=>Object.hasOwn(settings,key)).map(([label,key])=>`${label} ${settings[key]===true?'on':'off'}`);
  const details=[...numeric,...toggles];
  if(details.length)document.getElementById("summary").insertAdjacentHTML("beforeend",`<p class="sub"><b>Run settings:</b> ${esc(details.join(" · "))}</p>`);
}
function phaseLabel(phase){return phase==="recovered"?"Fallback completed":phase.charAt(0).toUpperCase()+phase.slice(1)}
function renderPhases(){
  renderSettingsAddon();
  const groups=[["precommit","Direct precommit"],["code","Shared code"],["recovery","Runtime recovery"],["reconcile","Reconcile"],["finalizing","Finalizing"],["complete","Complete"],["recovered","Fallback completed"]];
  document.getElementById("phase-strip").innerHTML=groups.map(([key,label])=>`<div class="phase"><strong>${DATA.phase_counts[key]||0}</strong><span>${label}</span></div>`).join("");
}
function applyFilter(){
  const value=document.getElementById("phase-filter").value;
  filtered=DATA.tasks.filter(task=>value==="all"||(value==="active"&&!["complete","recovered","error"].includes(task.phase))||task.phase===value);
  active=Math.min(active,Math.max(0,filtered.length-1));
  renderRows();renderDetail();
}
function renderRows(){
  const body=document.getElementById("task-rows");
  body.innerHTML=filtered.map((task,index)=>{const done=task.completed_queries===task.test_count;const extra=task.top2_hits-task.top1_hits;const phaseTitle=task.phase==="recovered"?"Initial solver failed; a fallback candidate was committed. This does not imply correctness.":"";return `<tr data-index="${index}" class="${index===active?'selected':''}"><td><b>${esc(task.task_id)}</b></td><td>${task.test_count}</td><td><span class="pill ${esc(task.phase)}" title="${esc(phaseTitle)}">${esc(phaseLabel(task.phase))}</span></td><td class="${done?(task.top1_hits?'hit':'miss'):''}">${done?`${task.top1_hits}/${task.test_count} (${task.top1_points.toFixed(2)} pt)`:"—"}</td><td class="${done?(task.top2_hits?'hit':'miss'):''}">${done?`${task.top2_hits}/${task.test_count} (${task.top2_points.toFixed(2)} pt)`:"—"}</td><td>${done?`+${extra}`:"—"}</td><td>${yesno(task.runtime_recovery_ran)}</td><td>${yesno(task.reconciliation_ran)}</td><td>${yesno(task.training_ok_final)}</td><td>${yesno(task.protocol_clean)}</td><td>${task.seconds==null?"—":Number(task.seconds).toFixed(1)}</td></tr>`}).join("");
  body.querySelectorAll("tr").forEach(row=>row.addEventListener("click",()=>{active=Number(row.dataset.index);renderRows();renderDetail();saveView()}));
  document.getElementById("selection-count").textContent=`${filtered.length} tasks`;
}
function stageBlock(stage){
  const tools=Array.isArray(stage.tool_trace)?stage.tool_trace:[];
  const usage=stage.usage||{};const tokenText=usage.total_tokens?` · ${Number(usage.input_tokens||0)}+${Number(usage.output_tokens||0)} tok`:"";
  return `<details class="trace" data-detail-key="stage-${esc(stage.name||'stage')}"><summary>${esc(stage.name||"stage")} · ${duration(stage.seconds)} · ${tools.length} tool calls${tokenText}</summary><div>${stage.error?`<p class="miss">${esc(stage.error)}</p>`:""}${stage.stderr?`<h3>Stage stderr</h3><pre>${esc(stage.stderr)}</pre>`:""}${stage.reasoning?`<h3>Reasoning</h3><pre>${esc(stage.reasoning)}</pre>`:""}${stage.content?`<h3>Visible model text</h3><pre>${esc(stage.content)}</pre>`:""}${tools.length?`<h3>Tool trace</h3><pre>${esc(JSON.stringify(tools,null,2))}</pre>`:""}</div></details>`;
}
function airvCandidatesBlock(q){
  const candidates=Array.isArray(q.airv_ranked_candidates)?q.airv_ranked_candidates:[];
  if(!candidates.length)return "";
  const grids=candidates.map((candidate,index)=>{const views=Array.isArray(candidate.views)?candidate.views.join(", "):"";const verified=Array.isArray(candidate.training_verified_views)?candidate.training_verified_views.join(", "):"";const title=`Rank ${index+1} · ${Number(candidate.votes||0)} vote${Number(candidate.votes||0)===1?'':'s'} · views ${views||'none'} · training-verified ${verified||'none'}`;return gridHTML(candidate.grid,title,undefined,q.gold,"Gold")}).join("");
  return `<details class="trace" data-detail-key="airv-candidates-${esc(q.test_index)}"><summary>AIRV vote candidates · ${candidates.length} distinct</summary><div class="grids">${grids}</div></details>`;
}
function renderDetail(){
  const root=document.getElementById("detail");
  const task=filtered[active];if(!task){root.innerHTML='<div class="empty">No tasks match this filter.</div>';return;}
  const done=task.completed_queries===task.test_count;
  const airvProgress=Array.isArray(task.airv_planned_views)&&task.airv_planned_views.length?` · AIRV ${esc((task.airv_completed_views||[]).join(", ")||"none")}/${esc(task.airv_planned_views.join(", "))} · upgrade pending ${yesno(task.airv_upgrade_pending)}`:"";
  const trainHTML=(task.train||[]).map((pair,index)=>`<section class="query"><div class="query-head"><h3>Training pair ${index+1}</h3></div><div class="grids">${gridHTML(pair.input,"Train input")}${gridHTML(pair.output,"Train output")}</div></section>`).join("");
  const queryHTML=task.queries.map(q=>`<section class="query"><div class="query-head"><h3>Test ${q.test_index+1}</h3>${done?`<span class="pill ${q.top1_correct?'complete':q.top2_only?'reconcile':'error'}">${q.top1_correct?'top-1 exact':q.top2_only?'top-2 saved':'miss'}</span>`:'<span class="sub">awaiting candidates</span>'}</div><div class="grids">${gridHTML(q.input,"Input")}${gridHTML(q.gold,"Gold · differences vs Attempt 1",undefined,q.attempt_1,"Attempt 1")}${gridHTML(q.precommit_answer,"Manual pre-code · frozen",undefined,q.gold,"Gold")}${gridHTML(q.code_before_reconcile,"Code before reconcile",undefined,q.gold,"Gold")}${gridHTML(q.attempt_1,`Attempt 1 · ${q.attempt_1_source||'missing'}`,q.top1_correct,q.gold,"Gold")}${gridHTML(q.attempt_2,`Attempt 2 · ${q.attempt_2_source||'missing'}`,q.top2_only,q.gold,"Gold")}</div>${airvCandidatesBlock(q)}${q.error?`<p class="miss"><b>Final code error:</b> ${esc(q.error)}</p>`:""}</section>`).join("");
  const executionFeedback=(task.host_execution_feedback||[]).filter(row=>row.executed||row.error).map((row,index)=>{const status=row.error?'error returned':'no error returned';const training=row.training_ok==null?'':` · training ${row.training_ok?'passed':'failed'}`;return `<details class="trace" ${row.error?'open':''} data-detail-key="host-execution-${esc(row.stage||index)}"><summary>${esc(row.label||row.stage||'Host execution')} · ${status}${training}</summary><div>${row.error?`<h3>Exact host execution error</h3><pre>${esc(row.error)}</pre>`:'<p class="sub">No host execution error was returned for this stage.</p>'}</div></details>`}).join("");
  const auditEntries=Object.entries(task.audit||{}).map(([key,value])=>`<dt>${esc(key)}</dt><dd>${esc(typeof value==='object'?JSON.stringify(value):value)}</dd>`).join("");
  const codeBlocks=[["Initial solver.py",task.solver_source_initial],["Before reconciliation",task.solver_source_before_reconcile],["Final solver.py",task.solver_source_final]].filter(([,code],index,array)=>code&&array.findIndex(([,other])=>other===code)===index).map(([label,code])=>`<details class="trace" data-detail-key="code-${esc(label)}"><summary>${esc(label)}</summary><div><pre>${esc(code)}</pre></div></details>`).join("");
  root.innerHTML=`<div class="detail-head"><div><h2>${esc(task.task_id)} <span class="pill ${esc(task.phase)}">${esc(phaseLabel(task.phase))}</span></h2><div class="detail-meta">${task.test_count} test inputs · one shared transformation · ${task.seconds==null?'still running':duration(task.seconds)}${airvProgress}</div></div><div class="detail-meta">manual ${yesno(task.precommit_available)} · error feedback ${yesno(task.runtime_recovery_ran)} · discrepancy ${yesno(task.candidate_discrepancy)} · reconciliation ${yesno(task.reconciliation_ran)} · final training ${yesno(task.training_ok_final)} · clean ${yesno(task.protocol_clean)}</div></div>${task.phase==="recovered"?'<p class="empty"><b>Fallback completed</b> means the initial solver failed and a fallback candidate was committed; it does not mean the candidate is correct.</p>':""}${!done?`<p class="empty">This whole task is currently in the <b>${esc(task.phase)}</b> phase. The direct answer and model reasoning stay outside the workspace and appear here only after the task record is safely committed.</p>`:""}<h3>All training pairs</h3>${trainHTML||'<p class="empty">No training pairs.</p>'}<h3>Test candidates and provenance</h3>${queryHTML}${executionFeedback?`<h3>Host execution error feedback</h3>${executionFeedback}`:""}${task.error?`<details class="trace" open data-detail-key="task-error"><summary>Final execution error</summary><div><pre>${esc(task.error)}</pre></div></details>`:""}${codeBlocks?`<h3>Generated solver code</h3>${codeBlocks}`:""}${task.stages.length?`<h3>Stage reasoning and auditable traces</h3>${task.stages.map(stageBlock).join("")}`:""}${auditEntries?`<details class="trace" data-detail-key="audit"><summary>Protocol and sandbox audit</summary><div><dl class="audit">${auditEntries}</dl></div></details>`:""}`;
}
function saveView(){try{const openDetails=[...document.querySelectorAll('details[data-detail-key][open]')].map(node=>node.dataset.detailKey);sessionStorage.setItem(storageKey,JSON.stringify({task:filtered[active]?.task_id||"",filter:document.getElementById("phase-filter").value,scrollY:window.scrollY,openDetails}))}catch(_){}}
function restoreView(){let saved=null;try{saved=JSON.parse(sessionStorage.getItem(storageKey)||"null")}catch(_){}if(!saved)return;const filter=document.getElementById("phase-filter");if(["all","active","complete","recovered","error"].includes(saved.filter))filter.value=saved.filter;applyFilter();const index=filtered.findIndex(task=>task.task_id===saved.task);if(index>=0){active=index;renderRows();renderDetail()}const wanted=new Set(saved.openDetails||[]);document.querySelectorAll('details[data-detail-key]').forEach(node=>{if(wanted.has(node.dataset.detailKey))node.open=true});requestAnimationFrame(()=>window.scrollTo(0,Number(saved.scrollY)||0));}
document.getElementById("phase-filter").addEventListener("change",()=>{active=0;applyFilter();saveView()});
document.getElementById("prev").addEventListener("click",()=>{if(filtered.length){active=(active-1+filtered.length)%filtered.length;renderRows();renderDetail();saveView()}});
document.getElementById("next").addEventListener("click",()=>{if(filtered.length){active=(active+1)%filtered.length;renderRows();renderDetail();saveView()}});
window.addEventListener("pagehide",saveView);window.addEventListener("beforeunload",saveView);
history.scrollRestoration="manual";renderSummary();renderPhases();applyFilter();restoreView();
</script>
</body>
</html>'''
    refresh_meta = (
        f'<meta http-equiv="refresh" content="{max(5, refresh_seconds)}" />'
        if refresh_seconds > 0
        else ""
    )
    related_nav = "".join(
        f'<a href="{escape(str(item.get("href")))}">{escape(str(item.get("label") or "Related run"))}</a>'
        for item in (data.get("related_dashboards") or [])
        if isinstance(item, dict) and item.get("href")
    )
    return (
        template.replace("__REFRESH_META__", refresh_meta)
        .replace("__RELATED_NAV__", related_nav)
        .replace("__DATA__", embedded)
    )


def _run_index_throughput_html(metrics: dict[str, Any]) -> str:
    values = (
        metrics.get("fully_solved_tasks_top1_per_hour"),
        metrics.get("official_top1_points_per_hour"),
        metrics.get("completed_tasks_per_hour"),
    )
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    ):
        return ""
    return (
        "<p>Throughput: {:.2f} exact solves/hour · "
        "{:.2f} task-points/hour · {:.2f} completed/hour</p>"
    ).format(*values)


def _load_hidden_run_dashboards(directory: Path) -> set[str]:
    """Load detail-page names that should stay archived but leave the run index."""
    hidden_path = directory / "hidden-run-dashboards.json"
    if not hidden_path.is_file():
        return set()
    try:
        hidden_payload = json.loads(hidden_path.read_text())
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(hidden_payload, list):
        return set()
    return {
        str(item).strip()
        for item in hidden_payload
        if isinstance(item, str) and str(item).strip()
    }


def update_run_index(directory: Path) -> None:
    """Write a compact permanent index for every archived/live grouped dashboard."""
    hidden = _load_hidden_run_dashboards(directory)
    rows: list[tuple[str, dict[str, Any]]] = []
    for json_path in sorted(directory.glob("grouped*.json")):
        html_path = json_path.with_suffix(".html")
        # Compatibility aliases and explicitly retired watcher snapshots are
        # preserved on disk, but listing them as live runs is misleading.
        if (
            not html_path.is_file()
            or html_path.is_symlink()
            or ".retired" in html_path.name
            or html_path.name == "grouped-fixed.html"
            or html_path.name in hidden
        ):
            continue
        try:
            value = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and isinstance(value.get("metrics"), dict):
            rows.append((html_path.name, value))
        elif isinstance(value, dict) and isinstance(value.get("summary"), dict):
            # ``watch_arc_sandbox_dashboard.py`` emits the compact
            # ``summary/items`` schema.  Normalize its index-facing fields so
            # current AIRV/progressive runs are not silently omitted.
            summary = value["summary"]
            if int(summary.get("expected_tasks") or 0) > 0:
                rows.append(
                    (
                        html_path.name,
                        {
                            "metrics": summary,
                            "state": {
                                "active": bool(summary.get("run_active")),
                                "final": bool(summary.get("run_final")),
                            },
                            "updated_at": summary.get("generated_at"),
                            "source": summary.get("source"),
                        },
                    )
                )

    # Some completed audits (notably Kaggle kernels) are archived outside the
    # live watcher directory.  An explicit registry lets the central index link
    # those permanent views without copying large trace-heavy dashboards or
    # accidentally treating arbitrary symlinks as live runs.
    registry_path = directory / "external-run-links.json"
    if registry_path.is_file():
        try:
            registry = json.loads(registry_path.read_text())
        except (OSError, json.JSONDecodeError):
            registry = []
        if isinstance(registry, list):
            for entry in registry:
                if not isinstance(entry, dict):
                    continue
                href = entry.get("href")
                metrics = entry.get("metrics")
                if (
                    isinstance(href, str)
                    and href.strip()
                    and isinstance(metrics, dict)
                    and href.strip() not in hidden
                ):
                    rows.append((href.strip(), entry))
    rows.sort(key=lambda item: str(item[1].get("updated_at") or ""), reverse=True)

    cards = []
    for filename, value in rows:
        metrics = value.get("metrics") or {}
        state = value.get("state") or {}
        stem = Path(filename).stem.removeprefix("grouped-").replace("-", " ")
        title = str(value.get("index_title") or (
            "Latest experiment" if filename == "grouped.html" else stem.title()
        ))
        phase_counts = value.get("phase_counts") or {}
        queued = (
            not state.get("active")
            and not state.get("final")
            and int(metrics.get("completed_tasks") or 0) == 0
            and int(metrics.get("expected_tasks") or 0) > 0
            and int(phase_counts.get("queued") or 0)
            == int(metrics.get("expected_tasks") or 0)
        )
        status = "Running" if state.get("active") and not state.get("final") else (
            "Complete" if state.get("final") else (
                "Queued" if queued else "Stopped / archived"
            )
        )
        completed = f"{int(metrics.get('completed_tasks') or 0)}/{int(metrics.get('expected_tasks') or 0)} tasks"
        completed_count = int(metrics.get("completed_tasks") or 0)
        protocol_metrics = value.get("protocol_metrics") or {}
        clean_value = protocol_metrics.get("protocol_clean_tasks")
        if clean_value is None:
            clean_value = value.get("protocol_clean_tasks")
        audit_text = (
            f"Protocol audit: {int(clean_value)}/{completed_count} completed tasks clean"
            if clean_value is not None and completed_count > 0
            else (
                "Protocol audit: no completed task records"
                if clean_value is not None
                else "Protocol audit: not reported in this artifact"
            )
        )
        top1 = 100.0 * float(metrics.get("official_task_macro_top1") or 0.0)
        top2 = 100.0 * float(metrics.get("official_task_macro_top2") or 0.0)
        throughput_html = _run_index_throughput_html(metrics)
        cards.append(
            '<a class="run" href="{}"><h2>{}</h2><p><b>{}</b> · {}</p>'
            '<p>Official lower bound: top-1 {:.2f}% · top-2 {:.2f}%</p>'
            '{}'
            '<p>{}</p>'
            '<small>Updated {}<br>{}</small></a>'.format(
                escape(filename),
                escape(title),
                escape(status),
                escape(completed),
                top1,
                top2,
                throughput_html,
                escape(audit_text),
                escape(str(value.get("updated_at") or "unknown")),
                escape(str(value.get("source") or "unknown source")),
            )
        )
    body = "".join(cards) or '<p class="empty">No run dashboards have been archived yet.</p>'
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="refresh" content="30" /><title>ARC experiment runs</title>
<style>:root{{--bg:#0b1017;--panel:#121a24;--line:#29374a;--text:#e7eef8;--muted:#92a2b7;--accent:#67a2ff}}
*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at 20% 0,#142137 0,var(--bg) 38%);color:var(--text);font:14px/1.45 ui-sans-serif,system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:28px 18px 60px}}h1{{font-size:32px;margin:0 0 4px}}.sub,small{{color:var(--muted)}}
.runs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px;margin-top:22px}}.run{{display:block;text-decoration:none;color:inherit;border:1px solid var(--line);border-radius:14px;background:var(--panel);padding:16px}}.run:hover{{border-color:var(--accent)}}.run h2{{margin:0 0 8px;font-size:19px}}.run p{{margin:7px 0}}.empty{{color:var(--muted)}}</style></head>
<body><main><h1>ARC grouped experiment runs</h1><p class="sub">Permanent views for live, stopped, and completed evaluations. This index refreshes every 30 seconds.</p><section class="runs">{body}</section></main></body></html>'''
    atomic_write(directory / "runs.html", page)


def dashboard_output_paths(output: Path) -> tuple[Path, Path]:
    """Return canonical HTML/JSON paths for a dashboard CLI output target.

    Older launchers pass an explicit ``.html`` path, while several queued
    experiment launchers pass a suffix-free stem.  Treating the latter as the
    HTML filename made the detail page invisible to ``runs.html``, whose
    index contract intentionally accepts only ``grouped*.html`` files.
    """
    html_path = output if output.suffix == ".html" else output.with_suffix(".html")
    return html_path, html_path.with_suffix(".json")


def _payload_finished(payload: dict[str, Any] | None) -> bool:
    """Return whether a structured evaluator checkpoint proves normal completion.

    ``submission.json`` is intentionally written progressively so that a
    stopped run still leaves a usable partial submission.  Its mere presence
    must therefore never make a live dashboard look complete.  The grouped
    evaluator writes ``finished_unix`` only into its structured records
    checkpoint after the task queue has drained.
    """
    if not isinstance(payload, dict):
        return False
    metadata = payload.get("metadata")
    summary = payload.get("summary")
    return bool(
        (isinstance(metadata, dict) and metadata.get("finished_unix") is not None)
        or (isinstance(summary, dict) and summary.get("finished_unix") is not None)
    )


def update_dashboard(args: argparse.Namespace) -> dict[str, Any]:  # noqa: PLR0912
    is_local = args.host.lower() == "local"
    if is_local:
        state = local_state(
            pid_path=args.pid,
            final_path=args.final,
            metrics_url=getattr(args, "local_metrics_url", None),
        )
        read_json = local_json
        phases = local_task_phases(args.scratch_root)
    else:
        ssh_port = getattr(args, "ssh_port", None)
        ssh_key = getattr(args, "ssh_key", None)
        remote_metrics_url = getattr(
            args, "remote_metrics_url", "http://127.0.0.1:8000/metrics"
        )
        state = remote_state(
            args.host,
            pid_path=args.pid,
            final_path=args.final,
            ssh_port=ssh_port,
            ssh_key=ssh_key,
            metrics_url=remote_metrics_url,
        )

        def read_json(path: str) -> dict[str, Any] | None:
            options: dict[str, Any] = {}
            if ssh_port is not None:
                options["ssh_port"] = ssh_port
            if ssh_key is not None:
                options["ssh_key"] = ssh_key
            return remote_json(args.host, path, **options)

        phase_options: dict[str, Any] = {}
        if ssh_port is not None:
            phase_options["ssh_port"] = ssh_port
        if ssh_key is not None:
            phase_options["ssh_key"] = ssh_key
        phases = remote_task_phases(
            args.host,
            args.scratch_root,
            **phase_options,
        )
    # The fallback runner creates ``--output`` before work begins and refreshes
    # it after each task.  That artifact is a progressive submission, not a
    # completion marker.  Prefer the structured records checkpoint for both
    # live display and final-state determination; it carries ``finished_unix``
    # only after the evaluator drains normally.
    records_payload = read_json(args.records)
    final_payload = read_json(args.final) if not state.get("active") else None
    payload = records_payload or final_payload or {"records": []}
    source = args.records if records_payload is not None else args.final
    state["final"] = bool(
        not state.get("active")
        and (
            _payload_finished(records_payload)
            or _payload_finished(final_payload)
            or bool(state.get("complete_marker"))
        )
    )
    launch_metadata: dict[str, Any] = {}
    if is_local:
        # Live local runs have no evaluator checkpoint yet.  Seed their
        # dashboard from an explicit launcher sidecar rather than displaying
        # the remote c30 default.  A completed evaluator's metadata remains
        # authoritative over this sidecar.
        launch_metadata = {"concurrency": 1, **local_dashboard_metadata(args.records)}
    settings_json = getattr(args, "settings_json", None)
    if settings_json:
        explicit_metadata = read_json(settings_json)
        if explicit_metadata:
            launch_metadata = {**launch_metadata, **explicit_metadata}
    if launch_metadata:
        payload_summary = (
            payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        )
        payload_metadata = (
            payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        )
        payload = {
            **payload,
            "metadata": {**payload_summary, **launch_metadata, **payload_metadata},
        }
    if _payload_finished(payload):
        state["final"] = True
        state["active"] = False
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    selected_task_ids = parse_task_ids(getattr(args, "task_ids", None))
    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases=phases,
        state=state,
        source=f"{'local' if is_local else args.host}:{source}",
        updated_at=updated_at,
        task_ids=selected_task_ids,
    )
    reference_dashboard = getattr(args, "reference_dashboard", None)
    if reference_dashboard:
        reference_payload = local_json(str(reference_dashboard))
        if reference_payload is None:
            raise RuntimeError(
                f"could not read --reference-dashboard: {reference_dashboard}"
            )
        data["expectation"] = matched_expectation(data, reference_payload)
    html_output, json_output = dashboard_output_paths(args.output)
    vast_config = getattr(args, "vast_config", None)
    if vast_config:
        # Keep the existing GH200 dashboard as the source of truth and make the
        # Vast panel an explicitly opt-in sibling page.  The adapter reads only
        # the status/config path and the archive path named by that file.
        from watch_vast_l4fix4_dashboard import write_panel

        vast_output = getattr(args, "vast_panel_output", None)
        if vast_output is None:
            vast_output = html_output.parent / "grouped-vastl4fix4.html"
        vast_snapshot = write_panel(
            Path(vast_config),
            Path(vast_output),
            refresh_seconds=args.refresh,
        )
        data["related_dashboards"] = [
            {
                "href": os.path.relpath(Path(vast_output), html_output.parent),
                "label": str(vast_snapshot.get("title") or "Vast L4 fix4"),
            }
        ]
    atomic_write(html_output, render_html(data, refresh_seconds=args.refresh))
    atomic_write(json_output, json.dumps(data, indent=2))
    update_run_index(html_output.parent)
    return {
        "updated_at": updated_at,
        "completed_queries": data["metrics"]["completed_queries"],
        "phase_counts": data["phase_counts"],
        "state": state,
    }


def parse_args() -> argparse.Namespace:
    label = "arc_holdout30_opencode_nvfp4_taskgroup_precommit_reconcile_c30_20260825"
    base = "/home/ubuntu/arc2026/eval_out"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="ubuntu@192.222.56.189")
    parser.add_argument("--ssh-port", type=int)
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument(
        "--remote-metrics-url", default="http://127.0.0.1:8000/metrics"
    )
    parser.add_argument("--records", default=f"{base}/{label}.records.json")
    parser.add_argument("--final", default=f"{base}/{label}.json")
    parser.add_argument("--pid", default=f"{base}/{label}.pid")
    parser.add_argument(
        "--scratch-root",
        default=f"{base}/scratch_opencode_nvfp4_taskgroup_precommit_reconcile_c30_20260825",
    )
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument(
        "--task-ids",
        help=(
            "Comma-separated whole-task IDs included in this run. When omitted, retain "
            "legacy full-challenge denominators and cards."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--settings-json",
        help=(
            "Optional launch-metadata JSON read from the selected host. It seeds a "
            "live dashboard before the first task checkpoint; evaluator metadata wins."
        ),
    )
    parser.add_argument(
        "--reference-dashboard",
        type=Path,
        help=(
            "Local completed grouped-dashboard JSON used for exact-task expectation "
            "monitoring and conservative early-stop alerts."
        ),
    )
    parser.add_argument(
        "--local-metrics-url",
        help=(
            "Optional local Prometheus /metrics endpoint used only with --host local; "
            "accepts vLLM or llama.cpp request gauges."
        ),
    )
    parser.add_argument(
        "--vast-config",
        type=Path,
        help=(
            "Optional local Vast L4 status/config JSON. When supplied, write a "
            "grouped-vastl4fix4.html sibling panel and link it from this overview."
        ),
    )
    parser.add_argument(
        "--vast-panel-output",
        type=Path,
        help="Optional output path for the opt-in Vast L4 detail panel.",
    )
    parser.add_argument("--refresh", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    while True:
        try:
            print(json.dumps(update_dashboard(args), sort_keys=True), flush=True)
        except Exception as exc:
            print(f"grouped dashboard update failed: {exc!r}", file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(5, args.refresh))


if __name__ == "__main__":
    raise SystemExit(main())
