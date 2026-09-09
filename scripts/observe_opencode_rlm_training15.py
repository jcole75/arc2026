#!/usr/bin/env python3
"""Archive and project the finite, training-only RLM canary.

The observer is deliberately read-only with respect to the GH200 run: it only
pulls explicitly named receipts with rsync and scores completed outputs against
the workstation's public-training solutions.  It never sends labels or
feedback back to the worker.  A temporary SSH failure leaves the last local
projection intact and is retried, because a queued or partially published run
is normal while the remote worker starts.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time
from typing import Any

from arc_dashboard_records import source_delivery_state
from observe_opencode_eval15_pair import read, task_points
from watch_vast_l4fix4_dashboard import _token_usage


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "eval_out/opencode_rlm_training15_20260907"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm_training15_20260907")
REMOTE = (
    "ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_training15_20260907/"
)
SSH_OPTIONS = (
    "ssh -i /home/jcole75/.ssh/tpu_key -o BatchMode=yes "
    "-o ConnectTimeout=10"
)
OBSERVATION_SECONDS = 5400


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _records() -> list[dict[str, Any]]:
    payload = read(ARCHIVE / "pilot/records.json")
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        return []
    return [row for row in payload["records"] if isinstance(row, dict)]


def _helper_journal_path(task_id: str, archive: Path | None = None) -> Path:
    """Return the task-scoped RLM receipt without walking the archive.

    The evaluator writes one journal per scratch workspace.  Keeping this
    lookup explicit is important: a run-level journal cannot safely be
    attributed to a task and scratch may contain large unrelated artifacts.
    """
    return (archive or ARCHIVE) / "pilot" / "scratch" / f"scratch_{task_id}" / "rlm_calls.jsonl"


def _helper_journal(task_id: str, archive: Path | None = None) -> dict[str, Any]:
    """Project helper calls, including calls still in flight.

    ``rlm_calls.jsonl`` is append-only and deliberately records a ``started``
    event before opening the model stream.  A lone start event therefore means
    an active or interrupted call, never zero calls.  Finished events replace
    their matching start event; this leaves one displayed call per request and
    prevents double-counting when the final task record contains the same
    helper stage.
    """
    path = _helper_journal_path(task_id, archive)
    result: dict[str, Any] = {
        "available": False,
        "path": str(path) if path.is_file() else None,
        "calls": [],
        "calls_observed": 0,
        "calls_started": 0,
        "calls_finished": 0,
        "active_calls": 0,
        "completed_calls": 0,
        "timed_out_calls": 0,
        "failed_calls": 0,
        "usage_incomplete": False,
        "tokens": {"prompt": 0, "completion": 0, "total": 0},
        "measured_calls": 0,
    }
    if not path.is_file():
        return result
    result["available"] = True
    entries: "OrderedDict[tuple[str, int, float | None], dict[str, Any]]" = OrderedDict()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines:
        try:
            event = json.loads(line)
        except (TypeError, ValueError):
            # A process can be killed while appending its final JSONL line.
            # Keep preceding receipts visible and mark active usage below.
            continue
        if not isinstance(event, dict):
            continue
        name = str(event.get("name") or "")
        if not name:
            continue
        try:
            depth = int(event.get("depth", 1))
        except (TypeError, ValueError):
            depth = 1
        started_raw = event.get("started_unix")
        try:
            started = float(started_raw) if started_raw is not None else None
        except (TypeError, ValueError):
            started = None
        key = (name, depth, started)
        if event.get("event") == "started":
            # A repeated start with the same identity is retained as the most
            # recent receipt, but does not create a second observed call.
            entries[key] = dict(event)
        elif event.get("event") == "finished":
            prior = entries.get(key, {})
            merged = dict(prior)
            merged.update(event)
            entries[key] = merged
        else:
            # Future event names may carry useful partial fields.  Associate
            # them with an existing call when possible, otherwise retain them
            # as an observed call whose status remains unknown.
            prior = entries.get(key, {})
            merged = dict(prior)
            merged.update(event)
            entries[key] = merged

    calls: list[dict[str, Any]] = []
    for event in entries.values():
        finished = event.get("event") == "finished"
        error = event.get("error")
        if finished and error:
            error_text = str(error)
            status = "timed_out" if "timeout" in error_text.lower() else "failed"
        elif finished:
            status = "complete"
        elif event.get("event") == "started":
            status = "running"
        else:
            status = "unknown"
        usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        usage_view = _stage_usage({"usage": usage})
        incomplete = bool(event.get("usage_incomplete")) or not finished
        call = {
            "name": str(event.get("name") or "rlm_helper"),
            "depth": int(event.get("depth", 1) or 1),
            "status": status,
            "started_unix": event.get("started_unix"),
            "seconds": event.get("seconds"),
            "finish_reason": event.get("finish_reason"),
            "error": error,
            "max_tokens": event.get("max_tokens"),
            "usage": dict(usage),
            "usage_incomplete": incomplete,
            "reasoning_characters": len(event.get("reasoning") or ""),
            "content_characters": len(event.get("content") or ""),
            "tokens": usage_view,
        }
        calls.append(call)
        if incomplete:
            result["usage_incomplete"] = True
        else:
            result["measured_calls"] += 1
            for key_name in result["tokens"]:
                result["tokens"][key_name] += usage_view[key_name]
        if status == "running" or status == "unknown":
            result["active_calls"] += 1
        elif status == "complete":
            result["completed_calls"] += 1
        elif status == "timed_out":
            result["timed_out_calls"] += 1
        elif status == "failed":
            result["failed_calls"] += 1

    result["calls"] = calls
    result["calls_observed"] = len(calls)
    result["calls_started"] = sum(1 for call in calls if call["started_unix"] is not None)
    result["calls_finished"] = sum(1 for call in calls if call["status"] in
                                    {"complete", "timed_out", "failed"})
    return result


def _task_admission(task_id: str, archive: Path | None = None) -> dict[str, Any]:
    """Return concrete local evidence that a task entered the worker queue.

    The run-level ``STARTED`` marker only says that the controller began.  It
    does not mean every task was admitted, especially for a finite run with a
    worker limit smaller than the panel.  The evaluator creates the
    task-scoped scratch directory when it admits a task; a record or helper
    journal is additional evidence when the narrow observer sync omits an
    otherwise empty directory.
    """
    root = archive or ARCHIVE
    scratch = root / "pilot" / "scratch" / f"scratch_{task_id}"
    journal = scratch / "rlm_calls.jsonl"
    repl = scratch / "training_repl_journal.jsonl"
    evidence: list[str] = []
    if scratch.is_dir():
        evidence.append("scratch_dir")
    if journal.is_file():
        evidence.append("rlm_journal")
    if repl.is_file():
        evidence.append("repl_journal")
    return {"admitted": bool(evidence), "evidence": evidence}


def _expected_indices(rows: list[dict[str, Any]], expected: int) -> set[int]:
    """Return explicitly recorded query indices.

    The evaluator normally emits one record per task with ``test_index=0`` and
    ``attempt_1``/``attempt_2`` arrays.  Supporting one row per query as well
    makes the projection safe across evaluator revisions.  Coverage follows
    the explicit unique query index even when the output is ``None``: a
    terminal failed generation must remain a visible, scoreable failed row.
    We intentionally do not infer query coverage from the shape or height of a
    grid, because a normal ARC grid is itself a list of lists and can have the
    same length as the task's query count.
    """
    indices: set[int] = set()
    for row in rows:
        try:
            raw_index = row.get("test_index")
            if raw_index is None:
                continue
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if not 0 <= index < expected:
            continue
        # A record means that the query reached a terminal host-side outcome;
        # a failed generation may legitimately have attempt_1=None.  Coverage
        # must therefore follow the explicit unique query index, rather than
        # silently hiding failed rows from the dashboard.
        indices.add(index)
    return indices


def _record_complete(rows: list[dict[str, Any]], expected: int) -> bool:
    return _expected_indices(rows, expected) == set(range(expected))


def _aggregate_submission(records: list[dict[str, Any]], expected: int) -> list[dict[str, Any]]:
    """Build the evaluator's two-slot submission from records when needed."""
    # The canonical pilot/submission.json is preferred by snapshot().  This
    # fallback is only for partially published receipts and therefore maps
    # records by their explicit query index.  Inferring an array of queries
    # from len(attempt_1) is unsafe: attempt_1 is a single grid in native
    # per-query records, and its row count can equal ``expected``.
    by_index: dict[int, dict[str, Any]] = {}
    for row in records:
        try:
            index = int(row.get("test_index"))
        except (TypeError, ValueError):
            continue
        if index not in by_index:
            attempt_1 = row.get("attempt_1")
            attempt_2 = row.get("attempt_2")
            # Preserve None for a failed query so it is scored as a failed
            # prediction once coverage is complete.
            by_index[index] = {"attempt_1": attempt_1,
                               "attempt_2": attempt_2}
    return [by_index.get(index, {}) for index in range(expected)]


def _training_score(records: list[dict[str, Any]], expected: list[Any]) -> dict[str, float]:
    guesses = _aggregate_submission(records, len(expected))
    return {
        "top1": task_points(guesses, expected, 1),
        "top2": task_points(guesses, expected, 2),
    }


def _stage_usage(stage: dict[str, Any]) -> dict[str, int]:
    usage = _token_usage(stage)
    return {
        "prompt": int(usage.get("prompt") or 0),
        "completion": int(usage.get("completion") or 0),
        "total": int(usage.get("total") or 0),
    }


def _token_totals(record: dict[str, Any]) -> tuple[dict[str, int], dict[str, int], bool]:
    """Return root, helper and incomplete token totals without inventing data."""
    stages = [stage for stage in (record.get("stages") or []) if isinstance(stage, dict)]
    root = {"prompt": 0, "completion": 0, "total": 0}
    helper = {"prompt": 0, "completion": 0, "total": 0}
    incomplete = False
    if stages:
        for stage in stages:
            target = helper if stage.get("depth") == 1 else root
            usage = _stage_usage(stage)
            for key in target:
                target[key] += usage[key]
            if stage.get("depth") == 1:
                # Missing usage is an unknown amount of work.  A finished
                # helper timeout commonly has ``usage: {}`` and explicitly
                # sets ``usage_incomplete``; treat an unannotated empty helper
                # stage conservatively as incomplete as well.
                raw_usage = stage.get("usage")
                if raw_usage is None and isinstance(stage.get("model_result"), dict):
                    raw_usage = stage["model_result"].get("usage")
                if bool(stage.get("usage_incomplete")) or not isinstance(raw_usage, dict) or not raw_usage:
                    incomplete = True
    else:
        root = _stage_usage(record)
        incomplete = bool(record.get("usage_incomplete"))
    return root, helper, incomplete


def _helper_status(journal: dict[str, Any], helper_calls: int, incomplete: bool) -> str:
    """Collapse per-call journal states to the row's compact status."""
    calls = journal.get("calls") or []
    statuses = {str(call.get("status")) for call in calls if isinstance(call, dict)}
    if "running" in statuses or "unknown" in statuses:
        return "running" if "running" in statuses else "unknown"
    if "timed_out" in statuses:
        return "timed_out"
    if "failed" in statuses:
        return "failed"
    if "complete" in statuses:
        return "complete"
    if helper_calls:
        return "unknown" if incomplete else "complete"
    return "none"


def _status_name(terminal: bool, started: bool, complete: int, total: int) -> str:
    if terminal:
        return "complete" if complete >= total else "unfinished"
    if started:
        return "running"
    return "queued"


def snapshot() -> dict[str, Any]:
    plan = read(CONTROL / "bundle/PLAN.json") or {}
    task_ids = [str(task_id) for task_id in (plan.get("task_ids") or [])]
    records = _records()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        task_id = str(row.get("task_id") or "")
        if task_id:
            grouped.setdefault(task_id, []).append(row)
    solutions = read(ROOT / "data/arc-agi-2_training_solutions.json") or {}
    submission = read(ARCHIVE / "pilot/submission.json") or {}
    terminal = (ARCHIVE / "TERMINAL").exists()
    started = (ARCHIVE / "STARTED").exists()
    task_rows: list[dict[str, Any]] = []
    total_tokens = {"prompt": 0, "completion": 0, "total": 0}
    total_helper_tokens = {"prompt": 0, "completion": 0, "total": 0}
    total_helper_calls = 0
    total_helper_calls_observed = 0
    total_helper_active_calls = 0
    total_helper_timed_out_calls = 0
    total_helper_failed_calls = 0
    helper_usage_incomplete_any = False
    completed = 0
    top1_points = 0.0
    top2_points = 0.0
    for task_id in task_ids:
        rows = grouped.get(task_id, [])
        expected = solutions.get(task_id) or []
        is_complete = bool(expected) and _record_complete(rows, len(expected))
        admission = _task_admission(task_id)
        if rows and "record" not in admission["evidence"]:
            admission["evidence"].append("record")
            admission["admitted"] = True
        record = rows[0] if rows else {}
        root_tokens, helper_tokens, usage_incomplete = _token_totals(record)
        journal = _helper_journal(task_id)
        final_helper_stages = [stage for stage in (record.get("stages") or [])
                               if isinstance(stage, dict) and stage.get("depth") == 1]
        final_helper_names: dict[str, int] = {}
        for stage in final_helper_stages:
            name = str(stage.get("name") or "")
            if name:
                final_helper_names[name] = final_helper_names.get(name, 0) + 1
        record_rlm = record.get("rlm") if isinstance(record.get("rlm"), dict) else {}
        final_helper_calls = max(
            len(final_helper_stages),
            int(record_rlm.get("helper_calls") or 0),
        )
        # The final record is authoritative for calls it contains.  Journals
        # can be ahead of it while a task is still being written, so only
        # unmatched journal calls contribute additional measured tokens.
        journal_extra: list[dict[str, Any]] = []
        consumed_names: dict[str, int] = {}
        for call in journal.get("calls") or []:
            name = str(call.get("name") or "")
            used = consumed_names.get(name, 0)
            if used < final_helper_names.get(name, 0):
                consumed_names[name] = used + 1
            else:
                journal_extra.append(call)
        for call in journal_extra:
            if bool(call.get("usage_incomplete")):
                usage_incomplete = True
            else:
                usage = call.get("tokens") if isinstance(call.get("tokens"), dict) else {}
                for key in helper_tokens:
                    helper_tokens[key] += int(usage.get(key) or 0)
        helper_calls_observed = int(journal.get("calls_observed") or 0)
        helper_calls = max(final_helper_calls, helper_calls_observed)
        # Metadata can report a call before the stage is persisted.  In that
        # state its usage is unknown even if no journal has synced yet.
        if final_helper_calls and not final_helper_stages:
            usage_incomplete = True
        if int(record_rlm.get("helper_usage_incomplete") or 0) > 0:
            usage_incomplete = True
        helper_tokens_available = not usage_incomplete and (
            helper_calls == 0 or bool(final_helper_stages) or bool(journal_extra)
        )
        helper_status = _helper_status(journal, helper_calls, usage_incomplete)
        total_helper_calls += helper_calls
        total_helper_calls_observed += helper_calls_observed
        total_helper_active_calls += int(journal.get("active_calls") or 0)
        total_helper_timed_out_calls += int(journal.get("timed_out_calls") or 0)
        total_helper_failed_calls += int(journal.get("failed_calls") or 0)
        helper_usage_incomplete_any = helper_usage_incomplete_any or usage_incomplete
        if is_complete:
            completed += 1
            for key in total_tokens:
                total_tokens[key] += root_tokens[key]
                total_helper_tokens[key] += helper_tokens[key]
            try:
                scored = (
                    {"top1": task_points(submission[task_id], expected, 1),
                     "top2": task_points(submission[task_id], expected, 2)}
                    if (isinstance(submission, dict)
                            and isinstance(submission.get(task_id), list)
                            and len(submission[task_id]) == len(expected))
                    else _training_score(rows, expected)
                )
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                scored = _training_score(rows, expected)
            top1 = scored["top1"]
            top2 = scored["top2"]
            top1_points += top1
            top2_points += top2
        else:
            top1 = top2 = None
        task_rows.append({
            "task_id": task_id,
            # A task is terminal and scoreable as soon as its own record is
            # complete; the overall run can remain active.  For tasks with no
            # record, use task-scoped admission evidence rather than the
            # run-level STARTED marker, so queued work is not shown as active.
            "status": "complete" if is_complete else _status_name(
                terminal, bool(admission["admitted"]), 0, 1),
            "admitted": bool(admission["admitted"]),
            "admission_evidence": list(admission["evidence"]),
            "query_count": len(expected),
            "completed_queries": len(_expected_indices(rows, len(expected))) if expected else 0,
            "training_ok": record.get("training_ok_final", record.get("training_ok")),
            "top1": top1,
            "top2": top2,
            "training_top1_points": top1,
            "training_top2_points": top2,
            "root_tokens": root_tokens,
            # Keep the measured amount internally for run totals, but expose
            # no numeric helper total when any part of that call is unknown.
            # A timeout must never look like a zero-token successful call.
            "helper_tokens": (helper_tokens if helper_tokens_available else
                               {"prompt": None, "completion": None, "total": None}),
            "helper_tokens_measured": helper_tokens,
            "helper_tokens_available": helper_tokens_available,
            "token_usage_incomplete": usage_incomplete,
            "tokens": {**root_tokens, "helper": (helper_tokens if helper_tokens_available else
                                                    {"prompt": None, "completion": None, "total": None})},
            "seconds": record.get("seconds"),
            "reasoning_characters": len(record.get("reasoning") or ""),
            "rlm": record.get("rlm") or {"enabled": False},
            "helper_calls": helper_calls,
            "helper_calls_final": final_helper_calls,
            "helper_calls_observed": helper_calls_observed,
            "helper_active_calls": int(journal.get("active_calls") or 0),
            "helper_timed_out_calls": int(journal.get("timed_out_calls") or 0),
            "helper_failed_calls": int(journal.get("failed_calls") or 0),
            "helper_status": helper_status,
            "helper_journal": journal,
            "helper_usage_incomplete": usage_incomplete,
            **source_delivery_state(record),
        })
    failed_marker = (ARCHIVE / "FAILED").exists()
    archive_status = "complete" if (ARCHIVE / "COMPLETED").exists() else (
        "failed" if failed_marker else
        "unfinished" if terminal else "running" if started else "queued"
    )
    if completed == len(task_ids) and task_ids:
        archive_status = "complete" if (ARCHIVE / "COMPLETED").exists() else "running"
    expected_total = len(task_ids)
    total_tokens_available = any(total_tokens.values()) or any(total_helper_tokens.values())
    measured_total_tokens = total_tokens["total"] + total_helper_tokens["total"]
    return {
        "schema_version": "opencode-rlm-training15-dashboard-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "rlm",
        "run_id": CONTROL.name,
        "title": "PUBLIC TRAINING · RLM external context · 27B · 15 tasks",
        "scope": "PUBLIC TRAINING",
        "status": archive_status,
        "state": {"name": archive_status, "active": archive_status in {"queued", "running"},
                  "final": archive_status in {"complete", "unfinished", "failed"}},
        "model": plan.get("model"),
        "variant": "RLM external training context",
        "concurrency": plan.get("concurrency"),
        "expected_tasks": expected_total,
        "completed_tasks": completed,
        "complete": completed,
        "training_top1_points": top1_points if completed == expected_total and expected_total else None,
        "training_top2_points": top2_points if completed == expected_total and expected_total else None,
        "completed_training_top1_points": top1_points,
        "completed_training_top2_points": top2_points,
        "official_top1_points": None,
        "official_top2_points": None,
        "tokens": {
            "available": total_tokens_available,
            "exact": not helper_usage_incomplete_any,
            "incomplete": helper_usage_incomplete_any,
            "prompt": total_tokens["prompt"] if total_tokens_available else None,
            "completion": total_tokens["completion"] if total_tokens_available else None,
            # This remains a measured lower bound when an interrupted helper
            # has no usage receipt.  The dashboard labels it accordingly.
            "total": measured_total_tokens if total_tokens_available else None,
            "root_prompt": total_tokens["prompt"] if total_tokens_available else None,
            "root_completion": total_tokens["completion"] if total_tokens_available else None,
            "helper_prompt": (total_helper_tokens["prompt"]
                              if total_tokens_available and not helper_usage_incomplete_any else None),
            "helper_completion": (total_helper_tokens["completion"]
                                   if total_tokens_available and not helper_usage_incomplete_any else None),
            "helper_calls": total_helper_calls,
            "helper_calls_observed": total_helper_calls_observed,
            "helper_active_calls": total_helper_active_calls,
            "helper_timed_out_calls": total_helper_timed_out_calls,
            "helper_calls_timed_out": total_helper_timed_out_calls,
            "helper_failed_calls": total_helper_failed_calls,
        },
        "total_tokens": measured_total_tokens if total_tokens_available else None,
        "tokens_per_completed_task": (
            measured_total_tokens / completed
            if total_tokens_available and completed else None
        ),
        "tokens_per_completed_task_lower_bound": (
            measured_total_tokens / completed
            if total_tokens_available and completed and helper_usage_incomplete_any else None
        ),
        "helper_calls": total_helper_calls,
        "helper_calls_observed": total_helper_calls_observed,
        "helper_active_calls": total_helper_active_calls,
        "helper_timed_out_calls": total_helper_timed_out_calls,
        "helper_calls_timed_out": total_helper_timed_out_calls,
        "helper_failed_calls": total_helper_failed_calls,
        "helper_usage_incomplete": helper_usage_incomplete_any,
        "stage_seconds": plan.get("stage_seconds"),
        "analysis_seconds": plan.get("analysis_seconds"),
        "delivery_reserve_seconds": plan.get("delivery_reserve_seconds"),
        "helper_max_tokens": (plan.get("rlm") or {}).get("helper_max_tokens"),
        "helper_timeout_seconds": (plan.get("rlm") or {}).get("helper_timeout_seconds"),
        "max_depth": (plan.get("rlm") or {}).get("max_depth"),
        "max_calls": (plan.get("rlm") or {}).get("max_helper_calls_per_task"),
        "clock": read(ARCHIVE / "CLOCK.json"),
        "rows": task_rows,
        "source": {
            "kind": "arc2_public_training",
            "task_count": expected_total,
            "task_ids": task_ids,
            "challenge_path": str(CONTROL / "bundle/challenges.json"),
            "challenge_sha256": plan.get("source_sha256"),
            "selection": plan.get("selection"),
            "query_outputs_on_remote": plan.get("query_outputs_on_remote"),
            "query_labels_used_only_host_side": True,
            "archive_root": str(ARCHIVE),
            "remote_run_root": REMOTE.split(":", 1)[1].rstrip("/") if ":" in REMOTE else REMOTE,
        },
        "provenance": (
            "PUBLIC TRAINING · 15 tasks selected by salted task-ID hash; RLM external "
            "training context with up to two host-budgeted depth-one helper calls per "
            "task. Training verifier and scores are computed on this workstation. "
            "No public-evaluation tasks, query outputs, or query labels are supplied "
            "to the remote run; these are not official public-evaluation scores."
        ),
        "training_only": True,
        "labels_used_only_host_side": True,
        "observation": {"started_marker": started, "terminal_marker": terminal,
                        "records_available": len(records)},
    }


def write_snapshot(payload: dict[str, Any]) -> None:
    destination = CONTROL / "LIVE_STATUS.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def _sync(*, final: bool = False) -> None:
    command = ["rsync", "-a", "--timeout=30", "-e", SSH_OPTIONS]
    source = REMOTE
    # Scratch contains large transient workspaces.  The two append-only
    # receipts below are enough for live diagnostics, so do not pull the whole
    # directory even for a final archive.
    command.extend(["--exclude=scratch/", "--exclude=http_capture/"])
    subprocess.run(command + [source, str(ARCHIVE) + "/"], check=True, timeout=120)
    journal_command = [
        "rsync", "-a", "--prune-empty-dirs", "--timeout=30", "-e", SSH_OPTIONS,
        "--include=pilot/",
        "--include=pilot/scratch/",
        "--include=pilot/scratch/scratch_*/",
        "--include=pilot/scratch/scratch_*/rlm_calls.jsonl",
        "--include=pilot/scratch/scratch_*/training_repl_journal.jsonl",
        "--exclude=*",
    ]
    subprocess.run(journal_command + [source, str(ARCHIVE) + "/"],
                   check=True, timeout=120)


def main() -> None:
    if not Path("/media/jcole75/8T").is_mount():
        raise RuntimeError("8T is not mounted")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + OBSERVATION_SECONDS
    while time.monotonic() < deadline:
        try:
            _sync()
            payload = snapshot()
            write_snapshot(payload)
            print(json.dumps({"time": payload["generated_utc"], "status": payload["status"],
                              "complete": payload["completed_tasks"],
                              "expected": payload["expected_tasks"]}), flush=True)
            if payload["observation"]["terminal_marker"]:
                try:
                    _sync(final=True)
                except (subprocess.SubprocessError, OSError) as exc:
                    payload["observation_error"] = f"final sync: {type(exc).__name__}: {exc}"
                    write_snapshot(payload)
                else:
                    write_snapshot(snapshot())
                return
        except (subprocess.SubprocessError, OSError, ValueError, TypeError) as exc:
            payload = snapshot()
            payload["observation_error"] = f"{type(exc).__name__}: {exc}"
            payload["observation_error_utc"] = datetime.now(timezone.utc).isoformat()
            write_snapshot(payload)
            print(json.dumps({"observation_error": str(exc), "status": payload["status"]}), flush=True)
        time.sleep(30)
    payload = snapshot()
    payload["observation_error"] = "Observation window exhausted; remote termination is unknown"
    write_snapshot(payload)
    raise RuntimeError("Observation window exhausted; do not infer remote termination")


if __name__ == "__main__":
    main()
