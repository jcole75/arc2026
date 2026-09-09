#!/usr/bin/env python3
"""Archive and host-score the finite exploratory RLM public-eval run.

The remote worker receives the frozen challenge inputs only.  This observer
pulls its prediction receipts, reads the workstation-only ARC-2 evaluation
solutions, and publishes per-completed-task official-equivalent points.  It
never sends labels or scores to the worker.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any

from arc_dashboard_records import source_delivery_state
from observe_opencode_eval15_pair import read, task_points
from observe_opencode_rlm_training15 import (
    _aggregate_submission,
    _expected_indices,
    _helper_journal,
    _task_admission,
    _token_totals,
)
from opencode_prediction_checkpoints import (
    checkpoint_curve,
    coherent_candidate,
    publish_checkpoint,
    score_candidate,
)

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "eval_out/opencode_rlm_exploratory_random_eval15_20260907"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm_exploratory_random_eval15_20260907")
REMOTE = (
    "ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_exploratory_random_eval15_20260907/"
)
SSH_OPTIONS = (
    "ssh -i /home/jcole75/.ssh/tpu_key -o BatchMode=yes "
    "-o ConnectTimeout=10"
)
OBSERVATION_SECONDS = 5400
_LAST_SUBMISSION_FILE_MARK: tuple[int, int, int] | None = None
ACTIVE_TAIL_FILENAME = "ACTIVE_TAIL_TOKENS.json"
_TASK_ID_RE = re.compile(r"^[0-9a-f]{8}$")

# The full120 runner's shell wrapper writes COMPLETED even when the user stops
# generation with SIGTERM.  Keep the correction narrowly scoped to that one
# run; the ordinary random15 observer must retain its existing lifecycle
# semantics.
FULL120_USER_STOP_RUN_ID = "opencode_rlm_public_eval120_uncapped_20260907"

# This extractor runs on the model host through stdin/stdout.  It deliberately
# emits only step_finish metadata: prompts, tool arguments/results, reasoning,
# and query predictions never cross the observer boundary.  The native runner
# defines total usage as input + output (its ``cache`` object is diagnostic and
# is not added to total); keep that definition here so live and final totals
# remain comparable.
_ACTIVE_TAIL_REMOTE_SCRIPT = r'''
import json
from pathlib import Path
import re
import sys
import time

root = Path(sys.argv[1]).resolve()
tasks = sys.argv[2:]
task_re = re.compile(r"^[0-9a-f]{8}$")

def integer(value):
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0

def task_metadata(task):
    if not task_re.fullmatch(task):
        return {"task_id": task, "status": "invalid_task_id"}
    trace = root / "pilot" / "scratch" / ("scratch_" + task) / ".sandbox" / "opencode.raw.stdout"
    try:
        stat = trace.stat()
    except OSError:
        return {"task_id": task, "status": "missing", "trace_path": str(trace)}
    if trace.is_symlink() or stat.st_size > 64 * 1024 * 1024:
        return {"task_id": task, "status": "rejected_trace", "trace_path": str(trace),
                "trace_bytes": int(stat.st_size)}
    try:
        raw = trace.read_bytes()
    except OSError as exc:
        return {"task_id": task, "status": "read_error", "trace_path": str(trace),
                "error": type(exc).__name__}
    events = {}
    raw_step_events = 0
    malformed_lines = 0
    missing_token_steps = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            malformed_lines += 1
            continue
        if not isinstance(event, dict) or event.get("type") != "step_finish":
            continue
        part = event.get("part")
        if not isinstance(part, dict):
            continue
        raw_step_events += 1
        session_id = event.get("sessionID")
        part_id = part.get("id")
        if not isinstance(session_id, str) or not session_id:
            continue
        if not isinstance(part_id, str) or not part_id:
            continue
        tokens = part.get("tokens")
        if not isinstance(tokens, dict):
            missing_token_steps += 1
            continue
        # The event stream can repeat a part while it is being flushed.  The
        # last complete metadata record for a (sessionID, part.id) pair wins.
        events[(session_id, part_id)] = tokens
    usage = {"prompt": 0, "completion": 0, "total": 0,
             "reasoning": 0, "cache_read": 0, "cache_write": 0}
    for tokens in events.values():
        usage["prompt"] += integer(tokens.get("input"))
        usage["completion"] += integer(tokens.get("output"))
        usage["reasoning"] += integer(tokens.get("reasoning"))
        cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
        usage["cache_read"] += integer(cache.get("read"))
        usage["cache_write"] += integer(cache.get("write"))
    usage["total"] = usage["prompt"] + usage["completion"]
    return {
        "task_id": task,
        "status": "available",
        "trace_path": str(trace),
        "trace_bytes": int(stat.st_size),
        "trace_mtime_unix": float(stat.st_mtime),
        "raw_step_events": raw_step_events,
        "unique_step_count": len(events),
        "duplicate_step_events": max(0, raw_step_events - len(events)),
        "missing_token_steps": missing_token_steps,
        "malformed_lines": malformed_lines,
        "usage": usage,
    }

print(json.dumps({
    "schema": "opencode-rlm-active-tail-tokens-v1",
    "observed_unix": time.time(),
    "run_root": str(root),
    "deduplication_key": "sessionID+part.id",
    "usage_definition": "input+output; cache read/write reported separately",
    "tasks": [task_metadata(task) for task in tasks],
}, separators=(",", ":")))
'''


def _records() -> list[dict[str, Any]]:
    payload = read(ARCHIVE / "pilot/records.json")
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        return []
    return [row for row in payload["records"] if isinstance(row, dict)]


def _unique_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one receipt per explicit query index, preserving first-seen order."""
    result: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in rows:
        try:
            index = int(row.get("test_index"))
        except (TypeError, ValueError):
            # A task-level native receipt may omit the query index.  Keep that
            # single row; duplicate index-less retries are not score evidence.
            if row.get("test_index") is not None:
                continue
            if result:
                continue
            result.append(row)
            continue
        if index in seen:
            continue
        seen.add(index)
        result.append(row)
    return result


def _merge_usage(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    return {key: int(left.get(key) or 0) + int(right.get(key) or 0)
            for key in ("prompt", "completion", "total")}


def _empty_tail_usage() -> dict[str, int]:
    return {
        "prompt": 0,
        "completion": 0,
        "total": 0,
        "reasoning": 0,
        "cache_read": 0,
        "cache_write": 0,
    }


def _merge_tail_usage(left: dict[str, int], right: dict[str, Any]) -> dict[str, int]:
    """Merge native step usage without charging cache tokens to ``total``."""
    result = _empty_tail_usage()
    for key in result:
        try:
            result[key] = int(left.get(key) or 0) + int(right.get(key) or 0)
        except (AttributeError, TypeError, ValueError):
            # A malformed optional metadata field makes that field unavailable;
            # it must never turn a missing stream into a fabricated zero.
            result[key] = int(left.get(key) or 0)
    result["total"] = result["prompt"] + result["completion"]
    return result


def _tail_usage_view(value: dict[str, Any] | None) -> dict[str, int] | None:
    """Normalize one remote task projection, or return None when unmeasured."""
    if not isinstance(value, dict) or value.get("status") != "available":
        return None
    usage = value.get("usage")
    if not isinstance(usage, dict):
        return None
    try:
        steps = int(value.get("unique_step_count") or 0)
    except (TypeError, ValueError):
        steps = 0
    if steps <= 0:
        return None
    result = _empty_tail_usage()
    for key in result:
        try:
            result[key] = max(0, int(usage.get(key) or 0))
        except (TypeError, ValueError):
            return None
    result["total"] = result["prompt"] + result["completion"]
    return result


def _active_tail_path() -> Path:
    return CONTROL / ACTIVE_TAIL_FILENAME


def _read_active_tail() -> dict[str, Any]:
    """Read the last compact remote step-finish projection, if available."""
    payload = read(_active_tail_path())
    if not isinstance(payload, dict):
        return {
            "schema": "opencode-rlm-active-tail-tokens-v1",
            "status": "unavailable",
            "reason": "no active-tail observation has been synced",
            "tasks": [],
            "observed_unix": None,
        }
    if payload.get("schema") != "opencode-rlm-active-tail-tokens-v1":
        payload = dict(payload)
        payload["status"] = "unavailable"
        payload["reason"] = "unsupported active-tail schema"
        payload["tasks"] = []
    payload.setdefault("tasks", [])
    payload.setdefault("observed_unix", None)
    payload.setdefault("status", "available")
    return payload


def _write_active_tail(payload: dict[str, Any]) -> None:
    destination = _active_tail_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def _active_task_ids() -> list[str]:
    """Select only tasks without complete local query coverage.

    The remote extractor still checks the exact ``.sandbox/opencode.raw.stdout``
    path and reports missing traces.  Completed task IDs are excluded before
    SSH, so a just-finished task cannot be charged both from its final record
    and its native stream tail.
    """
    plan = read(CONTROL / "bundle/PLAN.json") or {}
    challenges = read(CONTROL / "bundle/challenges.json") or {}
    task_ids = [str(task_id) for task_id in (plan.get("task_ids") or list(challenges))]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _records():
        task_id = str(row.get("task_id") or "")
        if task_id:
            grouped.setdefault(task_id, []).append(row)
    candidates: list[str] = []
    for task_id in task_ids:
        task = challenges.get(task_id) if isinstance(challenges, dict) else {}
        expected = len(task.get("test") or []) if isinstance(task, dict) else 0
        rows = grouped.get(task_id, [])
        if expected > 0 and _expected_indices(rows, expected) == set(range(expected)):
            continue
        if _TASK_ID_RE.fullmatch(task_id):
            candidates.append(task_id)
    return candidates


def _sync_active_tail() -> None:
    """Pull numeric step_finish metadata for incomplete tasks only.

    This is a read-only SSH probe.  The remote helper reads the exact native
    raw stream but returns no prompts, tool data, reasoning, source, grids, or
    labels.  An unavailable probe is published explicitly and leaves token
    fields unavailable rather than reusing a stale zero.
    """
    task_ids = _active_task_ids()
    host_root = REMOTE.rstrip("/")
    if ":" not in host_root:
        _write_active_tail({
            "schema": "opencode-rlm-active-tail-tokens-v1",
            "status": "unavailable",
            "reason": "remote path has no SSH host",
            "observed_unix": time.time(),
            "requested_task_ids": task_ids,
            "tasks": [],
        })
        return
    host, remote_root = host_root.split(":", 1)
    if not task_ids:
        _write_active_tail({
            "schema": "opencode-rlm-active-tail-tokens-v1",
            "status": "no_incomplete_tasks",
            "reason": "all locally synchronized tasks have complete query coverage",
            "observed_unix": time.time(),
            "requested_task_ids": [],
            "tasks": [],
            "deduplication_key": "sessionID+part.id",
            "usage_definition": "input+output; cache read/write reported separately",
        })
        return
    command = shlex.split(SSH_OPTIONS) + [host, "python3", "-", remote_root, *task_ids]
    try:
        result = subprocess.run(
            command,
            input=_ACTIVE_TAIL_REMOTE_SCRIPT.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        payload = json.loads(result.stdout.decode("utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != "opencode-rlm-active-tail-tokens-v1":
            raise ValueError("remote active-tail extractor returned an invalid schema")
        payload["status"] = "available"
        payload["requested_task_ids"] = task_ids
        payload["synced_unix"] = time.time()
        _write_active_tail(payload)
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        _write_active_tail({
            "schema": "opencode-rlm-active-tail-tokens-v1",
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
            "observed_unix": time.time(),
            "requested_task_ids": task_ids,
            "tasks": [],
            "deduplication_key": "sessionID+part.id",
            "usage_definition": "input+output; cache read/write reported separately",
        })


def _task_usage(rows: list[dict[str, Any]], task_id: str) -> tuple[dict[str, int], dict[str, int], bool, dict[str, Any]]:
    """Return measured root/helper usage plus helper journal diagnostics."""
    unique_rows = _unique_rows(rows)
    root = {"prompt": 0, "completion": 0, "total": 0}
    helper = {"prompt": 0, "completion": 0, "total": 0}
    incomplete = False
    final_names: Counter[str] = Counter()
    record_rlm: dict[str, Any] = {}
    # A grouped native evaluator emits one record per query, but copies the
    # same task-level solver/helper stages (and their usage) into each row.
    # Deduplicate by the complete serialized stage receipt while retaining all
    # rows for query coverage and scoring.  This does not collapse genuinely
    # different stages whose outputs or usage differ.
    seen_stage_keys: set[str] = set()
    for row in unique_rows:
        stages = [stage for stage in (row.get("stages") or [])
                  if isinstance(stage, dict)]
        novel_stages = []
        for stage in stages:
            try:
                stage_key = json.dumps(stage, sort_keys=True, separators=(",", ":"))
            except (TypeError, ValueError):
                stage_key = repr(stage)
            if stage_key in seen_stage_keys:
                continue
            seen_stage_keys.add(stage_key)
            novel_stages.append(stage)
        if stages:
            row_root, row_helper, row_incomplete = _token_totals({"stages": novel_stages})
        else:
            # Records without stage receipts are uncommon.  Keep their direct
            # usage visible per query because there is no safe identity with
            # which to infer that those records shared a generation.
            row_root, row_helper, row_incomplete = _token_totals(row)
        root = _merge_usage(root, row_root)
        helper = _merge_usage(helper, row_helper)
        incomplete = incomplete or row_incomplete
        if isinstance(row.get("rlm"), dict):
            record_rlm.update(row["rlm"])
        for stage in novel_stages:
            if isinstance(stage, dict) and stage.get("depth") == 1:
                name = str(stage.get("name") or "")
                if name:
                    final_names[name] += 1

    journal = _helper_journal(task_id, ARCHIVE)
    consumed: Counter[str] = Counter()
    extra_calls: list[dict[str, Any]] = []
    for call in journal.get("calls") or []:
        name = str(call.get("name") or "")
        if consumed[name] < final_names[name]:
            consumed[name] += 1
        else:
            extra_calls.append(call)
    for call in extra_calls:
        if call.get("usage_incomplete"):
            incomplete = True
        else:
            helper = _merge_usage(helper, call.get("tokens") or {})
    if int(record_rlm.get("helper_usage_incomplete") or 0) > 0:
        incomplete = True
    final_calls = sum(final_names.values())
    observed_calls = int(journal.get("calls_observed") or 0)
    calls = max(final_calls, observed_calls, int(record_rlm.get("helper_calls") or 0))
    if calls and not final_names and not journal.get("calls"):
        incomplete = True
    available = not incomplete and (calls == 0 or bool(final_names) or bool(extra_calls))
    helper_view = helper if available else {"prompt": None, "completion": None, "total": None}
    status_counts = {str(call.get("status")) for call in journal.get("calls") or []
                     if isinstance(call, dict)}
    if "running" in status_counts:
        helper_status = "running"
    elif "unknown" in status_counts:
        helper_status = "unknown"
    elif "timed_out" in status_counts:
        helper_status = "timed_out"
    elif "failed" in status_counts:
        helper_status = "failed"
    elif "complete" in status_counts:
        helper_status = "complete"
    elif calls:
        helper_status = "unknown" if incomplete else "complete"
    else:
        helper_status = "none"
    return root, helper_view, incomplete, {
        "calls": calls,
        "calls_final": final_calls,
        "calls_observed": observed_calls,
        "active_calls": int(journal.get("active_calls") or 0),
        "timed_out_calls": int(journal.get("timed_out_calls") or 0),
        "failed_calls": int(journal.get("failed_calls") or 0),
        "status": helper_status,
        "journal": journal,
        "measured_tokens": helper,
    }


def _task_guesses(task_id: str, rows: list[dict[str, Any]], submission: dict[str, Any], expected_count: int) -> list[dict[str, Any]]:
    candidate = submission.get(task_id) if isinstance(submission, dict) else None
    if isinstance(candidate, list) and len(candidate) == expected_count and all(isinstance(item, dict) for item in candidate):
        return candidate
    return _aggregate_submission(_unique_rows(rows), expected_count)


def _started_unix() -> float | None:
    for path in (ARCHIVE / "GLOBAL_STARTED_UNIX", ARCHIVE / "STARTED_UNIX"):
        try:
            return float(path.read_text().strip())
        except (OSError, ValueError):
            continue
    return None


def _elapsed(clock: dict[str, Any], status: str) -> tuple[float | None, str]:
    for key in ("startup_inclusive_elapsed_seconds", "wall_seconds_startup_inclusive", "elapsed_seconds"):
        value = clock.get(key)
        if value is not None:
            try:
                return float(value), "run receipt"
            except (TypeError, ValueError):
                pass
    started = _started_unix()
    if started is not None and status in {"queued", "running"} and started <= time.time():
        return time.time() - started, "workstation clock since GLOBAL_STARTED_UNIX"
    return None, "unavailable until the run receipt is synced"


def _challenge_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _publish_prediction_checkpoint() -> dict[str, Any] | None:
    """Capture one coherent candidate and score it locally on the full panel.

    This is intentionally called by the observer after rsync.  It does not
    write to the remote run or include evaluation solutions in any generation
    request.  A candidate is published only when the evaluator's records and
    submission agree and both files remain stable during the read.
    """
    global _LAST_SUBMISSION_FILE_MARK
    submission_path = ARCHIVE / "pilot/submission.json"
    try:
        stat = submission_path.stat()
        file_mark = (int(stat.st_ino), int(stat.st_size), int(stat.st_mtime_ns))
    except OSError:
        return None
    # Records are already read once by snapshot().  Avoid another large
    # records parse on every 30-second observation when the candidate file has
    # not changed; a new submission is the only event that can create a new
    # content-addressed checkpoint.
    if file_mark == _LAST_SUBMISSION_FILE_MARK:
        return None
    candidate = coherent_candidate(submission_path, ARCHIVE / "pilot/records.json")
    if candidate is None:
        return None
    plan = read(CONTROL / "bundle/PLAN.json") or {}
    challenges = read(CONTROL / "bundle/challenges.json") or {}
    task_ids = [str(task_id) for task_id in
                (plan.get("task_ids") or list(challenges))]
    solutions = read(ROOT / "data/arc-agi-2_evaluation_solutions.json") or {}
    score = score_candidate(candidate["submission"], task_ids, challenges,
                            solutions, candidate["records"])
    receipt = publish_checkpoint(ARCHIVE / "prediction_checkpoints", candidate,
                                score, _started_unix())
    _LAST_SUBMISSION_FILE_MARK = file_mark
    return receipt


def _user_requested_stop_evidence(
    control: Path | None = None,
    archive: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any] | None:
    """Return a stop receipt only after an actual generation terminal marker.

    ``COMPLETED`` is deliberately ignored here: the full120 shell wrapper
    writes it for a SIGTERM exit as part of normal cleanup.  Requiring both
    ``TERMINAL`` and a parsed ``GENERATION_EXIT_CODE`` prevents a request file
    alone, or a stale status snapshot, from changing a live dashboard.
    """
    run_id = run_id or str(getattr(Path(archive or ARCHIVE), "name", ""))
    if run_id != FULL120_USER_STOP_RUN_ID:
        return None
    roots: list[Path] = []
    for value in (control or CONTROL, archive or ARCHIVE):
        path = Path(value)
        if path not in roots:
            roots.append(path)
    receipt = None
    receipt_path = None
    for root in roots:
        candidate_path = root / "USER_REQUESTED_STOP.json"
        candidate = read(candidate_path)
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("run_id") or run_id) != run_id:
            continue
        if candidate.get("do_not_treat_as_full_completion") is not True:
            continue
        receipt, receipt_path = candidate, candidate_path
        break
    if receipt is None:
        return None

    terminal_path = next((root / "TERMINAL" for root in roots
                          if (root / "TERMINAL").is_file()), None)
    exit_path = next((root / "GENERATION_EXIT_CODE" for root in roots
                      if (root / "GENERATION_EXIT_CODE").is_file()), None)
    if terminal_path is None or exit_path is None:
        return None
    try:
        generation_exit_code = int(exit_path.read_text(encoding="utf-8").strip())
    except (OSError, TypeError, ValueError):
        return None
    return {
        "receipt": receipt,
        "receipt_path": str(receipt_path),
        "terminal_path": str(terminal_path),
        "exit_path": str(exit_path),
        "generation_exit_code": generation_exit_code,
    }


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def apply_user_requested_stop(
    payload: dict[str, Any],
    *,
    control: Path | None = None,
    archive: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Override the full120 lifecycle after a verified user stop.

    The newest immutable checkpoint at or before the stop is the banked
    prediction/score boundary.  Rows completed only while the SIGTERM was
    draining remain explicitly incomplete, even when the shell wrapper also
    wrote ``COMPLETED``.  This function is run-scoped and label-free; it does
    not recompute scores or inspect query solutions.
    """
    if not isinstance(payload, dict):
        return payload
    evidence = _user_requested_stop_evidence(control, archive, run_id)
    if evidence is None:
        return payload
    result = dict(payload)
    receipt = evidence["receipt"]
    interrupted = {
        str(value) for value in (receipt.get("interrupted_task_ids") or [])
        if isinstance(value, str) and value
    }
    try:
        requested_unix = float(receipt.get("requested_unix"))
    except (TypeError, ValueError):
        requested_unix = None

    # Never let a post-stop observer pass become the banked score.  The
    # checkpoint receipts are immutable and carry the full 120-task
    # denominator even when only 117 tasks were complete.
    checkpoints = result.get("prediction_checkpoints")
    checkpoints = checkpoints if isinstance(checkpoints, dict) else {}
    curve = [item for item in (checkpoints.get("curve") or [])
             if isinstance(item, dict)]
    if requested_unix is not None:
        curve = [item for item in curve
                 if _safe_float(item.get("observed_unix")) is not None
                 and _safe_float(item.get("observed_unix")) <= requested_unix]
    curve.sort(key=lambda item: (_safe_float(item.get("observed_unix")) or 0.0,
                                str(item.get("checkpoint_id") or "")))
    banked_checkpoint = curve[-1] if curve else None
    if curve:
        result["prediction_checkpoints"] = {
            **checkpoints, "count": len(curve), "curve": curve,
            "latest": banked_checkpoint,
        }

    def number(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    expected_tasks = number(result.get("expected_tasks")) or 120
    completed_before_stop = number(
        (banked_checkpoint or {}).get("completed_tasks")
    )
    if completed_before_stop is None:
        completed_before_stop = number(receipt.get("completed_before_stop"))
    if completed_before_stop is None:
        completed_before_stop = sum(
            1 for row in (result.get("rows") or [])
            if isinstance(row, dict)
            and str(row.get("task_id") or "") not in interrupted
            and row.get("status") == "complete"
        )
    completed_before_stop = max(0, min(expected_tasks, completed_before_stop))
    completed_queries = number((banked_checkpoint or {}).get("completed_queries"))
    if completed_queries is None:
        completed_queries = number(receipt.get("completed_queries_before_stop"))
    if completed_queries is None:
        completed_queries = sum(
            int(row.get("completed_queries") or 0)
            for row in (result.get("rows") or [])
            if isinstance(row, dict)
            and str(row.get("task_id") or "") not in interrupted
            and row.get("status") == "complete"
        )

    banked_top1 = (banked_checkpoint or {}).get("full_denominator_top1_points")
    banked_top2 = (banked_checkpoint or {}).get("full_denominator_top2_points")
    if banked_top1 is None:
        banked_top1 = result.get("full_denominator_top1_points")
    if banked_top2 is None:
        banked_top2 = result.get("full_denominator_top2_points")

    checkpoint_scores = {
        str(item.get("task_id")): item for item in
        ((banked_checkpoint or {}).get("task_scores") or [])
        if isinstance(item, dict) and item.get("task_id")
    }
    has_checkpoint_rows = bool(checkpoint_scores)
    rows = []
    for raw_row in result.get("rows") or []:
        if not isinstance(raw_row, dict):
            continue
        row = dict(raw_row)
        task_id = str(row.get("task_id") or "")
        checkpoint_row = checkpoint_scores.get(task_id)
        checkpoint_complete = (
            isinstance(checkpoint_row, dict)
            and checkpoint_row.get("status") == "complete"
        )
        should_interrupt = task_id in interrupted or (
            has_checkpoint_rows
            and row.get("status") == "complete"
            and not checkpoint_complete
        )
        if should_interrupt:
            row.update({
                "status": "user_stopped_interrupted" if task_id in interrupted
                         else "user_stopped_incomplete",
                "complete": False,
                "completed_queries": 0,
                "official_top1_points": None,
                "official_top2_points": None,
                "top1": None,
                "top2": None,
                "prediction_available": False,
                "user_stop_interrupted": task_id in interrupted,
            })
        rows.append(row)

    result.update({
        "status": "user_stopped_partial",
        "state": {"name": "user_stopped_partial", "active": False, "final": False},
        "terminal_status": "user_stopped_partial",
        "user_requested_stop": True,
        "user_stop_receipt": {
            "schema": receipt.get("schema"),
            "reason": receipt.get("reason"),
            "authorized_by": receipt.get("authorized_by"),
            "requested_unix": receipt.get("requested_unix"),
            "signal": receipt.get("signal"),
            "interrupted_task_ids": sorted(interrupted),
            "generation_exit_code": evidence["generation_exit_code"],
            "receipt_path": evidence["receipt_path"],
            "terminal_path": evidence["terminal_path"],
        },
        "generation_exit_code": evidence["generation_exit_code"],
        "completed_tasks": completed_before_stop,
        "complete": completed_before_stop,
        "completed_queries": completed_queries,
        "official_top1_points": None,
        "official_top2_points": None,
        "completed_official_top1_points": banked_top1,
        "completed_official_top2_points": banked_top2,
        "full_denominator_top1_points": banked_top1,
        "full_denominator_top2_points": banked_top2,
        "full_denominator_top1_rate": (
            banked_top1 / expected_tasks if isinstance(banked_top1, (int, float)) else None
        ),
        "full_denominator_top2_rate": (
            banked_top2 / expected_tasks if isinstance(banked_top2, (int, float)) else None
        ),
        "banked_official_top1_points": banked_top1,
        "banked_official_top2_points": banked_top2,
        "score_status": "banked_user_requested_stop",
        "score_is_final": False,
        "rows": rows,
        "warning": (
            f"User requested stop after {completed_before_stop}/{expected_tasks} tasks. "
            f"The runner exited with GENERATION_EXIT_CODE={evidence['generation_exit_code']}; "
            "the run is partial, not a natural full completion. Banked scores use the full denominator."
        ),
        "provenance": str(result.get("provenance") or "") +
        " USER-REQUESTED STOP: terminal evidence is present; this is a partial run and "
        "the interrupted tasks are not counted as naturally completed.",
    })
    observation = dict(result.get("observation") or {})
    observation.update({
        "terminal_marker": True,
        "completed_marker": bool((Path(archive or ARCHIVE) / "COMPLETED").exists()),
        "user_requested_stop": True,
        "natural_completion": False,
        "interrupted_task_ids": sorted(interrupted),
    })
    result["observation"] = observation
    source = dict(result.get("source") or {})
    source["user_stop_receipt_path"] = evidence["receipt_path"]
    source["user_stop_terminal_path"] = evidence["terminal_path"]
    source["user_stop_snapshot_boundary"] = (
        "latest immutable host checkpoint observed at or before USER_REQUESTED_STOP"
    )
    result["source"] = source
    return result


def _root_usage_incomplete(rows):
    """Completed-step accounting cannot certify a forcibly stopped generation."""
    for row in rows:
        for stage in row.get('stages') or []:
            if not isinstance(stage, dict) or stage.get('depth') == 1:
                continue
            result = stage.get('model_result') or {}
            raw_segments = result.get('segments')
            segments = [result] + ([x for x in raw_segments if isinstance(x, dict)]
                                   if isinstance(raw_segments, list) else [])
            for item in segments:
                accounting = item.get('usage_accounting') or result.get('usage_accounting') or {}
                interrupted = (item.get('timed_out') or item.get('stopped_after_artifact')
                               or item.get('stopped_after_step_cap') or item.get('stopped_after_unmodified_step_cap')
                               or item.get('error'))
                if interrupted and accounting.get('interrupted_generation_tokens_included') is not True:
                    return True
    return False


def snapshot() -> dict[str, Any]:
    plan = read(CONTROL / "bundle/PLAN.json") or {}
    challenge_path = CONTROL / "bundle/challenges.json"
    challenges = read(challenge_path) or {}
    task_ids = [str(task_id) for task_id in (plan.get("task_ids") or list(challenges))]
    records = _records()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        task_id = str(row.get("task_id") or "")
        if task_id:
            grouped.setdefault(task_id, []).append(row)
    submission = read(ARCHIVE / "pilot/submission.json") or {}
    solutions = read(ROOT / "data/arc-agi-2_evaluation_solutions.json") or {}
    started_marker = (ARCHIVE / "STARTED").exists()
    terminal_marker = (ARCHIVE / "TERMINAL").exists()
    completed_marker = (ARCHIVE / "COMPLETED").exists()
    task_rows: list[dict[str, Any]] = []
    total_root = {"prompt": 0, "completion": 0, "total": 0}
    total_helper = {"prompt": 0, "completion": 0, "total": 0}
    helper_calls = helper_observed = helper_active = helper_timed_out = helper_failed = 0
    helper_incomplete_any = False
    root_incomplete_any = False
    completed_tasks = completed_queries = 0
    official_top1_completed = official_top2_completed = 0.0
    active_tail = _read_active_tail()
    active_tail_by_task = {
        str(item.get("task_id")): item
        for item in (active_tail.get("tasks") or [])
        if isinstance(item, dict) and item.get("task_id")
    }
    active_tail_root = _empty_tail_usage()
    completed_root = {"prompt": 0, "completion": 0, "total": 0}
    completed_helper = {"prompt": 0, "completion": 0, "total": 0}
    unfinished_record_root = {"prompt": 0, "completion": 0, "total": 0}
    active_tail_task_ids: list[str] = []
    for task_id in task_ids:
        task = challenges.get(task_id) if isinstance(challenges, dict) else {}
        task = task if isinstance(task, dict) else {}
        expected = len(task.get("test") or [])
        rows = grouped.get(task_id, [])
        explicit = _expected_indices(rows, expected)
        complete = expected > 0 and explicit == set(range(expected))
        root_tokens, helper_tokens, usage_incomplete, helper = _task_usage(rows, task_id)
        record_root_tokens = dict(root_tokens)
        root_incomplete = not complete or _root_usage_incomplete(rows)
        measured_helper = helper.get("measured_tokens") or {"prompt": 0, "completion": 0, "total": 0}
        tail_item = active_tail_by_task.get(task_id)
        tail_usage = _tail_usage_view(tail_item)
        if complete:
            # Once a task has complete query coverage, its final record is the
            # authority.  The native stream remains on disk for audit, but its
            # overlapping step_finish metadata must not be charged again.
            completed_root = _merge_usage(completed_root, record_root_tokens)
            completed_helper = _merge_usage(completed_helper, measured_helper)
            root_source = "completed_record" if any(
                int(value or 0) for value in record_root_tokens.values()
            ) else "completed_record_unavailable"
            if not any(int(value or 0) for value in record_root_tokens.values()):
                root_tokens = {"prompt": None, "completion": None, "total": None}
        else:
            if tail_usage is not None:
                # A partial record and the native stream may describe the
                # same root session.  Their identities are not shared, so do
                # not add them.  Prefer the larger measured view as the
                # conservative lower-bound projection and charge it to only
                # one subtotal.  Final complete records still always win.
                record_total = int(record_root_tokens.get("total") or 0)
                tail_total = int(tail_usage.get("total") or 0)
                if tail_total >= record_total:
                    root_tokens = _merge_usage({"prompt": 0, "completion": 0, "total": 0}, tail_usage)
                    active_tail_root = _merge_tail_usage(active_tail_root, tail_usage)
                    active_tail_task_ids.append(task_id)
                    root_source = (
                        "active_step_finish_preferred_overlapping_record"
                        if record_total else "active_step_finish"
                    )
                else:
                    root_tokens = record_root_tokens
                    unfinished_record_root = _merge_usage(unfinished_record_root, record_root_tokens)
                    root_source = "partial_record_preferred_overlapping_tail"
            elif any(int(value or 0) for value in root_tokens.values()):
                unfinished_record_root = _merge_usage(unfinished_record_root, record_root_tokens)
                root_source = "partial_record_lower_bound"
            else:
                # Zero is a valid measured count only when a native step was
                # actually observed.  Empty/incomplete rows have no measured
                # token value and are rendered as unavailable instead.
                root_tokens = {"prompt": None, "completion": None, "total": None}
                root_source = "unavailable"
        root_incomplete_any = root_incomplete_any or root_incomplete
        if any(value is not None and int(value or 0) for value in root_tokens.values()):
            total_root = _merge_usage(total_root, root_tokens)
        total_helper = _merge_usage(total_helper, measured_helper)
        helper_calls += int(helper.get("calls") or 0)
        helper_observed += int(helper.get("calls_observed") or 0)
        helper_active += int(helper.get("active_calls") or 0)
        helper_timed_out += int(helper.get("timed_out_calls") or 0)
        helper_failed += int(helper.get("failed_calls") or 0)
        helper_incomplete_any = helper_incomplete_any or usage_incomplete
        guesses = _task_guesses(task_id, rows, submission, expected) if expected else []
        top1 = top2 = None
        if complete and task_id in solutions:
            try:
                top1 = task_points(guesses, solutions[task_id], 1)
                top2 = task_points(guesses, solutions[task_id], 2)
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                top1 = top2 = None
        if complete and top1 is not None and top2 is not None:
            completed_tasks += 1
            completed_queries += expected
            official_top1_completed += float(top1)
            official_top2_completed += float(top2)
        row = rows[0] if rows else {}
        admission = _task_admission(task_id, ARCHIVE)
        if rows and "record" not in admission["evidence"]:
            admission["evidence"].append("record")
            admission["admitted"] = True
        task_status = (
            "complete" if complete else
            "unfinished" if terminal_marker else
            "running" if admission["admitted"] else "queued"
        )
        task_rows.append({
            "task_id": task_id,
            "status": task_status,
            "admitted": bool(admission["admitted"]),
            "admission_evidence": list(admission["evidence"]),
            "complete": complete,
            "query_count": expected,
            "completed_queries": len(explicit),
            "official_top1_points": top1,
            "official_top2_points": top2,
            "top1": top1,
            "top2": top2,
            "prediction_available": bool(guesses),
            "root_tokens": root_tokens,
            "root_tokens_available": all(value is not None for value in root_tokens.values()),
            "root_tokens_source": root_source,
            "active_tail_tokens": tail_usage,
            "active_tail_step_count": int((tail_item or {}).get("unique_step_count") or 0),
            "active_tail_observed_unix": (tail_item or {}).get("trace_mtime_unix") if tail_item else None,
            "root_usage_incomplete": root_incomplete,
            "helper_tokens": helper_tokens,
            "helper_tokens_measured": measured_helper,
            "helper_tokens_available": helper["status"] not in {"running", "unknown", "timed_out", "failed"} and not usage_incomplete,
            "helper_usage_incomplete": usage_incomplete,
            "helper_calls": int(helper.get("calls") or 0),
            "helper_calls_final": int(helper.get("calls_final") or 0),
            "helper_calls_observed": int(helper.get("calls_observed") or 0),
            "helper_active_calls": int(helper.get("active_calls") or 0),
            "helper_timed_out_calls": int(helper.get("timed_out_calls") or 0),
            "helper_failed_calls": int(helper.get("failed_calls") or 0),
            "helper_status": helper.get("status"),
            "helper_journal": helper.get("journal"),
            "seconds": row.get("seconds") if isinstance(row, dict) else None,
            "reasoning_characters": len(row.get("reasoning") or "") if isinstance(row, dict) else 0,
            "training_ok": row.get("training_ok_final", row.get("training_ok")) if isinstance(row, dict) else None,
            **source_delivery_state(row),
        })

    all_complete = bool(task_ids) and completed_tasks == len(task_ids)
    if completed_marker and all_complete:
        run_status = "complete"
    elif terminal_marker:
        run_status = "unfinished" if completed_tasks else "failed"
    elif started_marker:
        run_status = "running"
    elif (ARCHIVE / "QUEUED").exists() or plan:
        run_status = "queued"
    else:
        run_status = "unavailable"
    clock = read(ARCHIVE / "CLOCK.json") or {}
    elapsed, elapsed_basis = _elapsed(clock, run_status)
    measured_total = total_root["total"] + total_helper["total"]
    completed_subtotal = {
        key: completed_root[key] + completed_helper[key]
        for key in ("prompt", "completion", "total")
    }
    active_tail_subtotal = {
        key: active_tail_root[key]
        for key in ("prompt", "completion", "total", "cache_read", "cache_write")
    }
    unfinished_record_subtotal = {
        key: unfinished_record_root[key]
        for key in ("prompt", "completion", "total")
    }
    tokens_available = bool(any(total_root.values()) or any(total_helper.values()))
    active_tail_available = bool(active_tail_task_ids)
    admitted_tasks = sum(1 for row in task_rows if row.get("admitted"))
    root_tokens_measured = bool(any(total_root.values()))
    helper_tokens_measured = bool(any(total_helper.values()))
    completed_per_task = (
        completed_subtotal["total"] / completed_tasks if completed_tasks else None
    )
    admitted_lower_bound_per_task = (
        measured_total / admitted_tasks if admitted_tasks and tokens_available else None
    )
    active_tail_items = {
        str(item.get("task_id")): item
        for item in (active_tail.get("tasks") or [])
        if isinstance(item, dict) and item.get("task_id")
    }
    requested_tail_ids = [
        str(task_id) for task_id in (active_tail.get("requested_task_ids") or [])
    ]
    missing_tail_ids = [
        task_id for task_id in requested_tail_ids
        if active_tail_items.get(task_id, {}).get("status") != "available"
    ]
    tokens = {
        "available": tokens_available,
        "exact": not (helper_incomplete_any or root_incomplete_any),
        "incomplete": helper_incomplete_any or root_incomplete_any,
        "root_usage_incomplete": root_incomplete_any,
        "usage_basis": (
            "Completed task record usage plus deduplicated native step_finish metadata for "
            "incomplete tasks; active streams are lower bounds. Native total=input+output; "
            "cache read/write are reported separately."
        ),
        "prompt": total_root["prompt"] + total_helper["prompt"] if tokens_available else None,
        "completion": total_root["completion"] + total_helper["completion"] if tokens_available else None,
        "total": measured_total if tokens_available else None,
        "root_prompt": total_root["prompt"] if root_tokens_measured else None,
        "root_completion": total_root["completion"] if root_tokens_measured else None,
        "helper_prompt": total_helper["prompt"] if helper_tokens_measured and not helper_incomplete_any else None,
        "helper_completion": total_helper["completion"] if helper_tokens_measured and not helper_incomplete_any else None,
        "helper_calls": helper_calls,
        "helper_calls_observed": helper_observed,
        "helper_active_calls": helper_active,
        "helper_calls_timed_out": helper_timed_out,
        "helper_failed_calls": helper_failed,
        "completed_subtotal": completed_subtotal,
        "unfinished_record_subtotal": unfinished_record_subtotal,
        "active_tail_subtotal": active_tail_subtotal,
        "active_tail_available": active_tail_available,
        "active_tail_task_ids": active_tail_task_ids,
        "active_tail": {
            "status": active_tail.get("status"),
            "observed_unix": active_tail.get("observed_unix"),
            "synced_unix": active_tail.get("synced_unix"),
            "asof_basis": "remote extractor observation time; trace mtime is per task",
            "requested_task_count": len(active_tail.get("requested_task_ids") or []),
            "trace_tasks_available": sum(
                1 for item in (active_tail.get("tasks") or [])
                if isinstance(item, dict) and item.get("status") == "available"
            ),
            "trace_tasks_with_usage": len(active_tail_task_ids),
            "trace_tasks_without_usage": [
                str(item.get("task_id")) for item in (active_tail.get("tasks") or [])
                if isinstance(item, dict)
                and item.get("status") == "available"
                and str(item.get("task_id")) not in active_tail_task_ids
            ],
            "missing_or_unavailable_tasks": missing_tail_ids,
            "incomplete": True if active_tail_available or active_tail.get("status") != "no_incomplete_tasks" else False,
            "deduplication_key": active_tail.get("deduplication_key", "sessionID+part.id"),
            "usage_definition": active_tail.get(
                "usage_definition", "input+output; cache read/write reported separately"
            ),
            "reason": active_tail.get("reason"),
        },
    }
    source_hash = _challenge_sha256(challenge_path)
    public_hash = plan.get("public_panel_challenges_sha256") or source_hash
    checkpoints = checkpoint_curve(ARCHIVE / "prediction_checkpoints")
    latest_checkpoint = checkpoints.get("latest") or {}
    result = {
        "schema_version": "opencode-rlm-exploratory-random-eval15-dashboard-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "rlmeval",
        "run_id": CONTROL.name,
        "title": "PUBLIC EVALUATION · RLM external context · 27B · random15",
        "scope": "PUBLIC EVALUATION",
        "status": run_status,
        "state": {"name": run_status, "active": run_status in {"queued", "running"},
                  "final": run_status in {"complete", "unfinished", "failed"}},
        "model": plan.get("model"),
        "variant": "Exploratory RLM external context",
        "concurrency": plan.get("concurrency"),
        "expected_tasks": len(task_ids),
        "completed_tasks": completed_tasks,
        "complete": completed_tasks,
        "completed_queries": completed_queries,
        "expected_queries": int(plan.get("query_count") or sum(len((challenges.get(t) or {}).get("test") or []) for t in task_ids)),
        "official_top1_points": official_top1_completed if completed_marker and all_complete else None,
        "official_top2_points": official_top2_completed if completed_marker and all_complete else None,
        "completed_official_top1_points": official_top1_completed,
        "completed_official_top2_points": official_top2_completed,
        # Full-denominator scores come from the latest immutable host-side
        # candidate checkpoint.  Keep the legacy completed_* projection above
        # for compatibility with existing dashboard consumers.
        "full_denominator_top1_points": latest_checkpoint.get("full_denominator_top1_points"),
        "full_denominator_top2_points": latest_checkpoint.get("full_denominator_top2_points"),
        "full_denominator_top1_rate": latest_checkpoint.get("full_denominator_top1_rate"),
        "full_denominator_top2_rate": latest_checkpoint.get("full_denominator_top2_rate"),
        "prediction_checkpoints": checkpoints,
        "tokens": tokens,
        "total_tokens": measured_total if tokens_available else None,
        # This denominator intentionally excludes unfinished active-tail work.
        # The aggregate live total above is useful for throughput accounting,
        # but must not be mislabeled as per-completed-task usage.
        "tokens_per_completed_task": completed_per_task,
        "tokens_per_completed_task_lower_bound": completed_per_task if completed_tasks else None,
        "tokens_per_admitted_task_lower_bound": admitted_lower_bound_per_task,
        "tokens_per_admitted_task_denominator": admitted_tasks,
        "active_tail_tokens": active_tail_subtotal,
        "active_tail_token_tasks": active_tail_task_ids,
        "active_tail_token_asof_unix": active_tail.get("observed_unix"),
        "helper_calls": helper_calls,
        "helper_calls_observed": helper_observed,
        "helper_active_calls": helper_active,
        "helper_calls_timed_out": helper_timed_out,
        "helper_failed_calls": helper_failed,
        "helper_usage_incomplete": helper_incomplete_any,
        "stage_seconds": plan.get("stage_seconds"),
        "analysis_seconds": plan.get("analysis_seconds"),
        "delivery_reserve_seconds": plan.get("delivery_reserve_seconds"),
        "helper_max_tokens": (plan.get("rlm") or {}).get("helper_max_tokens"),
        "helper_timeout_seconds": (plan.get("rlm") or {}).get("helper_timeout_seconds"),
        "max_depth": (plan.get("rlm") or {}).get("max_depth"),
        "max_calls": (plan.get("rlm") or {}).get("max_helper_calls_per_task"),
        "clock": clock,
        "wall_seconds_startup_inclusive": elapsed,
        "wall_time_basis": elapsed_basis,
        "rows": task_rows,
        "source": {
            "kind": "arc2_public_evaluation",
            "task_count": len(task_ids),
            "query_count": int(plan.get("query_count") or sum(len((challenges.get(t) or {}).get("test") or []) for t in task_ids)),
            "task_ids": task_ids,
            "challenge_path": str(challenge_path),
            "challenge_sha256": public_hash,
            "challenge_sha256_actual_local": source_hash,
            "source_sha256": plan.get("source_sha256"),
            "selection": plan.get("selection"),
            "query_outputs_on_remote": plan.get("query_outputs_on_remote"),
            "query_labels_used_only_host_side": True,
            "solutions_in_generation_bundle": False,
            "archive_root": str(ARCHIVE),
            "remote_run_root": REMOTE.split(":", 1)[1].rstrip("/") if ":" in REMOTE else REMOTE,
        },
        "provenance": (
            "PUBLIC EVALUATION · uniform random15 from the 105 public-evaluation IDs remaining after the prior smallest15; "
            "23 queries; exploratory RLM external-context run on the GH200. Generation uses no query labels or query outputs; "
            "official-equivalent top-1/top-2 points are computed only on this workstation. This exploratory run is not promoted "
            "and does not by itself meet the speed/accuracy goal."
        ),
        "training_only": False,
        "labels_used_only_host_side": True,
        "exploratory": True,
        "promotion_status": "not_promoted",
        "observation": {"started_marker": started_marker, "terminal_marker": terminal_marker,
                        "completed_marker": completed_marker, "records_available": len(records)},
    }
    return apply_user_requested_stop(result)


def write_snapshot(payload: dict[str, Any]) -> None:
    destination = CONTROL / "LIVE_STATUS.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def _sync(*, final: bool = False) -> None:
    command = ["rsync", "-a", "--timeout=30", "-e", SSH_OPTIONS,
               "--exclude=scratch/", "--exclude=http_capture/"]
    subprocess.run(command + [REMOTE, str(ARCHIVE) + "/"], check=True, timeout=120)
    journal_command = [
        "rsync", "-a", "--prune-empty-dirs", "--timeout=30", "-e", SSH_OPTIONS,
        "--include=pilot/", "--include=pilot/scratch/",
        "--include=pilot/scratch/scratch_*/",
        "--include=pilot/scratch/scratch_*/rlm_calls.jsonl",
        "--include=pilot/scratch/scratch_*/training_repl_journal.jsonl",
        "--exclude=*",
    ]
    subprocess.run(journal_command + [REMOTE, str(ARCHIVE) + "/"], check=True, timeout=120)
    # Keep the native stream itself out of the archive.  The remote extractor
    # returns only bounded numeric step_finish metadata for locally incomplete
    # task IDs, which is enough to project live token lower bounds without
    # copying prompts, tool output, or reasoning text.
    _sync_active_tail()


def main() -> None:
    if not Path("/media/jcole75/8T").is_mount():
        raise RuntimeError("8T is not mounted")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + OBSERVATION_SECONDS
    while time.monotonic() < deadline:
        try:
            _sync()
            _publish_prediction_checkpoint()
            payload = snapshot()
            write_snapshot(payload)
            print(json.dumps({"time": payload["generated_utc"], "status": payload["status"],
                              "complete": payload["completed_tasks"], "expected": payload["expected_tasks"]}), flush=True)
            if payload["observation"]["terminal_marker"]:
                _sync(final=True)
                _publish_prediction_checkpoint()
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
