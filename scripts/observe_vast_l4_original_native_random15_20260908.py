#!/usr/bin/env python3
"""Read-only observer for the corrected Vast 4xL4 native-tools control.

The managed summary observer calls :func:`sync_once` when an explicit native
``PLAN.json`` registration exists.  This module never sends labels, scores, or
query outputs to Vast.  It synchronizes durable label-free records, publishes
immutable host-side prediction checkpoints, and projects the latest checkpoint
plus task progress to ``LIVE_STATUS.json``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from observe_opencode_eval15_pair import read
from arc_dashboard_records import source_delivery_state
from opencode_prediction_checkpoints import (
    checkpoint_curve,
    coherent_candidate,
    publish_checkpoint,
    score_candidate,
)
from sync_rlm_l4_early_dashboard import _controller_status_details
from watch_vast_l4fix4_dashboard import _token_usage


RUN_ID = "opencode_original_random15_l4_native_tools_verified_20260908"
CONTROL = ROOT / "eval_out" / RUN_ID
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
REMOTE_ROOT: str | None = None
REMOTE_HOST = "root@162.210.22.189"
REMOTE_PORT = 40124
SSH_KEY = "/home/jcole75/.ssh/vast_ai_ed25519"
SSH = [
    "ssh", "-i", SSH_KEY, "-p", str(REMOTE_PORT),
    "-oBatchMode=yes", "-oConnectTimeout=10",
]
RUN_KEY = "l4originalnative"
ARM_NAME = "original_native"
RUN_BUDGET_SECONDS = 3600
EXPECTED_TASKS = 15
EXPECTED_QUERIES = 23
# The first observer publication used the legacy dispatch marker as its
# origin.  Keep that directory immutable as audit evidence and publish all
# subsequent receipts under a distinct namespace whose clock provenance is
# explicit.  A checkpoint is content-addressed within its directory, so
# changing the namespace is the smallest safe way to correct elapsed time
# without rewriting an existing receipt.
LEGACY_CHECKPOINT_DIRNAME = "prediction_checkpoints"
CHECKPOINT_DIRNAME = "prediction_checkpoints_clockcorrected_20260908"
FALLBACK_CHALLENGES = ROOT / "eval_out/opencode_random_eval15_20260907/challenges.json"
PROVENANCE = (
    "PUBLIC EVALUATION · uniform random15 from the 105 public-evaluation IDs "
    "remaining after the prior smallest15; 23 queries; Qwen3.8-27B original "
    "structured executable OpenCode on four L4s with verified native tools; "
    "query labels scored locally only."
)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                         dir=path.parent)
    temporary = Path(name)
    try:
        with open(descriptor, "wb", closefd=True) as handle:
            data = _json_bytes(value) + b"\n"
            handle.write(data)
            handle.flush()
            import os
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _numeric_marker(path: Path, keys: tuple[str, ...] = ()) -> float | None:
    """Read one numeric marker without treating malformed data as a clock."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not text:
        return None
    try:
        value = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        value = text
    if isinstance(value, dict):
        for key in keys:
            candidate = value.get(key)
            if candidate is None or isinstance(candidate, bool):
                continue
            try:
                return float(candidate)
            except (TypeError, ValueError):
                continue
        return None
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clock_info(archive: Path) -> dict[str, Any]:
    """Resolve the run origin and retain every conflicting marker for audit.

    Native cold runs have an explicit origin in ``CLOCK.json``.  Dispatch and
    legacy ``*_STARTED_UNIX`` files are retained as provenance, but cannot
    override that origin: dispatch may happen several minutes after the cold
    server begins.  This function is deliberately read-only so an observer
    cannot repair or rewrite owner-produced markers.
    """
    origin = None
    origin_source = None
    for name in ("CLOCK.json", "PUBLIC_CLOCK.json"):
        value = read(archive / name)
        if not isinstance(value, dict):
            continue
        candidate = value.get("run_origin_unix")
        if candidate is None or isinstance(candidate, bool):
            continue
        try:
            origin = float(candidate)
        except (TypeError, ValueError):
            continue
        origin_source = f"{name}.run_origin_unix"
        break

    legacy: dict[str, float] = {}
    for name in ("PUBLIC_STARTED_UNIX", "GLOBAL_STARTED_UNIX", "STARTED"):
        value = _numeric_marker(archive / name,
                                ("started_unix", "launch_unix", "started_at"))
        if value is not None:
            legacy[name] = value

    dispatch = None
    dispatch_source = None
    for name in ("PUBLIC_CLOCK.json", "CLOCK.json", "DISPATCH_RECEIPT.json"):
        value = read(archive / name)
        if not isinstance(value, dict) or value.get("dispatch_unix") is None:
            continue
        try:
            dispatch = float(value["dispatch_unix"])
        except (TypeError, ValueError):
            continue
        dispatch_source = f"{name}.dispatch_unix"
        break

    conflicts = {
        name: value for name, value in legacy.items()
        if origin is not None and abs(value - origin) > 1e-3
    }
    return {
        "run_origin_unix": origin,
        "clock_origin_source": origin_source,
        "dispatch_unix": dispatch,
        "dispatch_source": dispatch_source,
        "legacy_markers": legacy,
        "legacy_clock_conflict": bool(conflicts),
        "legacy_conflicting_markers": conflicts,
    }


def _started_unix(archive: Path) -> float | None:
    """Return the authoritative cold-run origin, not the later dispatch time."""
    return _clock_info(archive).get("run_origin_unix")


def _dispatch_unix(archive: Path) -> float | None:
    return _clock_info(archive).get("dispatch_unix")


def _checkpoint_dir(archive: Path) -> Path:
    return Path(archive) / CHECKPOINT_DIRNAME


def _plan(control: Path = CONTROL) -> dict[str, Any] | None:
    """Read only an explicit PLAN.json registration; PLAN_DRAFT is ignored."""
    value = read(control / "PLAN.json")
    if not isinstance(value, dict):
        return None
    plan_run = value.get("run_id") or value.get("run")
    if plan_run is not None and str(plan_run) != RUN_ID:
        raise ValueError(f"native plan run_id mismatch: {plan_run!r}")
    if value.get("status") in {"review_pending_not_dispatched", "prepared_not_dispatched"}:
        return None
    return value


def _registered_remote_root(plan: dict[str, Any], control: Path = CONTROL) -> str:
    """Resolve the owner-selected root; never fall back to an old run root."""
    candidates: list[Any] = [
        plan.get("remote_root"),
        (plan.get("remote") or {}).get("root") if isinstance(plan.get("remote"), dict) else None,
        (plan.get("dispatch") or {}).get("root") if isinstance(plan.get("dispatch"), dict) else None,
    ]
    receipt = read(control / "DISPATCH_RECEIPT.json")
    if isinstance(receipt, dict):
        remote = receipt.get("remote") if isinstance(receipt.get("remote"), dict) else {}
        candidates.extend([remote.get("root"), receipt.get("remote_root")])
    root = next((str(item) for item in candidates if isinstance(item, str) and item), None)
    if not root or not root.startswith("/workspace/") or ".." in Path(root).parts:
        raise ValueError("native run has no explicit safe remote_root registration")
    return root.rstrip("/")


def _plan_panel(plan: dict[str, Any]) -> tuple[str, int, int]:
    panel = plan.get("panel") if isinstance(plan.get("panel"), dict) else {}
    challenge_sha = (plan.get("challenge_sha256") or panel.get("challenge_sha256") or
                     plan.get("public_panel_challenges_sha256"))
    if not isinstance(challenge_sha, str) or len(challenge_sha) != 64:
        raise ValueError("native plan lacks exact frozen challenge_sha256")
    task_count = int(plan.get("task_count") or panel.get("task_count") or EXPECTED_TASKS)
    query_count = int(plan.get("query_count") or panel.get("query_count") or EXPECTED_QUERIES)
    return challenge_sha, task_count, query_count


def _load_challenges(plan: dict[str, Any], control: Path = CONTROL) -> tuple[dict[str, Any], str, str]:
    expected_sha, expected_tasks, expected_queries = _plan_panel(plan)
    path = control / "bundle/challenges.json"
    if not path.is_file():
        path = FALLBACK_CHALLENGES
    raw = path.read_bytes()
    actual_sha = _sha256_bytes(raw)
    if actual_sha != expected_sha:
        raise ValueError(
            f"native challenge hash mismatch: expected {expected_sha}, got {actual_sha}"
        )
    challenges = json.loads(raw.decode("utf-8"))
    if not isinstance(challenges, dict):
        raise ValueError("native challenge projection is not an object")
    task_count = len(challenges)
    query_count = sum(len((task or {}).get("test") or [])
                      for task in challenges.values() if isinstance(task, dict))
    if task_count != expected_tasks or query_count != expected_queries:
        raise ValueError(
            f"native panel denominator mismatch: {task_count}/{query_count} "
            f"versus {expected_tasks}/{expected_queries}"
        )
    # The frozen public projection is prompt-only.  Any test output means this
    # is not the label-safe bundle and must not be scored.
    if any("output" in query for task in challenges.values()
           if isinstance(task, dict) for query in (task.get("test") or [])
           if isinstance(query, dict)):
        raise ValueError("native challenge projection contains a test output label")
    # The plan binds the exact frozen file bytes.  Native records bind the
    # evaluator's canonical JSON projection instead; both identities must be
    # retained and checked rather than treating the canonical hash as a
    # different panel.
    canonical_sha = _sha256_bytes(_json_bytes(challenges))
    return challenges, actual_sha, canonical_sha


def _remote_controller_probe(*, remote_host: str, remote_port: int,
                             ssh_key: str, remote_root: str,
                             runner: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Probe only the registered controller PID; never infer failure on SSH loss."""
    pid_path = f"{remote_root.rstrip('/')}/controller.pid"
    script = (
        f"pid=$(cat -- {shlex.quote(pid_path)} 2>/dev/null) || exit 3; "
        "case \"$pid\" in ''|*[!0-9]*) exit 3;; esac; "
        "kill -0 \"$pid\" 2>/dev/null || exit 4; "
        "printf 'running:%s\\n' \"$pid\""
    )
    # OpenSSH concatenates all arguments after the host into one remote shell
    # command.  Quote the script as one argument; passing ``sh``, ``-c``, and
    # the unquoted body separately makes the remote shell consume the PID
    # assignment as an argument and silently return the "missing pid" code.
    command = ["ssh", "-i", ssh_key, "-p", str(remote_port),
               "-oBatchMode=yes", "-oConnectTimeout=10", remote_host,
               "sh -c " + shlex.quote(script)]
    try:
        result = (runner(command) if runner is not None else
                  subprocess.run(command, capture_output=True, text=True,
                                 check=False, timeout=20))
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "unknown", "source": "remote_controller_pid_probe",
                "probe_error": f"{type(exc).__name__}: {exc}"}
    output = str(getattr(result, "stdout", "") or "").strip()
    if getattr(result, "returncode", 1) == 0 and output.startswith("running:"):
        pid = output.split(":", 1)[1]
        return {"status": "running", "source": "remote_controller_pid_probe",
                "pid": pid, "stale": False}
    return {"status": "unknown", "source": "remote_controller_pid_probe",
            "stale": True, "probe_returncode": getattr(result, "returncode", None),
            "probe_error": output or None}


def _state(archive: Path, *, controller_probe: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Use final receipts or a fresh controller heartbeat; stale STARTED is unknown."""
    details = _controller_status_details(archive)
    status = str(details.get("status") or "unknown")
    final = read(archive / "FINAL_STATUS.json")
    if isinstance(final, dict):
        final_name = str(final.get("status") or final.get("state") or "").lower()
        if final_name in {"complete", "completed", "success", "succeeded"}:
            return "complete", {**final, "terminal_status": "complete",
                                 "liveness": "terminal_receipt"}
        if final_name in {"failed", "error", "stopped"}:
            return "failed", {**final, "terminal_status": "failed",
                               "liveness": "terminal_receipt"}
    # The native controller does not emit the generic heartbeat file.  When a
    # fresh read-only PID probe is available, use it; an unavailable probe is
    # deliberately unknown rather than a guessed crash/queue transition.
    if isinstance(controller_probe, dict):
        if controller_probe.get("status") == "running":
            return "running", {**controller_probe,
                                "terminal_status": "running",
                                "liveness": "remote_controller_pid_probe"}
        # A missing PID or an unavailable SSH probe is evidence only that the
        # terminal state is unconfirmed.  A previous heartbeat must not turn
        # that observation back into a live claim.
        return "unknown", {**controller_probe,
                            "terminal_status": "unknown",
                            "liveness": "remote_controller_pid_probe_failed"}
    if status in {"running", "active", "starting"}:
        return "running", details
    if status in {"complete", "completed", "success", "succeeded"}:
        return "complete", details
    if status in {"failed", "error", "stopped"}:
        return "failed", details
    if status in {"unknown_stale", "unknown", "unknown_terminal"}:
        return "unknown", details
    if (archive / "DISPATCHED").exists() or (archive / "DISPATCH_RECEIPT.json").exists():
        return "unknown", details
    if (archive / "COMPLETED").exists():
        return "complete", read(archive / "PUBLIC_CLOCK.json") or {}
    return "queued", details


def _records(archive: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = read(archive / "pilot/records.json")
    if not isinstance(payload, dict):
        return {}, []
    rows = [row for row in payload.get("records") or [] if isinstance(row, dict)]
    return payload, rows


def _record_indices(rows: list[dict[str, Any]], expected: int) -> set[int]:
    indices: set[int] = set()
    for row in rows:
        try:
            index = int(row.get("test_index"))
        except (TypeError, ValueError):
            continue
        if 0 <= index < expected:
            indices.add(index)
    return indices


def _stable(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return repr(value)


def _execution_signature(row: dict[str, Any]) -> str:
    # Native grouped records repeat the same task stages once per test query.
    # Stage content is the strongest stable execution identity.  A true record
    # id, when supplied, is authoritative and prevents accidental collapsing.
    for key in ("record_id", "execution_id", "task_execution_id", "rollout_id"):
        if row.get(key) is not None:
            return f"{key}:{row[key]}"
    stages = row.get("stages")
    if isinstance(stages, list) and stages:
        return "stages:" + _stable(stages)
    ignored = {"test_index", "attempt_1", "attempt_2", "pred", "pred_shape"}
    return "record:" + _stable({key: value for key, value in row.items()
                                 if key not in ignored})


def _unique_execution_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        signature = _execution_signature(row)
        if signature in seen:
            continue
        seen.add(signature)
        result.append(row)
    return result


def _record_usage(row: dict[str, Any]) -> tuple[dict[str, int], bool]:
    stages = [stage for stage in row.get("stages") or [] if isinstance(stage, dict)]
    total = {"prompt": 0, "completion": 0, "total": 0}
    incomplete = bool(row.get("usage_incomplete"))
    if stages:
        for stage in stages:
            usage = _token_usage(stage)
            for key in total:
                total[key] += int(usage.get(key) or 0)
            accounting = stage.get("usage_accounting")
            if not isinstance(accounting, dict) and isinstance(stage.get("model_result"), dict):
                accounting = stage["model_result"].get("usage_accounting")
            if isinstance(accounting, dict):
                scope = str(accounting.get("scope") or "")
                if scope and scope != "full_generation":
                    incomplete = True
                if accounting.get("interrupted_generation_tokens_included") is False:
                    incomplete = True
            raw_usage = stage.get("usage")
            if raw_usage is None and isinstance(stage.get("model_result"), dict):
                raw_usage = stage["model_result"].get("usage")
            if raw_usage is None or not isinstance(raw_usage, dict):
                incomplete = True
    else:
        usage = _token_usage(row)
        for key in total:
            total[key] += int(usage.get(key) or 0)
        accounting = row.get("usage_accounting")
        if isinstance(accounting, dict) and accounting.get("scope") not in (None, "full_generation"):
            incomplete = True
    return total, incomplete


def _candidate_challenge_sha(metadata: dict[str, Any]) -> str | None:
    candidates = [metadata.get("challenge_sha256"), metadata.get("challenges_sha256"),
                  metadata.get("public_panel_challenges_sha256")]
    for nested_key in ("resume_manifest", "task_panel", "panel"):
        nested = metadata.get(nested_key)
        if isinstance(nested, dict):
            candidates.extend([nested.get("challenge_sha256"), nested.get("challenges_sha256")])
    return next((str(value) for value in candidates if isinstance(value, str)), None)


def _validate_candidate_binding(candidate: dict[str, Any], challenge_sha: str) -> None:
    metadata = candidate.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("native candidate records metadata is missing")
    bound = _candidate_challenge_sha(metadata)
    if bound != challenge_sha:
        raise ValueError(
            f"native candidate challenge binding mismatch: expected {challenge_sha}, got {bound}"
        )


def _checkpoint_task_scores(directory: Path, checkpoint: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Load per-task scores from the immutable receipt behind a curve view."""
    checkpoint_id = checkpoint.get("checkpoint_id") if isinstance(checkpoint, dict) else None
    if not checkpoint_id or not isinstance(checkpoint_id, str):
        return {}
    receipt_path = Path(directory) / f"{checkpoint_id}.receipt.json"
    receipt = read(receipt_path)
    if not isinstance(receipt, dict):
        return {}
    scores = receipt.get("task_scores")
    if not isinstance(scores, list):
        return {}
    return {
        str(item.get("task_id")): item for item in scores
        if isinstance(item, dict) and item.get("task_id") is not None
    }


def _record_source_delivered(record: dict[str, Any]) -> bool:
    """Count only explicit, non-stub source delivery.

    Native records always carry the seeded ``solver_source_final`` text, so
    testing that field for truthiness turns an untouched NotImplemented stub
    into a false positive.  Require the evaluator's explicit ``source_written``
    bit and the shared AST-based non-stub check.
    """
    if record.get("source_written") is not True:
        return False
    return bool(source_delivery_state(record).get("source_written"))


def _task_rows(challenges: dict[str, Any], rows: list[dict[str, Any]],
               checkpoint: dict[str, Any] | None, state: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        task_id = str(row.get("task_id") or "")
        if task_id:
            grouped.setdefault(task_id, []).append(row)
    checkpoint_tasks = (checkpoint or {}).get("task_scores") or {}
    if isinstance(checkpoint_tasks, list):
        checkpoint_tasks = {
            str(item.get("task_id")): item for item in checkpoint_tasks
            if isinstance(item, dict) and item.get("task_id") is not None
        }
    if not isinstance(checkpoint_tasks, dict):
        checkpoint_tasks = {}
    result: list[dict[str, Any]] = []
    totals = {"prompt": 0, "completion": 0, "total": 0}
    incomplete_any = False
    for task_id, task in challenges.items():
        expected = len((task or {}).get("test") or []) if isinstance(task, dict) else 0
        task_records = grouped.get(str(task_id), [])
        unique_records = _unique_execution_rows(task_records)
        complete = _record_indices(task_records, expected) == set(range(expected)) and expected > 0
        task_usage = {"prompt": 0, "completion": 0, "total": 0}
        task_incomplete = False
        for record in unique_records:
            usage, incomplete = _record_usage(record)
            for key in task_usage:
                task_usage[key] += usage[key]
            task_incomplete = task_incomplete or incomplete
        source_delivered = any(_record_source_delivered(record)
                               for record in task_records)
        if complete:
            for key in totals:
                totals[key] += task_usage[key]
            incomplete_any = incomplete_any or task_incomplete
        score = checkpoint_tasks.get(str(task_id), {})
        first = task_records[-1] if task_records else {}
        training_values = [record.get("training_ok_final", record.get("training_ok"))
                           for record in task_records]
        training_ok = all(training_values) if training_values and all(value is not None for value in training_values) else None
        result.append({
            "arm": ARM_NAME, "task_id": str(task_id),
            "status": "complete" if complete else ("running" if task_records else state),
            "phase": "complete" if complete else ("recorded" if task_records else state),
            "admitted": bool(task_records), "query_count": expected,
            "completed_queries": len(_record_indices(task_records, expected)),
            "training_ok": training_ok, "training_ok_final": training_ok,
            "source_written": source_delivered,
            "source_delivered": source_delivered,
            "solver_source_final": any(bool(record.get("solver_source_final")) for record in task_records),
            # Scores come only from the immutable checkpoint receipt.  Raw
            # mutable records never populate these fields.
            "top1": score.get("top1_points"), "top2": score.get("top2_points"),
            "top1_points": score.get("top1_points"), "top2_points": score.get("top2_points"),
            "banked_top1_points": score.get("top1_points"),
            "banked_top2_points": score.get("top2_points"),
            "official_top1_points": score.get("top1_points") if (checkpoint or {}).get("score_status") == "final" else None,
            "official_top2_points": score.get("top2_points") if (checkpoint or {}).get("score_status") == "final" else None,
            "score_status": (checkpoint or {}).get("score_status", "unscored"),
            "seconds": sum(float(record.get("seconds") or 0) for record in unique_records) or None,
            "tokens": task_usage, "token_usage_incomplete": task_incomplete,
            "prompt": first.get("prompt"), "reasoning": first.get("reasoning"),
            "stages": first.get("stages", []), "record": first,
            "queries": [record for record in task_records],
            "error": next((record.get("error") for record in task_records if record.get("error")), None),
        })
    return result, {"prompt": totals["prompt"], "completion": totals["completion"],
                    "total": totals["total"], "incomplete": incomplete_any}


def _snapshot_from_local(plan: dict[str, Any], challenges: dict[str, Any],
                         rows: list[dict[str, Any]], archive: Path,
                         curve: dict[str, Any], state_detail: dict[str, Any],
                         challenge_sha: str, remote_root: str,
                         observed_unix: float | None = None) -> dict[str, Any]:
    # ``sync_once`` may have a fresh remote PID result even though the remote
    # controller has no generic heartbeat file.  Recomputing state from the
    # local archive here would discard that evidence and regress a live run to
    # ``unknown``.  The caller's state detail is the authoritative projection
    # for this snapshot; the next sync will probe again.
    state = str(state_detail.get("status") or "unknown") if isinstance(state_detail, dict) else "unknown"
    if state == "unknown_stale":
        state = "unknown"
    latest = curve.get("latest") if isinstance(curve, dict) else None
    latest = latest if isinstance(latest, dict) else {}
    latest = dict(latest)
    latest["task_scores"] = _checkpoint_task_scores(_checkpoint_dir(archive), latest)
    task_rows, usage = _task_rows(challenges, rows, latest, state)
    completed = sum(row["status"] == "complete" for row in task_rows)
    clock_info = _clock_info(archive)
    started = clock_info.get("run_origin_unix")
    observation = time.time() if observed_unix is None else float(observed_unix)
    clock = read(archive / "PUBLIC_CLOCK.json") or {}
    if not isinstance(clock, dict):
        clock = {}
    # Recompute from the authoritative cold-run origin.  PUBLIC_CLOCK can
    # contain a stale dispatch-relative elapsed value; retaining it would
    # mislabel dispatch/generation time as startup-inclusive time.
    if started is not None:
        clock.update({
            "run_origin_unix": started,
            "started_unix": started,
            "clock_origin_source": clock_info.get("clock_origin_source"),
            "dispatch_unix": clock_info.get("dispatch_unix"),
            "dispatch_source": clock_info.get("dispatch_source"),
            "legacy_clock_conflict": clock_info.get("legacy_clock_conflict", False),
            "legacy_conflicting_markers": clock_info.get("legacy_conflicting_markers", {}),
            "startup_inclusive_seconds": max(0.0, observation - started),
            "budget_seconds": RUN_BUDGET_SECONDS,
            "elapsed_basis": (
                "startup-inclusive from CLOCK.json run_origin_unix to local observer "
                "observation; this is not generation time"
            ),
        })
    elif clock:
        clock.setdefault("budget_seconds", RUN_BUDGET_SECONDS)
    top1 = latest.get("full_denominator_top1_points")
    top2 = latest.get("full_denominator_top2_points")
    score_status = str(latest.get("score_status") or "unscored")
    score_final = score_status == "final"
    expected_tasks = len(challenges)
    arm = {
        "name": ARM_NAME, "status": state, "complete": completed,
        "task_count": expected_tasks,
        "query_count": sum(len((task or {}).get("test") or []) for task in challenges.values()
                            if isinstance(task, dict)),
        # ``top1``/``top2`` retain the banked full-denominator points for
        # existing consumers.  The official aliases stay null until the
        # immutable checkpoint is final; an interim zero is not an official
        # zero score.
        "top1": top1, "top2": top2,
        "banked_top1_points": top1, "banked_top2_points": top2,
        "official_top1": latest.get("full_denominator_top1_rate") if score_final else None,
        "official_top2": latest.get("full_denominator_top2_rate") if score_final else None,
        "official_top1_points": top1 if score_final else None,
        "official_top2_points": top2 if score_final else None,
        "banked_top1_rate": latest.get("full_denominator_top1_rate"),
        "banked_top2_rate": latest.get("full_denominator_top2_rate"),
        "score_status": score_status,
        "score_is_final": score_final,
        "checkpoint_id": latest.get("checkpoint_id"),
        "clock": clock, "tokens": {key: usage[key] for key in ("prompt", "completion", "total")},
        "tokens_per_completed_item": usage["total"] / completed if completed else None,
        "token_usage_incomplete": usage["incomplete"],
        "server_startup_seconds": (read(archive / "PUBLIC_SERVER_READY.json") or {}).get("startup_inclusive_seconds"),
        "training_passes": sum(row.get("training_ok") is True for row in task_rows),
        "source_delivered": sum(bool(row.get("source_delivered")) for row in task_rows),
        # Until the immutable checkpoint is final, these points are useful as
        # a banked progress curve but are not an official run score.  Keep the
        # corresponding rate separate so the dashboard cannot present a
        # partial checkpoint as a final solves/hour result.
        "banked_points_per_startup_inclusive_hour": (
            float(top2) * 3600 / float(clock["startup_inclusive_seconds"])
            if top2 is not None and clock.get("startup_inclusive_seconds") else None
        ),
        "points_per_startup_inclusive_hour": (
            float(top2) * 3600 / float(clock["startup_inclusive_seconds"])
            if score_final and top2 is not None and clock.get("startup_inclusive_seconds") else None
        ),
        "provenance": PROVENANCE,
    }
    return {
        "schema_version": "opencode-l4-native-original-random15-dashboard-v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "status": state,
        "phase": state_detail.get("phase") if isinstance(state_detail, dict) else None,
        "run": RUN_KEY, "run_id": RUN_ID, "arms": [arm], "rows": task_rows,
        "concurrency": 15, "expected_tasks": expected_tasks,
        "completed_tasks": completed, "checkpoint_curve": curve,
        "legacy_checkpoint_curve": checkpoint_curve(archive / LEGACY_CHECKPOINT_DIRNAME),
        "error": state_detail.get("error") if isinstance(state_detail, dict) else None,
        "terminal_status": (
            state_detail.get("terminal_status") if isinstance(state_detail, dict)
            else (state if state in {"complete", "failed"} else "unknown")
        ),
        "liveness": (
            state_detail.get("liveness") if isinstance(state_detail, dict)
            else "unconfirmed"
        ),
        "provenance": PROVENANCE, "scope": "PUBLIC EVALUATION",
        "public_task_ids": list(challenges), "budget_seconds": RUN_BUDGET_SECONDS,
        "source": {"query_labels_used_only_host_side": True,
                   "query_outputs_on_remote": False,
                   "challenge_sha256": challenge_sha,
                   "remote_root": remote_root,
                   "archive_root": str(archive),
                   "checkpoint_namespace": CHECKPOINT_DIRNAME,
                   "legacy_checkpoint_namespace": LEGACY_CHECKPOINT_DIRNAME,
                   "legacy_checkpoint_superseded": bool(
                       (checkpoint_curve(archive / LEGACY_CHECKPOINT_DIRNAME) or {}).get("count")
                   ),
                   "clock_origin_unix": clock_info.get("run_origin_unix"),
                   "clock_origin_source": clock_info.get("clock_origin_source"),
                   "dispatch_unix": clock_info.get("dispatch_unix"),
                   "dispatch_source": clock_info.get("dispatch_source"),
                   "legacy_clock_conflict": clock_info.get("legacy_clock_conflict", False),
                   "legacy_conflicting_markers": clock_info.get("legacy_conflicting_markers", {}),
                   "liveness": (
                       state_detail.get("liveness") if isinstance(state_detail, dict)
                       else "unconfirmed"
                   ),
                   "terminal_status": (
                       state_detail.get("terminal_status") if isinstance(state_detail, dict)
                       else (state if state in {"complete", "failed"} else "unknown")
                   )},
    }


def _rsync_command(*, remote_host: str, remote_port: int, ssh_key: str,
                   remote_root: str, archive: Path) -> list[str]:
    ssh = (f"ssh -i {ssh_key} -p {remote_port} -oBatchMode=yes "
           "-oConnectTimeout=10 -oServerAliveInterval=15 -oServerAliveCountMax=2")
    return ["rsync", "-az", "--partial", "--timeout=30", "-e", ssh,
            "--exclude=bundle/", "--exclude=scratch/", "--exclude=http_capture/",
            f"{remote_host}:{remote_root.rstrip('/')}/", str(archive) + "/"]


def sync_once(*, remote_host: str = REMOTE_HOST, remote_port: int = REMOTE_PORT,
              ssh_key: str = SSH_KEY, remote_root: str | None = REMOTE_ROOT,
              control: Path = CONTROL, archive: Path = ARCHIVE,
              plan_path: Path | None = None, runner: Callable[..., Any] | None = None,
              observed_unix: float | None = None) -> dict[str, Any]:
    """Synchronize and publish one immutable host-only checkpoint projection."""
    control, archive = Path(control), Path(archive)
    plan_file = Path(plan_path) if plan_path is not None else control / "PLAN.json"
    plan = _plan(control) if plan_file == control / "PLAN.json" else read(plan_file)
    if not isinstance(plan, dict):
        return {"status": "not_registered", "run_id": RUN_ID,
                "reason": "explicit native PLAN.json registration is absent"}
    registered_root = _registered_remote_root(plan, control)
    if remote_root is not None and remote_root.rstrip("/") != registered_root:
        return {"status": "registration_mismatch", "run_id": RUN_ID,
                "reason": "caller remote_root differs from explicit local registration",
                "registered_remote_root": registered_root,
                "caller_remote_root": remote_root}
    remote_root = registered_root
    archive.mkdir(parents=True, exist_ok=True)
    command = _rsync_command(remote_host=remote_host, remote_port=remote_port,
                              ssh_key=ssh_key, remote_root=remote_root, archive=archive)
    if runner is None:
        result = subprocess.run(command, capture_output=True, text=True,
                                check=False, timeout=60)
    else:
        result = runner(command)
    if getattr(result, "returncode", 1) != 0:
        health = {"status": "sync_error", "run_id": RUN_ID,
                  "observed_unix": time.time(),
                  "error": (getattr(result, "stderr", None) or "rsync failed").strip()}
        _atomic_json(archive / "SYNC_HEALTH.json", health)
        return health
    try:
        observation = time.time() if observed_unix is None else float(observed_unix)
        challenges, challenge_sha, candidate_challenge_sha = _load_challenges(plan, control)
        controller_probe = _remote_controller_probe(
            remote_host=remote_host, remote_port=remote_port, ssh_key=ssh_key,
            remote_root=remote_root, runner=runner,
        )
        state, state_detail = _state(archive, controller_probe=controller_probe)
        records_payload, rows = _records(archive)
        candidate = coherent_candidate(archive / "pilot/submission.json",
                                        archive / "pilot/records.json")
        receipt = None
        rejection = None
        if candidate is not None:
            try:
                _validate_candidate_binding(candidate, candidate_challenge_sha)
            except ValueError as exc:
                rejection = str(exc)
                candidate = None
            if candidate is not None:
                task_ids = list(challenges)
                solutions = read(ROOT / "data/arc-agi-2_evaluation_solutions.json") or {}
                score = score_candidate(candidate["submission"], task_ids, challenges,
                                        solutions, candidate["records"])
                receipt = publish_checkpoint(_checkpoint_dir(archive), candidate,
                                             score, _started_unix(archive), observation)
        curve = checkpoint_curve(_checkpoint_dir(archive))
        payload = _snapshot_from_local(plan, challenges, rows, archive, curve, state_detail,
                                       challenge_sha, remote_root, observation)
        _atomic_json(control / "LIVE_STATUS.json", payload)
        clock_info = _clock_info(archive)
        health = {"status": state, "run_id": RUN_ID,
                  "observed_unix": observation,
                  "archive_root": str(archive), "remote_root": remote_root,
                  "challenge_sha256": challenge_sha, "records_count": len(rows),
                  "candidate_challenge_sha256": candidate_challenge_sha,
                  "completed_tasks": payload["completed_tasks"],
                  "checkpoint_count": curve.get("count", 0),
                  "latest_checkpoint": curve.get("latest"),
                  "candidate_observed": candidate is not None,
                  "candidate_rejection": rejection,
                  "solutions_local_only": True, "remote_write_performed": False,
                  "budget_seconds": RUN_BUDGET_SECONDS,
                  "checkpoint_namespace": CHECKPOINT_DIRNAME,
                  "legacy_checkpoint_namespace": LEGACY_CHECKPOINT_DIRNAME,
                  "clock_origin_unix": clock_info.get("run_origin_unix"),
                  "clock_origin_source": clock_info.get("clock_origin_source"),
                  "dispatch_unix": clock_info.get("dispatch_unix"),
                  "dispatch_source": clock_info.get("dispatch_source"),
                  "legacy_clock_conflict": clock_info.get("legacy_clock_conflict", False),
                  "legacy_conflicting_markers": clock_info.get("legacy_conflicting_markers", {})}
        if receipt is not None:
            health["checkpoint_id"] = receipt.get("checkpoint_id")
        _atomic_json(archive / "SYNC_HEALTH.json", health)
        return health
    except Exception as exc:
        health = {"status": "projection_error", "run_id": RUN_ID,
                  "observed_unix": time.time(), "error": f"{type(exc).__name__}: {exc}",
                  "remote_write_performed": False}
        _atomic_json(archive / "SYNC_HEALTH.json", health)
        return health


def snapshot() -> dict[str, Any]:
    """Project already-synced local artifacts without remote access."""
    plan = _plan(CONTROL)
    if not isinstance(plan, dict):
        return {"status": "not_registered", "run_id": RUN_ID}
    try:
        challenges, challenge_sha, _candidate_challenge_sha = _load_challenges(plan, CONTROL)
        archived_state, archived_detail = _state(ARCHIVE)
        # A local archive has no current remote PID probe.  Even a fresh
        # heartbeat is therefore insufficient to call it live.  Preserve a
        # proven terminal receipt, otherwise expose a clearly offline
        # projection with an unknown terminal state.
        if archived_state in {"complete", "failed"}:
            state = "synced"
            terminal_status = archived_state
        else:
            state = "synced"
            terminal_status = "unknown"
        detail = {
            **(archived_detail if isinstance(archived_detail, dict) else {}),
            "status": state,
            "terminal_status": terminal_status,
            "liveness": "local_archive_projection",
            "archive_status": archived_state,
        }
        _payload, rows = _records(ARCHIVE)
        remote_root = _registered_remote_root(plan, CONTROL)
        return _snapshot_from_local(plan, challenges, rows, ARCHIVE,
                                    checkpoint_curve(_checkpoint_dir(ARCHIVE)), detail,
                                    challenge_sha, remote_root)
    except Exception as exc:
        return {"status": "projection_error", "run_id": RUN_ID,
                "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--remote-root", default=REMOTE_ROOT)
    parser.add_argument("--remote-host", default=REMOTE_HOST)
    parser.add_argument("--remote-port", type=int, default=REMOTE_PORT)
    parser.add_argument("--ssh-key", default=SSH_KEY)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()
    started = time.monotonic()
    while args.max_seconds is None or time.monotonic() - started < args.max_seconds:
        health = sync_once(remote_host=args.remote_host, remote_port=args.remote_port,
                           ssh_key=args.ssh_key, remote_root=args.remote_root,
                           control=args.control, archive=args.archive)
        print(json.dumps(health), flush=True)
        if health.get("status") in {"complete", "failed", "preflight_failed"}:
            return
        time.sleep(args.poll_seconds)
    raise TimeoutError("native observer window exhausted")


if __name__ == "__main__":
    main()
