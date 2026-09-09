#!/usr/bin/env python3
"""Observe and host-score the matched RLM compaction-policy training pair.

The remote runner executes the two compaction-policy arms sequentially after the
vision pair. This process only synchronizes their receipts and computes
training equivalents locally; it never sends labels, scores, or feedback to
the model.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
import subprocess
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from opencode_prediction_checkpoints import (
    checkpoint_curve,
    coherent_candidate,
    publish_checkpoint,
    score_candidate,
)
import observe_opencode_rlm_training15 as training_observer


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "eval_out/opencode_rlm_summary_pair_training15_20260908"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm_summary_pair_training15_20260908")
REMOTE = (
    "ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_summary_pair_training15_20260908/"
)
SSH_OPTIONS = (
    "ssh -i /home/jcole75/.ssh/tpu_key -o BatchMode=yes "
    "-o ConnectTimeout=10"
)
# The matched pair is queued behind the full120 run and has no local runtime
# bound.  A finite observer window can leave a healthy queued arm looking
# stale.  Tests may still set this to a number to exercise the explicit
# timeout/error path below.
OBSERVATION_SECONDS: float | None = None
ARMS = ("default_summary", "nonthinking_summary")
NATIVE_L4_CONTROL_NAME = "opencode_original_random15_l4_native_tools_verified_20260908"
PUBLIC_CROSSMODEL_CONTROL_NAME = "opencode_rlm_pseudocode_crossmodel_random15_checkpointed_20260908"
_LAST_FILE_MARKS: dict[str, tuple[int, int, int, int, int, int]] = {}


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return {}


def _provider_stopped(instance_id: Any) -> bool:
    """Honor the authoritative Vast stop receipt before any remote sync."""
    try:
        wanted = int(instance_id)
    except (TypeError, ValueError):
        return False
    receipt = _read(ROOT / "eval_out/vast_l4_joint_stop_20260908/API_STATUS.json")
    if not isinstance(receipt, dict):
        return False
    for item in receipt.get("instances") or []:
        if not isinstance(item, dict):
            continue
        try:
            item_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if item_id != wanted:
            continue
        actual = str(item.get("actual_status") or item.get("cur_state") or "").lower()
        intended = str(item.get("intended_status") or "").lower()
        return actual in {"exited", "stopped", "destroyed"} or intended in {"stopped", "destroyed"}
    return False


def _arm_archive(arm: str) -> Path:
    if arm not in ARMS:
        raise ValueError(f"unknown summary-pair arm: {arm}")
    return ARCHIVE / arm


def _summary_runtime_plan() -> tuple[dict[str, Any], Path]:
    """Read the dispatched runtime bundle when the receipt names one.

    A superseded/prepared bundle may remain under ``bundle/`` for provenance.
    The dispatch receipt's ``runtime_bundle`` is the authoritative plan for
    the actual server run.  Restrict that path to the local experiment root
    so a malformed receipt cannot make the observer read an unrelated file.
    """
    fallback = CONTROL / "bundle/PLAN.json"
    receipt = _read(CONTROL / "DISPATCH_RECEIPT.json")
    runtime_value = receipt.get("runtime_bundle") if isinstance(receipt, dict) else None
    if isinstance(runtime_value, dict):
        runtime_value = runtime_value.get("path") or runtime_value.get("root")
    if isinstance(runtime_value, str) and runtime_value:
        candidate = Path(runtime_value)
        if not candidate.is_absolute():
            candidate = CONTROL / candidate
        if candidate.name != "PLAN.json":
            candidate = candidate / "PLAN.json"
        try:
            candidate = candidate.resolve()
            if candidate.is_relative_to(CONTROL.resolve()):
                plan = _read(candidate)
                if isinstance(plan, dict):
                    return plan, candidate
        except (OSError, RuntimeError, ValueError):
            pass
    plan = _read(fallback)
    return (plan if isinstance(plan, dict) else {}), fallback


def _started_unix(archive: Path) -> float | None:
    for path in (archive / "GLOBAL_STARTED_UNIX", archive / "STARTED"):
        try:
            return float(path.read_text(encoding="utf-8").strip())
        except (OSError, UnicodeDecodeError, ValueError):
            continue
    return None


def _score_arm(arm: str) -> dict[str, Any] | None:
    """Publish a checkpoint only after a stable arm candidate is observed."""
    archive = _arm_archive(arm)
    submission_path = archive / "pilot/submission.json"
    records_path = archive / "pilot/records.json"
    try:
        sub_stat = submission_path.stat()
        rec_stat = records_path.stat()
        mark = (int(sub_stat.st_ino), int(sub_stat.st_size), int(sub_stat.st_mtime_ns),
                int(rec_stat.st_ino), int(rec_stat.st_size), int(rec_stat.st_mtime_ns))
    except OSError:
        return None
    if _LAST_FILE_MARKS.get(arm) == mark:
        return None
    candidate = coherent_candidate(submission_path, records_path)
    if candidate is None:
        return None
    plan, _plan_path = _summary_runtime_plan()
    challenges = _read(CONTROL / "bundle/challenges.json")
    challenges = challenges if isinstance(challenges, dict) else {}
    task_ids = [str(task_id) for task_id in
                (plan.get("task_ids") or list(challenges))]
    solutions = _read(ROOT / "data/arc-agi-2_training_solutions.json")
    solutions = solutions if isinstance(solutions, dict) else {}
    score = score_candidate(candidate["submission"], task_ids, challenges,
                            solutions, candidate["records"])
    receipt = publish_checkpoint(archive / "prediction_checkpoints", candidate,
                                score, _started_unix(archive))
    _LAST_FILE_MARKS[arm] = mark
    return receipt


def _text_manifest(archive: Path) -> dict[str, Any]:
    """Make the text-only arm's modality explicit without reading images."""
    return {"available": False, "manifest_count": 0, "png_count": 0,
            "png_bytes": 0, "verified": False, "reason": "text-only arm"}


def _arm_policy(plan: dict[str, Any], arm: str) -> tuple[str, str]:
    """Return the current frozen compaction label and its user-facing detail."""
    configured = plan.get("compaction_output_limit")
    if configured is None:
        configured = plan.get("root_output_limit")
    native = plan.get("compaction_native_max_tokens")
    if native is None:
        native = 32000 if configured is not None else None
    policy = next(
        (str(item.get("compaction_policy")) for item in (plan.get("arms") or [])
         if isinstance(item, dict) and str(item.get("name")) == arm),
        "default" if arm == "default_summary" else "qwen27_nonthinking_matched",
    )
    if policy == "qwen27_nonthinking_matched":
        detail = "enable_thinking=false only"
    elif policy == "default":
        detail = "native default compaction"
    else:
        detail = policy
    if configured is not None:
        detail += f"; output {configured} configured/{native or '—'} native"
    return policy, detail


def _mark_active_tokens_lower_bound(live: dict[str, Any], *, unmetered_compaction=False) -> dict[str, Any]:
    """Do not call completed-record usage exact while an arm is still live."""
    if not unmetered_compaction and str(live.get("status") or "") in {"complete", "unfinished", "failed"}:
        return live
    tokens = live.get("tokens")
    if not isinstance(tokens, dict) or tokens.get("available") is not True:
        return live
    tokens = dict(tokens)
    tokens["exact"] = False
    tokens["incomplete"] = True
    live["tokens"] = tokens
    live["token_usage_incomplete"] = True
    live["token_usage_basis"] = (
        "Reported root/helper usage only; native compaction usage has not been independently reconciled."
        if unmetered_compaction else
        "completed-record usage only; active arm may still have unobserved native steps"
    )
    if unmetered_compaction:
        tokens['native_compaction_usage_available'] = False
        tokens['basis'] = live['token_usage_basis']
    return live


def _record_rows(path: Path) -> list[dict[str, Any]]:
    """Read the native records envelope without copying task contents.

    Native runs have used both ``{"records": [...]}`` and a task-id mapping
    while the schema was being stabilized.  The timing projection only needs
    the task id and the small shared-slot timing object, so normalize those
    two shapes here and ignore malformed rows.
    """
    payload = _read(path)
    values: list[Any]
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        values = payload.get("records") or payload.get("tasks") or []
        if isinstance(values, dict):
            values = [dict(value, task_id=key) for key, value in values.items()
                      if isinstance(value, dict)]
    else:
        values = []
    return [value for value in values if isinstance(value, dict)]


def _finite_number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _shared_slot_timings(archive: Path) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Project completed per-task shared-slot timing from native records.

    A native task with multiple test inputs repeats the same timing object on
    every query row.  Deduplicate by task id so queue wait and admitted active
    time are not multiplied by query count.  A timing object is emitted only
    after it has a finite admission and finish timestamp; incomplete rows stay
    unmeasured rather than becoming zeroes.
    """
    by_task: dict[str, dict[str, float]] = {}
    conflicts = 0
    for row in _record_rows(archive / "pilot/records.json"):
        task_id = str(row.get("task_id") or "")
        raw = row.get("shared_slot_timing")
        if not task_id or not isinstance(raw, dict):
            continue
        queued = _finite_number(raw.get("queued_unix"))
        admitted = _finite_number(raw.get("admitted_unix"))
        finished = _finite_number(raw.get("finished_unix"))
        queue_wait = _finite_number(raw.get("queue_wait_seconds"))
        active = _finite_number(raw.get("active_seconds"))
        if None in (queued, admitted, finished):
            continue
        if queue_wait is None:
            queue_wait = admitted - queued
        if active is None:
            active = finished - admitted
        timing = {
            "queued_unix": queued,
            "admitted_unix": admitted,
            "finished_unix": finished,
            "queue_wait_seconds": max(0.0, queue_wait),
            "active_seconds": max(0.0, active),
        }
        previous = by_task.get(task_id)
        if previous is None:
            by_task[task_id] = timing
        elif previous != timing:
            # Preserve the first durable timing as the stable task record and
            # make disagreement visible to the dashboard.
            conflicts += 1
    queue_wait_total = sum(item["queue_wait_seconds"] for item in by_task.values())
    active_total = sum(item["active_seconds"] for item in by_task.values())
    count = len(by_task)
    return by_task, {
        "available": bool(by_task),
        "completed_timed_tasks": count,
        "queue_wait_seconds": queue_wait_total if count else None,
        "admitted_active_seconds": active_total if count else None,
        "mean_queue_wait_seconds": queue_wait_total / count if count else None,
        "mean_admitted_active_seconds": active_total / count if count else None,
        "timing_conflict_count": conflicts,
        "basis": (
            "completed native task timing; duplicate query rows deduplicated by task_id; "
            "arm wall time remains separate"
        ),
    }


def _shared_slot_event_summary(archive: Path) -> dict[str, Any]:
    """Summarize archived shared-slot lease events without inferring GPU state.

    Only event identity, event type, slot identity, capacity, and observed
    timestamps are used.  The final active count is explicitly historical
    event evidence, not a live utilization probe.
    """
    events_root = archive / "shared_slots/events"
    if not events_root.is_dir() or events_root.is_symlink():
        return {
            "available": False,
            "event_file_count": 0,
            "event_count": 0,
            "basis": "no archived shared-slot events synced yet",
        }
    events: list[tuple[float, str, str, str, str, int, int | None]] = []
    seen: set[tuple[str, str]] = set()
    file_count = 0
    for path in sorted(events_root.glob("*.jsonl")):
        if path.is_symlink() or not path.is_file():
            continue
        file_count += 1
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for line_no, line in enumerate(lines, 1):
            try:
                value = json.loads(line)
            except (TypeError, ValueError):
                continue
            if not isinstance(value, dict):
                continue
            observed = _finite_number(value.get("observed_unix"))
            event = str(value.get("event") or "")
            if observed is None or event not in {"acquired", "released"}:
                continue
            owner = str(value.get("owner_token") or path.name)
            event_id = value.get("event_id")
            if event_id is None:
                event_id = value.get("event_index")
            identity = (owner, str(event_id) if event_id is not None else f"{path.name}:{line_no}")
            if identity in seen:
                continue
            seen.add(identity)
            pool = str(value.get("pool_id") or "shared")
            slot = str(value.get("slot_id") or "")
            if not slot:
                continue
            raw_capacity = _finite_number(value.get("capacity"))
            event_capacity = int(raw_capacity) if raw_capacity is not None else None
            events.append((observed, path.name, owner, event, f"{pool}:{slot}", line_no,
                           event_capacity))
    events.sort(key=lambda item: (item[0], item[1], item[2], item[5]))
    if not events:
        return {
            "available": False,
            "event_file_count": file_count,
            "event_count": 0,
            "basis": "archived shared-slot event files contain no acquired/released events",
        }
    active: set[str] = set()
    peak = 0
    acquired = released = unmatched_release = 0
    last_event: tuple[float, str] | None = None
    # Capacity is metadata from events, but reading it does not affect active
    # lease counting.  Keep the largest observed value as a useful audit hint.
    capacity: int | None = None
    for observed, _filename, _owner, event, slot, _line_no, event_capacity in events:
        if event_capacity is not None:
            capacity = max(capacity or event_capacity, event_capacity)
        if event == "acquired":
            active.add(slot)
            acquired += 1
        else:
            if slot in active:
                active.remove(slot)
            else:
                unmatched_release += 1
            released += 1
        peak = max(peak, len(active))
        last_event = (observed, event)
    # Do not inspect owner PIDs or task/query payloads.
    return {
        "available": True,
        "event_file_count": file_count,
        "event_count": len(events),
        "acquired_event_count": acquired,
        "released_event_count": released,
        "unmatched_release_count": unmatched_release,
        "peak_active_leases": peak,
        "last_event_active_lease_count": len(active),
        "last_event_type": last_event[1] if last_event else None,
        "last_event_observed_unix": last_event[0] if last_event else None,
        "capacity": capacity,
        "basis": (
            "archived shared-slot event IDs and observed timestamps; last-event "
            "count is historical event evidence, not live GPU utilization"
        ),
    }


def _snapshot_arm(arm: str) -> dict[str, Any]:
    """Reuse the audited training projection for one arm."""
    archive = _arm_archive(arm)
    # The existing training observer is parameterized through module globals.
    # This process is single-threaded, so sequentially switching its archive
    # is deterministic and keeps the established row/detail schema intact.
    previous = (training_observer.ROOT, training_observer.CONTROL,
                training_observer.ARCHIVE)
    training_observer.ROOT = ROOT
    training_observer.CONTROL = CONTROL
    training_observer.ARCHIVE = archive
    try:
        live = training_observer.snapshot()
    finally:
        training_observer.ROOT, training_observer.CONTROL, training_observer.ARCHIVE = previous
    live = _mark_active_tokens_lower_bound(live, unmetered_compaction=True)
    plan, runtime_plan_path = _summary_runtime_plan()
    compaction_policy, compaction_detail = _arm_policy(plan, arm)
    visual = _text_manifest(archive)
    checkpoint = checkpoint_curve(archive / "prediction_checkpoints")
    score = checkpoint.get("latest") or {}
    arm_clock = _read(archive / "ARM_CLOCK.json") or _read(archive / "CLOCK.json")
    arm_clock = arm_clock if isinstance(arm_clock, dict) else {}
    slot_timings, slot_timing_summary = _shared_slot_timings(archive)
    vision = False
    rows = []
    for row in live.get("rows") or []:
        value = dict(row)
        value["arm"] = arm
        value["vision"] = vision
        timing = slot_timings.get(str(value.get("task_id") or ""))
        if timing is not None:
            value["shared_slot_timing"] = timing
        rows.append(value)
    completed_queries = sum(int(row.get("completed_queries") or 0) for row in rows)
    expected_queries = sum(int(row.get("query_count") or 0) for row in rows)
    live.update({
        "run": "rlmsummary",
        "run_id": CONTROL.name,
        "arm": arm,
        "vision": vision,
        "title": ("PUBLIC TRAINING · RLM thinking-off compaction arm · 27B · 15 tasks"
                  if arm == "nonthinking_summary" else
                  "PUBLIC TRAINING · RLM default compaction arm · 27B · 15 tasks"),
        "scope": "PUBLIC TRAINING",
        "training_only": True,
        "labels_used_only_host_side": True,
        "provenance": (
            "PUBLIC TRAINING · matched RLM compaction-policy arm from the same frozen 15-task panel; "
            "text-only delivery. Both arms use the same model, seed, concurrency, context and helper policy. "
            f"Current policy: {compaction_policy} ({compaction_detail}). "
            "Training equivalents are scored "
            "only on this workstation; no public-evaluation labels or query outputs are sent remotely."
        ),
        "variant": f"Compaction policy: {compaction_policy} ({compaction_detail})",
        "summary_policy": ("thinking-off" if arm == "nonthinking_summary" else "default"),
        "compaction_policy": compaction_policy,
        "compaction_output_limit": plan.get("compaction_output_limit", plan.get("root_output_limit")),
        "compaction_native_max_tokens": plan.get("compaction_native_max_tokens"),
        "runtime_plan_path": str(runtime_plan_path),
        "shared_task_slots": plan.get("shared_task_slots", plan.get("global_task_slots")),
        "shared_server_startup": plan.get("shared_server_startup", plan.get("shared_startup")),
        "arm_elapsed_seconds": arm_clock.get("arm_elapsed_seconds"),
        "server_startup_seconds": arm_clock.get("server_startup_seconds"),
        "shared_slot_timing_summary": slot_timing_summary,
        "rows": rows,
        "expected_queries": expected_queries,
        "completed_queries": completed_queries,
        "prediction_checkpoints": checkpoint,
        "full_denominator_training_top1_points": score.get("full_denominator_top1_points"),
        "full_denominator_training_top2_points": score.get("full_denominator_top2_points"),
        "full_denominator_training_top1_rate": score.get("full_denominator_top1_rate"),
        "full_denominator_training_top2_rate": score.get("full_denominator_top2_rate"),
        "checkpoint_score_status": score.get("score_status"),
        "visual_manifest": visual,
        "source": {
            **(live.get("source") or {}),
            "kind": "arc2_public_training",
            "task_count": len(plan.get("task_ids") or []),
            "task_ids": [str(task_id) for task_id in (plan.get("task_ids") or [])],
            "challenge_sha256": plan.get("challenge_sha256"),
            "query_outputs_on_remote": False,
            "query_labels_used_only_host_side": True,
            "arm": arm,
            "vision": vision,
            "matched_pair": CONTROL.name,
        },
    })
    return live


def snapshot() -> dict[str, Any]:
    arms = [_snapshot_arm(arm) for arm in ARMS]
    shared_slot_events = _shared_slot_event_summary(ARCHIVE)
    statuses = [str(arm.get("status") or "queued") for arm in arms]
    if all(status == "complete" for status in statuses):
        status = "complete"
    elif any(status == "running" for status in statuses):
        status = "running"
    elif any(status == "unfinished" for status in statuses):
        status = "unfinished"
    elif any(status == "failed" for status in statuses):
        status = "failed"
    elif any(status == "complete" for status in statuses):
        status = "running"
    else:
        status = "queued"
    plan, runtime_plan_path = _summary_runtime_plan()
    task_ids = [str(task_id) for task_id in (plan.get("task_ids") or [])]
    query_count = sum(len((_read(CONTROL / "bundle/challenges.json").get(task_id) or {}).get("test") or [])
                      for task_id in task_ids)
    flat_rows = [row for arm in arms for row in arm.get("rows") or []]
    return {
        "schema_version": "opencode-rlm-summary-pair-training15-dashboard-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "rlmsummary",
        "run_id": CONTROL.name,
        "title": "PUBLIC TRAINING · RLM compaction-policy pair · Qwen3.8-27B · 15 tasks",
        "scope": "PUBLIC TRAINING",
        "status": status,
        "state": {"name": status, "active": status in {"queued", "running"},
                  "final": status in {"complete", "unfinished", "failed"}},
        "model": plan.get("model"),
        "variant": "Matched compaction-policy pair; output limits inherited",
        "concurrency": plan.get("concurrency"),
        "shared_task_slots": plan.get("shared_task_slots", plan.get("global_task_slots")),
        "shared_server_startup": plan.get("shared_server_startup", plan.get("shared_startup")),
        "shared_slot_events": shared_slot_events,
        "runtime_plan_path": str(runtime_plan_path),
        "expected_tasks": len(task_ids),
        "completed_tasks": {arm["arm"]: arm.get("completed_tasks", 0) for arm in arms},
        "expected_queries": query_count,
        "completed_queries": {arm["arm"]: arm.get("completed_queries", 0) for arm in arms},
        "arms": arms,
        "shared_slot_timing_summaries": {
            arm["arm"]: arm.get("shared_slot_timing_summary") for arm in arms
        },
        "rows": flat_rows,
        "checkpoint_summaries": {arm["arm"]: arm.get("prediction_checkpoints") for arm in arms},
        "source": {
            "kind": "arc2_public_training",
            "selection": plan.get("source"),
            "task_count": len(task_ids),
            "query_count": query_count,
            "task_ids": task_ids,
            "challenge_sha256": plan.get("challenge_sha256"),
            "query_outputs_on_remote": False,
            "query_labels_used_only_host_side": True,
            "solutions_in_generation_bundle": False,
            "archive_root": str(ARCHIVE),
            "remote_run_root": REMOTE.split(":", 1)[1].rstrip("/") if ":" in REMOTE else REMOTE,
            "arms": [{"name": name, "vision": False} for name in ARMS],
            "matched_settings": plan.get("matched_settings"),
        },
        "provenance": (
            "PUBLIC TRAINING · matched RLM compaction-policy pair on the frozen 15-task panel. "
            "The current amendment changes only hidden compaction thinking; model/server settings, text interface, "
            "seed and output limits are matched. "
            "Training top-1/top-2 equivalents and prediction checkpoints are computed on this "
            "workstation. This panel is not public-evaluation evidence."
        ),
        "training_only": True,
        "labels_used_only_host_side": True,
        "exploratory": True,
        "promotion_status": "not_promoted",
        "observation": {
            "arms": {arm["arm"]: arm.get("observation") for arm in arms},
            "records_available": {arm["arm"]: arm.get("observation", {}).get("records_available", 0)
                                  for arm in arms},
        },
    }


def write_snapshot(payload: dict[str, Any]) -> None:
    destination = CONTROL / "LIVE_STATUS.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def _sync(*, final: bool = False) -> None:
    del final
    command = ["rsync", "-a", "--timeout=30", "-e", SSH_OPTIONS,
               "--exclude=scratch/", "--exclude=http_capture/"]
    subprocess.run(command + [REMOTE, str(ARCHIVE) + "/"], check=True, timeout=120)
    # Keep the text-only audit artifacts narrow: only the per-task RLM
    # journals used by the table.  Board images belong to the separate vision
    # pair and are never copied into this arm's archive.
    remote_host, remote_root = REMOTE.split(":", 1)
    for arm in ARMS:
        # The controller creates the arm directory only after the predecessor
        # has completed.  Probe that directory read-only so a normal queued
        # interval does not become a noisy rsync error or an observer failure.
        probe = subprocess.run(
            [*shlex.split(SSH_OPTIONS), remote_host, "test", "-d",
             f"{remote_root.rstrip('/')}/{arm}"],
            check=False, timeout=30,
        )
        if probe.returncode != 0:
            continue
        source = f"{REMOTE}{arm}/"
        destination = ARCHIVE / arm
        journal_command = [
            "rsync", "-a", "--prune-empty-dirs", "--ignore-missing-args",
            "--timeout=30", "-e", SSH_OPTIONS,
            "--include=pilot/", "--include=pilot/scratch/",
            "--include=pilot/scratch/scratch_*/",
            "--include=pilot/scratch/scratch_*/rlm_calls.jsonl",
            "--include=pilot/scratch/scratch_*/training_repl_journal.jsonl",
            "--exclude=*",
        ]
        subprocess.run(journal_command + [source, str(destination) + "/"],
                       check=True, timeout=120)


def sync_opted_in_early_pilot() -> None:
    """Refresh explicitly registered early-answer runs in this observer.

    This does not create another service or alter either model runner. Errors
    stay in each run's health receipt/log, independently of the GH200 pair.
    A registry entry must be enabled and carry an explicit sync configuration
    before a non-default run can be contacted.  This is what permits the 9B
    and 4×L4 workers to coexist without one sync overwriting the other's
    archive or health file.
    """
    registry = _read(ROOT / 'eval_out/early_submission_dashboard.json')
    if not isinstance(registry, dict):
        return
    declared = registry.get('runs')
    if isinstance(declared, dict):
        entries = [(key, value) for key, value in declared.items()
                   if isinstance(key, str) and isinstance(value, dict)]
    elif isinstance(registry.get('run_id'), str):
        entries = [(registry['run_id'], registry)]
    else:
        return
    try:
        from sync_rlm_l4_early_dashboard import sync_once
    except Exception as exc:
        print(json.dumps({'early_pilot_sync_error': f'{type(exc).__name__}: {exc}'}), flush=True)
        return
    for key, metadata in entries:
        if metadata.get('enabled') is not True:
            continue
        if metadata.get('sync_paused') is True:
            print(json.dumps({'early_pilot_sync_skipped': key,
                              'reason': 'provider stopped; historical artifacts retained'}),
                  flush=True)
            continue
        run_id = metadata.get('run_id')
        if not isinstance(run_id, str) or not run_id:
            continue
        sync_config = metadata.get('sync_config')
        if sync_config is None and run_id == 'opencode_rlm_qwen35_9b_training15_l4_20260908':
            sync_config = {}
        if not isinstance(sync_config, dict):
            # A run can be visible in the registry without granting the
            # existing observer enough explicit transport metadata to sync it.
            continue
        try:
            if sync_config.get('transport') == 'local':
                # Local workers write directly to the approved archive.  Use
                # the label-safe host scorer without entering the remote L4
                # rsync path; every path and arm identity remains explicit in
                # the registry entry.
                from observe_opencode_local9b_early_source_pair_training15 import (
                    sync_once_from_metadata,
                )

                health = sync_once_from_metadata(metadata)
                print(json.dumps({'local_early_pair_sync': health.get('status'),
                                  'run_id': health.get('run_id', run_id),
                                  'registry_key': key}), flush=True)
                continue
            if not sync_config:
                health = sync_once()
            else:
                required = ('remote_host', 'remote_port', 'ssh_key',
                            'remote_run_root', 'archive_root', 'plan_path',
                            'challenges_path', 'solutions_path')
                if any(sync_config.get(name) in (None, '') for name in required):
                    print(json.dumps({'early_pilot_sync_skipped': key,
                                      'reason': 'incomplete explicit sync_config'}), flush=True)
                    continue
                health = sync_once(run_id=run_id, **{
                    name: sync_config[name] for name in (
                        'remote_host', 'remote_port', 'ssh_key',
                        'remote_run_root', 'archive_root', 'plan_path',
                        'challenges_path', 'solutions_path', 'score_root')
                    if name in sync_config
                })
            print(json.dumps({'early_pilot_sync': health.get('status'),
                              'run_id': health.get('run_id', run_id),
                              'registry_key': key}), flush=True)
        except Exception as exc:
            print(json.dumps({'early_pilot_sync_error': f'{type(exc).__name__}: {exc}',
                              'run_id': run_id, 'registry_key': key}), flush=True)


def _local9b_early_source_pair_should_keep_observing() -> bool:
    """Keep this managed observer alive for enabled local pair entries.

    The pair has no remote heartbeat.  An explicit arm terminal marker is the
    only completion evidence; missing markers mean queued/running/unknown and
    must remain observable.  This function never starts a worker or infers
    completion from a stale server plan.
    """
    registry = _read(ROOT / 'eval_out/early_submission_dashboard.json')
    if not isinstance(registry, dict):
        return False
    declared = registry.get('runs')
    entries = (declared.items() if isinstance(declared, dict) else
               [(registry.get('run_id'), registry)] if isinstance(registry.get('run_id'), str)
               else [])
    local_entries = [value for _key, value in entries
                     if isinstance(value, dict) and value.get('enabled') is True
                     and isinstance(value.get('sync_config'), dict)
                     and value['sync_config'].get('transport') == 'local'
                     and value['sync_config'].get('pair_run_id') ==
                     'opencode_rlm_local9b_early_source_pair_training15_20260908']
    if not local_entries:
        return False
    for metadata in local_entries:
        sync = metadata['sync_config']
        archive = Path(str(sync.get('archive_root', '')))
        if not archive.is_absolute():
            return True
        terminal = any((archive / marker).is_file()
                       for marker in ('GENERATION_TERMINAL', 'TERMINAL', 'COMPLETED', 'FAILED'))
        if not terminal:
            return True
    # The local pair controller creates the second arm only after the control
    # arm finishes.  Keep this already-managed observer alive during that
    # hand-off so the treatment dispatch receipt can promote its registry
    # entry on the next cycle.  Once the pair itself is terminal, no missing
    # arm can appear and the observer may exit normally.
    try:
        from observe_opencode_local9b_early_source_pair_training15 import PAIR_ROOT

        pair_root = Path(PAIR_ROOT)
        if ((pair_root / 'PAIR_PLAN.json').is_file()
                and not any((pair_root / marker).is_file()
                            for marker in ('PAIR_TERMINAL', 'PAIR_RESULT', 'PAIR_ABORTED'))):
            return True
    except Exception:
        pass
    return False


def sync_opted_in_native_original_l4() -> None:
    """Refresh the explicitly registered native-original L4 run.

    The summary observer is already a managed, long-lived observer.  Keep the
    native-original sync inside that process instead of starting another
    monitor, but require a dispatched ``PLAN.json`` with a registered remote
    root.  A draft plan alone must never cause a remote connection or make the
    dashboard claim that this run exists.
    """
    control = ROOT / "eval_out" / NATIVE_L4_CONTROL_NAME
    plan = _read(control / "PLAN.json")
    if not isinstance(plan, dict) or not plan:
        return
    if plan.get("run_id") not in (None, NATIVE_L4_CONTROL_NAME):
        return
    if plan.get("status") in {"review_pending_not_dispatched", "prepared_not_dispatched"}:
        return
    # ``_read`` returns an empty mapping for a missing file.  Require the
    # explicit remote registration here as well as in ``sync_once`` so a
    # missing PLAN cannot even trigger an import or a failed connection log.
    remote = plan.get("remote") if isinstance(plan.get("remote"), dict) else {}
    receipt = _read(control / "DISPATCH_RECEIPT.json")
    receipt_remote = receipt.get("remote") if isinstance(receipt, dict) else {}
    registered_root = (
        plan.get("remote_root") or remote.get("root") or
        (receipt_remote.get("root") if isinstance(receipt_remote, dict) else None) or
        (receipt.get("remote_root") if isinstance(receipt, dict) else None)
    )
    if not isinstance(registered_root, str) or not registered_root.startswith("/workspace/"):
        return
    plan_host = plan.get("host") if isinstance(plan.get("host"), dict) else {}
    if _provider_stopped(plan.get("instance_id") or plan_host.get("instance_id")):
        print(json.dumps({
            "native_l4_sync_skipped": NATIVE_L4_CONTROL_NAME,
            "reason": "provider stopped; historical artifacts retained",
        }), flush=True)
        return
    # The observer itself performs the full registration, panel-hash, and
    # remote-root validation before any rsync.  Import lazily so a prepared
    # dashboard never gains a new dependency or side effect at startup.
    try:
        from observe_vast_l4_original_native_random15_20260908 import sync_once

        health = sync_once()
        print(json.dumps({
            "native_l4_sync": health.get("status"),
            "run_id": health.get("run_id", NATIVE_L4_CONTROL_NAME),
            "checkpoint_count": health.get("checkpoint_count"),
        }), flush=True)
    except Exception as exc:
        # A transient L4/SSH failure must not stop the managed GH observer.
        print(json.dumps({
            "native_l4_sync_error": f"{type(exc).__name__}: {exc}",
            "run_id": NATIVE_L4_CONTROL_NAME,
        }), flush=True)


def _queue_retired_before_inference(control: Path) -> bool:
    receipt = _read(control / "QUEUE_RETIREMENT.json")
    return (isinstance(receipt, dict)
            and receipt.get("status") == "retired_before_inference"
            and receipt.get("run_id") == control.name
            and receipt.get("started_marker_absent") is True)


def sync_opted_in_pseudocode_crossmodel() -> None:
    """Refresh the explicitly dispatched teacher/coder queue in this process.

    The cross-model queue has a different three-stage schema from the matched
    summary pair, so it is deliberately opt-in and requires a local dispatch
    receipt plus a complete transport declaration.  A prepared plan alone
    cannot cause SSH or rsync activity.  Host-side scoring remains isolated in
    the dedicated observer module and never feeds the remote stages.
    """
    control = ROOT / "eval_out" / "opencode_rlm_pseudocode_crossmodel_training15_20260908"
    if _queue_retired_before_inference(control):
        return
    plan = _read(control / "bundle/PLAN.json")
    if not isinstance(plan, dict) or plan.get("schema") != "opencode-rlm-pseudocode-crossmodel-queue-v1":
        return
    receipt = _read(control / "DISPATCH_RECEIPT.json") or _read(control / "DISPATCH.json")
    if not isinstance(receipt, dict):
        return
    metadata = _read(control / "DASHBOARD_SYNC.json")
    if not isinstance(metadata, dict) or metadata.get("enabled") is not True:
        return
    required = (
        "remote_host", "remote_port", "ssh_key", "remote_run_root", "archive_root",
        "plan_path", "challenges_path", "solutions_path",
    )
    if any(metadata.get(name) in (None, "") for name in required):
        print(json.dumps({"crossmodel_sync_skipped": control.name,
                          "reason": "incomplete explicit DASHBOARD_SYNC.json"}), flush=True)
        return
    try:
        from observe_opencode_rlm_pseudocode_crossmodel_training15 import sync_once

        health = sync_once(
            run_id=str(metadata.get("run_id") or control.name),
            remote_host=str(metadata["remote_host"]),
            remote_port=int(metadata["remote_port"]),
            ssh_key=metadata["ssh_key"],
            remote_run_root=str(metadata["remote_run_root"]),
            archive_root=metadata["archive_root"],
            plan_path=metadata["plan_path"],
            challenges_path=metadata["challenges_path"],
            solutions_path=metadata["solutions_path"],
        )
        print(json.dumps({"crossmodel_sync": health.get("status"),
                          "run_id": health.get("run_id", control.name)}), flush=True)
    except Exception as exc:
        # A transient queue/SSH failure must not stop the managed summary and
        # full120 observations.  The next loop retries the same declaration.
        print(json.dumps({"crossmodel_sync_error": f"{type(exc).__name__}: {exc}",
                          "run_id": control.name}), flush=True)


def _public_crossmodel_dispatch_receipt(control: Path, observer: Any) -> dict[str, Any] | None:
    """Validate the exact public crossmodel dispatch before any remote sync."""
    receipt = _read(control / "DISPATCH_RECEIPT.json")
    if not isinstance(receipt, dict):
        return None
    plan_path = control / "bundle" / "PLAN.json"
    challenges_path = control / "bundle" / "challenges.json"
    try:
        plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        challenge_sha = hashlib.sha256(challenges_path.read_bytes()).hexdigest()
    except OSError:
        return None
    if str(receipt.get("run_id") or "") != observer.RUN_ID:
        return None
    if str(receipt.get("plan_sha256") or "") != plan_sha:
        return None
    receipt_challenge_sha = receipt.get("challenge_sha256")
    if str(receipt_challenge_sha or "") != challenge_sha:
        return None
    try:
        pid = int(receipt.get("controller_pid") or receipt.get("pid") or 0)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    remote_output = receipt.get("remote_run_root") or receipt.get("remote_output")
    declared_output = observer._read(plan_path) or {}
    expected_output = declared_output.get("remote_output") or declared_output.get("output")
    if remote_output is not None and expected_output is not None and str(remote_output) != str(expected_output):
        return None
    return {**receipt, "plan_sha256_verified": plan_sha, "challenge_sha256_verified": challenge_sha}


def sync_opted_in_pseudocode_crossmodel_public() -> None:
    """Refresh the explicitly dispatched public teacher/coder queue.

    This is separate from the older PUBLIC TRAINING crossmodel hook.  A
    corrected public plan alone remains inert; both a matching dispatch
    receipt and an enabled, explicit DASHBOARD_SYNC declaration are required
    before this process performs SSH/rsync or host-side scoring.
    """
    control = ROOT / "eval_out" / PUBLIC_CROSSMODEL_CONTROL_NAME
    plan_path = control / "bundle" / "PLAN.json"
    if not plan_path.is_file():
        return
    try:
        import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as observer
    except Exception:
        return
    plan = observer._read(plan_path)
    if not isinstance(plan, dict) or str(plan.get("run_id") or "") != observer.RUN_ID:
        return
    receipt = _public_crossmodel_dispatch_receipt(control, observer)
    if receipt is None:
        return
    metadata = _read(control / "DASHBOARD_SYNC.json")
    if not isinstance(metadata, dict) or metadata.get("enabled") is not True:
        return
    remote_root = metadata.get("remote_run_root") or receipt.get("remote_run_root") or receipt.get("remote_output")
    archive_root = metadata.get("archive_root") or str(observer.DEFAULT_ARCHIVE)
    required = ("remote_host", "ssh_key", "remote_run_root", "archive_root")
    values = {"remote_run_root": remote_root, "archive_root": archive_root, **metadata}
    if any(values.get(name) in (None, "") for name in required):
        return
    try:
        health = observer.sync_once(
            run_id=observer.RUN_ID,
            remote_host=str(values["remote_host"]),
            remote_port=int(values.get("remote_port") or receipt.get("remote_port") or 22),
            ssh_key=values["ssh_key"],
            remote_run_root=str(remote_root),
            archive_root=archive_root,
            plan_path=metadata.get("plan_path") or plan_path,
            challenges_path=metadata.get("challenges_path") or control / "bundle" / "challenges.json",
            solutions_path=metadata.get("solutions_path") or ROOT / "data" / "arc-agi-2_evaluation_solutions.json",
        )
        print(json.dumps({"crossmodel_public_sync": health.get("status"),
                          "run_id": health.get("run_id", observer.RUN_ID)}), flush=True)
    except Exception as exc:
        print(json.dumps({"crossmodel_public_sync_error": f"{type(exc).__name__}: {exc}",
                          "run_id": observer.RUN_ID}), flush=True)


def sync_opted_in_mixed_helper_gpu_smoke() -> None:
    """Refresh the explicitly dispatched GPU-only preflight projection.

    A prepared plan is intentionally inert.  The adapter validates the exact
    plan hash and run id in ``DISPATCH_RECEIPT.json`` before it performs any
    narrow status-file sync, so this managed observer cannot turn a draft into
    a queued workload or copy model/task artifacts.
    """
    control = ROOT / "eval_out/opencode_rlm_mixed_helper_gpu_smoke_20260908"
    if _queue_retired_before_inference(control):
        return
    plan = _read(control / "PLAN.json")
    if not isinstance(plan, dict) or not plan:
        return
    try:
        from observe_opencode_rlm_mixed_helper_gpu_smoke import sync_once

        health = sync_once()
        print(json.dumps({"mixed_helper_gpu_smoke_sync": health.get("sync_status", "not_synced"),
                          "status": health.get("status"),
                          "run_id": health.get("run_id", control.name)}), flush=True)
    except Exception as exc:
        # A preflight sync failure must not stop the summary observer or any
        # other research panel.  The next managed cycle retries it.
        print(json.dumps({"mixed_helper_gpu_smoke_sync_error": f"{type(exc).__name__}: {exc}",
                          "run_id": control.name}), flush=True)


def sync_opted_in_all9b_training15() -> None:
    """Refresh the explicitly dispatched single-arm Qwen3.5-9B run.

    The arm reuses the vision-pair output layout, but its adapter requires a
    matching frozen plan/dispatch receipt before it can contact the remote
    host. A draft or frozen-but-not-dispatched plan remains hidden and cannot
    add another monitor or remote request.
    """
    control = ROOT / "eval_out/opencode_rlm_all9b_training15_20260908"
    if _queue_retired_before_inference(control):
        return
    if not (control / "PLAN.json").is_file() or not (control / "DISPATCH_RECEIPT.json").is_file():
        return
    try:
        from observe_opencode_rlm_all9b_training15 import sync_once

        health = sync_once()
        print(json.dumps({"all9b_training15_sync": health.get("sync_status", "not_synced"),
                          "status": health.get("status"),
                          "run_id": health.get("run_id", control.name)}), flush=True)
    except Exception as exc:
        print(json.dumps({"all9b_training15_sync_error": f"{type(exc).__name__}: {exc}",
                          "run_id": control.name}), flush=True)


def sync_opted_in_local9b_early_source_pair() -> None:
    """Run the local-only host scorer for explicitly enabled pair arms."""
    registry_path = ROOT / 'eval_out/early_submission_dashboard.json'
    registry = _read(registry_path)
    if not isinstance(registry, dict):
        return
    # The control entry is the explicit opt-in anchor.  Promote the treatment
    # only when its own exact PLAN/challenge/dispatch receipt appears; this is
    # deliberately inside the existing managed observer and never starts a
    # second monitor or touches the local model process.
    try:
        from observe_opencode_local9b_early_source_pair_training15 import (
            auto_activate_dispatched_arm,
        )

        activation = auto_activate_dispatched_arm(registry_path)
        if activation.get('activated') and activation.get('changed'):
            registry = activation.get('registry') or registry
            print(json.dumps({'local_early_pair_activation': activation.get('status'),
                              'run_id': activation.get('run_id'),
                              'registry_key': activation.get('registry_key')}), flush=True)
        elif activation.get('activated'):
            registry = activation.get('registry') or registry
    except Exception as exc:
        # A malformed future arm must not interrupt the summary/GH observer or
        # hide the already-enabled control arm.
        print(json.dumps({'local_early_pair_activation_error':
                          f'{type(exc).__name__}: {exc}'}), flush=True)
    declared = registry.get('runs')
    if isinstance(declared, dict):
        entries = [(key, value) for key, value in declared.items()
                   if isinstance(key, str) and isinstance(value, dict)]
    elif isinstance(registry.get('run_id'), str):
        entries = [(registry['run_id'], registry)]
    else:
        return
    try:
        from observe_opencode_local9b_early_source_pair_training15 import (
            sync_once_from_metadata,
        )
    except Exception as exc:
        print(json.dumps({'local_early_pair_import_error': f'{type(exc).__name__}: {exc}'}),
              flush=True)
        return
    for key, metadata in entries:
        sync = metadata.get('sync_config')
        if (metadata.get('enabled') is not True or not isinstance(sync, dict)
                or sync.get('transport') != 'local'
                or sync.get('pair_run_id') !=
                'opencode_rlm_local9b_early_source_pair_training15_20260908'):
            continue
        try:
            health = sync_once_from_metadata(metadata)
            print(json.dumps({'local_early_pair_sync': health.get('status'),
                              'run_id': health.get('run_id', metadata.get('run_id')),
                              'registry_key': key}), flush=True)
        except Exception as exc:
            # Local checkpoint/score problems are isolated to this arm and do
            # not interrupt the GH200 summary observer or other registry arms.
            print(json.dumps({'local_early_pair_sync_error': f'{type(exc).__name__}: {exc}',
                              'run_id': metadata.get('run_id'),
                              'registry_key': key}), flush=True)


def _mixed_helper_gpu_smoke_should_keep_observing() -> bool:
    """Keep the managed observer alive for an active dispatched preflight."""
    control = ROOT / "eval_out/opencode_rlm_mixed_helper_gpu_smoke_20260908"
    if _queue_retired_before_inference(control):
        return False
    plan = _read(control / "PLAN.json")
    receipt = _read(control / "DISPATCH_RECEIPT.json")
    if not isinstance(plan, dict) or not isinstance(receipt, dict):
        return False
    try:
        from observe_opencode_rlm_mixed_helper_gpu_smoke import snapshot

        current = snapshot()
    except Exception:
        return False
    if current.get("activated") is not True:
        return False
    return bool((current.get("state") or {}).get("active"))


def _all9b_training15_should_keep_observing() -> bool:
    """Keep the managed observer alive while the dispatched 9B arm is live."""
    control = ROOT / "eval_out/opencode_rlm_all9b_training15_20260908"
    if _queue_retired_before_inference(control):
        return False
    if not (control / "PLAN.json").is_file() or not (control / "DISPATCH_RECEIPT.json").is_file():
        return False
    try:
        from observe_opencode_rlm_all9b_training15 import should_keep_observing

        return bool(should_keep_observing())
    except Exception:
        return False


def _crossmodel_should_keep_observing() -> bool:
    """Keep this managed observer alive for an explicitly dispatched queue.

    The summary pair can finish before the three-stage pseudocode queue even
    starts.  A dispatch receipt plus an enabled dashboard declaration is
    enough to keep polling, but only an explicit remote terminal marker lets
    the managed observer exit.  This prevents a predecessor's natural
    completion from silently orphaning the cross-model dashboard.
    """
    control = ROOT / "eval_out/opencode_rlm_pseudocode_crossmodel_training15_20260908"
    if _queue_retired_before_inference(control):
        return False
    metadata = _read(control / "DASHBOARD_SYNC.json")
    if not isinstance(metadata, dict) or metadata.get("enabled") is not True:
        return False
    receipt = _read(control / "DISPATCH_RECEIPT.json")
    if not isinstance(receipt, dict):
        receipt = _read(control / "DISPATCH.json")
    if not isinstance(receipt, dict):
        return False
    archive_value = metadata.get("archive_root")
    archive = Path(str(archive_value)) if archive_value else None
    if archive is not None and ((archive / "TERMINAL").is_file() or
                                (archive / "COMPLETED").is_file()):
        return False
    # If the explicit archive is not present yet, or has no terminal marker,
    # the queue is still queued/running/unknown and must remain observable.
    return True


def _crossmodel_public_should_keep_observing() -> bool:
    """Keep polling the explicitly dispatched public crossmodel queue."""
    control = ROOT / "eval_out" / PUBLIC_CROSSMODEL_CONTROL_NAME
    try:
        import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as observer
    except Exception:
        return False
    if _public_crossmodel_dispatch_receipt(control, observer) is None:
        return False
    metadata = _read(control / "DASHBOARD_SYNC.json")
    if not isinstance(metadata, dict) or metadata.get("enabled") is not True:
        return False
    archive_value = metadata.get("archive_root") or str(observer.DEFAULT_ARCHIVE)
    archive = Path(str(archive_value))
    return not (archive / "TERMINAL").is_file()


def main() -> None:
    if not Path("/media/jcole75/8T").is_mount():
        raise RuntimeError("8T is not mounted")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    deadline = (time.monotonic() + OBSERVATION_SECONDS
                if OBSERVATION_SECONDS is not None else None)
    summary_terminal_synced = False
    while deadline is None or time.monotonic() < deadline:
        if summary_terminal_synced:
            # The matched pair has an immutable terminal snapshot.  Keep this
            # managed process useful for explicitly opted-in successor queues
            # without repeatedly rsyncing the finished summary artifacts.
            # Poll the public crossmodel queue first: the other registered
            # adapters may spend minutes in local/L4 archive synchronization,
            # and must not starve its live teacher progress projection.
            sync_opted_in_pseudocode_crossmodel_public()
            sync_opted_in_early_pilot()
            sync_opted_in_native_original_l4()
            sync_opted_in_pseudocode_crossmodel()
            sync_opted_in_mixed_helper_gpu_smoke()
            sync_opted_in_all9b_training15()
            sync_opted_in_local9b_early_source_pair()
            if not (_crossmodel_should_keep_observing() or
                    _crossmodel_public_should_keep_observing() or
                    _mixed_helper_gpu_smoke_should_keep_observing() or
                    _all9b_training15_should_keep_observing() or
                    _local9b_early_source_pair_should_keep_observing()):
                return
            time.sleep(30)
            continue
        try:
            _sync()
            for arm in ARMS:
                _score_arm(arm)
            payload = snapshot()
            write_snapshot(payload)
            print(json.dumps({"time": payload["generated_utc"],
                              "status": payload["status"],
                              "arms": {arm["arm"]: arm.get("status")
                                       for arm in payload["arms"]}}), flush=True)
            if all((arm.get("observation") or {}).get("terminal_marker")
                   for arm in payload["arms"]):
                _sync(final=True)
                for arm in ARMS:
                    _score_arm(arm)
                write_snapshot(snapshot())
                summary_terminal_synced = True
                # A later explicitly dispatched cross-model queue may still
                # be pending when this matched pair reaches terminal.  Give
                # the opt-in hook one final bounded sync before returning;
                # this still uses the same managed observer and never starts
                # a second process.
                sync_opted_in_pseudocode_crossmodel_public()
                sync_opted_in_pseudocode_crossmodel()
                sync_opted_in_mixed_helper_gpu_smoke()
                sync_opted_in_all9b_training15()
                sync_opted_in_local9b_early_source_pair()
                if (_crossmodel_should_keep_observing() or
                        _crossmodel_public_should_keep_observing() or
                        _mixed_helper_gpu_smoke_should_keep_observing() or
                        _all9b_training15_should_keep_observing() or
                        _local9b_early_source_pair_should_keep_observing()):
                    time.sleep(30)
                    continue
                return
        except (subprocess.SubprocessError, OSError, ValueError, TypeError) as exc:
            payload = snapshot()
            payload["observation_error"] = f"{type(exc).__name__}: {exc}"
            payload["observation_error_utc"] = datetime.now(timezone.utc).isoformat()
            write_snapshot(payload)
            print(json.dumps({"observation_error": str(exc),
                              "status": payload["status"]}), flush=True)
        # Keep the active public crossmodel queue fresh even when a later
        # registered adapter performs a slow archive sync.
        sync_opted_in_pseudocode_crossmodel_public()
        sync_opted_in_early_pilot()
        sync_opted_in_native_original_l4()
        sync_opted_in_pseudocode_crossmodel()
        sync_opted_in_mixed_helper_gpu_smoke()
        sync_opted_in_all9b_training15()
        sync_opted_in_local9b_early_source_pair()
        time.sleep(30)
    # This branch is reachable only when a test or an operator explicitly
    # supplies a finite observation window.  The production observer keeps
    # waiting until both remote arms publish terminal markers.
    payload = snapshot()
    payload["observation_error"] = "Observation window exhausted; remote termination is unknown"
    write_snapshot(payload)
    raise RuntimeError("Observation window exhausted; do not infer remote termination")


if __name__ == "__main__":
    main()
