#!/usr/bin/env python3
"""Host-only observer for the public 27B-teacher -> 27B-coder pilot.

The remote 27B arm receives prompt-only ARC inputs and a frozen teacher handoff.
This observer mirrors only lifecycle markers plus the coder's durable
``submission.json``/``records.json`` pair.  It scores coherent coder
checkpoints against the workstation's public solution file and publishes a
dashboard snapshot.  Teacher handoff counts and cost are context; they are
never a solver score or completed coder-task count.

The default operation is one read-only synchronization.  It does not start
or stop a model, execute a remote command, or send query labels to the host.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as base


RUN_ID = "opencode_teacher_analysis_to_27b_random15_20260909"
CONTROL = ROOT / "eval_out" / RUN_ID
DEFAULT_PREPARATION = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_teacher_analysis_to_27b_random15_20260909_prepared/bundle"
)
DEFAULT_ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
DEFAULT_PLAN = DEFAULT_PREPARATION / "PLAN.json"
DEFAULT_CHALLENGES = DEFAULT_PREPARATION / "challenges.json"
DEFAULT_HANDOFF = DEFAULT_PREPARATION / "teacher_analysis_handoff.json"
DEFAULT_SOLUTIONS = ROOT / "data" / "arc-agi-2_evaluation_solutions.json"
DEFAULT_REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs/" + RUN_ID
DEFAULT_REMOTE_HOST = "ubuntu@192.222.56.189"
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "tpu_key"
STAGE = "coder27"
SCHEMA = "opencode-teacher-analysis-27b-public-host-observer-v1"
PLAN_SCHEMA = "opencode-teacher-analysis-to-27b-plan-v1"


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(_regular(path, "artifact").read_bytes()).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(dict(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_public_binding(
    plan_path: Path = DEFAULT_PLAN,
    challenges_path: Path = DEFAULT_CHALLENGES,
    handoff_path: Path = DEFAULT_HANDOFF,
    *,
    run_id: str = RUN_ID,
) -> tuple[dict[str, Any], dict[str, Any], list[str], dict[str, Any]]:
    """Validate this exact public teacher-analysis/coder binding."""

    plan, challenges, task_ids, binding = base.validate_public_binding(
        Path(plan_path), Path(challenges_path), run_id=run_id,
    )
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"unexpected plan schema: {plan.get('schema')!r}")
    if plan.get("dispatch_mode") != "server_controller_then_direct_existing_coder_arm":
        raise ValueError("plan is not the frozen 27B server-controller coder arm")
    if plan.get("single_code_only") is not True or plan.get("no_task_timeout") is not True:
        raise ValueError("coder policy is not the frozen single-code/no-timeout policy")
    if int(plan.get("original_task_denominator") or 0) != len(task_ids):
        raise ValueError("original task denominator does not match the panel")
    profile = plan.get("server_profile")
    if not isinstance(profile, Mapping):
        raise ValueError("27B server profile is missing")
    if profile.get("model_id") != "qwen38-nvfp4" or profile.get("model_port") != 8006:
        raise ValueError("unexpected 27B model or port binding")
    if int(profile.get("capture_port") or 0) != 8007:
        raise ValueError("unexpected 27B capture proxy binding")
    if int(plan.get("context_size") or 0) != 262144 or int(plan.get("output_limit") or 0) != 32768:
        raise ValueError("27B coder context/output policy differs from the frozen bundle")
    handoff = _regular(Path(handoff_path), "teacher analysis handoff")
    handoff_sha = _sha256(handoff)
    expected_handoff_sha = str(plan.get("teacher_analysis_handoff_sha256") or "")
    if not expected_handoff_sha or handoff_sha != expected_handoff_sha:
        raise ValueError(f"teacher analysis handoff hash mismatch: {handoff_sha} != {expected_handoff_sha}")
    status_counts = plan.get("teacher_analysis_status_counts")
    if not isinstance(status_counts, Mapping):
        raise ValueError("teacher analysis status counts are missing")
    binding = dict(binding)
    binding.update({
        "teacher_analysis_handoff_sha256": handoff_sha,
        "teacher_analysis_status_counts": {
            str(key): int(value or 0) for key, value in status_counts.items()
        },
    })
    return plan, challenges, task_ids, binding


def _teacher_context(plan: Mapping[str, Any], binding: Mapping[str, Any]) -> dict[str, Any]:
    cost = plan.get("teacher_cost")
    cost = dict(cost) if isinstance(cost, Mapping) else {}
    totals = cost.get("numeric_usage_totals")
    totals = dict(totals) if isinstance(totals, Mapping) else {}
    counts = binding.get("teacher_analysis_status_counts")
    counts = dict(counts) if isinstance(counts, Mapping) else {}
    return {
        "model_family": cost.get("model_family", "Qwen3.8-27B NVFP4"),
        "model_id": cost.get("model_id", "qwen38-nvfp4"),
        "startup_inclusive_seconds": cost.get("startup_inclusive_seconds"),
        "tokens": {
            "prompt": int(totals.get("prompt_tokens") or 0),
            "completion": int(totals.get("completion_tokens") or 0),
            "total": int(totals.get("total_tokens") or 0),
        },
        "status_counts": counts,
        "charge_scope": cost.get(
            "charge_scope",
            "all 15 teacher tasks, including unfinished/length-finished entries",
        ),
        "score_available": False,
        "interpretation": "Teacher handoff context only; it carries no ARC solve score.",
    }


def _marker_text(archive: Path, name: str, *, limit: int = 600) -> str | None:
    path = archive / name
    try:
        if path.is_symlink() or not path.is_file():
            return None
        return path.read_text(encoding="utf-8", errors="replace")[:limit].strip() or None
    except OSError:
        return None


def _root_result_status(archive: Path) -> str:
    value = _read(archive / "RESULT.json")
    if not isinstance(value, Mapping):
        return "unknown"
    status = str(value.get("status") or value.get("outcome") or value.get("state") or "").lower()
    if status in {"complete", "completed", "success", "succeeded"}:
        return "complete"
    if status in {"failed", "failure", "error", "cancelled", "canceled"}:
        return "failed"
    return status or "unknown"


def _queue_status(archive: Path) -> dict[str, Any] | None:
    """Read the explicit queue marker without treating it as coder progress."""
    for name in ("QUEUE_STATUS.json", "queue_status.json", "QUEUE_RECEIPT.json"):
        value = _read(archive / name)
        if isinstance(value, dict):
            return value
    return None


def _queue_state(value: Mapping[str, Any] | None) -> str | None:
    if not isinstance(value, Mapping):
        return None
    raw = value.get("status") or value.get("state") or value.get("outcome")
    state = str(raw or "").lower()
    if state in {"waiting", "waiting_for_predecessor", "waiting_for_gpu", "admitted"}:
        return "queued"
    if state in {"complete", "completed", "success", "succeeded", "terminal"}:
        return "complete"
    if state in {"failed", "failure", "error", "cancelled", "canceled"}:
        return "failed"
    if state in {"queued", "starting", "running"}:
        return state
    return state or None


def _arm_receipt(stage_root: Path) -> dict[str, Any]:
    output = base._stage_output(stage_root)
    for path in (
        stage_root / "output" / "ARM_RECEIPT.json",
        output / "ARM_RECEIPT.json",
        stage_root / "ARM_RECEIPT.json",
        stage_root / "output" / "RESULT.json",
        output / "RESULT.json",
    ):
        value = _read(path)
        if isinstance(value, dict):
            return value
    return {}


def _arm_status(stage_root: Path, archive: Path, *, terminal: bool, expected: int) -> str:
    """Project the wrapper's ARM_RECEIPT into the public observer states."""

    receipt = _arm_receipt(stage_root)
    receipt_status = str(receipt.get("status") or receipt.get("outcome") or "").lower()
    payload = base._records_payload(stage_root)
    records = base._record_map(payload)
    if receipt_status in {"failed", "failure", "error", "cancelled", "canceled"}:
        return "failed"
    if receipt_status in {"complete", "completed", "success", "succeeded"}:
        return "complete" if len(records) >= expected else "unfinished"
    if terminal:
        return "unfinished"
    if records or (stage_root / "PROCESS.json").is_file() or (stage_root / "output" / "PROCESS.json").is_file():
        return "running"
    if (archive / "STARTED").is_file():
        return "running"
    return "queued"


def _arm_terminal_success(stage_root: Path, *, terminal: bool, expected: int) -> bool:
    """Accept the frozen arm's durable receipt when STATUS/CLOCK are absent."""
    if base._stage_terminal_success(stage_root, terminal=terminal):
        return True
    if not terminal:
        return False
    receipt = _arm_receipt(stage_root)
    status = str(receipt.get("status") or receipt.get("outcome") or "").lower()
    if status not in {"complete", "completed", "success", "succeeded"}:
        return False
    if receipt.get("complete") is not True or receipt.get("exit_code") not in (0, None):
        return False
    child = receipt.get("child_outputs")
    if not isinstance(child, Mapping) or child.get("terminal_query_coverage_valid") is not True:
        return False
    records = base._record_map(base._records_payload(stage_root))
    return len(records) >= expected


def _stage_projection(
    *,
    archive: Path,
    task_ids: list[str],
    challenges: Mapping[str, Any],
    terminal: bool,
    run_started_unix: float | None,
    run_end_unix: float | None,
    observed_unix: float,
    final_allowed: bool,
) -> dict[str, Any]:
    stage_root = archive / STAGE
    stage = base._stage_projection(
        STAGE, stage_root, archive=archive, task_ids=task_ids,
        challenges=challenges, terminal=terminal, run_started_unix=run_started_unix,
        run_end_unix=run_end_unix, observed_unix=observed_unix,
        final_allowed=final_allowed,
    )
    status = _arm_status(stage_root, archive, terminal=terminal, expected=len(task_ids))
    stage["status"] = status
    stage["label"] = "27B OpenCode coder · 27B teacher-analysis context"
    if status == "failed":
        # A failed wrapper can leave no per-task records.  Make that terminal
        # condition visible rather than leaving every absent task looking
        # queued.  Existing scored rows remain intact if failure was later.
        for row in stage.get("rows") or []:
            if isinstance(row, dict) and row.get("status") in {"queued", "running", "unfinished"}:
                row["status"] = "failed"
        stage["failed_processes"] = max(
            int(stage.get("failed_processes") or 0),
            len(task_ids) - int(stage.get("completed_tasks") or 0),
        )
    return stage


def project_snapshot(
    *,
    plan_path: Path = DEFAULT_PLAN,
    challenges_path: Path = DEFAULT_CHALLENGES,
    handoff_path: Path = DEFAULT_HANDOFF,
    solutions_path: Path = DEFAULT_SOLUTIONS,
    archive_root: Path = DEFAULT_ARCHIVE,
    run_id: str = RUN_ID,
    observed_unix: float | None = None,
) -> dict[str, Any]:
    """Build one label-safe snapshot from a synchronized local archive."""

    plan, challenges, task_ids, binding = validate_public_binding(
        plan_path, challenges_path, handoff_path, run_id=run_id,
    )
    solutions = _read(_regular(Path(solutions_path), "host public solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host public solutions are invalid")
    del solutions  # scoring is performed by _score_stage during sync_once
    archive = Path(archive_root)
    observed = time.time() if observed_unix is None else float(observed_unix)
    queue_status = _queue_status(archive)
    queue_state = _queue_state(queue_status)
    run_started = base._started_unix(archive)
    terminal = (archive / "TERMINAL").is_file()
    completed_marker = (archive / "COMPLETED").is_file()
    failed_marker = (archive / "FAILED").is_file()
    run_end = base._marker_unix(archive, ("TERMINAL", "COMPLETED")) if terminal or completed_marker else None
    root_result = _root_result_status(archive)
    stage_root = archive / STAGE
    arm_terminal_success = _arm_terminal_success(
        stage_root, terminal=terminal, expected=len(task_ids),
    )
    root_result_missing = root_result == "unknown" and arm_terminal_success
    # A final score is permitted only after the wrapper and root both give
    # explicit successful terminal evidence and a coherent full checkpoint.
    final_allowed = bool(
        completed_marker and terminal and not failed_marker
        and (root_result == "complete" or root_result_missing)
        and base._has_final_checkpoint(archive, STAGE)
        and arm_terminal_success
    )
    stage = _stage_projection(
        archive=archive, task_ids=task_ids, challenges=challenges, terminal=terminal,
        run_started_unix=run_started, run_end_unix=run_end, observed_unix=observed,
        final_allowed=final_allowed,
    )
    latest = (stage.get("checkpoint") or {}).get("latest")
    if (final_allowed and isinstance(latest, Mapping)
            and latest.get("final") is True
            and latest.get("score_status") == "final"):
        stage["official_top1_points"] = latest.get("official_top1_points")
        stage["official_top2_points"] = latest.get("official_top2_points")
        stage["score_status"] = "final"
        stage["final_score_allowed"] = True
    if failed_marker or root_result == "failed":
        status = "failed"
    elif final_allowed:
        status = "complete"
    elif terminal:
        status = "terminal_incomplete"
    elif queue_state in {"queued", "starting", "running"} and not (archive / "STARTED").is_file():
        # A dispatcher can publish a queue state before the controller owns
        # the remote run root.  Keep that state visible, but do not invent
        # coder rows or progress from the queue receipt.
        status = queue_state
    elif (archive / "STARTED").is_file():
        status = "running"
    else:
        status = "queued"
    if status == "failed":
        failure = _marker_text(archive, "FAILED")
        if not failure:
            receipt = _arm_receipt(stage_root)
            failure = str(receipt.get("error") or "Remote coder/controller failed; no score is authorized.")
    else:
        failure = None
    pipeline_elapsed = None
    pipeline_end = run_end if run_end is not None else observed
    if run_started is not None and pipeline_end >= run_started:
        pipeline_elapsed = pipeline_end - run_started
    teacher = _teacher_context(plan, binding)
    source = {
        "kind": "arc2_public_evaluation",
        "panel": plan.get("panel", "random15"),
        "task_count": len(task_ids),
        "query_count": binding["query_count"],
        "task_ids": task_ids,
        "challenge_sha256": binding["challenge_sha256"],
        "teacher_analysis_handoff_sha256": binding["teacher_analysis_handoff_sha256"],
        "query_labels_used_only_host_side": True,
        "query_outputs_on_remote": False,
        "solutions_in_generation_bundle": False,
        "plan_path": str(plan_path),
        "archive_root": str(archive),
        "remote_run_root": plan.get("remote_output") or plan.get("output"),
    }
    return {
        "schema_version": SCHEMA,
        "generated_utc": datetime.fromtimestamp(observed, timezone.utc).isoformat(),
        "run": "teacheranalysis27b",
        "run_id": run_id,
        "title": "PUBLIC EVALUATION · 27B teacher analysis → 27B coder · random15",
        "scope": "PUBLIC EVALUATION",
        "training_only": False,
        "status": status,
        "state": {"name": status, "active": status in {"queued", "running"},
                  "final": status in {"complete", "terminal_incomplete", "failed"}},
        "current_stage": STAGE if status in {"queued", "running"} else None,
        "current_stage_progress": stage,
        "expected_tasks": len(task_ids),
        "expected_queries": binding["query_count"],
        "completed_tasks": int(stage.get("completed_tasks") or 0),
        "completed_queries": int((stage.get("checkpoint") or {}).get("latest", {}).get("completed_queries") or 0),
        "observed_records_tasks": int(stage.get("observed_records_tasks") or 0),
        "stages": [stage],
        "arms": [stage],
        "rows": [{**row, "stage": STAGE, "stage_label": stage["label"],
                  "score_source": "host_public_solutions"}
                 for row in stage.get("rows") or []],
        "official_top1_points": stage.get("official_top1_points") if final_allowed else None,
        "official_top2_points": stage.get("official_top2_points") if final_allowed else None,
        "completed_official_top1_points": stage.get("official_equivalent_top1_points"),
        "completed_official_top2_points": stage.get("official_equivalent_top2_points"),
        "score_status": stage.get("score_status", "unavailable"),
        "final_score_allowed": final_allowed,
        "model": "Qwen3.8-27B NVFP4",
        "model_id": "qwen38-nvfp4",
        "concurrency": int(plan.get("concurrency") or 15),
        "teacher_context": teacher,
        "teacher_charge": teacher,
        "source": source,
        "provenance": (
            "PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). The 27B teacher "
            "analysis is frozen context for the isolated 27B executable coder. Teacher "
            "entries are charged for timing/tokens but have no solve score. Coder scores "
            "are host-only and remain full-denominator interim equivalents until a "
            "coherent terminal checkpoint is authorized."
        ),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "leaderboard_eligible": False,
        "promotion_status": "not_promoted",
        "root_result_status": root_result,
        "protocol_status": "arm_authoritative" if root_result_missing else
                           ("clean" if root_result == "complete" else "unknown"),
        "protocol_warning": (
            "This frozen controller does not emit generic root RESULT.json; "
            "ARM_RECEIPT + COMPLETED + TERMINAL + the full host checkpoint are "
            "authoritative for this completed arm."
            if root_result_missing else None
        ),
        "queue_status": queue_status,
        "queue_state": queue_state,
        "queue_waiting_for": (queue_status or {}).get("waiting_for") if isinstance(queue_status, Mapping) else None,
        "root_markers": {"started": (archive / "STARTED").is_file(),
                         "completed": completed_marker, "failed": failed_marker,
                         "terminal": terminal},
        "failure": failure,
        "error": failure,
        "timing": {
            "pipeline_start_unix": run_started,
            "pipeline_elapsed_seconds": pipeline_elapsed,
            "pipeline_elapsed_frozen": run_end is not None,
            "pipeline_end_unix": run_end,
            "pipeline_time_basis": "local observation minus root STARTED; includes teacher charge and coder startup",
            "coder_only_time_basis": "coder ARM_RECEIPT/PREDICTION checkpoint timing when available",
            "stage_timings": {STAGE: stage.get("clock") or {}},
        },
        "checkpoint_summaries": {STAGE: stage.get("checkpoint") or {}},
    }


def _rsync_named(
    *,
    remote_host: str,
    remote_port: int,
    ssh_key: Path,
    remote_root: str,
    archive_root: Path,
    remote_sudo: bool = False,
) -> None:
    """Mirror lifecycle and coder result files without raw request traces."""

    if not remote_root.startswith("/"):
        raise ValueError("remote_run_root must be absolute")
    _regular(ssh_key, "SSH key")
    archive_root.mkdir(parents=True, exist_ok=True)
    includes = [
        "REMOTE_DISPATCH.json", "STARTED", "COMPLETED", "FAILED", "TERMINAL",
        "RESULT.json", "CLOCK.json", "QUEUE_STATUS.json", "queue_status.json",
        "QUEUE_RECEIPT.json",
        f"{STAGE}/", f"{STAGE}/STATUS.json", f"{STAGE}/CLOCK.json",
        f"{STAGE}/RESULT.json", f"{STAGE}/ARM_RECEIPT.json", f"{STAGE}/DISPATCH.json",
        f"{STAGE}/PROCESS.json", f"{STAGE}/output/", f"{STAGE}/output/records.json",
        f"{STAGE}/output/records.json.pending", f"{STAGE}/output/submission.json",
        f"{STAGE}/output/RESULT.json", f"{STAGE}/output/ARM_RECEIPT.json",
        f"{STAGE}/output/DISPATCH.json", f"{STAGE}/output/PROCESS.json",
        f"{STAGE}/records.json", f"{STAGE}/records.json.pending",
        f"{STAGE}/submission.json",
    ]
    command = [
        "rsync", "-a", "--timeout=30", "--prune-empty-dirs", "--ignore-missing-args",
        "-e", f"ssh -i {ssh_key} -p {int(remote_port)} -o BatchMode=yes -o ConnectTimeout=10",
    ]
    if remote_sudo:
        command.append("--rsync-path=sudo -n rsync")
    for pattern in includes:
        command.extend(["--include", pattern])
    command.extend(["--exclude", "*", f"{remote_host}:{remote_root.rstrip('/')}/", str(archive_root) + "/"])
    subprocess.run(command, check=True, timeout=120)


def _reconcile_pending(
    *, remote_host: str, remote_port: int, ssh_key: Path,
    remote_root: str, archive_root: Path, remote_sudo: bool = False,
) -> None:
    """Remove a stale local pending marker only after an absent remote probe."""

    remote_path = f"{remote_root.rstrip('/')}/{STAGE}/output/records.json.pending"
    probe = [
        "ssh", "-i", str(ssh_key), "-p", str(int(remote_port)),
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", remote_host,
        *( ["sudo", "-n"] if remote_sudo else [] ), "test", "-f", remote_path,
    ]
    result = subprocess.run(probe, check=False, timeout=30)
    if result.returncode != 1:
        return
    for local in (archive_root / STAGE / "output" / "records.json.pending",
                  archive_root / STAGE / "records.json.pending"):
        try:
            local.unlink()
        except FileNotFoundError:
            pass


def sync_once(
    *,
    remote_host: str = DEFAULT_REMOTE_HOST,
    remote_port: int = 22,
    ssh_key: str | Path = DEFAULT_SSH_KEY,
    remote_run_root: str = DEFAULT_REMOTE_ROOT,
    archive_root: str | Path = DEFAULT_ARCHIVE,
    plan_path: str | Path = DEFAULT_PLAN,
    challenges_path: str | Path = DEFAULT_CHALLENGES,
    handoff_path: str | Path = DEFAULT_HANDOFF,
    solutions_path: str | Path = DEFAULT_SOLUTIONS,
    run_id: str = RUN_ID,
    control_root: str | Path | None = None,
    observed_unix: float | None = None,
    remote_sudo: bool = False,
) -> dict[str, Any]:
    """Mirror, host-score, and write one ``LIVE_STATUS.json`` snapshot."""

    plan_file, challenge_file, handoff_file, solution_file = map(
        Path, (plan_path, challenges_path, handoff_path, solutions_path)
    )
    plan, challenges, task_ids, binding = validate_public_binding(
        plan_file, challenge_file, handoff_file, run_id=run_id,
    )
    solutions = _read(_regular(solution_file, "host public solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host public solutions are invalid")
    archive = Path(archive_root)
    _rsync_named(
        remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
        remote_root=remote_run_root, archive_root=archive, remote_sudo=remote_sudo,
    )
    _reconcile_pending(
        remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
        remote_root=remote_run_root, archive_root=archive, remote_sudo=remote_sudo,
    )
    observed = time.time() if observed_unix is None else float(observed_unix)
    checkpoint: dict[str, Any] | None = None
    stage_root = archive / STAGE
    if stage_root.exists():
        checkpoint = base._score_stage(
            STAGE, stage_root, archive=archive, task_ids=task_ids,
            challenges=challenges, solutions=solutions,
            run_started_unix=base._started_unix(archive), observed_unix=observed,
            run_id=run_id,
        )
    snapshot = project_snapshot(
        plan_path=plan_file, challenges_path=challenge_file, handoff_path=handoff_file,
        solutions_path=solution_file, archive_root=archive, run_id=run_id,
        observed_unix=observed,
    )
    snapshot["dashboard"] = {
        "stage_roots": {STAGE: str(stage_root)},
        "observer_control_root": str(Path(control_root) if control_root is not None else CONTROL),
    }
    snapshot["sync"] = {
        "status": "ok", "observed_unix": observed, "run_id": run_id,
        "remote_host": remote_host, "remote_port": int(remote_port),
        "remote_run_root": remote_run_root, "archive_root": str(archive),
        "binding": binding, "checkpoint_published": bool(checkpoint),
        "checkpoint": {
            key: checkpoint.get(key) for key in (
                "checkpoint_id", "score_status", "full_denominator_top1_points",
                "full_denominator_top2_points",
            ) if isinstance(checkpoint, Mapping) and key in checkpoint
        },
        "solutions_host_only": True,
        "raw_remote_traces_synced": False,
    }
    destination = Path(control_root) if control_root is not None else CONTROL
    _atomic_json(destination / "LIVE_STATUS.json", snapshot)
    _atomic_json(destination / "SYNC_HEALTH.json", snapshot["sync"])
    return snapshot


def _parser() -> Any:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-host", default=DEFAULT_REMOTE_HOST)
    parser.add_argument("--remote-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)
    parser.add_argument("--remote-run-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--control-root", type=Path, default=CONTROL)
    parser.add_argument("--remote-sudo", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    result = sync_once(
        remote_host=args.remote_host, remote_port=args.remote_port, ssh_key=args.ssh_key,
        remote_run_root=args.remote_run_root, archive_root=args.archive_root,
        plan_path=args.plan, challenges_path=args.challenges, handoff_path=args.handoff,
        solutions_path=args.solutions, run_id=args.run_id, control_root=args.control_root,
        remote_sudo=args.remote_sudo,
    )
    print(json.dumps({
        "run_id": result.get("run_id"), "status": result.get("status"),
        "completed_tasks": result.get("completed_tasks"),
        "completed_official_top2_points": result.get("completed_official_top2_points"),
        "sync": result.get("sync"),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
