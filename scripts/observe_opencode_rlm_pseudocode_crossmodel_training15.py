#!/usr/bin/env python3
"""Synchronize and project the explicit pseudocode cross-model training run.

The queue controller never sees ARC solutions and never scores a query.  This
observer is the opposite boundary: it copies only named lifecycle/record
receipts from the registered remote run, scores coder submissions against the
workstation's frozen training solutions, and publishes immutable prediction
checkpoints.  It has no default remote connection; callers must provide the
run root, archive, plan, panel, and solution paths explicitly.  The managed
summary observer can call :func:`sync_once` as an opt-in hook without starting
another service.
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
RUN_ID = "opencode_rlm_pseudocode_crossmodel_training15_20260908"
CONTROL = ROOT / "eval_out" / RUN_ID
DEFAULT_ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
STAGES = ("teacher27", "coder27", "coder9")
CODER_STAGES = ("coder27", "coder9")
SCHEMA = "opencode-rlm-pseudocode-crossmodel-dashboard-v1"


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
    return hashlib.sha256(_regular(path, "challenge file").read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _number(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _task_ids(plan: Mapping[str, Any], challenges: Mapping[str, Any]) -> list[str]:
    panel = plan.get("panel") if isinstance(plan.get("panel"), Mapping) else {}
    values = plan.get("task_ids") or panel.get("task_ids") or list(challenges)
    return [str(value) for value in values if str(value) in challenges]


def _validate_binding(
    plan_path: Path,
    challenges_path: Path,
    *,
    run_id: str,
) -> tuple[dict[str, Any], dict[str, Any], list[str], dict[str, Any]]:
    plan = _read(_regular(plan_path, "cross-model plan"))
    if not isinstance(plan, dict):
        raise ValueError("cross-model plan is not a JSON object")
    plan_run_id = str(plan.get("run_id") or run_id)
    if plan_run_id != run_id:
        raise ValueError(f"plan run_id mismatch: {plan_run_id!r} != {run_id!r}")
    challenges = _read(_regular(challenges_path, "frozen challenge panel"))
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("frozen challenge panel is empty or invalid")
    actual_sha = _sha256(challenges_path)
    panel = plan.get("panel") if isinstance(plan.get("panel"), Mapping) else {}
    expected_sha = (
        plan.get("challenge_sha256")
        or plan.get("source_sha256")
        or panel.get("sha256")
        or panel.get("challenge_sha256")
    )
    if expected_sha is not None and str(expected_sha) != actual_sha:
        raise ValueError(f"challenge hash mismatch: {actual_sha} != {expected_sha}")
    if not expected_sha:
        # A queue plan without a binding is not safe to score.  The queue may
        # still be shown as prepared by the dashboard, but this observer must
        # not turn an unbound artifact into a host score.
        raise ValueError("cross-model plan has no frozen challenge hash")
    task_ids = _task_ids(plan, challenges)
    if not task_ids:
        raise ValueError("cross-model plan has no tasks in the frozen panel")
    binding = {
        "challenge_sha256": actual_sha,
        "task_count": len(task_ids),
        "task_ids": task_ids,
        "query_count": sum(len((challenges[task].get("test") or [])) for task in task_ids),
    }
    return plan, challenges, task_ids, binding


def _stage_output(stage_root: Path) -> Path:
    nested = stage_root / "output"
    if nested.is_dir() and any((nested / name).is_file() for name in ("records.json", "submission.json")):
        return nested
    return stage_root


def _records_payload(stage_root: Path) -> dict[str, Any]:
    output = _stage_output(stage_root)
    for candidate in (output / "records.json", stage_root / "records.json"):
        value = _read(candidate)
        if isinstance(value, dict):
            return value
    return {}


def _record_map(payload: Mapping[str, Any], *, teacher: bool) -> dict[str, dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    tasks = payload.get("tasks")
    if teacher and isinstance(tasks, Mapping):
        for task_id, record in tasks.items():
            if isinstance(record, Mapping):
                item = dict(record)
                item.setdefault("task_id", str(task_id))
                raw.append(item)
    records = payload.get("records")
    if isinstance(records, list):
        raw.extend(item for item in records if isinstance(item, Mapping))
    if not raw and isinstance(payload.get("task_id"), str):
        raw.append(dict(payload))
    result: dict[str, dict[str, Any]] = {}
    for raw_record in raw:
        task_id = str(raw_record.get("task_id") or "")
        if not task_id:
            continue
        inner = raw_record.get("result") if isinstance(raw_record.get("result"), Mapping) else raw_record
        merged = {**dict(raw_record), **dict(inner), "task_id": task_id}
        old = result.get(task_id)
        if old is None:
            result[task_id] = merged
            continue
        old_done = str(old.get("status") or "").lower() in {"complete", "completed", "finished", "success"}
        new_done = str(merged.get("status") or "").lower() in {"complete", "completed", "finished", "success"}
        if new_done and not old_done:
            result[task_id] = merged
        elif new_done == old_done and (merged.get("finished_unix") or 0) >= (old.get("finished_unix") or 0):
            result[task_id] = merged
    return result


def _usage(record: Mapping[str, Any]) -> tuple[dict[str, int], bool]:
    usage: Any = record.get("usage") or record.get("tokens")
    token_record = record.get("token_record")
    if not isinstance(usage, Mapping) and isinstance(token_record, Mapping):
        usage = token_record.get("root_model_usage") or token_record.get("usage")
    if not isinstance(usage, Mapping) and isinstance(record.get("model_result"), Mapping):
        usage = record["model_result"].get("usage")
    usage = usage if isinstance(usage, Mapping) else {}
    # Native coder records often keep per-step provider usage only in their
    # ``stages`` list.  Sum those stages when no aggregate is present; this is
    # task-scoped and avoids the multi-query row duplication that the native
    # observer explicitly guards against.
    if not usage and isinstance(record.get("stages"), list):
        aggregate = {"prompt": 0, "completion": 0, "total": 0}
        for stage in record["stages"]:
            if not isinstance(stage, Mapping):
                continue
            stage_usage = stage.get("usage")
            if not isinstance(stage_usage, Mapping) and isinstance(stage.get("model_result"), Mapping):
                stage_usage = stage["model_result"].get("usage")
            if not isinstance(stage_usage, Mapping):
                continue
            prompt = _number(stage_usage.get("prompt", stage_usage.get("prompt_tokens", stage_usage.get("input_tokens"))))
            completion = _number(stage_usage.get("completion", stage_usage.get("completion_tokens", stage_usage.get("output_tokens"))))
            total = _number(stage_usage.get("total", stage_usage.get("total_tokens"))) or prompt + completion
            aggregate["prompt"] += prompt
            aggregate["completion"] += completion
            aggregate["total"] += total
        usage = aggregate if any(aggregate.values()) else {}
    prompt = _number(usage.get("prompt", usage.get("prompt_tokens", usage.get("input_tokens"))))
    completion = _number(usage.get("completion", usage.get("completion_tokens", usage.get("output_tokens"))))
    total = _number(usage.get("total", usage.get("total_tokens"))) or prompt + completion
    accounting: Any = record.get("usage_accounting")
    if not isinstance(accounting, Mapping) and isinstance(token_record, Mapping):
        accounting = token_record.get("root_usage_accounting")
    if not isinstance(accounting, Mapping) and isinstance(record.get("model_result"), Mapping):
        accounting = record["model_result"].get("usage_accounting")
    incomplete = isinstance(accounting, Mapping) and (
        accounting.get("scope") not in (None, "full_generation")
        or accounting.get("interrupted_generation_tokens_included") is False
    )
    if isinstance(record.get("stages"), list):
        for stage in record["stages"]:
            if not isinstance(stage, Mapping):
                continue
            stage_accounting = stage.get("usage_accounting")
            if not isinstance(stage_accounting, Mapping) and isinstance(stage.get("model_result"), Mapping):
                stage_accounting = stage["model_result"].get("usage_accounting")
            if isinstance(stage_accounting, Mapping) and (
                stage_accounting.get("scope") not in (None, "full_generation")
                or stage_accounting.get("interrupted_generation_tokens_included") is False
            ):
                incomplete = True
    if isinstance(token_record, Mapping) and token_record.get("helper_usage_included") is False:
        # A root-only usage record cannot be treated as exact merely because
        # the helper-call count is absent.  Only an explicit numeric zero is
        # enough to establish that no unaccounted helper generation exists.
        helper = record.get("rlm") if isinstance(record.get("rlm"), Mapping) else {}
        helper_calls = helper.get("helper_calls")
        if not isinstance(helper_calls, (int, float)) or helper_calls < 0:
            incomplete = True
        elif helper_calls > 0:
            incomplete = True
    return {"prompt": prompt, "completion": completion, "total": total}, bool(incomplete)


def _status(stage_root: Path, records: Mapping[str, Any], *, terminal: bool, expected: int) -> str:
    value = _read(stage_root / "STATUS.json")
    state = str(value.get("state") if isinstance(value, Mapping) else "").lower()
    if state in {"completed", "complete", "success"}:
        return "complete" if len(records) >= expected else "unfinished"
    if state in {"failed", "error"}:
        return "failed"
    if state in {"running", "waiting_for_model", "admission_preflight"}:
        return "running"
    clock = _read(stage_root / "CLOCK.json")
    if state == "terminal" and isinstance(clock, Mapping):
        if clock.get("error"):
            return "failed"
        if clock.get("completed_unix") is not None:
            return "complete" if len(records) >= expected else "unfinished"
    if any(str(item.get("status") or "").lower() in {"complete", "completed", "success"}
           for item in records.values() if isinstance(item, Mapping)):
        # Per-task records alone are not a stage-success receipt.  A parent
        # terminal marker can accompany a partial/failed stage, so preserve
        # that uncertainty until STATUS/CLOCK/RESULT explicitly confirms the
        # stage outcome.
        return "running" if not terminal else "unfinished"
    if state == "terminal":
        return "unfinished" if terminal else "unknown"
    return "queued"


def _started_unix(archive: Path) -> float | None:
    for path in (archive / "STARTED", archive / "CLOCK.json"):
        try:
            value = _read(path) if path.name.endswith(".json") else path.read_text(encoding="utf-8").strip()
            if isinstance(value, Mapping):
                value = value.get("queued_unix") or value.get("generation_started_unix")
            return float(value)
        except (OSError, UnicodeDecodeError, TypeError, ValueError):
            continue
    return None


def _stage_projection(
    stage_name: str,
    stage_root: Path,
    *,
    task_ids: list[str],
    challenges: Mapping[str, Any],
    solutions: Mapping[str, Any],
    terminal: bool,
    score: Mapping[str, Any] | None,
) -> dict[str, Any]:
    teacher = stage_name == "teacher27"
    payload = _records_payload(stage_root)
    records = _record_map(payload, teacher=teacher)
    status = _status(stage_root, records, terminal=terminal, expected=len(task_ids))
    task_scores = {
        str(item.get("task_id")): item for item in (score or {}).get("task_scores", [])
        if isinstance(item, Mapping)
    }
    rows: list[dict[str, Any]] = []
    totals = {"prompt": 0, "completion": 0, "total": 0}
    tokens_available = False
    usage_incomplete = False
    complete = 0
    training_passes = 0
    for task_id in task_ids:
        record = records.get(task_id) or {}
        rec_status = str(record.get("status") or "").lower()
        # Coder records are emitted only after the task's host execution has
        # reached its terminal outcome and do not carry a top-level status in
        # the native fallback format.  A present coder record therefore counts
        # as completed even when ``training_ok_final`` is false.
        done = rec_status in {"complete", "completed", "finished", "success"} or (not teacher and bool(record))
        if done:
            complete += 1
        training_ok = record.get("training_ok_final", record.get("training_ok"))
        if training_ok is True:
            training_passes += 1
        usage, incomplete = _usage(record)
        usage_incomplete = usage_incomplete or incomplete
        tokens_available = tokens_available or bool(usage["total"])
        for key in totals:
            totals[key] += usage[key]
        task_score = task_scores.get(task_id) or {}
        if done:
            row_status = "complete"
        elif record:
            row_status = "running" if status == "running" else "unfinished"
        else:
            row_status = "queued" if status in {"queued", "running"} else status
        artifact = record.get("teacher_artifact") if teacher else None
        rows.append({
            "task_id": task_id,
            "status": row_status,
            "query_count": len((challenges.get(task_id) or {}).get("test") or []),
            "completed_queries": task_score.get("completed_queries", 0),
            "training_ok": training_ok,
            "training_artifact_valid": artifact.get("validated") if isinstance(artifact, Mapping) else None,
            "teacher_artifact_path": artifact.get("path") if isinstance(artifact, Mapping) else None,
            "teacher_artifact_sha256": artifact.get("sha256") if isinstance(artifact, Mapping) else None,
            "training_top1_points": None if teacher else task_score.get("top1_points"),
            "training_top2_points": None if teacher else task_score.get("top2_points"),
            "top1": None if teacher else task_score.get("top1_points"),
            "top2": None if teacher else task_score.get("top2_points"),
            "tokens": usage,
            "tokens_available": bool(usage["total"]),
            "token_usage_incomplete": incomplete,
            "seconds": record.get("seconds", record.get("elapsed_seconds")),
            "error": record.get("error"),
        })
    clock = _read(stage_root / "CLOCK.json")
    return {
        "name": stage_name,
        "label": ("27B RLM pseudocode teacher" if teacher else
                   "27B OpenCode coder" if stage_name == "coder27" else "9B OpenCode coder"),
        "status": status,
        "complete": complete,
        "completed_tasks": complete,
        "task_count": len(task_ids),
        "training_passes": training_passes,
        "training_top1_points": None if teacher else (score or {}).get("full_denominator_top1_points"),
        "training_top2_points": None if teacher else (score or {}).get("full_denominator_top2_points"),
        "completed_training_top1_points": None if teacher else (score or {}).get("full_denominator_top1_points"),
        "completed_training_top2_points": None if teacher else (score or {}).get("full_denominator_top2_points"),
        "tokens": {**totals, "available": tokens_available, "incomplete": usage_incomplete},
        "tokens_per_completed_task": totals["total"] / complete if tokens_available and complete else None,
        "rows": rows,
        "teacher_artifacts_valid": sum(row["training_artifact_valid"] is True for row in rows) if teacher else None,
        "teacher_artifacts_checked": sum(row["training_artifact_valid"] is not None for row in rows) if teacher else None,
        "clock": clock if isinstance(clock, Mapping) else {},
        "records_path": str(_stage_output(stage_root) / "records.json"),
        "submission_path": str(_stage_output(stage_root) / "submission.json") if not teacher else None,
        "timing_basis": (
            "teacher stage wall time"
            if teacher else
            "coder stage wall time only; shared teacher and prior coder cost are excluded"
        ),
    }


def _latest_receipt(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return compact curve plus the full latest receipt for task rows."""
    from opencode_prediction_checkpoints import checkpoint_curve
    curve = checkpoint_curve(directory)
    latest = curve.get("latest") if isinstance(curve, Mapping) else None
    if not isinstance(latest, Mapping):
        return curve if isinstance(curve, dict) else {}, {}
    checkpoint_id = str(latest.get("checkpoint_id") or "")
    full = _read(directory / f"{checkpoint_id}.receipt.json") if checkpoint_id else None
    return curve if isinstance(curve, dict) else {}, full if isinstance(full, dict) else dict(latest)


def project_snapshot(
    *,
    plan_path: Path,
    archive_root: Path,
    challenges_path: Path,
    solutions_path: Path,
    run_id: str = RUN_ID,
) -> dict[str, Any]:
    """Build the dashboard payload from one already-synced archive."""
    plan, challenges, task_ids, binding = _validate_binding(plan_path, challenges_path, run_id=run_id)
    solutions = _read(_regular(solutions_path, "host training solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host training solutions are invalid")
    terminal = (archive_root / "TERMINAL").is_file()
    completed = (archive_root / "COMPLETED").is_file()
    stages: list[dict[str, Any]] = []
    checkpoint_summaries: dict[str, Any] = {}
    for stage_name in STAGES:
        stage_root = archive_root / stage_name
        score = None
        if stage_name in CODER_STAGES:
            curve, score = _latest_receipt(stage_root / "prediction_checkpoints")
            checkpoint_summaries[stage_name] = curve
        stages.append(_stage_projection(
            stage_name, stage_root, task_ids=task_ids, challenges=challenges,
            solutions=solutions, terminal=terminal, score=score,
        ))
    status = "complete" if completed else ("unfinished" if terminal else "running" if (archive_root / "STARTED").is_file() else "queued")
    current_stage = next((stage["name"] for stage in stages if stage["status"] == "running"), None)
    if current_stage is None and status in {"queued", "running"}:
        current_stage = next((stage["name"] for stage in stages if stage["status"] == "queued"), None)
    return {
        "schema_version": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "pseudocodecrossmodel",
        "run_id": run_id,
        "title": "PUBLIC TRAINING · 27B RLM pseudocode teacher → 27B/9B coders · 15 tasks",
        "scope": "PUBLIC TRAINING",
        "training_only": True,
        "status": status,
        "state": {"name": status, "active": status in {"queued", "running"}, "final": status in {"complete", "unfinished"}},
        "current_stage": current_stage,
        "current_stage_progress": next((stage for stage in stages if stage["name"] == current_stage), None),
        "expected_tasks": len(task_ids),
        "expected_queries": binding["query_count"],
        "completed_tasks": {stage["name"]: stage["completed_tasks"] for stage in stages},
        "stages": stages,
        "arms": [stage for stage in stages if stage["name"] in CODER_STAGES],
        "rows": [{**row, "stage": stage["name"], "stage_label": stage["label"],
                  "score_source": "host_training_solutions" if stage["name"] in CODER_STAGES else "not_applicable"}
                 for stage in stages for row in stage["rows"]],
        "training_top1_points": {stage["name"]: stage.get("training_top1_points") for stage in stages},
        "training_top2_points": {stage["name"]: stage.get("training_top2_points") for stage in stages},
        "official_top1_points": None,
        "official_top2_points": None,
        "prediction_checkpoints": checkpoint_summaries,
        "source": {
            "kind": "arc2_public_training",
            "task_count": len(task_ids),
            "query_count": binding["query_count"],
            "task_ids": task_ids,
            "challenge_sha256": binding["challenge_sha256"],
            "query_labels_used_only_host_side": True,
            "query_outputs_on_remote": False,
            "archive_root": str(archive_root),
            "remote_run_root": plan.get("remote_output") or plan.get("output"),
            "plan_path": str(plan_path),
        },
        "provenance": (
            "PUBLIC TRAINING · fixed ARC2 training15 panel. A 27B RLM teacher freezes pseudocode before "
            "matched 27B and 9B coder arms. Teacher artifact validity is not a solve score; coder scores "
            "are host-side training equivalents. Query labels and outputs stay off all model requests."
        ),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "leaderboard_eligible": False,
        "promotion_status": "not_promoted",
        "checkpoint_summaries": checkpoint_summaries,
        "timing": {
            "checkpoint_elapsed_basis": (
                "whole queue STARTED to local observation; coder checkpoints include shared teacher and prior-stage wait"
            ),
            "stage_comparison_eligible": False,
        },
    }


def _rsync_named(
    *,
    remote_host: str,
    remote_port: int,
    ssh_key: Path,
    remote_root: str,
    archive_root: Path,
    task_ids: list[str],
) -> None:
    if not remote_root.startswith("/"):
        raise ValueError("remote_run_root must be absolute")
    if ssh_key.is_symlink() or not ssh_key.is_file():
        raise ValueError(f"SSH key must be a regular file: {ssh_key}")
    archive_root.mkdir(parents=True, exist_ok=True)
    includes = [
        "queue_status.json", "STARTED", "COMPLETED", "TERMINAL", "RESULT.json", "HANDOFF_FROZEN.json",
    ]
    for stage in STAGES:
        includes.extend([
            f"{stage}/", f"{stage}/STATUS.json", f"{stage}/CLOCK.json", f"{stage}/RESULT.json",
            f"{stage}/ARM_RECEIPT.json", f"{stage}/DISPATCH.json", f"{stage}/PROCESS.json",
            f"{stage}/output/", f"{stage}/output/records.json", f"{stage}/output/submission.json",
            f"{stage}/output/RESULT.json", f"{stage}/output/ARM_RECEIPT.json",
            f"{stage}/output/DISPATCH.json", f"{stage}/output/PROCESS.json",
            f"{stage}/output/panel_state.json", f"{stage}/output/panel_result.json", f"{stage}/output/handoff.json",
            f"{stage}/records.json", f"{stage}/submission.json", f"{stage}/panel_state.json",
            f"{stage}/panel_result.json", f"{stage}/handoff.json",
        ])
    # Teacher records retain the worker's absolute pseudocode path.  Copy the
    # label-safe artifact by frozen task ID so the dashboard can resolve it
    # inside the local archive after synchronization.
    for task_id in task_ids:
        if "/" in task_id or ".." in task_id:
            raise ValueError(f"unsafe frozen task id: {task_id!r}")
        includes.extend([
            f"teacher27/output/{task_id}/",
            f"teacher27/output/{task_id}/workspace/",
            f"teacher27/output/{task_id}/workspace/pseudocode.txt",
        ])
    command = [
        "rsync", "-a", "--timeout=30", "--prune-empty-dirs", "--ignore-missing-args",
        "-e", f"ssh -i {ssh_key} -p {int(remote_port)} -o BatchMode=yes -o ConnectTimeout=10",
    ]
    for pattern in includes:
        command.extend(["--include", pattern])
    command.extend(["--exclude", "*", f"{remote_host}:{remote_root.rstrip('/')}/", str(archive_root) + "/"])
    subprocess.run(command, check=True, timeout=120)


def _score_stage(
    stage_name: str,
    stage_root: Path,
    *,
    task_ids: list[str],
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    started_unix: float | None,
) -> dict[str, Any] | None:
    if stage_name not in CODER_STAGES:
        return None
    output = _stage_output(stage_root)
    submission = output / "submission.json"
    records = output / "records.json"
    if not submission.is_file() or not records.is_file():
        return None
    from opencode_prediction_checkpoints import coherent_candidate, publish_checkpoint, score_candidate
    candidate = coherent_candidate(submission, records)
    if candidate is None:
        return None
    score = score_candidate(candidate["submission"], task_ids, challenges, solutions, candidate["records"])
    receipt = publish_checkpoint(stage_root / "prediction_checkpoints", candidate, score, started_unix)
    return receipt


def sync_once(
    *,
    remote_host: str,
    remote_port: int,
    ssh_key: str | Path,
    remote_run_root: str,
    archive_root: str | Path,
    plan_path: str | Path,
    challenges_path: str | Path,
    solutions_path: str | Path,
    run_id: str = RUN_ID,
) -> dict[str, Any]:
    """One bounded read-only sync, score, and projection."""
    archive = Path(archive_root)
    plan_file = Path(plan_path)
    challenge_file = Path(challenges_path)
    solution_file = Path(solutions_path)
    plan, challenges, task_ids, binding = _validate_binding(plan_file, challenge_file, run_id=run_id)
    solutions = _read(_regular(solution_file, "host training solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host training solutions are invalid")
    _rsync_named(remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
                 remote_root=remote_run_root, archive_root=archive, task_ids=task_ids)
    started = _started_unix(archive)
    checkpoints: dict[str, Any] = {}
    for stage_name in CODER_STAGES:
        receipt = _score_stage(stage_name, archive / stage_name, task_ids=task_ids,
                               challenges=challenges, solutions=solutions, started_unix=started)
        if receipt is not None:
            checkpoints[stage_name] = receipt
    snapshot = project_snapshot(plan_path=plan_file, archive_root=archive,
                               challenges_path=challenge_file, solutions_path=solution_file,
                               run_id=run_id)
    snapshot["dashboard"] = {"stage_roots": {stage: str(archive / stage) for stage in STAGES}}
    snapshot["sync"] = {
        "status": "ok", "observed_unix": time.time(), "run_id": run_id,
        "remote_host": remote_host, "remote_port": int(remote_port),
        "remote_run_root": remote_run_root, "archive_root": str(archive),
        "binding": binding, "checkpoints_published": sorted(checkpoints),
        "solutions_host_only": True,
    }
    _atomic_json(CONTROL / "LIVE_STATUS.json", snapshot)
    health = dict(snapshot["sync"])
    _atomic_json(CONTROL / "SYNC_HEALTH.json", health)
    return health


def _parser() -> Any:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-host", required=True)
    parser.add_argument("--remote-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path, required=True)
    parser.add_argument("--remote-run-root", required=True)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--run-id", default=RUN_ID)
    return parser


def main() -> int:
    args = _parser().parse_args()
    result = sync_once(
        remote_host=args.remote_host, remote_port=args.remote_port, ssh_key=args.ssh_key,
        remote_run_root=args.remote_run_root, archive_root=args.archive_root,
        plan_path=args.plan, challenges_path=args.challenges, solutions_path=args.solutions,
        run_id=args.run_id,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
