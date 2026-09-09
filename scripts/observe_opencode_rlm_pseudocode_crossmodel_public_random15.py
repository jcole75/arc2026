#!/usr/bin/env python3
"""Host-only incremental observer for the corrected public pseudocode run.

The remote queue receives only prompt-only ARC inputs and never receives query
labels or host scores.  This module is the host boundary: it synchronizes a
small allowlist of lifecycle and checkpoint files, validates a coherent
submission/records pair, scores coder tasks against the local public solution
file, and publishes immutable checkpoint receipts.  Final public-equivalent
scores remain terminal-gated; interim task-macro points are retained while the
pipeline is running.

The corrected checkpointed preparation is intentionally bound by default.  The
older ``opencode_rlm_pseudocode_crossmodel_random15_20260908`` preparation is
preserved but is not accepted by this observer because its plan/run identity is
superseded.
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

RUN_ID = "opencode_rlm_pseudocode_crossmodel_random15_checkpointed_20260908"
CONTROL = ROOT / "eval_out" / RUN_ID
DEFAULT_ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
DEFAULT_PLAN = CONTROL / "bundle" / "PLAN.json"
DEFAULT_CHALLENGES = CONTROL / "bundle" / "challenges.json"
DEFAULT_SOLUTIONS = ROOT / "data" / "arc-agi-2_evaluation_solutions.json"
STAGES = ("teacher27", "coder27", "coder9")
CODER_STAGES = ("coder27", "coder9")
SCHEMA = "opencode-rlm-pseudocode-public-checkpoint-observer-v1"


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
    result = [str(value) for value in values if str(value) in challenges]
    if len(result) != len(set(result)):
        raise ValueError("public plan contains duplicate task IDs")
    return result


def validate_public_binding(
    plan_path: Path,
    challenges_path: Path,
    *,
    run_id: str = RUN_ID,
) -> tuple[dict[str, Any], dict[str, Any], list[str], dict[str, Any]]:
    """Validate the corrected public plan and prompt-only panel binding."""
    plan = _read(_regular(plan_path, "public cross-model plan"))
    if not isinstance(plan, dict):
        raise ValueError("public cross-model plan is not a JSON object")
    if str(plan.get("run_id") or "") != run_id:
        raise ValueError(f"plan run_id mismatch: {plan.get('run_id')!r} != {run_id!r}")
    if plan.get("public_eval") is not True:
        raise ValueError("public plan must explicitly declare public_eval=true")
    if plan.get("query_labels_deployed") is not False or plan.get("query_outputs_available") is not False:
        raise ValueError("public plan must keep query labels and outputs unavailable remotely")
    if plan.get("query_solution_file_read") is True:
        raise ValueError("public plan must not read query solutions")
    challenges = _read(_regular(challenges_path, "frozen public challenge panel"))
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("frozen public challenge panel is empty or invalid")
    actual_sha = _sha256(challenges_path)
    expected_sha = str(plan.get("challenge_sha256") or "")
    if not expected_sha or expected_sha != actual_sha:
        raise ValueError(f"challenge hash mismatch: {actual_sha} != {expected_sha}")
    task_ids = _task_ids(plan, challenges)
    if len(task_ids) != int(plan.get("task_count") or len(task_ids)):
        raise ValueError("public plan task_count does not match its frozen panel")
    binding = {
        "challenge_sha256": actual_sha,
        "task_count": len(task_ids),
        "task_ids": task_ids,
        "query_count": sum(len((challenges[task].get("test") or [])) for task in task_ids),
    }
    expected_queries = int(plan.get("query_count") or binding["query_count"])
    if expected_queries != binding["query_count"]:
        raise ValueError("public plan query_count does not match its frozen panel")
    binding["query_count"] = expected_queries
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


def _record_map(payload: Mapping[str, Any], *, teacher: bool = False) -> dict[str, dict[str, Any]]:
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
    if not isinstance(usage, Mapping) and isinstance(record.get("response"), Mapping):
        usage = record["response"].get("usage")
    usage = usage if isinstance(usage, Mapping) else {}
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
    if isinstance(token_record, Mapping) and token_record.get("helper_usage_included") is False:
        helper = record.get("rlm") if isinstance(record.get("rlm"), Mapping) else {}
        helper_calls = helper.get("helper_calls")
        if not isinstance(helper_calls, (int, float)) or helper_calls < 0 or helper_calls > 0:
            incomplete = True
    return {"prompt": prompt, "completion": completion, "total": total}, bool(incomplete)


def _records_without_invalid_task_coverage(
    records: Mapping[str, Any],
    task_ids: list[str],
    challenges: Mapping[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    """Exclude duplicate/invalid task rows so score_candidate cannot over-credit them."""
    raw = records.get("records") if isinstance(records.get("records"), list) else []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in raw:
        if isinstance(row, Mapping):
            grouped.setdefault(str(row.get("task_id") or ""), []).append(dict(row))
    invalid: set[str] = set()
    for task_id in task_ids:
        expected = len((challenges.get(task_id) or {}).get("test") or [])
        seen: list[int] = []
        for row in grouped.get(task_id, []):
            try:
                index = int(row.get("test_index"))
            except (TypeError, ValueError):
                invalid.add(task_id)
                continue
            if index < 0 or index >= expected or index in seen:
                invalid.add(task_id)
            seen.append(index)
    if not invalid:
        return dict(records), invalid
    filtered = dict(records)
    filtered["records"] = [
        row for row in raw
        if not isinstance(row, Mapping) or str(row.get("task_id") or "") not in invalid
    ]
    return filtered, invalid


def _status(stage_root: Path, records: Mapping[str, Any], *, terminal: bool, expected: int) -> str:
    value = _read(stage_root / "STATUS.json")
    state = str(value.get("state") if isinstance(value, Mapping) else "").lower()
    outcome = str(value.get("outcome") if isinstance(value, Mapping) else "").lower()
    if state in {"failed", "error"} or outcome in {"failed", "error"}:
        return "failed"
    if state in {"completed", "complete", "success"} or outcome in {"completed", "complete", "success"}:
        return "complete" if len(records) >= expected else "unfinished"
    if state in {"running", "waiting_for_model", "admission_preflight", "starting"}:
        return "running"
    if state == "terminal":
        return "unfinished" if terminal else "unknown"
    if any(isinstance(item, Mapping) for item in records.values()):
        return "running" if not terminal else "unfinished"
    return "queued"


def _started_unix(archive: Path) -> float | None:
    for path in (archive / "STARTED", archive / "CLOCK.json"):
        try:
            if path.name.endswith(".json"):
                value = _read(path)
                if isinstance(value, Mapping):
                    value = value.get("run_origin_unix") or value.get("started_unix") or value.get("generation_started_unix")
            else:
                value = path.read_text(encoding="utf-8").strip()
            return float(value)
        except (OSError, UnicodeDecodeError, TypeError, ValueError):
            continue
    return None


def _marker_unix(archive: Path, names: tuple[str, ...]) -> float | None:
    """Read a recorded lifecycle timestamp without using filesystem mtime."""
    for name in names:
        path = archive / name
        try:
            raw = path.read_text(encoding="utf-8").strip()
            value: Any = raw
            if raw.startswith("{"):
                value = json.loads(raw)
            if isinstance(value, Mapping):
                value = (value.get("terminal_unix") or value.get("completed_unix")
                         or value.get("observed_unix") or value.get("finished_unix"))
            parsed = float(value)
            if parsed > 0:
                return parsed
        except (OSError, UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return None


def _clock_times(
    stage_root: Path,
    observed_unix: float,
    run_started_unix: float | None,
    run_end_unix: float | None = None,
) -> dict[str, Any]:
    clock = _read(stage_root / "CLOCK.json")
    clock = dict(clock) if isinstance(clock, Mapping) else {}
    live_status = _read(stage_root / "STATUS.json")
    live_status = dict(live_status) if isinstance(live_status, Mapping) else {}
    # The frozen queue nests all measured timestamps under STATUS.clocks.
    live_clocks = live_status.get("clocks")
    live_clocks = dict(live_clocks) if isinstance(live_clocks, Mapping) else {}
    # STATUS is the live source; a terminal CLOCK is the immutable source.
    # Prefer the latter when both report a field so a later poll cannot move a
    # completed stage backwards or forwards.
    merged = {**live_status, **live_clocks, **clock}
    start = merged.get("generation_started_unix") or merged.get("started_unix")
    finish = (merged.get("generation_finished_unix") or merged.get("completed_unix")
              or merged.get("terminal_unix"))
    try:
        start_f = float(start) if start is not None else None
    except (TypeError, ValueError):
        start_f = None
    try:
        finish_f = float(finish) if finish is not None else None
    except (TypeError, ValueError):
        finish_f = None
    end_f = finish_f if finish_f is not None else observed_unix
    stage_wall = end_f - start_f if start_f is not None and end_f >= start_f else None
    startup_start = merged.get("container_create_invoked_unix") or merged.get("container_start_invoked_unix")
    try:
        startup_start = float(startup_start) if startup_start is not None else None
    except (TypeError, ValueError):
        startup_start = None
    startup_wall = end_f - startup_start if startup_start is not None and end_f >= startup_start else None
    pipeline_end = run_end_unix if run_end_unix is not None else observed_unix
    pipeline_elapsed = (pipeline_end - run_started_unix
                        if run_started_unix is not None and pipeline_end >= run_started_unix else None)
    return {
        "raw": merged,
        "generation_started_unix": start_f,
        "generation_finished_unix": finish_f,
        "stage_wall_seconds": stage_wall,
        "coder_only_stage_wall_seconds": stage_wall,
        "startup_inclusive_stage_wall_seconds": startup_wall,
        "pipeline_elapsed_seconds": pipeline_elapsed,
        "pipeline_elapsed_frozen": run_end_unix is not None,
        "basis": "remote STATUS/CLOCK for stage wall; recorded root terminal/completion time when available, otherwise local observation, minus source STARTED for pipeline elapsed",
    }


def _checkpoint_root(archive: Path, stage_name: str) -> Path:
    return archive / "host_observer" / "live_score" / "checkpoints" / stage_name


def _checkpoint_receipt(checkpoint_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from opencode_prediction_checkpoints import checkpoint_curve
    curve = checkpoint_curve(checkpoint_root)
    latest = curve.get("latest") if isinstance(curve, Mapping) else None
    if not isinstance(latest, Mapping):
        return curve if isinstance(curve, dict) else {}, {}, {}
    checkpoint_id = str(latest.get("checkpoint_id") or "")
    receipt_path = checkpoint_root / f"{checkpoint_id}.receipt.json"
    receipt = _read(receipt_path)
    receipt = receipt if isinstance(receipt, dict) else dict(latest)
    sidecars = sorted(checkpoint_root.glob("*.observer.json"))
    sidecar = {}
    for path in sidecars:
        value = _read(path)
        if isinstance(value, Mapping) and value.get("checkpoint_id") == checkpoint_id:
            sidecar = dict(value)
            break
    return curve if isinstance(curve, dict) else {}, receipt, sidecar


def _publish_public_checkpoint(
    *,
    archive: Path,
    stage_name: str,
    candidate: dict[str, Any],
    score: dict[str, Any],
    run_started_unix: float | None,
    stage_root: Path,
    observed_unix: float,
    run_id: str = RUN_ID,
) -> dict[str, Any]:
    from opencode_prediction_checkpoints import _durable_write, publish_checkpoint
    root = _checkpoint_root(archive, stage_name)
    receipt = publish_checkpoint(root, candidate, score, run_started_unix, observed_unix)
    checkpoint_id = str(receipt["checkpoint_id"])
    metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), Mapping) else {}
    sequence = metadata.get("checkpoint_sequence")
    sequence_text = str(sequence) if sequence is not None else checkpoint_id
    if not sequence_text or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in sequence_text):
        sequence_text = checkpoint_id
    observer_path = root / f"{sequence_text}-{receipt['submission_sha256']}.observer.json"
    observer_payload = {
        "schema_version": "opencode-public-pseudocode-observer-checkpoint-v1",
        "run_id": run_id,
        "arm": stage_name,
        "checkpoint_id": checkpoint_id,
        "checkpoint_sequence": sequence,
        "submission_sha256": receipt.get("submission_sha256"),
        "records_sha256": receipt.get("records_sha256"),
        "observed_unix": observed_unix,
        "observed_utc": datetime.fromtimestamp(observed_unix, timezone.utc).isoformat(),
        "stage_clock": _read(stage_root / "CLOCK.json") or {},
        "score_status": score.get("score_status"),
        "full_denominator_top1_points": score.get("full_denominator_top1_points"),
        "full_denominator_top2_points": score.get("full_denominator_top2_points"),
        "official_top1_points": score.get("official_top1_points"),
        "official_top2_points": score.get("official_top2_points"),
        "submission_path": receipt.get("submission_path"),
        "records_path": receipt.get("records_path"),
    }
    if not observer_path.exists():
        _durable_write(observer_path, json.dumps(observer_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return receipt


def _score_stage(
    stage_name: str,
    stage_root: Path,
    *,
    archive: Path,
    task_ids: list[str],
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    run_started_unix: float | None,
    observed_unix: float,
    run_id: str = RUN_ID,
) -> dict[str, Any] | None:
    if stage_name not in CODER_STAGES:
        return None
    output = _stage_output(stage_root)
    # A pending journal explicitly means the pair is in flight.  Keep the last
    # immutable checkpoint instead of mixing a new submission with old records.
    if (output / "records.json.pending").is_file() or (stage_root / "records.json.pending").is_file():
        return None
    submission = output / "submission.json"
    records = output / "records.json"
    if not submission.is_file() or not records.is_file():
        return None
    from opencode_prediction_checkpoints import coherent_candidate, score_candidate
    candidate = coherent_candidate(submission, records)
    if candidate is None:
        return None
    metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), Mapping) else {}
    expected_submission_sha = metadata.get("last_checkpoint_submission_sha256")
    if not expected_submission_sha or str(expected_submission_sha) != candidate["submission_sha256"]:
        return None
    expected_record_count = metadata.get("last_checkpoint_record_count")
    if expected_record_count is not None:
        try:
            actual_record_count = len(candidate["records"].get("records") or [])
            if int(expected_record_count) != actual_record_count:
                return None
        except (TypeError, ValueError):
            return None
    safe_records, _invalid_tasks = _records_without_invalid_task_coverage(
        candidate["records"], task_ids, challenges,
    )
    score = score_candidate(candidate["submission"], task_ids, challenges, solutions, safe_records)
    return _publish_public_checkpoint(
        archive=archive, stage_name=stage_name, candidate=candidate, score=score,
        run_started_unix=run_started_unix, stage_root=stage_root,
        observed_unix=observed_unix,
        run_id=run_id,
    )


def _stage_terminal_success(stage_root: Path, *, terminal: bool) -> bool:
    status = _read(stage_root / "STATUS.json")
    status = status if isinstance(status, Mapping) else {}
    state = str(status.get("state") or "").lower()
    outcome = str(status.get("outcome") or "").lower()
    clock = _read(stage_root / "CLOCK.json")
    clock = clock if isinstance(clock, Mapping) else {}
    success = state in {"complete", "completed", "success"} or outcome in {"complete", "completed", "success"}
    if state == "terminal" and clock.get("completed_unix") is not None and outcome not in {"failed", "error"}:
        success = True
    # A coder may finish and publish a final arm checkpoint while the next
    # sequential coder is still running.  The caller separately requires the
    # root terminal marker before promoting the whole pipeline.
    return bool(success and (
        terminal
        or state in {"complete", "completed", "success"}
        or outcome in {"complete", "completed", "success"}
        # A sequential arm can be terminal before the root pipeline is
        # terminal.  Its completed CLOCK is sufficient arm-local evidence;
        # the root caller still requires both arms before promoting the run.
        or (state == "terminal" and clock.get("completed_unix") is not None
            and outcome not in {"failed", "error"})
    ))


def _has_final_checkpoint(archive: Path, stage_name: str) -> bool:
    """Return true only for an immutable, all-task checkpoint receipt."""
    _curve, receipt, _sidecar = _checkpoint_receipt(_checkpoint_root(archive, stage_name))
    return bool(
        isinstance(receipt, Mapping)
        and receipt.get("final") is True
        and receipt.get("score_status") == "final"
    )


def _root_result_status(archive: Path) -> str:
    result = _read(archive / "RESULT.json")
    if not isinstance(result, Mapping):
        return "unknown"
    value = str(result.get("status") or result.get("outcome") or result.get("state") or "").lower()
    if value in {"complete", "completed", "success", "succeeded"}:
        return "complete"
    if value in {"failed", "failure", "error", "cancelled", "canceled"}:
        return "failed"
    return value or "unknown"


def _stage_projection(
    stage_name: str,
    stage_root: Path,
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
    teacher = stage_name == "teacher27"
    payload = _records_payload(stage_root)
    records = _record_map(payload, teacher=teacher)
    stage_status = _status(stage_root, records, terminal=terminal, expected=len(task_ids))
    curve, receipt, sidecar = ({}, {}, {}) if teacher else _checkpoint_receipt(_checkpoint_root(archive, stage_name))
    score = receipt if isinstance(receipt, Mapping) else {}
    task_scores = {
        str(item.get("task_id")): dict(item) for item in score.get("task_scores", [])
        if isinstance(item, Mapping) and item.get("task_id") is not None
    }
    totals = {"prompt": 0, "completion": 0, "total": 0}
    tokens_available = False
    usage_incomplete = False
    rows: list[dict[str, Any]] = []
    observed_records_tasks = 0
    record_statuses = {"complete", "completed", "finished", "success"}
    failed_record_statuses = {"failed", "failure", "error", "cancelled", "canceled", "rejected"}
    for task_id in task_ids:
        record = records.get(task_id) or {}
        task_score = task_scores.get(task_id) or {}
        record_status = str(record.get("status") or "").lower()
        record_done = record_status in record_statuses
        record_finished = record_status in record_statuses or record_status in failed_record_statuses
        # ``records.json`` is the durable per-task observation boundary.  Some
        # producer versions omit a top-level status while still writing a
        # complete task record (including seconds and nested model usage).  The
        # observed-task count is therefore distinct from finished_processes:
        # count the deduplicated nonempty record map here, while retaining the
        # explicit status gate below for process/row completion semantics.
        if record:
            observed_records_tasks += 1
        usage, incomplete = _usage(record)
        for key in totals:
            totals[key] += usage[key]
        tokens_available = tokens_available or bool(usage["total"])
        usage_incomplete = usage_incomplete or incomplete
        query_count = len((challenges.get(task_id) or {}).get("test") or [])
        score_status = task_score.get("status")
        if record_status in failed_record_statuses:
            # A process can exit normally after reporting a failed task.  Keep
            # that terminal process visible, but never present it as a usable
            # handoff or completed coder result.
            row_status = "failed"
        elif teacher:
            row_status = "complete" if record_done else ("running" if record else stage_status)
        elif score_status == "complete":
            row_status = "complete"
        elif score_status == "partial":
            row_status = "partial"
        elif record:
            row_status = "running" if stage_status == "running" else "unfinished"
        else:
            row_status = "queued" if stage_status in {"queued", "running"} else stage_status
        artifact = record.get("teacher_artifact") if teacher else None
        rows.append({
            "task_id": task_id,
            "status": row_status,
            "query_count": query_count,
            "completed_queries": task_score.get("completed_queries", 0) if not teacher else 0,
            "score_status": score_status if not teacher else "not_applicable",
            "training_ok": record.get("training_ok_final", record.get("training_ok")),
            "teacher_artifact_valid": artifact.get("validated") if isinstance(artifact, Mapping) else None,
            "teacher_artifact_path": artifact.get("path") if isinstance(artifact, Mapping) else None,
            "teacher_artifact_sha256": artifact.get("sha256") if isinstance(artifact, Mapping) else None,
            "official_equivalent_top1_points": None if teacher else task_score.get("top1_points"),
            "official_equivalent_top2_points": None if teacher else task_score.get("top2_points"),
            "tokens": usage,
            "tokens_available": bool(usage["total"]),
            "token_usage_incomplete": incomplete,
            "seconds": record.get("seconds", record.get("elapsed_seconds")),
            "error": record.get("error"),
        })
    interim_top1 = None if teacher else score.get("full_denominator_top1_points")
    interim_top2 = None if teacher else score.get("full_denominator_top2_points")
    stage_final_allowed = bool(
        not teacher and score.get("final") is True
        and _stage_terminal_success(stage_root, terminal=terminal)
    )
    official_top1 = score.get("official_top1_points") if stage_final_allowed else None
    official_top2 = score.get("official_top2_points") if stage_final_allowed else None
    checkpoint_final = official_top2 is not None
    clock = _clock_times(stage_root, observed_unix, run_started_unix, run_end_unix)
    score_state = "not_applicable" if teacher else ("final" if checkpoint_final else ("interim" if receipt else "unavailable"))
    return {
        "name": stage_name,
        "label": ("27B RLM pseudocode teacher" if teacher else
                   "27B OpenCode pseudocode coder" if stage_name == "coder27" else
                   "9B OpenCode pseudocode coder"),
        "status": stage_status,
        "complete": sum(row["status"] == "complete" for row in rows),
        "completed_tasks": sum(row["status"] == "complete" for row in rows),
        "finished_processes": sum(row["status"] in {"complete", "failed"} for row in rows),
        "failed_processes": sum(row["status"] == "failed" for row in rows),
        "observed_records_tasks": observed_records_tasks,
        "task_count": len(task_ids),
        "scoreable_tasks": sum(item.get("status") == "complete" for item in task_scores.values()),
        "official_equivalent_top1_points": interim_top1,
        "official_equivalent_top2_points": interim_top2,
        "official_top1_points": official_top1,
        "official_top2_points": official_top2,
        "score_status": score_state,
        "tokens": {**totals, "available": tokens_available, "incomplete": usage_incomplete},
        "tokens_per_observed_task": totals["total"] / observed_records_tasks if tokens_available and observed_records_tasks else None,
        "rows": rows,
        "teacher_artifacts_valid": sum(row["teacher_artifact_valid"] is True for row in rows) if teacher else None,
        "teacher_artifacts_checked": sum(row["teacher_artifact_valid"] is not None for row in rows) if teacher else None,
        "clock": clock,
        "checkpoint": {
            "curve": curve,
            "latest": receipt,
            "observer_sidecar": sidecar,
        },
        "records_path": str(_stage_output(stage_root) / "records.json"),
        "submission_path": str(_stage_output(stage_root) / "submission.json") if not teacher else None,
        "timing_basis": ("teacher stage wall time" if teacher else
                          "coder-only generation stage wall time; pipeline elapsed is reported separately"),
    }


def project_snapshot(
    *,
    plan_path: Path = DEFAULT_PLAN,
    archive_root: Path = DEFAULT_ARCHIVE,
    challenges_path: Path = DEFAULT_CHALLENGES,
    solutions_path: Path = DEFAULT_SOLUTIONS,
    run_id: str = RUN_ID,
    observed_unix: float | None = None,
) -> dict[str, Any]:
    """Build a label-safe public dashboard snapshot from a local archive."""
    plan, challenges, task_ids, binding = validate_public_binding(plan_path, challenges_path, run_id=run_id)
    solutions = _read(_regular(solutions_path, "host public solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host public solutions are invalid")
    archive = Path(archive_root)
    observed = time.time() if observed_unix is None else float(observed_unix)
    run_started = _started_unix(archive)
    terminal = (archive / "TERMINAL").is_file()
    completed_marker = (archive / "COMPLETED").is_file()
    run_end_unix = _marker_unix(archive, ("TERMINAL", "COMPLETED")) if (terminal or completed_marker) else None
    root_result = _root_result_status(archive)
    final_allowed = bool(
        completed_marker and terminal and root_result == "complete"
        and all(
            _stage_terminal_success(archive / stage, terminal=True)
            and _has_final_checkpoint(archive, stage)
            for stage in CODER_STAGES
        )
    )
    stages = [
        _stage_projection(
            stage, archive / stage, archive=archive, task_ids=task_ids,
            challenges=challenges, terminal=terminal, run_started_unix=run_started,
            run_end_unix=run_end_unix,
            observed_unix=observed, final_allowed=final_allowed,
        )
        for stage in STAGES
    ]
    if plan.get("teacher_mode") == "single_call":
        stages[0]["label"] = "27B single-call pseudocode teacher"
    failed = (archive / "FAILED").is_file() or root_result == "failed" or any(stage["status"] == "failed" for stage in stages)
    if final_allowed:
        status = "complete"
    elif failed and terminal:
        status = "terminal_incomplete"
    elif terminal:
        status = "terminal_incomplete"
    elif (archive / "STARTED").is_file():
        status = "running"
    else:
        status = "queued"
    current_stage = next((stage["name"] for stage in stages if stage["status"] == "running"), None)
    if current_stage is None and status in {"queued", "running"}:
        current_stage = next((stage["name"] for stage in stages if stage["status"] == "queued"), None)
    coder_scores = {stage["name"]: {
        "official_equivalent_top1_points": stage["official_equivalent_top1_points"],
        "official_equivalent_top2_points": stage["official_equivalent_top2_points"],
        "official_top1_points": stage["official_top1_points"],
        "official_top2_points": stage["official_top2_points"],
        "score_status": stage["score_status"],
    } for stage in stages if stage["name"] in CODER_STAGES}
    run_elapsed = None
    pipeline_end = run_end_unix if run_end_unix is not None else observed
    if run_started is not None and pipeline_end >= run_started:
        run_elapsed = pipeline_end - run_started
    return {
        "schema_version": SCHEMA,
        "generated_utc": datetime.fromtimestamp(observed, timezone.utc).isoformat(),
        "run": "pseudocodecrossmodelpublic",
        "run_id": run_id,
        "title": "PUBLIC EVALUATION · pseudocode teacher → 27B/9B coders · random15",
        "scope": "PUBLIC EVALUATION",
        "training_only": False,
        "status": status,
        "state": {"name": status, "active": status in {"queued", "running"}, "final": status in {"complete", "terminal_incomplete"}},
        "current_stage": current_stage,
        "current_stage_progress": next((stage for stage in stages if stage["name"] == current_stage), None),
        "expected_tasks": len(task_ids),
        "expected_queries": binding["query_count"],
        "completed_tasks": {stage["name"]: stage["completed_tasks"] for stage in stages},
        "stages": stages,
        "arms": [stage for stage in stages if stage["name"] in CODER_STAGES],
        "rows": [{**row, "stage": stage["name"], "stage_label": stage["label"],
                  "score_source": "host_public_solutions" if stage["name"] in CODER_STAGES else "not_applicable"}
                 for stage in stages for row in stage["rows"]],
        "official_top1_points": (coder_scores.get("coder27", {}).get("official_top1_points") if final_allowed else None),
        "official_top2_points": (coder_scores.get("coder27", {}).get("official_top2_points") if final_allowed else None),
        "coder_scores": coder_scores,
        "source": {
            "kind": "arc2_public_evaluation",
            "panel": plan.get("panel"),
            "task_count": len(task_ids),
            "query_count": binding["query_count"],
            "task_ids": task_ids,
            "challenge_sha256": binding["challenge_sha256"],
            "query_labels_used_only_host_side": True,
            "query_outputs_on_remote": False,
            "solutions_in_generation_bundle": False,
            "known_training_collection_overlap_ids": (plan.get("panel_selection") or {}).get("known_training_collection_overlap_ids", []),
            "archive_root": str(archive),
            "remote_run_root": plan.get("remote_output") or plan.get("output"),
            "plan_path": str(plan_path),
        },
        "provenance": (
            "PUBLIC EVALUATION fixed random15 panel (15 tasks / 23 queries). The teacher emits only a validated "
            "pseudocode handoff; 27B and 9B coder predictions are scored host-side against the private evaluation "
            "solutions. Incremental points are full-denominator official-equivalent diagnostics; final official-equivalent "
            "claims require root COMPLETED + TERMINAL, RESULT status complete, both coder stages terminal, and coherent final checkpoints."
        ),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "leaderboard_eligible": False,
        "promotion_status": "not_promoted",
        "final_score_allowed": final_allowed,
        "root_result_status": root_result,
        "root_markers": {"started": (archive / "STARTED").is_file(), "completed": completed_marker,
                         "failed": (archive / "FAILED").is_file(), "terminal": terminal},
        "timing": {
            "pipeline_start_unix": run_started,
            "pipeline_elapsed_seconds": run_elapsed,
            "pipeline_elapsed_frozen": run_end_unix is not None,
            "pipeline_end_unix": run_end_unix,
            "pipeline_time_basis": "local observation minus root STARTED; includes teacher and both sequential coder stages plus startup",
            "coder_only_time_basis": "each coder CLOCK generation_started_unix to generation_finished_unix; excludes teacher and other coder wait",
            "stage_timings": {stage["name"]: stage["clock"] for stage in stages},
            "stage_comparison_eligible": True,
        },
        "checkpoint_summaries": {stage["name"]: stage["checkpoint"] for stage in stages if stage["name"] in CODER_STAGES},
    }


def _rsync_public_named(
    *,
    remote_host: str,
    remote_port: int,
    ssh_key: Path,
    remote_root: str,
    archive_root: Path,
    task_ids: list[str],
    remote_sudo: bool = False,
) -> None:
    if not remote_root.startswith("/"):
        raise ValueError("remote_run_root must be absolute")
    if ssh_key.is_symlink() or not ssh_key.is_file():
        raise ValueError(f"SSH key must be a regular file: {ssh_key}")
    archive_root.mkdir(parents=True, exist_ok=True)
    includes = [
        "queue_status.json", "STARTED", "COMPLETED", "FAILED", "TERMINAL", "RESULT.json",
        "HANDOFF_FROZEN.json", "CLOCK.json",
    ]
    for stage in STAGES:
        includes.extend([
            f"{stage}/", f"{stage}/STATUS.json", f"{stage}/CLOCK.json", f"{stage}/RESULT.json",
            f"{stage}/ARM_RECEIPT.json", f"{stage}/DISPATCH.json", f"{stage}/PROCESS.json",
            f"{stage}/output/", f"{stage}/output/records.json", f"{stage}/output/records.json.pending",
            f"{stage}/output/submission.json", f"{stage}/output/RESULT.json",
            f"{stage}/output/ARM_RECEIPT.json", f"{stage}/output/DISPATCH.json",
            f"{stage}/output/PROCESS.json", f"{stage}/output/panel_state.json",
            f"{stage}/output/panel_result.json", f"{stage}/output/handoff.json",
            f"{stage}/records.json", f"{stage}/records.json.pending", f"{stage}/submission.json",
            f"{stage}/panel_state.json", f"{stage}/panel_result.json", f"{stage}/handoff.json",
            # The queue proxy writes directly under <stage>/http_capture.
            # Retain the legacy output/http_capture patterns below because
            # older runs used that layout.
            f"{stage}/http_capture/",
            f"{stage}/http_capture/*/",
            f"{stage}/http_capture/*/request.json",
            f"{stage}/http_capture/*/request.body",
            f"{stage}/http_capture/*/forwarded_request.body",
            f"{stage}/http_capture/*/response.body",
            f"{stage}/http_capture/*/response.body.partial",
            f"{stage}/http_capture/*/usage.json",
            f"{stage}/http_capture/*/result.json",
            # Keep the raw OpenAI-compatible trace for auditability.  The
            # queue sends prompt-only public inputs; the observer never syncs
            # query solutions.  Capture metadata and usage are especially
            # useful for the one-request single-call teacher, whose provider
            # usage may be present only in the response sidecar.
            f"{stage}/output/http_capture/",
            f"{stage}/output/http_capture/*/",
            f"{stage}/output/http_capture/*/request.json",
            f"{stage}/output/http_capture/*/request.body",
            f"{stage}/output/http_capture/*/forwarded_request.body",
            f"{stage}/output/http_capture/*/response.body",
            f"{stage}/output/http_capture/*/response.body.partial",
            f"{stage}/output/http_capture/*/usage.json",
            f"{stage}/output/http_capture/*/result.json",
        ])
    for task_id in task_ids:
        if "/" in task_id or ".." in task_id:
            raise ValueError(f"unsafe frozen task id: {task_id!r}")
        includes.extend([
            f"teacher27/output/{task_id}/",
            f"teacher27/output/{task_id}/request.json",
            f"teacher27/output/{task_id}/response.raw.json",
            f"teacher27/output/{task_id}/result.json",
            f"teacher27/output/{task_id}/workspace/",
            f"teacher27/output/{task_id}/workspace/pseudocode.txt",
        ])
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


def _reconcile_pending_markers(
    *,
    remote_host: str,
    remote_port: int,
    ssh_key: Path,
    remote_root: str,
    archive_root: Path,
    remote_sudo: bool = False,
) -> None:
    """Mirror the existence of checkpoint journals after an atomic rename.

    The main allowlist rsync intentionally does not use ``--delete`` because
    the archive also contains immutable host checkpoints.  A remote
    ``records.json.pending`` can therefore disappear after the worker renames
    it to ``records.json`` while the stale local marker remains.  Probe only
    the two declared coder journal paths: a successful absent probe removes
    the local marker, while a transport error leaves it intact for retry.
    """
    for stage in CODER_STAGES:
        remote_path = f"{remote_root.rstrip('/')}/{stage}/output/records.json.pending"
        probe_command = [
            "ssh", "-i", str(ssh_key), "-p", str(int(remote_port)),
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            remote_host, *(["sudo", "-n"] if remote_sudo else []), "test", "-f", remote_path,
        ]
        probe = subprocess.run(probe_command, check=False, timeout=30)
        return_code = getattr(probe, "returncode", 0)
        local_paths = (
            archive_root / stage / "output" / "records.json.pending",
            archive_root / stage / "records.json.pending",
        )
        if return_code == 1:
            for local_path in local_paths:
                try:
                    local_path.unlink()
                except FileNotFoundError:
                    pass
            continue
        if return_code != 0:
            # SSH/probe failures are transient.  Never delete evidence on an
            # unknown remote state.
            continue
        destination = archive_root / stage / "output" / "records.json.pending"
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy_command = [
            "rsync", "-a", "--timeout=30",
            "-e", f"ssh -i {ssh_key} -p {int(remote_port)} -o BatchMode=yes -o ConnectTimeout=10",
            f"{remote_host}:{remote_path}", str(destination),
        ]
        if remote_sudo:
            copy_command.insert(1, "--rsync-path=sudo -n rsync")
        subprocess.run(copy_command, check=True, timeout=60)


def sync_once(
    *,
    remote_host: str,
    remote_port: int,
    ssh_key: str | Path,
    remote_run_root: str,
    archive_root: str | Path = DEFAULT_ARCHIVE,
    plan_path: str | Path = DEFAULT_PLAN,
    challenges_path: str | Path = DEFAULT_CHALLENGES,
    solutions_path: str | Path = DEFAULT_SOLUTIONS,
    run_id: str = RUN_ID,
    observed_unix: float | None = None,
    control_root: str | Path | None = None,
    remote_sudo: bool = False,
) -> dict[str, Any]:
    """Synchronize, score coherent coder checkpoints, and publish a snapshot."""
    plan_file = Path(plan_path)
    challenge_file = Path(challenges_path)
    solution_file = Path(solutions_path)
    plan, challenges, task_ids, binding = validate_public_binding(plan_file, challenge_file, run_id=run_id)
    solutions = _read(_regular(solution_file, "host public solutions"))
    if not isinstance(solutions, dict):
        raise ValueError("host public solutions are invalid")
    archive = Path(archive_root)
    _rsync_public_named(
        remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
        remote_root=remote_run_root, archive_root=archive, task_ids=task_ids,
        **({"remote_sudo": True} if remote_sudo else {}),
    )
    _reconcile_pending_markers(
        remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
        remote_root=remote_run_root, archive_root=archive,
        **({"remote_sudo": True} if remote_sudo else {}),
    )
    observed = time.time() if observed_unix is None else float(observed_unix)
    run_started = _started_unix(archive)
    checkpoints: dict[str, Any] = {}
    deferred: dict[str, str] = {}
    for stage_name in CODER_STAGES:
        if (stage_root := archive / stage_name).exists():
            receipt = _score_stage(
                stage_name, stage_root, archive=archive, task_ids=task_ids,
                challenges=challenges, solutions=solutions, run_started_unix=run_started,
                observed_unix=observed, run_id=run_id,
            )
            if receipt is not None:
                checkpoints[stage_name] = {
                    "checkpoint_id": receipt.get("checkpoint_id"),
                    "score_status": receipt.get("score_status"),
                    "full_denominator_top1_points": receipt.get("full_denominator_top1_points"),
                    "full_denominator_top2_points": receipt.get("full_denominator_top2_points"),
                }
            elif (_stage_output(stage_root) / "records.json.pending").is_file() or (stage_root / "records.json.pending").is_file():
                deferred[stage_name] = "records.json.pending present; prior coherent checkpoint retained"
            else:
                deferred[stage_name] = "no new coherent submission/records checkpoint"
    snapshot = project_snapshot(
        plan_path=plan_file, archive_root=archive, challenges_path=challenge_file,
        solutions_path=solution_file, run_id=run_id, observed_unix=observed,
    )
    snapshot["dashboard"] = {"stage_roots": {stage: str(archive / stage) for stage in STAGES}}
    snapshot["sync"] = {
        "status": "ok", "observed_unix": observed, "run_id": run_id,
        "remote_host": remote_host, "remote_port": int(remote_port),
        "remote_run_root": remote_run_root, "archive_root": str(archive),
        "binding": binding, "checkpoints_published": checkpoints,
        "deferred": deferred, "solutions_host_only": True,
    }
    destination = Path(control_root) if control_root is not None else CONTROL
    _atomic_json(destination / "LIVE_STATUS.json", snapshot)
    _atomic_json(destination / "SYNC_HEALTH.json", snapshot["sync"])
    return snapshot["sync"]


def _parser() -> Any:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-host", required=True)
    parser.add_argument("--remote-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path, required=True)
    parser.add_argument("--remote-run-root", required=True)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--control-root", type=Path)
    parser.add_argument("--remote-sudo", action="store_true", help="Read root-owned run artifacts using remote sudo rsync/test; no remote writes.")
    return parser


def main() -> int:
    args = _parser().parse_args()
    result = sync_once(
        remote_host=args.remote_host, remote_port=args.remote_port, ssh_key=args.ssh_key,
        remote_run_root=args.remote_run_root, archive_root=args.archive_root,
        plan_path=args.plan, challenges_path=args.challenges, solutions_path=args.solutions,
        run_id=args.run_id, control_root=args.control_root, remote_sudo=args.remote_sudo,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
