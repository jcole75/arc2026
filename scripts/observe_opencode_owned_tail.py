#!/usr/bin/env python3
"""Host-only projection for the prepared owned-server tail experiment.

The owned-tail runtime is a shared-throughput experiment.  This observer reads
only an explicitly mapped local archive; it never connects to the remote host,
executes a task, or sends labels or scores to a model.  A dispatch receipt
bound to the frozen bundle is required before the projection becomes visible.

The task exporter writes one immutable projection per registered job.  The
observer validates those projections, scores complete task projections
against the local ARC-2 solution file, and keeps queue, server-startup, and
task-active clocks separate.  Task-active time is an overlapping task-service
area, so it is not presented as an isolated wall-time comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any


try:
    from scripts.opencode_capture_usage_totals import capture_usage_totals, combine_usage
except ModuleNotFoundError:
    from opencode_capture_usage_totals import capture_usage_totals, combine_usage


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_owned_tail_summary_random15_20260908"
CONTROL = ROOT / "eval_out/opencode_owned_tail_preparation_20260908"
BUNDLE = Path("/media/jcole75/8T/arc2026-runs/opencode_owned_tail_preparation_20260908/bundle_v2")
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs/" + RUN_ID
SOLUTIONS = ROOT / "data/arc-agi-2_evaluation_solutions.json"
SCHEMA = "opencode-owned-tail-dashboard-v1"
CHECKPOINT_SCHEMA = "opencode-tail-task-checkpoint-v1"
CHECKPOINT_COMPLETE_SCHEMA = "opencode-tail-task-checkpoint-complete-v1"
SUPERVISOR_SCHEMA = "opencode-shared-server-supervisor-v1"
QUEUE_SCHEMA = "opencode-owned-tail-queue-v1"


class OwnedTailProjectionError(ValueError):
    """Raised when frozen owned-tail identity or a checkpoint is invalid."""


def _read(path: Path) -> Any:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
        return None


def _bytes(path: Path) -> bytes | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        return path.read_bytes()
    except OSError:
        return None


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256(path: Path) -> str | None:
    raw = _bytes(path)
    return _sha256_bytes(raw) if raw is not None else None


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _unix(value: Any) -> float | None:
    result = _number(value)
    if result is not None:
        return result
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _iso(value: float | None) -> str | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(value, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _path_under(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _manifest_entries(bundle: Path) -> tuple[str, list[dict[str, str]]]:
    """Verify the immutable bundle manifest without trusting self-claims."""

    manifest_path = bundle / "SHA256SUMS"
    raw = _bytes(manifest_path)
    if raw is None:
        raise OwnedTailProjectionError("owned-tail bundle manifest is missing")
    manifest_sha = _sha256_bytes(raw)
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        fields = line.strip().split(maxsplit=1)
        if not fields:
            continue
        if len(fields) != 2 or len(fields[0]) != 64 or any(c not in "0123456789abcdef" for c in fields[0]):
            raise OwnedTailProjectionError(f"malformed SHA256SUMS line {line_number}")
        name = fields[1][1:] if fields[1].startswith("*") else fields[1]
        relative = Path(name)
        if not name or relative.is_absolute() or ".." in relative.parts or name == "SHA256SUMS" or name in seen:
            raise OwnedTailProjectionError(f"invalid or duplicate manifest entry: {name!r}")
        target = bundle / relative
        if not _path_under(target, bundle) or target.is_symlink() or not target.is_file():
            raise OwnedTailProjectionError(f"manifest entry is not a regular bundle file: {name}")
        actual = _sha256(target)
        if actual != fields[0]:
            raise OwnedTailProjectionError(f"manifest hash mismatch: {name}")
        seen.add(name)
        entries.append({"path": name, "sha256": actual})
    if not entries:
        raise OwnedTailProjectionError("owned-tail bundle manifest is empty")
    return manifest_sha, entries


def validate_frozen_bundle(  # noqa: PLR0912
    control: Path = CONTROL,
    bundle: Path = BUNDLE,
    *,
    expected_run_id: str = RUN_ID,
    expected_remote_root: str = REMOTE_ROOT,
) -> dict[str, Any]:
    """Validate the prepared bundle and return its bound panel metadata.

    The control directory is intentionally allowed to remain
    ``prepared_not_dispatched``.  That state can never activate the card by
    itself; the separate runtime receipt gate below is still required.
    """

    control = Path(control)
    bundle = Path(bundle)
    frozen = _read(control / "FROZEN_BUNDLE_VALIDATION.json")
    if not isinstance(frozen, dict):
        raise OwnedTailProjectionError("frozen bundle validation receipt is missing")
    if frozen.get("status") not in {"prepared_not_dispatched", "validated", "dispatched"}:
        raise OwnedTailProjectionError("unsupported frozen bundle lifecycle status")
    if frozen.get("bundle") and Path(str(frozen["bundle"])).resolve(strict=False) != bundle.resolve(strict=False):
        raise OwnedTailProjectionError("frozen receipt bundle path differs from explicit bundle mapping")
    manifest_sha, entries = _manifest_entries(bundle)
    if frozen.get("manifest_sha256") != manifest_sha:
        raise OwnedTailProjectionError("frozen receipt manifest hash differs from SHA256SUMS")
    plan_path = bundle / "PLAN.json"
    tail_path = bundle / "TAIL_PLAN.json"
    plan = _read(plan_path)
    tail = _read(tail_path)
    challenges = _read(bundle / "challenges.json")
    if not isinstance(plan, dict) or not isinstance(tail, dict) or not isinstance(challenges, dict):
        raise OwnedTailProjectionError("owned-tail frozen plan or challenges are missing")
    if plan.get("schema") != QUEUE_SCHEMA or plan.get("run_id") != expected_run_id:
        raise OwnedTailProjectionError("owned-tail queue plan identity mismatch")
    if plan.get("output_root") != expected_remote_root:
        raise OwnedTailProjectionError("owned-tail queue output root differs from explicit remote mapping")
    if tail.get("schema") != "opencode-tail-backfill-plan-v1" or tail.get("run_id") != expected_run_id:
        raise OwnedTailProjectionError("owned-tail task plan identity mismatch")
    panel = tail.get("panel") if isinstance(tail.get("panel"), dict) else {}
    task_ids = panel.get("task_ids")
    if not isinstance(task_ids, list) or not task_ids or len(task_ids) != len(set(task_ids)):
        raise OwnedTailProjectionError("owned-tail panel task IDs are invalid")
    if set(task_ids) != set(challenges) or panel.get("task_count") != len(task_ids):
        raise OwnedTailProjectionError("owned-tail panel task IDs do not bind challenges")
    challenge_sha = _sha256(bundle / "challenges.json")
    if challenge_sha != panel.get("challenge_sha256"):
        raise OwnedTailProjectionError("owned-tail challenge hash mismatch")
    # FROZEN_BUNDLE_VALIDATION predates a top-level server-fingerprint field;
    # its validated CLI result is embedded in validation_stdout.  Bind that
    # claim when present, but derive the authoritative value from TAIL_PLAN.
    validation_stdout = frozen.get("validation_stdout")
    if isinstance(validation_stdout, str) and validation_stdout:
        try:
            validation_result = json.loads(validation_stdout)
        except (UnicodeError, json.JSONDecodeError, TypeError) as exc:
            raise OwnedTailProjectionError("frozen validation stdout is not valid JSON") from exc
        if isinstance(validation_result, dict) and validation_result.get("server_fingerprint") not in (
            None,
            tail.get("server_fingerprint"),
        ):
            raise OwnedTailProjectionError("owned-tail validation server fingerprint mismatch")
    primary = tail.get("primary") if isinstance(tail.get("primary"), dict) else {}
    backfill = tail.get("backfill") if isinstance(tail.get("backfill"), dict) else {}
    if not primary.get("arm") or not backfill.get("arm") or primary.get("arm") == backfill.get("arm"):
        raise OwnedTailProjectionError("owned-tail arm identities are invalid")
    return {
        "control": str(control),
        "bundle": str(bundle),
        "manifest_sha256": manifest_sha,
        "manifest_entries": entries,
        "plan_sha256": _sha256(plan_path),
        "tail_plan_sha256": _sha256(tail_path),
        "plan": plan,
        "tail_plan": tail,
        "challenges": challenges,
        "task_ids": [str(item) for item in task_ids],
        "challenge_sha256": challenge_sha,
        "expected_remote_root": expected_remote_root,
        "arms": {str(primary["arm"]): dict(primary), str(backfill["arm"]): dict(backfill)},
    }


def _receipt(control: Path, archive: Path) -> tuple[dict[str, Any], Path | None]:
    """Read only the two explicitly allowed dispatch receipt locations."""

    for path in (Path(control) / "DISPATCH_RECEIPT.json", Path(archive) / "DISPATCH_RECEIPT.json"):
        value = _read(path)
        if isinstance(value, dict) and value:
            return value, path
    return {}, None


def _dispatch_valid(
    receipt: Mapping[str, Any],
    frozen: Mapping[str, Any],
    archive: Path,
    expected_run_id: str,
    expected_remote_root: str,
) -> tuple[bool, str | None]:
    if not receipt:
        return False, "dispatch_receipt_missing"
    if receipt.get("run_id") != expected_run_id:
        return False, "dispatch_run_id_mismatch"
    plan_claims = {receipt.get(key) for key in ("plan_sha256", "plan_hash", "queue_plan_sha256")}
    plan_claims.discard(None)
    if frozen.get("plan_sha256") not in plan_claims and frozen.get("tail_plan_sha256") not in plan_claims:
        return False, "dispatch_plan_hash_mismatch"
    manifest_claims = {receipt.get(key) for key in ("manifest_sha256", "bundle_manifest_sha256", "manifest_hash")}
    manifest_claims.discard(None)
    if frozen.get("manifest_sha256") not in manifest_claims:
        return False, "dispatch_manifest_hash_mismatch"
    remote = receipt.get("remote_output") or receipt.get("remote_root") or receipt.get("output_root")
    if remote != expected_remote_root:
        return False, "dispatch_remote_root_mismatch"
    for key in ("local_archive_root", "archive_root", "local_output_root"):
        if key in receipt and Path(str(receipt[key])).resolve(strict=False) != archive.resolve(strict=False):
            return False, f"dispatch_{key}_mismatch"
    pid = receipt.get("pid") or receipt.get("controller_pid")
    try:
        if int(pid) <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return False, "dispatch_pid_missing"
    return True, None


def _lifecycle(archive: Path, receipt: Mapping[str, Any]) -> dict[str, Any]:
    queue = _read(archive / "QUEUE_STATUS.json")
    started = _read(archive / "STARTED.json")
    completed = _read(archive / "COMPLETED.json")
    failed = _read(archive / "FAILED.json")
    terminal = _read(archive / "TERMINAL.json")
    if isinstance(completed, dict) or (archive / "COMPLETED").is_file():
        status = "complete"
    elif isinstance(failed, dict) or (archive / "FAILED").is_file():
        status = "failed"
    elif isinstance(terminal, dict) or (archive / "TERMINAL").is_file():
        status = "terminal_incomplete"
    elif isinstance(started, dict) or (archive / "STARTED").is_file():
        status = "running"
    elif isinstance(queue, dict):
        raw = str(queue.get("state") or "queued").lower().replace(" ", "_")
        status = (
            "queued"
            if raw
            in {
                "queued",
                "waiting_for_predecessor",
                "predecessor_ready",
                "waiting_for_gpu",
                "gpu_empty",
                "gpu_observation_error",
            }
            else raw
        )
    else:
        status = "queued"
    queued_unix = _unix(receipt.get("queued_unix"))
    if queued_unix is None and isinstance(queue, dict):
        queued_unix = _unix(queue.get("queued_unix"))
    started_unix = (
        _unix((started or {}).get("started_unix")) if isinstance(started, dict) else _unix(receipt.get("started_unix"))
    )
    finished_unix = None
    for item in (completed, failed, terminal):
        if isinstance(item, dict):
            finished_unix = _unix(item.get("finished_unix")) or _unix(item.get("terminal_unix"))
            if finished_unix is not None:
                break
    observed_unix = _unix((queue or {}).get("observed_unix")) if isinstance(queue, dict) else None
    return {
        "status": status,
        "queue_state": queue.get("state") if isinstance(queue, dict) else None,
        "queue_status": queue,
        "queued_unix": queued_unix,
        "started_unix": started_unix,
        "finished_unix": finished_unix,
        "observed_unix": observed_unix,
        "completed": completed,
        "failed": failed,
        "terminal": terminal,
    }


def _checkpoint_dirs(archive: Path, arm: str, task_id: str) -> tuple[Path, ...]:
    # These are the only producer layouts accepted.  No recursive search is
    # used, so unrelated historic checkpoints cannot enter the run.
    return (
        archive / "task_checkpoints" / arm / task_id,
        archive / "jobs" / arm / task_id / "pilot" / "task_checkpoints",
    )


def _valid_checkpoint(
    path: Path,
    receipt_path: Path,
    *,
    expected_identity: Mapping[str, str],
) -> tuple[dict[str, Any], float] | None:
    receipt = _read(receipt_path)
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != CHECKPOINT_COMPLETE_SCHEMA
        or receipt.get("status") != "complete"
    ):
        return None
    checkpoint_id = receipt.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or path.name != f"{checkpoint_id}.json":
        return None
    raw = _bytes(path)
    payload = _read(path)
    if raw is None or not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        return None
    if (
        receipt.get("checkpoint_sha256") != _sha256_bytes(raw)
        or payload.get("identity") != dict(expected_identity)
        or receipt.get("identity") != dict(expected_identity)
    ):
        return None
    observed = _unix(receipt.get("observed_unix")) or _unix(payload.get("observed_unix"))
    if observed is None:
        return None
    return payload, observed


def _latest_checkpoint(
    archive: Path,
    arm: str,
    task_id: str,
    identity: Mapping[str, str],
) -> tuple[dict[str, Any], float] | None:
    candidates: list[tuple[float, dict[str, Any]]] = []
    for directory in _checkpoint_dirs(archive, arm, task_id):
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            receipts = sorted(directory.glob("*.COMPLETE.json"))
        except OSError:
            continue
        for receipt_path in receipts:
            checkpoint_id = receipt_path.name[: -len(".COMPLETE.json")]
            checkpoint_path = directory / f"{checkpoint_id}.json"
            result = _valid_checkpoint(checkpoint_path, receipt_path, expected_identity=identity)
            if result is not None:
                candidates.append((result[1], result[0]))
    if not candidates:
        return None
    observed, payload = max(candidates, key=lambda item: item[0])
    return payload, observed


def _grid_equal(left: Any, right: Any) -> bool:
    return isinstance(left, list) and isinstance(right, list) and left == right


def _task_score(predictions: Any, target: Any, expected_queries: int) -> tuple[float, float] | None:
    if (
        not isinstance(predictions, list)
        or not isinstance(target, list)
        or len(predictions) != expected_queries
        or len(target) != expected_queries
        or expected_queries <= 0
    ):
        return None
    top1 = top2 = 0.0
    for row, expected in zip(predictions, target, strict=True):
        if not isinstance(row, Mapping):
            return None
        if _grid_equal(row.get("attempt_1"), expected):
            top1 += 1.0 / expected_queries
        if _grid_equal(row.get("attempt_1"), expected) or _grid_equal(row.get("attempt_2"), expected):
            top2 += 1.0 / expected_queries
    return top1, top2


def _job_state(archive: Path, arm: str, task_id: str) -> dict[str, Any]:
    root = archive / "jobs" / arm / task_id
    registered = _read(root / "JOB_REGISTERED.json")
    dispatch = _read(root / "JOB_DISPATCH.json")
    terminal = _read(root / "JOB_TERMINAL.json")
    aborted = _read(root / "JOB_ABORTED.json")
    not_admitted = _read(root / "JOB_NOT_ADMITTED.json")
    if isinstance(terminal, dict):
        status = str(terminal.get("status") or "terminal").lower()
    elif isinstance(aborted, dict):
        status = "aborted"
    elif isinstance(not_admitted, dict):
        status = "not_admitted"
    elif isinstance(dispatch, dict):
        status = "active"
    elif isinstance(registered, dict):
        status = "queued"
    else:
        status = "unseen"
    queued = _unix((dispatch or {}).get("queued_unix")) if isinstance(dispatch, dict) else None
    admitted = _unix((dispatch or {}).get("admitted_unix")) if isinstance(dispatch, dict) else None
    solver_started = _unix((dispatch or {}).get("solver_started_unix")) if isinstance(dispatch, dict) else None
    finished = _unix((terminal or {}).get("finished_unix")) if isinstance(terminal, dict) else None
    active_seconds = _number((terminal or {}).get("active_seconds")) if isinstance(terminal, dict) else None
    return {
        "status": status,
        "queued_unix": queued,
        "admitted_unix": admitted,
        "solver_started_unix": solver_started,
        "finished_unix": finished,
        "active_seconds": active_seconds,
        "capture_drain_wait_seconds": _number((terminal or {}).get("capture_drain_wait_seconds"))
        if isinstance(terminal, dict)
        else None,
        "job_id": (registered or {}).get("job_id") if isinstance(registered, dict) else None,
    }


def _arm_projection(
    archive: Path,
    frozen: Mapping[str, Any],
    arm: str,
    *,
    solutions: Mapping[str, Any],
    observed_unix: float,
) -> dict[str, Any]:
    tail = frozen["tail_plan"]
    arm_spec = frozen["arms"][arm]
    arm_run_id = str(arm_spec.get("run_id"))
    model = str(tail.get("model_id"))
    fingerprint = str(tail.get("server_fingerprint"))
    rows: list[dict[str, Any]] = []
    top1 = top2 = 0.0
    complete_tasks = 0
    partial_tasks = 0
    active_sum = 0.0
    active_known = 0
    queue_waits: list[float] = []
    wall_starts: list[float] = []
    wall_finishes: list[float] = []
    for task_id in frozen["task_ids"]:
        identity = {
            "job_id": f"{arm_run_id}:{arm}:{task_id}",
            "experiment_id": arm_run_id,
            "arm": arm,
            "task_id": task_id,
            "model_identity": model,
            "server_fingerprint": fingerprint,
        }
        checkpoint = _latest_checkpoint(archive, arm, task_id, identity)
        job = _job_state(archive, arm, task_id)
        task = frozen["challenges"].get(task_id) or {}
        expected_queries = len(task.get("test") or [])
        status = "pending"
        task_top1 = task_top2 = None
        checkpoint_status = None
        checkpoint_observed = None
        available_queries = 0
        if checkpoint is not None:
            payload, checkpoint_observed = checkpoint
            checkpoint_status = payload.get("task_status")
            available_queries = int(payload.get("available_queries") or 0)
            if checkpoint_status == "complete":
                scored = _task_score(
                    payload.get("predictions"),
                    (solutions.get(task_id) if isinstance(solutions, Mapping) else None),
                    expected_queries,
                )
                if scored is not None:
                    status = "complete"
                    task_top1, task_top2 = scored
                    top1 += task_top1
                    top2 += task_top2
                    complete_tasks += 1
                else:
                    status = "invalid_checkpoint"
            else:
                status = "partial"
                partial_tasks += 1
        elif job["status"] not in {"unseen", "queued"}:
            status = job["status"]
        if job["active_seconds"] is not None:
            active_sum += job["active_seconds"]
            active_known += 1
        if job["queued_unix"] is not None and job["admitted_unix"] is not None:
            queue_waits.append(max(0.0, job["admitted_unix"] - job["queued_unix"]))
        if job["admitted_unix"] is not None:
            wall_starts.append(job["admitted_unix"])
        if job["finished_unix"] is not None:
            wall_finishes.append(job["finished_unix"])
        rows.append(
            {
                "task_id": task_id,
                "status": status,
                "capture_state": job["status"],
                "checkpoint_status": checkpoint_status,
                "checkpoint_available": checkpoint is not None,
                "checkpoint_observed_unix": checkpoint_observed,
                "available_queries": available_queries,
                "query_count": expected_queries,
                "official_top1_points": task_top1,
                "official_top2_points": task_top2,
                "queued_unix": job["queued_unix"],
                "admitted_unix": job["admitted_unix"],
                "solver_started_unix": job["solver_started_unix"],
                "finished_unix": job["finished_unix"],
                "active_seconds": job["active_seconds"],
                "capture_drain_wait_seconds": job["capture_drain_wait_seconds"],
                "tokens": capture_usage_totals(archive / "jobs" / arm / task_id / "http_capture"),
            }
        )
    return {
        "name": arm,
        "arm": arm,
        "run_id": arm_run_id,
        "model": model,
        "policy": arm_spec.get("compaction_policy", "default"),
        "status": "running" if any(row["capture_state"] == "active" for row in rows) else "queued",
        "task_count": len(frozen["task_ids"]),
        "completed_tasks": complete_tasks,
        "partial_tasks": partial_tasks,
        "available_query_rows": sum(row["available_queries"] for row in rows),
        "official_top1_points": top1 if complete_tasks else None,
        "official_top2_points": top2 if complete_tasks else None,
        "official_top1_rate": top1 / len(frozen["task_ids"]) if complete_tasks else None,
        "official_top2_rate": top2 / len(frozen["task_ids"]) if complete_tasks else None,
        "score_status": "interim" if complete_tasks else "unavailable",
        "queue_wait_seconds": max(queue_waits) if queue_waits else None,
        "task_active_seconds_sum": active_sum if active_known else None,
        "task_active_seconds_known": active_known,
        "task_wall_seconds": max(wall_finishes) - min(wall_starts) if wall_finishes and wall_starts else None,
        "tokens": combine_usage([row["tokens"] for row in rows]),
        "rows": rows,
    }


def snapshot(
    *,
    control: Path = CONTROL,
    bundle: Path = BUNDLE,
    archive: Path = ARCHIVE,
    remote_root: str = REMOTE_ROOT,
    solutions_path: Path = SOLUTIONS,
    now: float | None = None,
) -> dict[str, Any]:
    """Return one dashboard projection; prepared-only bundles stay hidden."""

    now = time.time() if now is None else float(now)
    try:
        frozen = validate_frozen_bundle(control, bundle, expected_remote_root=remote_root)
    except (OwnedTailProjectionError, OSError, ValueError) as exc:
        return {
            "schema_version": SCHEMA,
            "run": "ownedtail",
            "run_id": RUN_ID,
            "title": "Owned-server tail backfill · Qwen3.8-27B · random15",
            "scope": "PUBLIC EVALUATION",
            "visible": False,
            "activated": False,
            "prepared": True,
            "status": "unavailable",
            "activation_reason": f"frozen_bundle_invalid: {exc}",
            "provenance": "Shared throughput experiment; not an isolated time comparison.",
        }
    receipt, receipt_path = _receipt(Path(control), Path(archive))
    valid, reason = _dispatch_valid(receipt, frozen, Path(archive), RUN_ID, remote_root)
    base = {
        "schema_version": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "ownedtail",
        "run_id": RUN_ID,
        "title": "PUBLIC EVALUATION · owned-server tail/backfill · Qwen3.8-27B · random15",
        "scope": "PUBLIC EVALUATION",
        "visible": bool(valid),
        "activated": bool(valid),
        "prepared": not valid,
        "activation_reason": reason,
        "dispatch_receipt_present": bool(receipt),
        "dispatch_receipt_valid": bool(valid),
        "status": "prepared" if not valid else "queued",
        "state": {"name": "prepared" if not valid else "queued", "active": False, "final": False},
        "model": frozen["tail_plan"].get("model_id"),
        "variant": "Shared owned server with primary RLM and same-model tail backfill",
        "concurrency": frozen["tail_plan"].get("concurrency"),
        "expected_tasks": len(frozen["task_ids"]),
        "expected_queries": sum(len((frozen["challenges"].get(t) or {}).get("test") or []) for t in frozen["task_ids"]),
        "completed_tasks": 0,
        "completed_queries": 0,
        "official_top1_points": None,
        "official_top2_points": None,
        "official_top1_rate": None,
        "official_top2_rate": None,
        "score_status": "unavailable",
        "tokens": {
            "available": False,
            "exact": False,
            "incomplete": True,
            "basis": "No dispatched task captures are available yet.",
        },
        "clock": {},
        "arms": [],
        "rows": [],
        "source": {
            "panel": "random15",
            "panel_label": "uniform random15",
            "task_ids": frozen["task_ids"],
            "task_count": len(frozen["task_ids"]),
            "query_count": base_query_count(frozen),
            "challenge_sha256": frozen["challenge_sha256"],
            "challenge_path": str(Path(bundle) / "challenges.json"),
            "plan_path": str(Path(bundle) / "TAIL_PLAN.json"),
            "queue_plan_path": str(Path(bundle) / "PLAN.json"),
            "bundle": str(bundle),
            "bundle_manifest_sha256": frozen["manifest_sha256"],
            "archive_root": str(archive),
            "remote_run_root": remote_root,
            "query_labels_used_only_host_side": True,
            "query_outputs_on_remote": False,
            "query_solution_file_read": False,
            "shared_throughput_experiment": True,
            "timing_comparison": "not isolated; shared server/cache and backfill admission change runtime conditions",
        },
        "dispatch": {
            "receipt_path": str(receipt_path) if receipt_path else None,
            "run_id": receipt.get("run_id") if valid else RUN_ID,
            "pid": receipt.get("pid") if valid else None,
            "remote_output": remote_root,
        },
        "provenance": (
            "Shared throughput experiment; not an isolated time comparison. Query labels and scores stay host-side."
        ),
    }
    if not valid:
        return base
    life = _lifecycle(Path(archive), receipt)
    status = life["status"]
    try:
        solutions = _read(Path(solutions_path))
        if not isinstance(solutions, dict):
            raise OwnedTailProjectionError("host evaluation solutions are unavailable")
        arms = [
            _arm_projection(Path(archive), frozen, arm, solutions=solutions, observed_unix=now)
            for arm in frozen["arms"]
        ]
    except (OSError, ValueError, TypeError, OwnedTailProjectionError) as exc:
        arms = []
        base["scoring_error"] = str(exc)
    # The arm status is derived from the root lifecycle, while its rows retain
    # per-job capture status.  A root terminal marker without COMPLETED is
    # never promoted to a successful final score.
    for arm in arms:
        arm["status"] = (
            status if status in {"queued", "running", "complete", "failed", "terminal_incomplete"} else arm["status"]
        )
        if status == "complete" and arm["completed_tasks"] == arm["task_count"]:
            arm["score_status"] = "final"
        elif arm["completed_tasks"]:
            arm["score_status"] = "interim"
    selected = next((arm for arm in arms if arm["completed_tasks"] or arm["name"] == "rlm"), arms[0] if arms else None)
    # The two arms are separate policies.  Never add their task-macro points
    # together (that would create a denominator larger than the 15-task
    # panel); expose the primary arm at the run-level and retain both arm
    # scores in ``arms``.
    complete_tasks = selected["completed_tasks"] if selected else 0
    completed_queries = (
        sum(row["available_queries"] for row in selected["rows"] if row["status"] == "complete") if selected else 0
    )
    top1 = selected["official_top1_points"] if selected else None
    top2 = selected["official_top2_points"] if selected else None
    started = life["started_unix"]
    finish = life["finished_unix"]
    observed = finish or now
    clock = {
        "queue_wait_seconds": max(0.0, started - life["queued_unix"])
        if started is not None and life["queued_unix"] is not None
        else None,
        "startup_inclusive_elapsed_seconds": max(0.0, observed - started) if started is not None else None,
        "started_unix": started,
        "finished_unix": finish,
        "observed_unix": observed,
        "basis": "owned-tail root clock; task-active seconds are separate overlapping lease-area measurements",
        "startup_seconds": None,
    }
    server_started = _read(Path(archive) / "supervisor/server/SERVER_STARTED.json")
    server_ready = _read(Path(archive) / "supervisor/server/SERVER_READY.json")
    if isinstance(server_started, dict) and isinstance(server_ready, dict):
        a = _unix(server_started.get("started_unix"))
        b = _unix(server_ready.get("ready_unix"))
        if a is not None and b is not None and b >= a:
            clock["startup_seconds"] = b - a
    base.update(
        {
            "status": status,
            "state": {
                "name": status,
                "active": status in {"queued", "running"},
                "final": status in {"complete", "failed", "terminal_incomplete"},
            },
            "queue_state": life["queue_state"],
            "completed_tasks": complete_tasks,
            "completed_queries": completed_queries,
            "primary_arm": selected["name"] if selected else None,
            "official_top1_points": top1 if complete_tasks and top1 is not None else None,
            "official_top2_points": top2 if complete_tasks and top2 is not None else None,
            "official_top1_rate": top1 / len(frozen["task_ids"]) if complete_tasks and top1 is not None else None,
            "official_top2_rate": top2 / len(frozen["task_ids"]) if complete_tasks and top2 is not None else None,
            "score_status": "final"
            if status == "complete" and selected and selected["completed_tasks"] == selected["task_count"]
            else "interim"
            if complete_tasks
            else "unavailable",
            "clock": clock,
            "wall_seconds_startup_inclusive": clock["startup_inclusive_elapsed_seconds"],
            "tokens": combine_usage([row["tokens"] for arm in arms for row in arm["rows"]]),
            "arms": arms,
            "rows": [row for arm in arms for row in [{**item, "arm": arm["name"]} for item in arm["rows"]]],
            "note": (
                "Official-equivalent task-macro scores are host-side and incremental. "
                "Shared-server timing is not an isolated comparison."
            ),
        }
    )
    return base


def base_query_count(frozen: Mapping[str, Any]) -> int:
    return sum(len((frozen["challenges"].get(task) or {}).get("test") or []) for task in frozen["task_ids"])


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--remote-root", default=REMOTE_ROOT)
    parser.add_argument("--solutions", type=Path, default=SOLUTIONS)
    args = parser.parse_args()
    print(
        json.dumps(
            snapshot(
                control=args.control,
                bundle=args.bundle,
                archive=args.archive,
                remote_root=args.remote_root,
                solutions_path=args.solutions,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
