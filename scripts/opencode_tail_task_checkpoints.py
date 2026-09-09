#!/usr/bin/env python3
"""Aggregate one assigned task from an owned tail-run pilot directory.

The tail supervisor runs one full-panel fallback per registered task.  Its
``pilot/submission.json`` therefore contains placeholders (and sometimes
predictions) for every task in the panel.  This module projects one stable
task only, using the identity in ``JOB_REGISTERED.json``.  It never reads
solutions, labels, challenges, or scores.

The source pair is accepted only when the records metadata binds the
canonical submission hash and both files survive a byte-for-byte reread.
Every accepted projection is content addressed and published with the same
fsynced hard-link primitive used by the early-answer worker.  A torn or
in-progress source leaves the last accepted immutable checkpoint untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any


try:
    from scripts.opencode_early_answer_worker import publish_immutable
except ModuleNotFoundError:
    from opencode_early_answer_worker import publish_immutable


SCHEMA = "opencode-tail-task-checkpoint-v1"
COMPLETE_SCHEMA = "opencode-tail-task-checkpoint-complete-v1"
SUPERVISOR_SCHEMA = "opencode-shared-server-supervisor-v1"
ATTEMPTS = ("attempt_1", "attempt_2")
PLACEHOLDER = [[0]]
# A checkpoint is only useful when it is bound to the exact job and serving
# process that produced it.  The model/fingerprint fields are deliberately
# included in the immutable identity rather than treated as display metadata:
# a caller may supply an output directory containing another arm's checkpoint.
IDENTITY_FIELDS = (
    "job_id",
    "experiment_id",
    "arm",
    "task_id",
    "model_identity",
    "server_fingerprint",
)


class TailCheckpointError(ValueError):
    """An owned-job identity or immutable checkpoint binding is invalid."""


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_regular(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise TailCheckpointError(f"{label} must be a regular non-symlink file: {path}")
    for parent in path.parents:
        if parent == path.anchor:
            break
        if parent.is_symlink():
            raise TailCheckpointError(f"symlink in {label} path: {path}")


def _stable_json(path: Path, label: str) -> tuple[Any, bytes] | None:
    """Read a producer file twice, returning None for a torn/missing read."""

    try:
        _safe_regular(path, label)
        first = path.read_bytes()
        second = path.read_bytes()
    except (OSError, TailCheckpointError):
        return None
    if first != second:
        return None
    try:
        value = json.loads(first.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return None
    return value, first


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise TailCheckpointError(f"{field} must be a nonempty string")
    return value


def _identity_from_manifest(job_root: Path) -> dict[str, str]:
    """Validate the registered and optional dispatch identity for one job."""

    raw_job_root = Path(job_root)
    if raw_job_root.is_symlink():
        raise TailCheckpointError(f"job root may not be a symlink: {raw_job_root}")
    job_root = raw_job_root.resolve(strict=False)
    if not job_root.is_dir():
        raise TailCheckpointError(f"job root must be a real directory: {job_root}")
    registered_path = job_root / "JOB_REGISTERED.json"
    registered_result = _stable_json(registered_path, "registered-job manifest")
    if registered_result is None:
        raise TailCheckpointError(f"registered-job manifest is missing or torn: {registered_path}")
    registered, _ = registered_result
    if not isinstance(registered, dict) or registered.get("schema") != SUPERVISOR_SCHEMA:
        raise TailCheckpointError("registered-job manifest has an unsupported schema")
    output_root = registered.get("output_root")
    if not isinstance(output_root, str) or Path(output_root).resolve(strict=False) != job_root:
        raise TailCheckpointError("registered-job output_root does not bind to the job directory")

    identity: dict[str, str] = {}
    for field in IDENTITY_FIELDS:
        identity[field] = _identifier(registered.get(field), f"registered {field}")
    if job_root.parent.name != identity["arm"] or job_root.name != identity["task_id"]:
        raise TailCheckpointError("registered run/arm/task identity does not bind to the job path")

    dispatch_result = _stable_json(job_root / "JOB_DISPATCH.json", "job dispatch receipt")
    if dispatch_result is not None:
        dispatch, _ = dispatch_result
        if not isinstance(dispatch, dict):
            raise TailCheckpointError("job dispatch receipt is not an object")
        for field in IDENTITY_FIELDS:
            if dispatch.get(field) != identity[field]:
                raise TailCheckpointError(f"job dispatch {field} differs from registered identity")
    return identity


def _grid(value: Any) -> list[list[int]] | None:
    if not isinstance(value, list) or not value or len(value) > 256:
        return None
    if not all(isinstance(row, list) and row for row in value):
        return None
    width = len(value[0])
    if width > 256:
        return None
    normalized: list[list[int]] = []
    for row in value:
        if len(row) != width:
            return None
        if any(isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9 for cell in row):
            return None
        normalized.append(list(row))
    return normalized


_UNAVAILABLE_SOURCES = {
    "",
    "none",
    "null",
    "missing",
    "omitted",
    "empty",
    "placeholder",
    "unfilled",
    "default",
    "duplicate_omitted",
}


def _source_is_candidate(value: Any) -> bool:
    """Return whether an attempt source explicitly represents a candidate."""

    if not isinstance(value, str):
        return False
    normalized = value.strip().lower()
    return bool(normalized) and normalized not in _UNAVAILABLE_SOURCES and "placeholder" not in normalized


def _zero_grid_is_candidate(record: Mapping[str, Any] | None, attempt: str, grid: list[list[int]]) -> bool:
    """Disambiguate a real black 1x1 prediction from the empty-slot marker.

    The historical submission format uses ``[[0]]`` as an unfilled slot, but
    ARC also permits a real black 1x1 output.  A zero grid is retained only
    when the corresponding record carries the evaluator's candidate metadata.
    This keeps old/default rows conservative while preserving legitimate
    predictions from the full record format.
    """

    if record is None:
        return False
    available = record.get("submission_candidate_available")
    if available is not True:
        return False

    # Prefer the per-attempt value/source.  ``pred`` is the canonical alias
    # for attempt_1 in the native records format.
    recorded_grid = record.get(attempt)
    if attempt == "attempt_1" and recorded_grid is None:
        recorded_grid = record.get("pred")
    if recorded_grid is not None:
        # An explicit record value must agree with the submission.  Do not let
        # a stale source string bless a mismatched or malformed grid.
        return _grid(recorded_grid) == grid
    return _source_is_candidate(record.get(f"{attempt}_source"))


def _candidate_grid(
    value: Any,
    record: Mapping[str, Any] | None,
    attempt: str,
) -> list[list[int]] | None:
    grid = _grid(value)
    if grid is None:
        return None
    if grid == PLACEHOLDER and not _zero_grid_is_candidate(record, attempt, grid):
        return None
    return grid


def _not_ready(identity: Mapping[str, str], reason: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": "not_ready",
        "reason": reason,
        "identity": dict(identity),
        "checkpoint_path": None,
        "last_checkpoint_path": None,
    }


def _attach_last_checkpoint(
    result: dict[str, Any], checkpoint_root: Path, identity: Mapping[str, str]
) -> dict[str, Any]:
    """Expose the last verified immutable projection while a source is torn."""

    if result.get("status") != "not_ready":
        return result
    candidates: list[tuple[float, Path]] = []
    for receipt_path in sorted(Path(checkpoint_root).glob("*.COMPLETE.json")):
        receipt_result = _stable_json(receipt_path, "task checkpoint completion receipt")
        if receipt_result is None:
            continue
        receipt, _ = receipt_result
        if not isinstance(receipt, dict) or receipt.get("schema") != COMPLETE_SCHEMA:
            continue
        checkpoint_id = receipt.get("checkpoint_id")
        if not isinstance(checkpoint_id, str) or receipt.get("status") != "complete":
            continue
        if receipt.get("identity") != dict(identity):
            continue
        checkpoint_path = Path(checkpoint_root) / f"{checkpoint_id}.json"
        try:
            checkpoint_result = _stable_json(checkpoint_path, "task checkpoint")
        except (OSError, TailCheckpointError):
            continue
        if checkpoint_result is None:
            continue
        checkpoint, checkpoint_bytes = checkpoint_result
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("schema") != SCHEMA
            or checkpoint.get("identity") != dict(identity)
        ):
            continue
        if receipt.get("checkpoint_sha256") != _sha256(checkpoint_bytes):
            continue
        observed = receipt.get("observed_unix")
        observed_value = float(observed) if isinstance(observed, (int, float)) else 0.0
        if not math.isfinite(observed_value):
            continue
        candidates.append((observed_value, checkpoint_path))
    if candidates:
        result["last_checkpoint_path"] = str(max(candidates, key=lambda item: (item[0], str(item[1])))[1])
    return result


def _source_pair(job_root: Path) -> tuple[dict[str, Any], dict[str, Any], bytes, bytes] | dict[str, Any]:
    pilot = job_root / "pilot"
    if pilot.is_symlink() or not pilot.is_dir():
        return {"status": "not_ready", "reason": "pilot_directory_missing"}
    submission_result = _stable_json(pilot / "submission.json", "pilot submission")
    records_result = _stable_json(pilot / "records.json", "pilot records")
    if submission_result is None or records_result is None:
        return {"status": "not_ready", "reason": "pilot_pair_missing_torn_or_invalid"}
    submission, submission_raw = submission_result
    records, records_raw = records_result
    if not isinstance(submission, dict) or not isinstance(records, dict):
        return {"status": "not_ready", "reason": "pilot_pair_not_object"}
    metadata = records.get("metadata")
    rows = records.get("records")
    if not isinstance(metadata, dict) or not isinstance(rows, list):
        return {"status": "not_ready", "reason": "records_checkpoint_metadata_missing"}
    expected_submission_sha = metadata.get("last_checkpoint_submission_sha256")
    canonical_sha = _sha256(_json_bytes(submission))
    if not isinstance(expected_submission_sha, str) or expected_submission_sha != canonical_sha:
        return {"status": "not_ready", "reason": "checkpoint_submission_binding_mismatch"}
    expected_count = metadata.get("last_checkpoint_record_count")
    if expected_count is not None and expected_count != len(rows):
        return {"status": "not_ready", "reason": "checkpoint_record_count_mismatch"}
    sequence = metadata.get("checkpoint_sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        return {"status": "not_ready", "reason": "checkpoint_sequence_missing_or_invalid"}
    return submission, records, submission_raw, records_raw


def _project_task(
    identity: Mapping[str, str],
    submission: Mapping[str, Any],
    records: Mapping[str, Any],
    submission_raw: bytes,
    records_raw: bytes,
) -> tuple[dict[str, Any], str] | dict[str, Any]:
    task_id = identity["task_id"]
    source_rows = submission.get(task_id)
    if not isinstance(source_rows, list) or not source_rows:
        return _not_ready(identity, "assigned_task_missing_from_submission")

    predictions: list[dict[str, Any]] = []
    records_by_index: dict[int, Mapping[str, Any]] = {}
    task_indices: list[int] = []
    for row in records.get("records", []):
        if not isinstance(row, dict) or str(row.get("task_id")) != task_id:
            continue
        index = row.get("test_index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(source_rows):
            return _not_ready(identity, "assigned_task_record_index_invalid")
        if index in records_by_index:
            return _not_ready(identity, "assigned_task_record_indices_duplicated")
        records_by_index[index] = row
        task_indices.append(index)

    available_queries = 0
    for index, source_row in enumerate(source_rows):
        if not isinstance(source_row, dict):
            return _not_ready(identity, "assigned_task_submission_row_invalid")
        record = records_by_index.get(index)
        projected: dict[str, Any] = {}
        for attempt in ATTEMPTS:
            grid = _candidate_grid(source_row.get(attempt), record, attempt)
            projected[attempt] = grid
            if grid is not None:
                available_queries += 1
        predictions.append(projected)

    expected_indices = set(range(len(predictions)))
    actual_indices = set(task_indices)
    task_status = "complete" if actual_indices == expected_indices else "partial"
    if available_queries == 0:
        return _not_ready(identity, "assigned_task_has_no_nonplaceholder_prediction")

    metadata = records["metadata"]
    payload = {
        "schema": SCHEMA,
        "identity": dict(identity),
        "task_status": task_status,
        "query_count": len(predictions),
        "record_indices": sorted(actual_indices),
        "record_count": len(task_indices),
        "available_queries": sum(
            any(row.get(attempt) is not None for attempt in ATTEMPTS) for row in predictions
        ),
        "predictions": predictions,
        "source": {
            "submission_sha256": _sha256(_json_bytes(submission)),
            "submission_raw_sha256": _sha256(submission_raw),
            "records_raw_sha256": _sha256(records_raw),
            "checkpoint_sequence": metadata["checkpoint_sequence"],
            "checkpoint_submission_sha256": metadata["last_checkpoint_submission_sha256"],
        },
    }
    return payload, _sha256(_json_bytes(payload))


def _publish(
    payload: Mapping[str, Any],
    checkpoint_id: str,
    output_root: Path,
    identity: Mapping[str, str],
) -> dict[str, Any]:
    output_root = Path(output_root)
    if output_root.is_symlink():
        raise TailCheckpointError(f"checkpoint output root may not be a symlink: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_root / f"{checkpoint_id}.json"
    complete_path = output_root / f"{checkpoint_id}.COMPLETE.json"
    payload_bytes = _json_bytes(payload)
    publish_immutable(checkpoint_path, payload_bytes)
    if complete_path.exists():
        existing = _stable_json(complete_path, "task checkpoint completion receipt")
        if existing is None:
            raise TailCheckpointError(f"task checkpoint completion receipt is torn: {complete_path}")
        value, _ = existing
        if (
            not isinstance(value, dict)
            or value.get("schema") != COMPLETE_SCHEMA
            or value.get("status") != "complete"
            or value.get("checkpoint_id") != checkpoint_id
            or value.get("checkpoint_sha256") != _sha256(payload_bytes)
            or value.get("identity") != dict(identity)
        ):
            raise TailCheckpointError(f"task checkpoint completion receipt binding mismatch: {complete_path}")
        return value
    receipt = {
        "schema": COMPLETE_SCHEMA,
        "status": "complete",
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": _sha256(payload_bytes),
        "identity": dict(identity),
        "task_status": payload["task_status"],
        "available_queries": payload["available_queries"],
        "observed_unix": time.time(),
        "checkpoint_path": str(checkpoint_path),
    }
    publish_immutable(complete_path, _json_bytes(receipt))
    return receipt


def aggregate_task_checkpoint(job_root: Path, *, output_root: Path | None = None) -> dict[str, Any]:
    """Project and immutably publish the assigned task's latest coherent state."""

    job_root = Path(job_root)
    identity = _identity_from_manifest(job_root)
    job_root = job_root.resolve(strict=False)
    checkpoint_root = Path(output_root) if output_root is not None else job_root / "pilot" / "task_checkpoints"
    pair = _source_pair(job_root)
    if isinstance(pair, dict):
        return _attach_last_checkpoint(
            _not_ready(identity, str(pair.get("reason", "source_not_ready"))), checkpoint_root, identity
        )
    submission, records, submission_raw, records_raw = pair
    projection = _project_task(identity, submission, records, submission_raw, records_raw)
    if isinstance(projection, dict):
        return _attach_last_checkpoint(projection, checkpoint_root, identity)
    payload, checkpoint_id = projection

    # The producer writes submission and records separately.  Re-read the
    # pair after projection and before publication so a source update cannot
    # be advertised as a coherent checkpoint.  The raw-byte comparison is
    # intentionally stricter than a semantic JSON comparison: formatting
    # changes are also evidence that the producer was still writing.
    latest_pair = _source_pair(job_root)
    if (
        isinstance(latest_pair, dict)
        or latest_pair[2] != submission_raw
        or latest_pair[3] != records_raw
    ):
        return _attach_last_checkpoint(
            _not_ready(identity, "pilot_pair_changed_during_projection"), checkpoint_root, identity
        )
    receipt = _publish(payload, checkpoint_id, checkpoint_root, identity)
    return {**receipt, "payload": payload}


def _isolated_job_error(job_root: Path, exc: BaseException) -> dict[str, Any]:
    """Return a label-free per-job error without trusting a bad manifest."""

    # The path is only a diagnostic locator.  It is not treated as a valid
    # identity and therefore cannot cause a checkpoint to be attached to an
    # unrelated task when the registration manifest itself is corrupt.
    return {
        "schema": SCHEMA,
        "status": "error",
        "reason": f"{type(exc).__name__}: {exc}",
        "job_root": str(job_root),
        "identity": {
            "arm": job_root.parent.name,
            "task_id": job_root.name,
        },
        "checkpoint_path": None,
        "last_checkpoint_path": None,
    }


def aggregate_tail_task_checkpoints(
    jobs_root: Path,
    *,
    output_root: Path | None = None,
    isolate_errors: bool = False,
) -> list[dict[str, Any]]:
    """Aggregate every registered ``jobs/<arm>/<task>`` without cross-task merging.

    Direct callers remain strict by default: a corrupt registration raises
    ``TailCheckpointError``.  The live collector opts into ``isolate_errors``
    so one bad job produces an explicit per-job error while healthy siblings
    still publish their immutable checkpoints.
    """

    jobs_root = Path(jobs_root)
    if jobs_root.is_symlink() or not jobs_root.is_dir():
        raise TailCheckpointError(f"jobs root must be a real directory: {jobs_root}")
    results: list[dict[str, Any]] = []
    for manifest in sorted(jobs_root.glob("*/*/JOB_REGISTERED.json")):
        job_root = manifest.parent
        try:
            target = None
            if output_root is not None:
                identity = _identity_from_manifest(job_root)
                target = Path(output_root) / identity["arm"] / identity["task_id"]
            results.append(aggregate_task_checkpoint(job_root, output_root=target))
        except Exception as exc:
            if not isolate_errors:
                raise
            results.append(_isolated_job_error(job_root, exc))
    return results


__all__ = [
    "COMPLETE_SCHEMA",
    "SCHEMA",
    "TailCheckpointError",
    "aggregate_tail_task_checkpoints",
    "aggregate_task_checkpoint",
]
