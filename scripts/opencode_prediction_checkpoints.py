#!/usr/bin/env python3
"""Immutable, workstation-only prediction checkpoints for ARC runs.

This module deliberately has no remote or model-facing code.  It reads a
candidate submission and its append-only record receipt, verifies that the
pair is coherent, scores the candidate against the local evaluation solutions,
and writes a content-addressed checkpoint to the 8T archive.  A checkpoint's
elapsed time is measured from the local observation made by this process; a
remote checkpoint timestamp is retained only as provenance.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any


def _json_bytes(value: Any) -> bytes:
    """Return the canonical JSON representation used for content hashes."""
    # Match the evaluator's checkpoint hash contract exactly: no indentation
    # and no trailing newline.  A newline would make an otherwise identical
    # submission fail the records metadata binding.
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json_bytes(path: Path) -> tuple[bytes, Any] | None:
    try:
        raw = path.read_bytes()
        return raw, json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def coherent_candidate(submission_path: Path, records_path: Path) -> dict[str, Any] | None:
    """Read a stable submission/records pair and return its hashes.

    The evaluator publishes ``last_checkpoint_submission_sha256`` in the
    records metadata.  When present, it must agree with the candidate.  The
    two byte-level rereads also reject a submission or records file changing
    while the observer is reading it.  A missing metadata field is accepted
    for older receipts only when both files remain stable.
    """
    first_submission = _read_json_bytes(submission_path)
    first_records = _read_json_bytes(records_path)
    if first_submission is None or first_records is None:
        return None
    submission_raw, submission = first_submission
    records_raw, records = first_records
    if not isinstance(submission, dict) or not isinstance(records, dict):
        return None
    canonical_submission = _json_bytes(submission)
    submission_sha = _sha256(canonical_submission)
    metadata = records.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    expected_sha = metadata.get("last_checkpoint_submission_sha256")
    if expected_sha is not None and str(expected_sha) != submission_sha:
        return None

    second_submission = _read_json_bytes(submission_path)
    second_records = _read_json_bytes(records_path)
    if second_submission is None or second_records is None:
        return None
    if second_submission[0] != submission_raw or second_records[0] != records_raw:
        return None
    return {
        "submission": submission,
        "records": records,
        "submission_raw": submission_raw,
        "records_raw": records_raw,
        "submission_canonical": canonical_submission,
        "submission_sha256": submission_sha,
        "submission_raw_sha256": _sha256(submission_raw),
        "records_sha256": _sha256(records_raw),
        "metadata": metadata,
        "submission_path": str(submission_path),
        "records_path": str(records_path),
    }


def _explicit_indices(rows: list[dict[str, Any]], expected: int) -> set[int]:
    indices: set[int] = set()
    for row in rows:
        try:
            index = int(row.get("test_index"))
        except (TypeError, ValueError):
            continue
        if 0 <= index < expected:
            # Presence of a terminal record is coverage even when its
            # prediction is None: failed rows must count in the denominator.
            indices.add(index)
    return indices


def _rows_by_task(records: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in records.get("records") or []:
        if not isinstance(row, dict):
            continue
        task_id = str(row.get("task_id") or "")
        if task_id:
            result.setdefault(task_id, []).append(row)
    return result


def _guesses_for_task(task_id: str, submission: dict[str, Any], rows: list[dict[str, Any]],
                      expected_count: int) -> list[dict[str, Any]]:
    value = submission.get(task_id)
    if (isinstance(value, list) and len(value) == expected_count
            and all(isinstance(item, dict) for item in value)):
        return value
    # A checkpoint scores the exact candidate submission that was persisted.
    # Never reconstruct missing slots from records: doing so could promote a
    # prediction that is present in a receipt but absent from the candidate.
    return [{} for _ in range(expected_count)]


def _query_match(guess: dict[str, Any], target: Any, attempts: int) -> bool:
    if not isinstance(guess, dict):
        return False
    return any(guess.get(f"attempt_{index}") == target
               for index in range(1, attempts + 1))


def score_candidate(submission: dict[str, Any], task_ids: list[str],
                    challenges: dict[str, Any], solutions: dict[str, Any],
                    records: dict[str, Any]) -> dict[str, Any]:
    """Compute host-only top-1/top-2 scores with the full task denominator.

    Incomplete tasks contribute zero to the aggregate points.  Their rows
    remain visible in ``task_scores`` so an interim checkpoint cannot be
    mistaken for a final score.  The official fields are populated only when
    every task and query is complete.
    """
    grouped = _rows_by_task(records)
    task_scores: list[dict[str, Any]] = []
    top1_points = 0.0
    top2_points = 0.0
    completed_tasks = completed_queries = expected_queries = 0
    for task_id in task_ids:
        challenge = challenges.get(task_id) if isinstance(challenges, dict) else {}
        challenge = challenge if isinstance(challenge, dict) else {}
        test = challenge.get("test") or []
        expected_count = len(test)
        expected_queries += expected_count
        rows = grouped.get(task_id, [])
        indices = _explicit_indices(rows, expected_count)
        complete = expected_count > 0 and indices == set(range(expected_count))
        guesses = _guesses_for_task(task_id, submission, rows, expected_count)
        gold = solutions.get(task_id) if isinstance(solutions, dict) else None
        top1 = top2 = None
        if complete and isinstance(gold, list) and len(gold) == expected_count:
            top1 = (sum(_query_match(guesses[index], gold[index], 1)
                        for index in range(expected_count)) / expected_count)
            top2 = (sum(_query_match(guesses[index], gold[index], 2)
                        for index in range(expected_count)) / expected_count)
            completed_tasks += 1
            completed_queries += expected_count
            top1_points += top1
            top2_points += top2
        elif indices:
            completed_queries += len(indices)
        task_scores.append({
            "task_id": task_id,
            "status": "complete" if complete and top1 is not None else
                      ("partial" if indices else "pending"),
            "complete": complete and top1 is not None,
            "query_count": expected_count,
            "completed_queries": len(indices),
            "top1_points": top1,
            "top2_points": top2,
        })

    expected_tasks = len(task_ids)
    all_complete = expected_tasks > 0 and completed_tasks == expected_tasks
    score_status = "final" if all_complete else "interim"
    return {
        "score_status": score_status,
        "final": all_complete,
        "expected_tasks": expected_tasks,
        "completed_tasks": completed_tasks,
        "expected_queries": expected_queries,
        "completed_queries": completed_queries,
        "full_denominator_top1_points": top1_points,
        "full_denominator_top2_points": top2_points,
        "full_denominator_top1_rate": top1_points / expected_tasks if expected_tasks else None,
        "full_denominator_top2_rate": top2_points / expected_tasks if expected_tasks else None,
        "official_top1_points": top1_points if all_complete else None,
        "official_top2_points": top2_points if all_complete else None,
        "official_top1_rate": top1_points / expected_tasks if all_complete and expected_tasks else None,
        "official_top2_rate": top2_points / expected_tasks if all_complete and expected_tasks else None,
        "task_scores": task_scores,
    }


def _utc(unix: float) -> str:
    return datetime.fromtimestamp(unix, timezone.utc).isoformat()


def _durable_write(path: Path, data: bytes) -> None:
    """Create an immutable file without exposing a partial final pathname.

    The fully fsynced temporary file is hard-linked into its final name.  A
    hard link is an atomic create that cannot overwrite a competing receipt;
    an interrupted write therefore leaves only a hidden temporary file and a
    later observer can retry safely.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise ValueError(f"immutable checkpoint collision: {path}")
        else:
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY)
            except OSError:
                pass
            else:
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _receipt_view(receipt: dict[str, Any]) -> dict[str, Any]:
    """Return a compact JSON-safe view suitable for LIVE_STATUS/dashboard."""
    keys = (
        "schema_version", "checkpoint_id", "submission_sha256", "observed_unix",
        "observed_utc", "started_unix", "startup_inclusive_elapsed_seconds",
        "elapsed_basis", "score_status", "final", "expected_tasks", "completed_tasks",
        "expected_queries", "completed_queries", "full_denominator_top1_points",
        "full_denominator_top2_points", "full_denominator_top1_rate",
        "full_denominator_top2_rate", "official_top1_points", "official_top2_points",
        "record_count", "submission_path", "receipt_path",
    )
    return {key: receipt.get(key) for key in keys if key in receipt}


def publish_checkpoint(directory: Path, candidate: dict[str, Any], score: dict[str, Any],
                       started_unix: float | None, observed_unix: float | None = None) -> dict[str, Any]:
    """Publish or return the immutable checkpoint for one candidate hash."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    candidate_id = str(candidate["submission_sha256"])
    # Include the records binding in the receipt identity.  This permits a
    # candidate with unchanged pixels to receive a new, final full-panel
    # receipt once its last query record arrives, while the submission itself
    # remains deduplicated by its own content hash.
    records_id = str(candidate["records_sha256"])
    checkpoint_id = _sha256(candidate["submission_canonical"] +
                            b"\nrecords:" + records_id.encode("ascii"))
    submission_path = directory / f"{candidate_id}.submission.json"
    receipt_path = directory / f"{checkpoint_id}.receipt.json"
    # Re-observing a candidate must retain its original receipt and timestamp.
    if receipt_path.exists():
        existing = json.loads(receipt_path.read_text(encoding="utf-8"))
        if existing.get("checkpoint_id") != checkpoint_id:
            raise ValueError(f"receipt hash mismatch: {receipt_path}")
        if submission_path.read_bytes() != candidate["submission_canonical"]:
            raise ValueError(f"submission hash mismatch: {submission_path}")
        return existing
    observed = time.time() if observed_unix is None else float(observed_unix)
    elapsed = None
    if started_unix is not None:
        try:
            started = float(started_unix)
        except (TypeError, ValueError):
            started = None
        if started is not None and observed >= started:
            elapsed = observed - started
    metadata = candidate.get("metadata") or {}
    receipt: dict[str, Any] = {
        "schema_version": "opencode-host-prediction-checkpoint-v1",
        "checkpoint_id": checkpoint_id,
        "submission_sha256": candidate_id,
        "submission_raw_sha256": candidate["submission_raw_sha256"],
        "records_sha256": candidate["records_sha256"],
        "candidate_identity": "submission_sha256 + records_sha256",
        "observed_unix": observed,
        "observed_utc": _utc(observed),
        "started_unix": started_unix,
        "startup_inclusive_elapsed_seconds": elapsed,
        "elapsed_basis": (
            "local host observed_unix minus source run started_unix; never backdated"
        ),
        "source_checkpoint_sequence": metadata.get("checkpoint_sequence"),
        "source_checkpoint_unix": metadata.get("last_checkpoint_unix"),
        "source_checkpoint_record_count": metadata.get("last_checkpoint_record_count"),
        "record_count": len(candidate.get("records", {}).get("records") or []),
        "submission_path": str(submission_path),
        "receipt_path": str(receipt_path),
        **{key: score.get(key) for key in (
            "score_status", "final", "expected_tasks", "completed_tasks",
            "expected_queries", "completed_queries", "full_denominator_top1_points",
            "full_denominator_top2_points", "full_denominator_top1_rate",
            "full_denominator_top2_rate", "official_top1_points", "official_top2_points",
            "official_top1_rate", "official_top2_rate",
        )},
        "task_scores": score.get("task_scores", []),
    }
    _durable_write(submission_path, candidate["submission_canonical"])
    _durable_write(receipt_path, (_json_bytes(receipt)))
    return receipt


def checkpoint_curve(directory: Path) -> dict[str, Any]:
    """Read compact immutable receipt views in observation order."""
    directory = Path(directory)
    receipts: list[dict[str, Any]] = []
    if directory.is_dir():
        for path in sorted(directory.glob("*.receipt.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError, TypeError):
                continue
            if isinstance(value, dict):
                receipts.append(_receipt_view(value))
    receipts.sort(key=lambda item: (float(item.get("observed_unix") or 0),
                                    str(item.get("checkpoint_id") or "")))
    return {
        "directory": str(directory),
        "count": len(receipts),
        "latest": receipts[-1] if receipts else None,
        "curve": receipts,
    }
