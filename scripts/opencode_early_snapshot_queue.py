#!/usr/bin/env python3
"""Durable, label-safe producer for preterminal OpenCode source snapshots.

This module is intentionally only a queue *producer*.  It has no model,
subprocess, ARC solver, verifier, scorer, or worker call.  A caller creates a
task-scoped sink before entering ``run_stage`` and passes the returned
``sink(source_bytes, stage_event)`` callback as ``source_snapshot_sink``::

    sink = create_task_sink(
        queue_root=Path("/media/jcole75/8T/arc2026-runs/run/early-queue"),
        scratch_root=scratch_dir,
        task_id=task_id,
        task=challenge[task_id],
        challenge_path="/lambda/.../bundle/challenges.json",
        challenge_sha256=challenge_sha256,
        provenance_path="/lambda/.../bundle/PLAN.json",
        provenance_sha256=plan_sha256,
        provenance={"run_id": run_id, "stage": "solver"},
    )

The callback only validates bytes and JSON metadata, then atomically archives
the source, a sanitized task fixture, and an immutable request.  The fixture
preserves training ``input``/``output`` pairs but permits test ``input`` only;
test outputs, solutions, scores, predictions, and raw training metrics are
rejected rather than silently removed.  A complete marker is published last,
so a worker can scan markers without treating an interrupted write as work.

The queue is deliberately outside the model agent scratch directory.  Queue
paths and hashes are explicit in each request, while the original stage event
is retained as provenance.  Repeated observations of the same task/source
SHA-256 deduplicate against the first immutable request, preserving its
observation time and snapshot ordinal.  A later worker may recompute training
metrics; no metrics are stored or computed here.

The worker-facing layout is stable: ``tasks/<task_id>/task.json`` contains the
sanitized fixture, ``sources/<task_id>/<source_sha>.solver.py`` contains the
source bytes, ``requests/<task_id>/<source_sha>.request.json`` is the immutable
request, and ``requests/<task_id>/<source_sha>.COMPLETE.json`` is published
last.  ``tasks/<task_id>/ORDINAL_STATE.json`` is small mutable allocation
bookkeeping: its task-global ordinal is independent of the stage-local
``original_stage_event.snapshot_index`` and is updated atomically under a
per-task lock.  ``read_complete_request`` and ``iter_complete_requests``
validate this exact marker/request/source/task binding for an external worker.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any


SCHEMA_VERSION = "opencode-early-snapshot-queue-v1"
REQUEST_SCHEMA_VERSION = "opencode-early-snapshot-request-v1"
MARKER_SCHEMA_VERSION = "opencode-early-snapshot-queue-marker-v1"
TASK_ID_RE = re.compile(r"^[0-9a-f]{8}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MAX_SOURCE_BYTES = 200_000
MAX_STAGE_EVENT_BYTES = 64 * 1024

# These names are rejected at every depth in the provenance event and the
# optional provenance metadata.  A producer must fail closed when a caller
# accidentally hands it labels or an answer instead of silently redacting it.
_FORBIDDEN_KEY_RE = re.compile(
    r"(?:^|_)(?:gold|solution|solutions|label|labels|score|scores|"
    r"correct(?:ness)?|accuracy|prediction(?:s)?|attempt(?:s)?|"
    r"output(?:s)?|result(?:s)?|response(?:s)?|completion(?:s)?|"
    r"query[_-]?(?:output|result)(?:s)?|test[_-]?(?:output|solution|result)(?:s)?|"
    r"training[_-]?metrics?|verifier[_-]?(?:result|output)|"
    r"submission|records)(?:_|$)",
    re.IGNORECASE,
)
_FORBIDDEN_EXACT_KEYS = frozenset({
    "gold", "solution", "solutions", "score", "scores", "label", "labels",
    "correct", "correctness", "accuracy", "prediction", "predictions",
    "attempt", "attempts", "query_output", "query_outputs", "test_output",
    "test_outputs", "test_solution", "test_solutions", "training_metrics",
    "raw_training_metrics", "verifier_result", "verifier_output", "submission",
    "records", "source_bytes_data", "output", "outputs", "result", "results",
    "response", "responses", "completion", "completions", "content",
    "query_results", "test_results",
})


class SnapshotQueueError(ValueError):
    """The producer cannot accept an input without weakening its contract."""


class SnapshotQueueCollision(SnapshotQueueError):
    """An immutable queue artifact already contains different content."""


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise SnapshotQueueError("value is not finite JSON") from exc


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc(unix: float | None = None) -> str:
    value = time.time() if unix is None else float(unix)
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def _valid_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise SnapshotQueueError(f"{label} must be a lowercase SHA-256 hex string")
    return value


def _safe_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise SnapshotQueueError(f"{label} must be a non-empty string without NUL")
    return value


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_immutable(path: Path, data: bytes) -> Path:
    """Publish complete bytes without exposing a partially written final path."""
    if path.parent.is_symlink() or _path_has_symlink_parent(path.parent):
        raise SnapshotQueueCollision(f"immutable parent is a symlink: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise SnapshotQueueCollision(f"immutable path is a symlink: {path}")
    if path.exists():
        try:
            existing = path.read_bytes()
        except OSError as exc:
            raise SnapshotQueueCollision(f"cannot read immutable path: {path}") from exc
        if existing != data:
            raise SnapshotQueueCollision(f"immutable collision: {path}")
        return path

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # A hard link gives create-once semantics without replacing a
            # complete file published by another process concurrently.
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise SnapshotQueueCollision(f"immutable collision: {path}")
        else:
            _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path


def _read_json(path: Path) -> tuple[Any, bytes] | None:
    try:
        raw = path.read_bytes()
        return json.loads(raw.decode("utf-8")), raw
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _path_has_symlink_parent(path: Path) -> bool:
    current = path
    # Check existing components only.  The queue root itself is checked after
    # creation; normal mount points such as /media are not symlinks here.
    while current != current.parent:
        if current.exists() and current.is_symlink():
            return True
        current = current.parent
    return False


def _prepare_queue_root(queue_root: Path, scratch_roots: Iterable[Path]) -> Path:
    raw = Path(queue_root).expanduser()
    if raw.is_symlink() or _path_has_symlink_parent(raw):
        raise SnapshotQueueError("queue root or its parent is symlinked")
    try:
        resolved = raw.resolve(strict=False)
    except OSError as exc:
        raise SnapshotQueueError("cannot resolve queue root") from exc
    for scratch in scratch_roots:
        scratch_path = Path(scratch).expanduser()
        try:
            scratch_resolved = scratch_path.resolve(strict=False)
        except OSError as exc:
            raise SnapshotQueueError("cannot resolve scratch root") from exc
        if resolved == scratch_resolved or scratch_resolved in resolved.parents:
            raise SnapshotQueueError("queue root must be outside agent scratch")
    raw.mkdir(parents=True, exist_ok=True)
    if raw.is_symlink() or not raw.is_dir():
        raise SnapshotQueueError("queue root is not a real directory")
    _fsync_directory(raw)
    return raw


def _reject_forbidden_keys(value: Any, *, label: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key)
            lowered = key.lower()
            if lowered in _FORBIDDEN_EXACT_KEYS or _FORBIDDEN_KEY_RE.search(lowered):
                raise SnapshotQueueError(
                    f"{label} contains forbidden label/output field: {key}"
                )
            _reject_forbidden_keys(nested, label=label)
    elif isinstance(value, list):
        for nested in value:
            _reject_forbidden_keys(nested, label=label)


def _grid(value: Any, label: str) -> list[list[int]]:
    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        raise SnapshotQueueError(f"{label} must be a non-empty grid")
    width = len(value[0])
    if width <= 0:
        raise SnapshotQueueError(f"{label} must have at least one column")
    result: list[list[int]] = []
    for row_index, row in enumerate(value):
        if len(row) != width:
            raise SnapshotQueueError(f"{label} is ragged at row {row_index}")
        converted: list[int] = []
        for col_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise SnapshotQueueError(
                    f"{label}[{row_index}][{col_index}] must be an ARC color integer"
                )
            converted.append(cell)
        result.append(converted)
    return result


def sanitize_task(task: Mapping[str, Any]) -> dict[str, list[dict[str, list[list[int]]]]]:
    """Return exactly ``train: input/output`` and ``test: input`` fields.

    This is deliberately fail-closed.  In particular, a test pair containing
    ``output`` or an alias such as ``solution`` raises instead of being copied
    with that field silently removed.
    """
    if not isinstance(task, Mapping):
        raise SnapshotQueueError("task must be an object")
    if set(task) != {"train", "test"}:
        raise SnapshotQueueError("task must contain exactly train and test")
    train_raw = task["train"]
    test_raw = task["test"]
    if not isinstance(train_raw, list) or not isinstance(test_raw, list):
        raise SnapshotQueueError("task train and test must be lists")
    train: list[dict[str, list[list[int]]]] = []
    for index, pair in enumerate(train_raw):
        if not isinstance(pair, Mapping) or set(pair) != {"input", "output"}:
            raise SnapshotQueueError(
                f"training pair {index} must contain exactly input and output"
            )
        train.append({
            "input": _grid(pair["input"], f"train[{index}].input"),
            "output": _grid(pair["output"], f"train[{index}].output"),
        })
    test: list[dict[str, list[list[int]]]] = []
    for index, pair in enumerate(test_raw):
        if not isinstance(pair, Mapping) or set(pair) != {"input"}:
            raise SnapshotQueueError(
                f"test pair {index} contains output/label data or unknown fields; "
                "test fixtures accept input only"
            )
        test.append({"input": _grid(pair["input"], f"test[{index}].input")})
    return {"train": train, "test": test}


def _sanitize_metadata(value: Mapping[str, Any] | None, *, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SnapshotQueueError(f"{label} must be an object")
    _reject_forbidden_keys(value, label=label)
    encoded = _canonical_bytes(value)
    if len(encoded) > MAX_STAGE_EVENT_BYTES:
        raise SnapshotQueueError(f"{label} is too large")
    decoded = json.loads(encoded.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise SnapshotQueueError(f"{label} must remain an object")
    return decoded


def _sanitize_stage_event(event: Mapping[str, Any], source_sha256: str, source_bytes: int) -> dict[str, Any]:
    if not isinstance(event, Mapping):
        raise SnapshotQueueError("original stage event must be an object")
    result = _sanitize_metadata(event, label="original stage event")
    declared_sha = result.get("source_sha256")
    if declared_sha is not None and declared_sha != source_sha256:
        raise SnapshotQueueError("stage event source_sha256 does not match source bytes")
    declared_bytes = result.get("source_bytes")
    if declared_bytes is not None and (
        isinstance(declared_bytes, bool) or not isinstance(declared_bytes, int)
        or declared_bytes != source_bytes
    ):
        raise SnapshotQueueError("stage event source_bytes does not match source bytes")
    ordinal = result.get("snapshot_index")
    if ordinal is not None and (isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0):
        raise SnapshotQueueError("stage event snapshot_index must be a non-negative integer")
    observed = result.get("observed_unix")
    if observed is not None:
        if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not math.isfinite(float(observed)):
            raise SnapshotQueueError("stage event observed_unix must be finite")
    return result


def _relative(root: Path, path: Path) -> str:
    return path.resolve(strict=False).relative_to(root.resolve(strict=False)).as_posix()


def _verify_existing_artifact(path: Path, expected: bytes, *, label: str) -> None:
    # A complete marker is only useful when every referenced artifact is
    # present.  Check symlinks before ``exists`` so a dangling link cannot be
    # mistaken for a missing optional file (or used to escape the queue).
    if path.is_symlink():
        raise SnapshotQueueCollision(f"{label} is a symlink")
    if not path.exists():
        raise SnapshotQueueCollision(f"{label} is missing")
    try:
        actual = path.read_bytes()
    except OSError as exc:
        raise SnapshotQueueCollision(f"cannot read existing {label}") from exc
    if actual != expected:
        raise SnapshotQueueCollision(f"existing {label} differs")


def _queue_path(root: Path, relative: Any, *, label: str) -> Path:
    """Resolve a marker path while rejecting traversal and symlinked parents."""
    if not isinstance(relative, str):
        raise SnapshotQueueError(f"{label} must be a queue-relative path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise SnapshotQueueError(f"{label} escapes the queue root")
    current = root
    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            raise SnapshotQueueError(f"{label} contains a symlink")
    try:
        current.resolve(strict=False).relative_to(root.resolve(strict=False))
    except (OSError, ValueError) as exc:
        raise SnapshotQueueError(f"{label} escapes the queue root") from exc
    return current


def _atomic_replace_bytes(path: Path, data: bytes) -> None:
    """Replace a mutable bookkeeping file without exposing partial JSON."""
    if path.parent.is_symlink() or _path_has_symlink_parent(path.parent):
        raise SnapshotQueueCollision(f"mutable parent is a symlink: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def _task_ordinal_lock(task_dir: Path):
    """Serialize allocation without making the immutable request files mutable."""
    if task_dir.is_symlink() or _path_has_symlink_parent(task_dir):
        raise SnapshotQueueCollision(f"task ordinal directory is a symlink: {task_dir}")
    task_dir.mkdir(parents=True, exist_ok=True)
    lock_path = task_dir / ".ordinal.lock"
    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _allocate_task_ordinal(queue_root: Path, task_id: str) -> int:
    """Allocate a durable task-global ordinal, independent of stage indices."""
    task_dir = queue_root / "tasks" / task_id
    state_path = task_dir / "ORDINAL_STATE.json"
    request_dir = queue_root / "requests" / task_id
    with _task_ordinal_lock(task_dir):
        next_ordinal: int | None = None
        if state_path.exists():
            if state_path.is_symlink():
                raise SnapshotQueueCollision("ordinal state is a symlink")
            state_pair = _read_json(state_path)
            if state_pair is None or not isinstance(state_pair[0], dict):
                raise SnapshotQueueCollision("ordinal state is unreadable")
            candidate = state_pair[0].get("next_ordinal")
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 0:
                raise SnapshotQueueCollision("ordinal state is invalid")
            next_ordinal = candidate
        if next_ordinal is None:
            next_ordinal = 0
            if request_dir.is_dir() and not request_dir.is_symlink():
                for request_path in request_dir.glob("*.request.json"):
                    pair = _read_json(request_path)
                    if pair is None or not isinstance(pair[0], dict):
                        raise SnapshotQueueCollision("existing request is unreadable while allocating ordinal")
                    value = pair[0].get("snapshot_ordinal")
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        raise SnapshotQueueCollision("existing request ordinal is invalid")
                    next_ordinal = max(next_ordinal, value + 1)
        allocated = next_ordinal
        _atomic_replace_bytes(
            state_path,
            _canonical_bytes({"schema_version": SCHEMA_VERSION, "next_ordinal": allocated + 1}),
        )
    return allocated


def _request_id(request: Mapping[str, Any]) -> str:
    """Recompute the immutable request identity from its bound fields."""
    identity = {
        "run_id": request.get("run_id"),
        "task_id": request.get("task_id"),
        "task_sha256": request.get("task_sha256"),
        "source_sha256": request.get("source_sha256"),
        "challenge_sha256": request.get("challenge_sha256"),
        "provenance_sha256": request.get("provenance_sha256"),
        "original_stage_event_sha256": request.get("original_stage_event_sha256"),
    }
    return _sha256(_canonical_bytes(identity))


def _validate_queue_schema(root: Path, run_id: str) -> dict[str, Any]:
    schema_path = root / "QUEUE_SCHEMA.json"
    if schema_path.is_symlink():
        raise SnapshotQueueError("queue schema is a symlink")
    pair = _read_json(schema_path)
    if pair is None or not isinstance(pair[0], dict):
        raise SnapshotQueueError("queue schema is missing or unreadable")
    schema = pair[0]
    if schema.get("schema_version") != SCHEMA_VERSION or schema.get("run_id") != run_id:
        raise SnapshotQueueError("queue schema/run binding differs")
    if schema.get("label_safe") is not True or any(
        schema.get(key) is not False
        for key in ("query_execution_performed", "scoring_performed", "worker_invoked")
    ):
        raise SnapshotQueueError("queue schema has unsafe execution flags")
    return schema


class TaskSnapshotSink:
    """A task-scoped callback compatible with ``run_stage`` source hooks."""

    def __init__(
        self,
        *,
        queue_root: Path,
        task_id: str,
        task: Mapping[str, Any],
        challenge_path: str,
        challenge_sha256: str,
        provenance_path: str,
        provenance_sha256: str,
        provenance: Mapping[str, Any] | None,
        run_id: str,
        max_source_bytes: int,
    ) -> None:
        if not TASK_ID_RE.fullmatch(task_id):
            raise SnapshotQueueError("task_id must be eight lowercase hexadecimal characters")
        if isinstance(max_source_bytes, bool) or not isinstance(max_source_bytes, int) or max_source_bytes <= 0:
            raise SnapshotQueueError("max_source_bytes must be positive")
        self.queue_root = queue_root
        self.task_id = task_id
        self.task = sanitize_task(task)
        self.task_bytes = _canonical_bytes(self.task)
        self.task_sha256 = _sha256(self.task_bytes)
        self.challenge_path = _safe_text(challenge_path, "challenge_path")
        self.challenge_sha256 = _valid_sha(challenge_sha256, "challenge_sha256")
        self.provenance_path = _safe_text(provenance_path, "provenance_path")
        self.provenance_sha256 = _valid_sha(provenance_sha256, "provenance_sha256")
        self.provenance = _sanitize_metadata(provenance, label="provenance")
        self.run_id = _safe_text(run_id, "run_id")
        self.max_source_bytes = max_source_bytes

        self.task_path = queue_root / "tasks" / task_id / "task.json"
        _publish_immutable(self.task_path, self.task_bytes)

    def __call__(self, source_bytes: bytes, event: Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(source_bytes, bytearray):
            source_bytes = bytes(source_bytes)
        if not isinstance(source_bytes, bytes) or not source_bytes:
            raise SnapshotQueueError("source_bytes must be non-empty bytes")
        if len(source_bytes) > self.max_source_bytes:
            raise SnapshotQueueError("source_bytes exceeds configured bound")
        source_sha256 = _sha256(source_bytes)
        stage_event = _sanitize_stage_event(event, source_sha256, len(source_bytes))

        source_dir = self.queue_root / "sources" / self.task_id
        request_dir = self.queue_root / "requests" / self.task_id
        source_path = source_dir / f"{source_sha256}.solver.py"
        request_path = request_dir / f"{source_sha256}.request.json"
        marker_path = request_dir / f"{source_sha256}.COMPLETE.json"
        source_rel = _relative(self.queue_root, source_path)
        task_rel = _relative(self.queue_root, self.task_path)
        request_rel = _relative(self.queue_root, request_path)
        marker_rel = _relative(self.queue_root, marker_path)
        event_bytes = _canonical_bytes(stage_event)
        observed_unix = stage_event.get("observed_unix")
        if observed_unix is None:
            observed_unix = time.time()
        snapshot_ordinal = stage_event.get("snapshot_index")
        if snapshot_ordinal is None:
            snapshot_ordinal = 0

        # A complete marker is authoritative only after all content hashes and
        # referenced files are checked.  This makes a new process restart-safe.
        if marker_path.exists():
            existing = self._load_complete(marker_path, source_path, request_path)
            return self._response("deduplicated", existing)

        _publish_immutable(source_path, source_bytes)
        # ``snapshot_index`` in the stage event is local to a stage and may
        # reset after compaction or a later code stage.  Allocate a durable
        # task-global ordinal for selection/ranking; retain the original event
        # untouched in the request for provenance.
        if request_path.exists():
            persisted_probe = _read_json(request_path)
            if persisted_probe is None or not isinstance(persisted_probe[0], dict):
                raise SnapshotQueueError("persisted request is unreadable")
            snapshot_ordinal = persisted_probe[0].get("snapshot_ordinal")
            if (isinstance(snapshot_ordinal, bool) or not isinstance(snapshot_ordinal, int)
                    or snapshot_ordinal < 0):
                raise SnapshotQueueCollision("persisted request ordinal is invalid")
        else:
            snapshot_ordinal = _allocate_task_ordinal(self.queue_root, self.task_id)
        request = self._request_for(
            source_sha256=source_sha256,
            source_bytes=len(source_bytes),
            source_path=source_rel,
            task_path=task_rel,
            request_path=request_rel,
            challenge_path=self.challenge_path,
            provenance_path=self.provenance_path,
            stage_event=stage_event,
            event_bytes=event_bytes,
            observed_unix=float(observed_unix),
            snapshot_ordinal=snapshot_ordinal,
        )
        request_bytes = _canonical_bytes(request)
        # Requests are immutable by source hash, but the first callback wins
        # when concurrent/repeated observations carry later event metadata.
        # A differing second event is therefore an expected deduplication case,
        # not an immutable collision.  Binding validation below still rejects
        # a request from a different task/challenge/provenance.
        if not request_path.exists():
            try:
                _publish_immutable(request_path, request_bytes)
            except SnapshotQueueCollision:
                if not request_path.exists():
                    raise

        # Always read the persisted request.  If another callback won the
        # create-once race, its earlier observation/ordinal must be retained.
        persisted = _read_json(request_path)
        if persisted is None or not isinstance(persisted[0], dict):
            raise SnapshotQueueError("persisted request is unreadable")
        persisted_request, persisted_bytes = persisted
        self._validate_request(persisted_request, source_sha256, source_path, request_path)
        marker = {
            "schema_version": MARKER_SCHEMA_VERSION,
            "status": "complete",
            "task_id": self.task_id,
            "run_id": self.run_id,
            "source_sha256": source_sha256,
            "task_sha256": self.task_sha256,
            "challenge_sha256": self.challenge_sha256,
            "provenance_sha256": self.provenance_sha256,
            "request_id": persisted_request["request_id"],
            "source_path": source_rel,
            "task_path": task_rel,
            "request_path": request_rel,
            "marker_path": marker_rel,
            "request_sha256": _sha256(persisted_bytes),
            "source_bytes": len(source_bytes),
            "first_observed_unix": persisted_request["observed_unix"],
            "first_snapshot_ordinal": persisted_request["snapshot_ordinal"],
            "completed_utc": _utc(),
            "query_execution_performed": False,
            "scoring_performed": False,
            "worker_invoked": False,
        }
        marker_bytes = _canonical_bytes(marker)
        if not marker_path.exists():
            try:
                _publish_immutable(marker_path, marker_bytes)
            except SnapshotQueueCollision:
                if not marker_path.exists():
                    raise
        loaded_marker = self._load_complete(marker_path, source_path, request_path)
        return self._response("queued", loaded_marker)

    def _request_for(
        self,
        *,
        source_sha256: str,
        source_bytes: int,
        source_path: str,
        task_path: str,
        request_path: str,
        challenge_path: str,
        provenance_path: str,
        stage_event: dict[str, Any],
        event_bytes: bytes,
        observed_unix: float,
        snapshot_ordinal: int,
    ) -> dict[str, Any]:
        event_sha256 = _sha256(event_bytes)
        request_identity = {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "task_sha256": self.task_sha256,
            "source_sha256": source_sha256,
            "challenge_sha256": self.challenge_sha256,
            "provenance_sha256": self.provenance_sha256,
            "original_stage_event_sha256": event_sha256,
        }
        request_id = _sha256(_canonical_bytes(request_identity))
        return {
            "schema_version": REQUEST_SCHEMA_VERSION,
            "status": "queued",
            "request_id": request_id,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "source_sha256": source_sha256,
            "source_bytes": source_bytes,
            "source_path": source_path,
            "task_sha256": self.task_sha256,
            "task_path": task_path,
            "request_path": request_path,
            "challenge_sha256": self.challenge_sha256,
            "challenge_path": challenge_path,
            "provenance_sha256": self.provenance_sha256,
            "provenance_path": provenance_path,
            "provenance": self.provenance,
            "original_stage_event": stage_event,
            "original_stage_event_sha256": event_sha256,
            "observed_unix": observed_unix,
            "observed_utc": _utc(observed_unix),
            "snapshot_ordinal": snapshot_ordinal,
            "query_execution_performed": False,
            "scoring_performed": False,
            "worker_invoked": False,
        }

    def _validate_request(self, request: Mapping[str, Any], source_sha256: str,
                          source_path: Path, request_path: Path) -> None:
        if not isinstance(request, Mapping):
            raise SnapshotQueueCollision("existing request is not an object")
        _reject_forbidden_keys(request, label="existing request")
        if request.get("schema_version") != REQUEST_SCHEMA_VERSION:
            raise SnapshotQueueCollision("existing request schema differs")
        if request.get("run_id") != self.run_id:
            raise SnapshotQueueCollision("existing request run binding differs")
        if request.get("task_id") != self.task_id or request.get("task_sha256") != self.task_sha256:
            raise SnapshotQueueCollision("existing request task binding differs")
        if request.get("source_sha256") != source_sha256:
            raise SnapshotQueueCollision("existing request source binding differs")
        if request.get("source_path") != _relative(self.queue_root, source_path):
            raise SnapshotQueueCollision("existing request source path differs")
        if request.get("task_path") != _relative(self.queue_root, self.task_path):
            raise SnapshotQueueCollision("existing request task path differs")
        expected_request_path = _relative(self.queue_root, request_path)
        if request.get("request_path") != expected_request_path:
            raise SnapshotQueueCollision("existing request path differs")
        if request.get("challenge_sha256") != self.challenge_sha256 or request.get("provenance_sha256") != self.provenance_sha256:
            raise SnapshotQueueCollision("existing request provenance binding differs")
        event = request.get("original_stage_event")
        if not isinstance(event, Mapping):
            raise SnapshotQueueCollision("existing request stage event is missing")
        event_bytes = _canonical_bytes(event)
        if request.get("original_stage_event_sha256") != _sha256(event_bytes):
            raise SnapshotQueueCollision("existing request stage event hash differs")
        if request.get("request_id") != _request_id(request):
            raise SnapshotQueueCollision("existing request ID differs")
        if request.get("query_execution_performed") is not False or request.get("scoring_performed") is not False or request.get("worker_invoked") is not False:
            raise SnapshotQueueCollision("existing request has unsafe execution flags")
        if request.get("training_metrics") is not None:
            raise SnapshotQueueCollision("existing request contains raw training metrics")
        if request_path.is_symlink() or not request_path.is_file():
            raise SnapshotQueueCollision("request path is not an immutable regular file")

    def _load_complete(self, marker_path: Path, source_path: Path, request_path: Path) -> dict[str, Any]:
        _validate_queue_schema(self.queue_root, self.run_id)
        if marker_path.is_symlink():
            raise SnapshotQueueCollision("complete marker is a symlink")
        marker_pair = _read_json(marker_path)
        if marker_pair is None or not isinstance(marker_pair[0], dict):
            raise SnapshotQueueCollision("complete marker is unreadable")
        marker = marker_pair[0]
        if marker.get("schema_version") != MARKER_SCHEMA_VERSION or marker.get("status") != "complete":
            raise SnapshotQueueCollision("complete marker schema/status differs")
        if marker.get("marker_path") != _relative(self.queue_root, marker_path):
            raise SnapshotQueueCollision("complete marker path binding differs")
        if marker.get("run_id") != self.run_id:
            raise SnapshotQueueCollision("complete marker run binding differs")
        if marker.get("task_id") != self.task_id or marker.get("task_sha256") != self.task_sha256:
            raise SnapshotQueueCollision("complete marker task binding differs")
        if marker.get("challenge_sha256") != self.challenge_sha256 or marker.get("provenance_sha256") != self.provenance_sha256:
            raise SnapshotQueueCollision("complete marker provenance binding differs")
        expected_paths = {
            "source_path": _relative(self.queue_root, source_path),
            "task_path": _relative(self.queue_root, self.task_path),
            "request_path": _relative(self.queue_root, request_path),
        }
        for key, expected in expected_paths.items():
            if marker.get(key) != expected:
                raise SnapshotQueueCollision(f"complete marker {key} binding differs")
        marker_source_sha = marker.get("source_sha256")
        if not isinstance(marker_source_sha, str) or marker_source_sha != source_path.name.split(".", 1)[0]:
            raise SnapshotQueueCollision("complete marker source binding differs")
        _verify_existing_artifact(self.task_path, self.task_bytes, label="task fixture")
        if source_path.is_symlink():
            raise SnapshotQueueCollision("complete marker source is a symlink")
        source_pair = None
        try:
            source_bytes = source_path.read_bytes()
            source_pair = source_bytes
        except OSError as exc:
            raise SnapshotQueueCollision("complete marker source is missing") from exc
        if _sha256(source_pair) != marker_source_sha:
            raise SnapshotQueueCollision("complete marker source hash mismatch")
        request_pair = _read_json(request_path)
        if request_pair is None or not isinstance(request_pair[0], dict):
            raise SnapshotQueueCollision("complete marker request is missing or invalid")
        request, request_bytes = request_pair
        self._validate_request(request, marker_source_sha, source_path, request_path)
        if marker.get("request_sha256") != _sha256(request_bytes):
            raise SnapshotQueueCollision("complete marker request hash mismatch")
        if marker.get("request_id") != request.get("request_id") or marker.get("request_id") != _request_id(request):
            raise SnapshotQueueCollision("complete marker request ID mismatch")
        if marker.get("query_execution_performed") is not False or marker.get("scoring_performed") is not False or marker.get("worker_invoked") is not False:
            raise SnapshotQueueCollision("complete marker has unsafe execution flags")
        return marker

    def _response(self, status: str, marker: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "status": status,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "source_sha256": marker["source_sha256"],
            "task_sha256": marker["task_sha256"],
            "request_id": marker["request_id"],
            "source_path": marker["source_path"],
            "task_path": marker["task_path"],
            "request_path": marker["request_path"],
            "marker_path": marker["marker_path"],
            "first_observed_unix": marker["first_observed_unix"],
            "first_snapshot_ordinal": marker["first_snapshot_ordinal"],
            "query_execution_performed": False,
            "scoring_performed": False,
            "worker_invoked": False,
        }


def read_complete_request(queue_root: str | os.PathLike[str],
                          marker_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read one complete queue item for a separate worker.

    This adapter performs only integrity and label-safety checks.  It does not
    execute the source, read challenge solutions, score a grid, or call a
    worker.  A worker may use the returned ``source_bytes`` and sanitized
    ``task`` after applying its own sandbox policy.
    """
    root = Path(queue_root).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise SnapshotQueueError("queue root is missing or symlinked")
    root = root.resolve()
    marker = _queue_path(root, os.fspath(marker_path), label="marker_path")
    if marker.suffix != ".json" or not marker.name.endswith(".COMPLETE.json"):
        raise SnapshotQueueError("marker_path is not a COMPLETE marker")
    marker_pair = _read_json(marker)
    if marker_pair is None or not isinstance(marker_pair[0], dict):
        raise SnapshotQueueError("complete marker is unreadable")
    marker_value, _marker_bytes = marker_pair
    if marker_value.get("schema_version") != MARKER_SCHEMA_VERSION or marker_value.get("status") != "complete":
        raise SnapshotQueueError("complete marker schema/status differs")
    if marker_value.get("marker_path") != marker.relative_to(root).as_posix():
        raise SnapshotQueueError("complete marker path does not match request")
    _validate_queue_schema(root, _safe_text(marker_value.get("run_id"), "marker run_id"))
    request = _queue_path(root, marker_value.get("request_path"), label="request_path")
    source = _queue_path(root, marker_value.get("source_path"), label="source_path")
    task_path = _queue_path(root, marker_value.get("task_path"), label="task_path")
    request_pair = _read_json(request)
    task_pair = _read_json(task_path)
    if request_pair is None or not isinstance(request_pair[0], dict):
        raise SnapshotQueueError("queued request is unreadable")
    if task_pair is None or not isinstance(task_pair[0], dict):
        raise SnapshotQueueError("sanitized task fixture is unreadable")
    request_value, request_bytes = request_pair
    task_value, task_bytes = task_pair
    task_sanitized = sanitize_task(task_value)
    task_canonical = _canonical_bytes(task_sanitized)
    if task_bytes != task_canonical:
        raise SnapshotQueueError("task fixture is not canonical sanitized JSON")
    source_bytes = source.read_bytes()
    source_sha = _valid_sha(marker_value.get("source_sha256"), "marker source_sha256")
    task_sha = _valid_sha(marker_value.get("task_sha256"), "marker task_sha256")
    challenge_sha = _valid_sha(marker_value.get("challenge_sha256"), "marker challenge_sha256")
    provenance_sha = _valid_sha(marker_value.get("provenance_sha256"), "marker provenance_sha256")
    run_id = _safe_text(marker_value.get("run_id"), "marker run_id")
    task_id = marker_value.get("task_id")
    if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
        raise SnapshotQueueError("marker task_id is invalid")
    if _sha256(source_bytes) != source_sha:
        raise SnapshotQueueError("queued source hash mismatch")
    if _sha256(task_bytes) != task_sha:
        raise SnapshotQueueError("queued task hash mismatch")
    if _sha256(request_bytes) != marker_value.get("request_sha256"):
        raise SnapshotQueueError("queued request hash mismatch")
    if request_value.get("schema_version") != REQUEST_SCHEMA_VERSION or request_value.get("status") != "queued":
        raise SnapshotQueueError("queued request schema/status differs")
    required_bindings = {
        "run_id": run_id,
        "task_id": task_id,
        "source_sha256": source_sha,
        "task_sha256": task_sha,
        "challenge_sha256": challenge_sha,
        "provenance_sha256": provenance_sha,
    }
    for key, expected in required_bindings.items():
        if request_value.get(key) != expected:
            raise SnapshotQueueError(f"queued request {key} binding mismatch")
    if request_value.get("request_id") != marker_value.get("request_id"):
        raise SnapshotQueueError("queued request ID binding mismatch")
    if marker_value.get("source_bytes") != len(source_bytes):
        raise SnapshotQueueError("queued source byte count mismatch")
    for key, expected in {
        "source_path": source.relative_to(root).as_posix(),
        "task_path": task_path.relative_to(root).as_posix(),
        "request_path": request.relative_to(root).as_posix(),
    }.items():
        if request_value.get(key) != expected or marker_value.get(key) != expected:
            raise SnapshotQueueError(f"queued {key} binding mismatch")
    _safe_text(request_value.get("challenge_path"), "challenge_path")
    _safe_text(request_value.get("provenance_path"), "provenance_path")
    if request_value.get("source_bytes") != len(source_bytes):
        raise SnapshotQueueError("queued request byte count mismatch")
    event_value = request_value.get("original_stage_event")
    if not isinstance(event_value, dict):
        raise SnapshotQueueError("queued request original stage event is missing")
    _reject_forbidden_keys(event_value, label="queued original stage event")
    event_bytes = _canonical_bytes(event_value)
    if request_value.get("original_stage_event_sha256") != _sha256(event_bytes):
        raise SnapshotQueueError("queued request stage event hash mismatch")
    if request_value.get("request_id") != _request_id(request_value):
        raise SnapshotQueueError("queued request ID hash mismatch")
    _reject_forbidden_keys(request_value, label="queued request")
    if request_value.get("query_execution_performed") is not False or request_value.get("scoring_performed") is not False or request_value.get("worker_invoked") is not False:
        raise SnapshotQueueError("queued request has unsafe execution flags")
    if marker_value.get("query_execution_performed") is not False or marker_value.get("scoring_performed") is not False or marker_value.get("worker_invoked") is not False:
        raise SnapshotQueueError("complete marker has unsafe execution flags")
    return {
        "marker": marker_value,
        "request": request_value,
        "source_bytes": source_bytes,
        "task": task_sanitized,
        "paths": {
            "marker": marker.relative_to(root).as_posix(),
            "request": request.relative_to(root).as_posix(),
            "source": source.relative_to(root).as_posix(),
            "task": task_path.relative_to(root).as_posix(),
        },
    }


def iter_complete_requests(queue_root: str | os.PathLike[str]) -> Iterable[dict[str, Any]]:
    """Yield integrity-checked queue items in deterministic marker order."""
    root = Path(queue_root).expanduser()
    request_root = root / "requests"
    if not request_root.is_dir() or request_root.is_symlink():
        return
    for marker in sorted(request_root.glob("*/*.COMPLETE.json")):
        yield read_complete_request(root, marker.relative_to(root))


def create_task_sink(
    *,
    queue_root: str | os.PathLike[str],
    task_id: str,
    task: Mapping[str, Any],
    challenge_path: str | os.PathLike[str],
    challenge_sha256: str,
    provenance_path: str | os.PathLike[str],
    provenance_sha256: str,
    provenance: Mapping[str, Any] | None = None,
    run_id: str,
    scratch_root: str | os.PathLike[str] | None = None,
    scratch_roots: Iterable[str | os.PathLike[str]] = (),
    max_source_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
) -> Callable[[bytes, Mapping[str, Any]], dict[str, Any]]:
    """Create a task-scoped ``sink(source_bytes, original_stage_event)``.

    All challenge/task/provenance bindings are validated before any queue file
    is created.  ``scratch_root`` is a convenience alias for one protected
    agent workspace; callers with multiple scratch paths may use
    ``scratch_roots``.  The returned callback performs no execution, scoring,
    model call, or worker invocation.
    """
    roots = list(scratch_roots)
    if scratch_root is not None:
        roots.append(scratch_root)
    if not TASK_ID_RE.fullmatch(task_id):
        raise SnapshotQueueError("task_id must be eight lowercase hexadecimal characters")
    if isinstance(max_source_bytes, bool) or not isinstance(max_source_bytes, int) or max_source_bytes <= 0:
        raise SnapshotQueueError("max_source_bytes must be positive")
    # Validate the task and all caller-provided metadata before creating the
    # durable root.  This is what makes query-output rejection fail closed.
    sanitized = sanitize_task(task)
    _ = _canonical_bytes(sanitized)
    challenge_text = _safe_text(os.fspath(challenge_path), "challenge_path")
    provenance_text = _safe_text(os.fspath(provenance_path), "provenance_path")
    challenge_hash = _valid_sha(challenge_sha256, "challenge_sha256")
    provenance_hash = _valid_sha(provenance_sha256, "provenance_sha256")
    run_text = _safe_text(run_id, "run_id")
    metadata = _sanitize_metadata(provenance, label="provenance")
    root = _prepare_queue_root(Path(queue_root), [Path(item) for item in roots])
    schema_path = root / "QUEUE_SCHEMA.json"
    schema = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_text,
        "label_safe": True,
        "query_execution_performed": False,
        "scoring_performed": False,
        "worker_invoked": False,
    }
    _publish_immutable(schema_path, _canonical_bytes(schema))
    # Use the sanitized copy so the task fixture and its hash are exactly what
    # was checked before the root was created.
    return TaskSnapshotSink(
        queue_root=root,
        task_id=task_id,
        task=sanitized,
        challenge_path=challenge_text,
        challenge_sha256=challenge_hash,
        provenance_path=provenance_text,
        provenance_sha256=provenance_hash,
        provenance=metadata,
        run_id=run_text,
        max_source_bytes=max_source_bytes,
    )


__all__ = [
    "DEFAULT_MAX_SOURCE_BYTES",
    "MARKER_SCHEMA_VERSION",
    "REQUEST_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "SnapshotQueueCollision",
    "SnapshotQueueError",
    "TaskSnapshotSink",
    "create_task_sink",
    "iter_complete_requests",
    "read_complete_request",
    "sanitize_task",
]
