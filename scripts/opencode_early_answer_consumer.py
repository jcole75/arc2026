#!/usr/bin/env python3
"""Bounded, label-blind consumer for the early-source snapshot queue.

The evaluator-side producer owns ``scripts/opencode_early_snapshot_queue.py``;
this module is a separate host-side orchestrator.  It scans only immutable
``requests/<task_id>/<source_sha>.COMPLETE.json`` markers, validates each item
through the producer's adapter, and calls ``run_queued_request``.  The worker
executes the source in its own sandbox and never receives a solution file or
model feedback.  This consumer itself never opens challenge labels or calls a
model.

The output root is separate from the producer queue and has three durable
layers::

    attempts/<request_id>/<n>.started.json
    attempts/<request_id>/<n>.result.json
    completed/<request_id>.json or failures/<request_id>.json

Started and result records make a process interruption retry-safe.  Worker
statuses are terminal for an immutable request; only an unexpected consumer
exception is retried, and only up to ``max_attempts``.  A corrupt producer
marker receives a permanent ``invalid_queue_item`` record so watch mode does
not retry it forever.

One-shot mode scans once.  Watch mode requires an explicit terminal marker;
after that marker appears it performs ``drain_idle_polls`` consecutive empty
scans before returning, so markers published at the producer's terminal
boundary are consumed.  No systemd/service installation is performed.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

try:  # package import for repository callers
    from .opencode_early_answer_worker import WorkerConfig, run_queued_request
    from .opencode_early_snapshot_queue import SnapshotQueueError, read_complete_request
except ImportError:  # direct ``python scripts/...`` execution
    from opencode_early_answer_worker import WorkerConfig, run_queued_request
    from opencode_early_snapshot_queue import SnapshotQueueError, read_complete_request


CONSUMER_SCHEMA_VERSION = "opencode-early-answer-consumer-v1"
TERMINAL_WORKER_STATUSES = frozenset({"published", "published_partial", "rejected"})


class ConsumerError(ValueError):
    """The consumer configuration or durable accounting is invalid."""


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ConsumerError("value is not finite JSON") from exc


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(value: str, label: str) -> str:
    if not value or "/" in value or "\\" in value or value in {".", ".."}:
        raise ConsumerError(f"{label} is not a safe path component")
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


def _publish_immutable(path: Path, value: Mapping[str, Any]) -> Path:
    """Publish one JSON record without exposing a partial final file."""
    data = _json_bytes(value)
    if path.parent.is_symlink() or _has_symlink_parent(path.parent):
        raise ConsumerError(f"immutable output parent is a symlink: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ConsumerError(f"immutable output is a symlink: {path}")
    if path.exists():
        try:
            existing = path.read_bytes()
        except OSError as exc:
            raise ConsumerError(f"cannot read immutable output: {path}") from exc
        if existing != data:
            raise ConsumerError(f"immutable output collision: {path}")
        return path
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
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
                raise ConsumerError(f"immutable output collision: {path}")
        else:
            _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path


def _read_json(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or _has_symlink_parent(path.parent) or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _has_symlink_parent(path: Path) -> bool:
    current = path
    while current != current.parent:
        if current.exists() and current.is_symlink():
            return True
        current = current.parent
    return False


def _resolved(path: str | os.PathLike[str], label: str, *, create: bool) -> Path:
    raw = Path(path).expanduser()
    if raw.is_symlink() or _has_symlink_parent(raw):
        raise ConsumerError(f"{label} or its parent is symlinked")
    try:
        resolved = raw.resolve(strict=False)
    except OSError as exc:
        raise ConsumerError(f"cannot resolve {label}") from exc
    if create:
        raw.mkdir(parents=True, exist_ok=True)
        if raw.is_symlink() or not raw.is_dir() or _has_symlink_parent(raw):
            raise ConsumerError(f"{label} is not a real directory")
    return resolved


def _outside(path: Path, root: Path) -> bool:
    # “Outside” means disjoint in both directions.  Merely checking that the
    # workspace is not an ancestor would incorrectly allow a solver workspace
    # nested below the consumer/output tree.
    return path != root and path not in root.parents and root not in path.parents


def _validate_roots(
    queue_root: str | os.PathLike[str],
    output_root: str | os.PathLike[str],
    solver_workspaces: Iterable[str | os.PathLike[str]],
) -> tuple[Path, Path, tuple[Path, ...]]:
    queue = _resolved(queue_root, "queue_root", create=False)
    if not queue.is_dir():
        raise ConsumerError("queue_root must be an existing directory")
    workspaces = tuple(_resolved(item, "solver_workspace", create=False)
                       for item in solver_workspaces)
    if not workspaces:
        raise ConsumerError("at least one solver_workspace is required for path isolation")
    output = _resolved(output_root, "output_root", create=True)
    if output == queue or output in queue.parents or queue in output.parents:
        raise ConsumerError("queue_root and output_root must be separate trees")
    for workspace in workspaces:
        if not _outside(queue, workspace):
            raise ConsumerError("queue_root must stay outside solver workspace")
        if not _outside(output, workspace):
            raise ConsumerError("output_root must stay outside solver workspace")
    return queue, output, workspaces


@dataclass(frozen=True)
class ConsumerConfig:
    """Bounded consumer policy; immutable producer/worker policies are separate."""

    max_workers: int = 2
    max_attempts: int = 2
    poll_seconds: float = 5.0
    drain_idle_polls: int = 2
    watch_timeout_seconds: float | None = None

    def validate(self) -> None:
        if isinstance(self.max_workers, bool) or not isinstance(self.max_workers, int) or not 1 <= self.max_workers <= 64:
            raise ConsumerError("max_workers must be an integer from 1 through 64")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or not 1 <= self.max_attempts <= 8:
            raise ConsumerError("max_attempts must be an integer from 1 through 8")
        if isinstance(self.poll_seconds, bool) or not isinstance(self.poll_seconds, (int, float)) or self.poll_seconds < 0:
            raise ConsumerError("poll_seconds must be non-negative")
        if isinstance(self.drain_idle_polls, bool) or not isinstance(self.drain_idle_polls, int) or self.drain_idle_polls < 1:
            raise ConsumerError("drain_idle_polls must be positive")
        if self.watch_timeout_seconds is not None and (
            isinstance(self.watch_timeout_seconds, bool)
            or not isinstance(self.watch_timeout_seconds, (int, float))
            or self.watch_timeout_seconds <= 0
        ):
            raise ConsumerError("watch_timeout_seconds must be positive when supplied")


@dataclass(frozen=True)
class CheckpointConfig:
    """Optional host-only submission publisher configuration."""

    checkpoint_root: Path
    challenges_path: Path
    run_id: str
    run_started_unix: float


@dataclass(frozen=True)
class QueueItem:
    marker_path: str
    request_path: Path
    request_id: str
    item: Mapping[str, Any]


def _schema(output_root: Path, queue_root: Path) -> None:
    schema_path = output_root / "CONSUMER_SCHEMA.json"
    value = {
        "schema_version": CONSUMER_SCHEMA_VERSION,
        "queue_root": str(queue_root),
        "label_safe": True,
        "query_execution_performed": "worker_only",
        "scoring_performed": False,
        "model_feedback_sent": False,
    }
    if schema_path.exists():
        existing = _read_json(schema_path)
        if existing != value:
            raise ConsumerError("output_root belongs to another queue/configuration")
    else:
        _publish_immutable(schema_path, value)


def _validate_checkpoint(
    checkpoint: CheckpointConfig | None,
    *,
    queue_root: Path,
    output_root: Path,
    solver_workspaces: Sequence[Path],
) -> CheckpointConfig | None:
    if checkpoint is None:
        return None
    root = _resolved(checkpoint.checkpoint_root, "checkpoint_root", create=True)
    challenges = Path(checkpoint.challenges_path).expanduser()
    if challenges.is_symlink() or _has_symlink_parent(challenges) or not challenges.is_file():
        raise ConsumerError("challenges must be an existing regular non-symlink file")
    if root == queue_root or root in queue_root.parents or queue_root in root.parents:
        raise ConsumerError("checkpoint_root and queue_root must be separate trees")
    if root == output_root or root in output_root.parents or output_root in root.parents:
        # A checkpoint tree nested below the accounting root is safe and keeps
        # all consumer-owned artifacts together; the reverse would hide the
        # accounting tree inside publisher output.
        if output_root not in root.parents:
            raise ConsumerError("checkpoint_root overlaps output_root")
    for workspace in solver_workspaces:
        if not _outside(root, workspace) or not _outside(challenges.resolve(), workspace):
            raise ConsumerError("checkpoint inputs/outputs must stay outside solver workspace")
    if not isinstance(checkpoint.run_id, str) or not checkpoint.run_id:
        raise ConsumerError("checkpoint run_id is required")
    if isinstance(checkpoint.run_started_unix, bool) or not isinstance(checkpoint.run_started_unix, (int, float)):
        raise ConsumerError("checkpoint run_started_unix must be numeric")
    return CheckpointConfig(root, challenges.resolve(), checkpoint.run_id, float(checkpoint.run_started_unix))


def _publish_checkpoint(
    checkpoint: CheckpointConfig,
    *,
    output_root: Path,
) -> dict[str, Any]:
    """Publish one observed full-panel state using the root-owned publisher."""
    # Keep this import lazy: queue consumption without checkpointing should
    # not import selector/publisher code, and this avoids a module cycle.
    try:
        from .opencode_early_submission import publish_submission
    except ImportError:
        from opencode_early_submission import publish_submission
    return publish_submission(
        worker_root=output_root / "worker",
        output_root=checkpoint.checkpoint_root,
        challenges_path=checkpoint.challenges_path,
        run_id=checkpoint.run_id,
        run_started_unix=checkpoint.run_started_unix,
    )


def _record_path(output_root: Path, category: str, request_id: str) -> Path:
    _safe_name(request_id, "request_id")
    return output_root / category / f"{request_id}.json"


def _attempt_dir(output_root: Path, request_id: str) -> Path:
    _safe_name(request_id, "request_id")
    return output_root / "attempts" / request_id


def _attempt_numbers(output_root: Path, request_id: str) -> tuple[set[int], dict[int, dict[str, Any]]]:
    directory = _attempt_dir(output_root, request_id)
    started: set[int] = set()
    results: dict[int, dict[str, Any]] = {}
    if not directory.is_dir() or directory.is_symlink():
        return started, results
    for path in sorted(directory.glob("*.started.json")):
        try:
            number = int(path.name.split(".", 1)[0])
        except ValueError:
            continue
        started.add(number)
    for path in sorted(directory.glob("*.result.json")):
        try:
            number = int(path.name.split(".", 1)[0])
        except ValueError:
            continue
        value = _read_json(path)
        if value is not None:
            results[number] = value
    return started, results


def _next_attempt(output_root: Path, request_id: str) -> int:
    started, results = _attempt_numbers(output_root, request_id)
    numbers = started | set(results)
    return max(numbers, default=0) + 1


def _marker_paths(queue_root: Path) -> list[Path]:
    requests = queue_root / "requests"
    if not requests.is_dir() or requests.is_symlink():
        return []
    return sorted(requests.glob("*/*.COMPLETE.json"))


def _invalid_key(marker_path: str) -> str:
    return _sha256(marker_path.encode("utf-8"))


def _discover(
    queue_root: Path,
    output_root: Path,
) -> tuple[list[QueueItem], int]:
    """Validate every marker independently so one corrupt item cannot block others."""
    pending: list[QueueItem] = []
    invalid = 0
    for marker in _marker_paths(queue_root):
        marker_rel = marker.relative_to(queue_root).as_posix()
        invalid_path = output_root / "invalid" / f"{_invalid_key(marker_rel)}.json"
        if invalid_path.exists():
            continue
        try:
            item = read_complete_request(queue_root, marker_rel)
            request_id = item["request"].get("request_id")
            if not isinstance(request_id, str) or len(request_id) != 64:
                raise SnapshotQueueError("complete request has invalid request_id")
            request_path = queue_root / item["paths"]["request"]
            pending.append(QueueItem(marker_rel, request_path, request_id, item))
        except (SnapshotQueueError, OSError, ValueError, TypeError) as exc:
            invalid += 1
            _publish_immutable(invalid_path, {
                "schema_version": CONSUMER_SCHEMA_VERSION,
                "status": "invalid_queue_item",
                "marker_path": marker_rel,
                "marker_key": _invalid_key(marker_rel),
                "error": str(exc)[:1000],
                "query_execution_performed": False,
                "scoring_performed": False,
                "model_feedback_sent": False,
                "recorded_utc": _utc(),
            })
    return pending, invalid


def _has_terminal(output_root: Path, request_id: str) -> bool:
    complete = _record_path(output_root, "completed", request_id)
    failure = _record_path(output_root, "failures", request_id)
    if complete.exists() and failure.exists():
        raise ConsumerError(f"request {request_id} has both completion and failure records")
    return complete.exists() or failure.exists()


def _result_record(
    *,
    request: QueueItem,
    attempt: int,
    worker_result: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": CONSUMER_SCHEMA_VERSION,
        "status": "worker_result",
        "request_id": request.request_id,
        "marker_path": request.marker_path,
        "request_path": request.request_path.as_posix(),
        "attempt": attempt,
        "worker_status": worker_result.get("status"),
        "worker_result": dict(worker_result),
        "query_execution_performed": bool(worker_result.get("test_inputs_executed_by_host", False)),
        "scoring_performed": False,
        "model_feedback_sent": False,
        "finished_utc": _utc(),
    }


def _finalize_from_result(output_root: Path, result: Mapping[str, Any]) -> str:
    request_id = result.get("request_id")
    if not isinstance(request_id, str):
        raise ConsumerError("attempt result has no request_id")
    worker_status = result.get("worker_status")
    if worker_status == "rejected":
        # Invalid candidate programs are expected while a solver is writing.
        # Only an explicit worker classification can make a rejection benign;
        # old or unknown receipts remain failures, without rewriting history.
        worker_result = result.get("worker_result", {})
        if worker_result.get("failure_kind") == "candidate_rejection":
            category = "completed"
            final_status = "candidate_rejected"
        else:
            category = "failures"
            final_status = "permanent_worker_failure"
    elif worker_status in {"published", "published_partial"}:
        category = "completed"
        final_status = "completed"
    else:
        category = "failures"
        final_status = "permanent_unknown_worker_status"
    final = dict(result)
    final["status"] = final_status
    final["finalized_utc"] = _utc()
    final_path = _record_path(output_root, category, request_id)
    _publish_immutable(final_path, final)
    return final_status


def _durable_health(output_root: Path) -> dict[str, Any]:
    """Retain failure visibility across idle scans and consumer restarts."""
    failures = len(list((output_root / "failures").glob("*.json")))
    invalid = len(list((output_root / "invalid").glob("*.json")))
    return {
        "permanent_failure_records": failures,
        "invalid_queue_records": invalid,
        "healthy": failures == 0 and invalid == 0,
    }


def _process_item(
    item: QueueItem,
    output_root: Path,
    config: ConsumerConfig,
    worker_config: WorkerConfig,
) -> dict[str, Any]:
    if _has_terminal(output_root, item.request_id):
        return {"request_id": item.request_id, "status": "already_accounted"}

    _started, prior_results = _attempt_numbers(output_root, item.request_id)
    # A result record is sufficient to finalize after a crash between worker
    # completion and the final accounting marker; do not execute the source
    # again in that case.
    for attempt in sorted(prior_results):
        result = prior_results[attempt]
        if result.get("request_id") != item.request_id:
            raise ConsumerError("attempt result request binding differs")
        final_status = _finalize_from_result(output_root, result)
        return {
            "request_id": item.request_id,
            "status": final_status,
            "attempt": attempt,
            "query_execution_performed": bool(result.get("query_execution_performed", False)),
        }

    attempt = _next_attempt(output_root, item.request_id)
    while attempt <= config.max_attempts:
        attempt_dir = _attempt_dir(output_root, item.request_id)
        started_path = attempt_dir / f"{attempt}.started.json"
        _publish_immutable(started_path, {
            "schema_version": CONSUMER_SCHEMA_VERSION,
            "status": "started",
            "request_id": item.request_id,
            "marker_path": item.marker_path,
            "request_path": item.request_path.as_posix(),
            "attempt": attempt,
            "query_execution_performed": False,
            "scoring_performed": False,
            "model_feedback_sent": False,
            "started_utc": _utc(),
        })
        try:
            worker_result = run_queued_request(item.request_path, output_root / "worker", worker_config)
            if not isinstance(worker_result, Mapping):
                raise ConsumerError("worker returned a non-object result")
            result = _result_record(request=item, attempt=attempt, worker_result=worker_result)
            result_path = attempt_dir / f"{attempt}.result.json"
            _publish_immutable(result_path, result)
            final_status = _finalize_from_result(output_root, result)
            return {
                "request_id": item.request_id,
                "status": final_status,
                "attempt": attempt,
                "query_execution_performed": bool(result.get("query_execution_performed", False)),
            }
        except Exception as exc:  # bounded and durably accounted below
            error_result = {
                "schema_version": CONSUMER_SCHEMA_VERSION,
                "status": "consumer_exception",
                "request_id": item.request_id,
                "marker_path": item.marker_path,
                "request_path": item.request_path.as_posix(),
                "attempt": attempt,
                "error": str(exc)[:1000],
                "query_execution_performed": False,
                "scoring_performed": False,
                "model_feedback_sent": False,
                "finished_utc": _utc(),
            }
            _publish_immutable(attempt_dir / f"{attempt}.result.json", error_result)
            if attempt >= config.max_attempts:
                final = dict(error_result)
                final["status"] = "permanent_consumer_failure"
                final["finalized_utc"] = _utc()
                _publish_immutable(_record_path(output_root, "failures", item.request_id), final)
                return {
                    "request_id": item.request_id,
                    "status": final["status"],
                    "attempt": attempt,
                    "query_execution_performed": False,
                }
            attempt += 1
    raise ConsumerError("unreachable attempt state")


def consume_once(
    *,
    queue_root: str | os.PathLike[str],
    output_root: str | os.PathLike[str],
    solver_workspaces: Iterable[str | os.PathLike[str]] = (),
    consumer_config: ConsumerConfig | None = None,
    worker_config: WorkerConfig | None = None,
    checkpoint: CheckpointConfig | None = None,
) -> dict[str, Any]:
    """Consume all currently valid complete markers once.

    The returned summary contains counts and request IDs only.  It never
    includes challenge outputs, labels, or a model-facing message.
    """
    policy = consumer_config or ConsumerConfig()
    policy.validate()
    queue, output, workspaces = _validate_roots(queue_root, output_root, solver_workspaces)
    checkpoint = _validate_checkpoint(
        checkpoint, queue_root=queue, output_root=output, solver_workspaces=workspaces
    )
    _schema(output, queue)
    checkpoint_receipt = _publish_checkpoint(checkpoint, output_root=output) if checkpoint else None
    pending, invalid = _discover(queue, output)
    pending = [item for item in pending if not _has_terminal(output, item.request_id)]
    results: list[dict[str, Any]] = []
    if pending:
        with ThreadPoolExecutor(max_workers=policy.max_workers, thread_name_prefix="early-answer") as pool:
            futures: dict[Future[dict[str, Any]], QueueItem] = {
                pool.submit(_process_item, item, output, policy, worker_config or WorkerConfig()): item
                for item in pending
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as exc:
                    # A consumer orchestration error is accounted separately;
                    # it must not make the remaining bounded batch disappear.
                    failure = {
                        "schema_version": CONSUMER_SCHEMA_VERSION,
                        "status": "permanent_consumer_orchestration_failure",
                        "request_id": item.request_id,
                        "marker_path": item.marker_path,
                        "request_path": item.request_path.as_posix(),
                        "error": str(exc)[:1000],
                        "query_execution_performed": False,
                        "scoring_performed": False,
                        "model_feedback_sent": False,
                        "finalized_utc": _utc(),
                    }
                    _publish_immutable(_record_path(output, "failures", item.request_id), failure)
                    results.append({
                        "request_id": item.request_id,
                        "status": failure["status"],
                        "query_execution_performed": False,
                    })
                if checkpoint is not None:
                    # Publisher failures are configuration/integrity errors;
                    # never misclassify an already-finished worker as a task
                    # failure.  The caller can retry the whole checkpoint.
                    checkpoint_receipt = _publish_checkpoint(checkpoint, output_root=output)
    results.sort(key=lambda row: row["request_id"])
    counts: dict[str, int] = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {
        "schema_version": CONSUMER_SCHEMA_VERSION,
        "status": "complete",
        "queue_root": str(queue),
        "output_root": str(output),
        "discovered": len(pending),
        "invalid_queue_items": invalid,
        "processed": len(results),
        "counts": counts,
        "results": results,
        "query_execution_performed": any(
            row.get("query_execution_performed", False) is True for row in results
        ),
        "scoring_performed": False,
        "model_feedback_sent": False,
        "checkpoint_receipt": checkpoint_receipt,
        "durable_health": _durable_health(output),
        "observed_utc": _utc(),
    }


def consume_watch(
    *,
    queue_root: str | os.PathLike[str],
    output_root: str | os.PathLike[str],
    terminal_marker: str | os.PathLike[str],
    solver_workspaces: Iterable[str | os.PathLike[str]] = (),
    consumer_config: ConsumerConfig | None = None,
    worker_config: WorkerConfig | None = None,
    checkpoint: CheckpointConfig | None = None,
) -> dict[str, Any]:
    """Watch until an explicit terminal marker, then drain idle scans."""
    policy = consumer_config or ConsumerConfig()
    policy.validate()
    queue, output, workspaces = _validate_roots(queue_root, output_root, solver_workspaces)
    marker = Path(terminal_marker).expanduser()
    if marker.is_symlink() or _has_symlink_parent(marker):
        raise ConsumerError("terminal_marker or its parent is symlinked")
    marker_resolved = marker.resolve(strict=False)
    if any(not _outside(marker_resolved, workspace) for workspace in workspaces):
        raise ConsumerError("terminal_marker must stay outside solver workspace")
    terminal_started = False
    idle = 0
    started_at = time.monotonic()
    aggregate: list[dict[str, Any]] = []
    invalid_total = 0
    checkpoint_receipt = None
    while True:
        summary = consume_once(
            queue_root=queue,
            output_root=output,
            solver_workspaces=workspaces,
            consumer_config=policy,
            worker_config=worker_config,
            checkpoint=checkpoint,
        )
        aggregate.extend(summary["results"])
        invalid_total += summary["invalid_queue_items"]
        if summary.get("checkpoint_receipt") is not None:
            checkpoint_receipt = summary["checkpoint_receipt"]
        if marker.exists():
            if not marker.is_file():
                raise ConsumerError("terminal_marker must be a regular file")
            terminal_started = True
        if terminal_started:
            # A scan that discovers no new work is only one idle observation;
            # require a second (configurable) observation after the terminal
            # marker so a final producer write cannot be missed.
            if summary["discovered"] == 0:
                idle += 1
            else:
                idle = 0
            if idle >= policy.drain_idle_polls:
                break
        if policy.watch_timeout_seconds is not None and time.monotonic() - started_at >= policy.watch_timeout_seconds:
            raise TimeoutError("consumer watch timeout before terminal drain")
        time.sleep(float(policy.poll_seconds))
    counts: dict[str, int] = {}
    for row in aggregate:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {
        "schema_version": CONSUMER_SCHEMA_VERSION,
        "status": "drained",
        "terminal_marker": str(marker),
        "terminal_marker_observed": terminal_started,
        "invalid_queue_items": invalid_total,
        "processed": len(aggregate),
        "counts": counts,
        "results": aggregate,
        "scoring_performed": False,
        "model_feedback_sent": False,
        "checkpoint_receipt": checkpoint_receipt,
        "durable_health": _durable_health(output),
        "observed_utc": _utc(),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--solver-workspace", type=Path, action="append", required=True,
                        help="workspace that queue and output must stay outside; repeatable")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--watch", action="store_true",
                       help="poll until --terminal-marker exists, then drain")
    modes.add_argument("--once", action="store_true",
                       help="scan and consume current COMPLETE markers once (the default)")
    parser.add_argument("--terminal-marker", type=Path,
                        help="required with --watch; existence triggers final draining")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--drain-idle-polls", type=int, default=2)
    parser.add_argument("--watch-timeout-seconds", type=float)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--worker-timeout-seconds", type=float, default=15.0)
    parser.add_argument("--worker-bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--worker-sandbox-backend", choices=("bubblewrap", "landlock"),
                        default="bubblewrap",
                        help="Landlock is opt-in and requires ABI 4 or newer; no network ports are granted.")
    parser.add_argument("--worker-python-site-packages")
    parser.add_argument("--checkpoint-root", type=Path,
                        help="optional publisher output root; requires the other checkpoint options")
    parser.add_argument("--challenges", type=Path,
                        help="label-safe train/test challenge manifest for checkpoint publication")
    parser.add_argument("--run-id", help="run identity for checkpoint publication")
    parser.add_argument("--run-started-unix", type=float,
                        help="startup-inclusive Unix timestamp for checkpoint elapsed time")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.watch and args.terminal_marker is None:
        parser.error("--watch requires --terminal-marker")
    if not args.watch and args.terminal_marker is not None:
        parser.error("--terminal-marker is only valid with --watch")
    checkpoint_values = (args.checkpoint_root, args.challenges, args.run_id, args.run_started_unix)
    if any(value is not None for value in checkpoint_values) and not all(
        value is not None for value in checkpoint_values
    ):
        parser.error("--checkpoint-root, --challenges, --run-id, and --run-started-unix are all required together")
    policy = ConsumerConfig(
        max_workers=args.max_workers,
        max_attempts=args.max_attempts,
        poll_seconds=args.poll_seconds,
        drain_idle_polls=args.drain_idle_polls,
        watch_timeout_seconds=args.watch_timeout_seconds,
    )
    worker_policy = WorkerConfig(
        sandbox_backend=args.worker_sandbox_backend,
        timeout_seconds=args.worker_timeout_seconds,
        bwrap_bin=args.worker_bwrap_bin,
        python_site_packages=args.worker_python_site_packages,
    )
    checkpoint = None
    if all(value is not None for value in checkpoint_values):
        checkpoint = CheckpointConfig(
            checkpoint_root=args.checkpoint_root,
            challenges_path=args.challenges,
            run_id=args.run_id,
            run_started_unix=args.run_started_unix,
        )
    try:
        if args.watch:
            summary = consume_watch(
                queue_root=args.queue_root,
                output_root=args.output_root,
                terminal_marker=args.terminal_marker,
                solver_workspaces=args.solver_workspace,
                consumer_config=policy,
                worker_config=worker_policy,
                checkpoint=checkpoint,
            )
        else:
            summary = consume_once(
                queue_root=args.queue_root,
                output_root=args.output_root,
                solver_workspaces=args.solver_workspace,
                consumer_config=policy,
                worker_config=worker_policy,
                checkpoint=checkpoint,
            )
    except (ConsumerError, TimeoutError, OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0 if summary["durable_health"]["healthy"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CONSUMER_SCHEMA_VERSION",
    "CheckpointConfig",
    "ConsumerConfig",
    "ConsumerError",
    "consume_once",
    "consume_watch",
    "main",
]
