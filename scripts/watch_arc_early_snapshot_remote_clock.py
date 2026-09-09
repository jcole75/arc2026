#!/usr/bin/env python3
"""Watch a registered ARC capture and acknowledge durable early snapshots.

This is a host-only sidecar for the CLOCKFIX2 admission clock.  A separate
watcher configuration binds the capture ``CONFIG.json``, execution ``v1``,
plan/challenge hashes, remote host/key, and the frozen capture implementation
hashes.  The sidecar waits for the capture's exact ``EXECUTION.json`` binding,
then scans only ``predictions/snapshots/<id>/COMPLETE.json`` markers.  Each
marker is passed to :mod:`acknowledge_arc_early_snapshot_remote_clock` once.

The watcher never reads query solutions, starts a model, writes remotely, or
uses a ``COMPLETED`` file as evidence of a final drain.  It records the exact
collector ``STATUS.json`` observation, including ``final_scan`` when present,
but keeps watching by default; use ``--once`` for a bounded poll.  A previous
acknowledgement is validated and preserved.  A previous error is retryable on
the next poll, while a malformed existing receipt is an error that cannot be
replaced.

Watcher configuration fields::

    schema_version: arc-early-snapshot-remote-clock-watcher-v1
    run_id, capture_config_path, capture_config_sha256
    expected_execution_id: v1
    expected_plan_path, expected_plan_sha256
    challenges_path, challenge_sha256
    output_root, ssh_host, ssh_key
    dependency_hashes: exact hashes for the frozen capture scripts plus the
        acknowledgement script
    poll_seconds: optional positive number, default 15

``output_root`` is the sidecar's own receipt/status tree.  The capture output
root is taken from the bound capture config and must be disjoint from it.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from contextlib import contextmanager
import errno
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

try:
    from scripts import acknowledge_arc_early_snapshot_remote_clock as acknowledger
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    import acknowledge_arc_early_snapshot_remote_clock as acknowledger


SCHEMA = "arc-early-snapshot-remote-clock-watcher-v1"
CAPTURE_CONFIG_SCHEMA = "opencode-registered-arc-capture-config-v1"
CAPTURE_EXECUTION_SCHEMA = "opencode-registered-arc-capture-execution-v1"
CAPTURE_STATUS_SCHEMA = "opencode-registered-arc-capture-status-v1"
EXPECTED_EXECUTION_ID = "v1"
DEFAULT_POLL_SECONDS = 15.0
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")
EXECUTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# This is the same capture dependency set bound in
# capture_registered_arc_candidates_20260909._implementation_sha256().  The
# acknowledgement module is added because this sidecar imports it directly.
FROZEN_CAPTURE_DEPENDENCIES = (
    "capture_registered_arc_candidates_20260909.py",
    "capture_opencode_rlm_early_sources.py",
    "opencode_early_answer_worker.py",
    "opencode_early_snapshot_queue.py",
    "opencode_early_submission.py",
    "opencode_early_candidate_selection.py",
    "acknowledge_arc_early_snapshot_remote_clock.py",
)


class WatchError(RuntimeError):
    """The sidecar configuration, binding, or receipt contract is invalid."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise WatchError(f"cannot hash {path}") from exc


def _stable_bytes(path: Path, label: str) -> bytes:
    try:
        first = path.read_bytes()
        second = path.read_bytes()
    except OSError as exc:
        raise WatchError(f"cannot read {label}: {path}") from exc
    if first != second:
        raise WatchError(f"{label} changed while being read: {path}")
    return first


def _read_json(path: Path, label: str) -> Mapping[str, Any]:
    data = _stable_bytes(path, label)
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise WatchError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, Mapping):
        raise WatchError(f"{label} must contain a JSON object: {path}")
    return value


def _has_symlink(path: Path) -> bool:
    current = Path(path)
    try:
        return any(component.is_symlink() for component in (current, *current.parents))
    except OSError:
        return True


def _absolute_path(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise WatchError(f"{label} must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute() or _has_symlink(path):
        raise WatchError(f"{label} must be an absolute non-symlink path: {path}")
    return path.resolve(strict=False)


def _regular_file(value: Any, label: str) -> Path:
    path = _absolute_path(value, label)
    if path.is_symlink() or not path.is_file():
        raise WatchError(f"{label} must be an existing regular file: {path}")
    return path


def _safe_directory(path: Path, label: str, *, create: bool) -> Path:
    if not path.is_absolute() or _has_symlink(path):
        raise WatchError(f"{label} must be an absolute non-symlink directory: {path}")
    if create:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise WatchError(f"cannot create {label}: {path}") from exc
    if path.is_symlink() or not path.is_dir():
        raise WatchError(f"{label} is not a regular directory: {path}")
    return path.resolve()


def _hash_field(value: Any, label: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise WatchError(f"{label} must be a lowercase SHA-256 hash")
    return value


def _text_field(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise WatchError(f"{label} must be a non-empty string")
    return value


def _finite_positive(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WatchError(f"{label} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise WatchError(f"{label} must be a positive finite number")
    return result


def _same_path(left: Path, right: Path) -> bool:
    return left.resolve(strict=False) == right.resolve(strict=False)


def _outside(left: Path, right: Path) -> bool:
    return left != right and left not in right.parents and right not in left.parents


def _validate_dependency_hashes(raw: Any) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise WatchError("dependency_hashes must be an object")
    if set(raw) != set(FROZEN_CAPTURE_DEPENDENCIES):
        raise WatchError("dependency_hashes must bind the complete frozen dependency set")
    values = {str(name): _hash_field(value, f"dependency_hashes[{name}]")
              for name, value in raw.items()}
    scripts_root = Path(__file__).resolve().parent
    for name, expected in values.items():
        if Path(name).name != name or "/" in name or "\\" in name:
            raise WatchError(f"unsafe dependency name: {name}")
        path = scripts_root / name
        if _sha256_file(path) != expected:
            raise WatchError(f"frozen dependency hash mismatch: {path}")
    return values


class WatchConfig:
    """Validated immutable bindings for one capture sidecar."""

    def __init__(
        self,
        *,
        config_path: Path,
        config_sha256: str,
        run_id: str,
        capture_config_path: Path,
        capture_config_sha256: str,
        execution_id: str,
        plan_path: Path,
        plan_sha256: str,
        challenges_path: Path,
        challenge_sha256: str,
        capture_output_root: Path,
        output_root: Path,
        ssh_host: str,
        ssh_key: Path,
        dependency_hashes: Mapping[str, str],
        poll_seconds: float,
    ) -> None:
        self.config_path = config_path
        self.config_sha256 = config_sha256
        self.run_id = run_id
        self.capture_config_path = capture_config_path
        self.capture_config_sha256 = capture_config_sha256
        self.execution_id = execution_id
        self.plan_path = plan_path
        self.plan_sha256 = plan_sha256
        self.challenges_path = challenges_path
        self.challenge_sha256 = challenge_sha256
        self.capture_output_root = capture_output_root
        self.output_root = output_root
        self.ssh_host = ssh_host
        self.ssh_key = ssh_key
        self.dependency_hashes = dict(dependency_hashes)
        self.poll_seconds = poll_seconds

    @property
    def execution_root(self) -> Path:
        return self.capture_output_root / "executions" / self.execution_id

    @property
    def snapshot_root(self) -> Path:
        return self.execution_root / "predictions" / "snapshots"

    @property
    def ack_root(self) -> Path:
        return self.output_root / "acks"

    @property
    def status_path(self) -> Path:
        return self.output_root / "STATUS.json"

    @property
    def lock_path(self) -> Path:
        return self.output_root / "WATCH.lock"


def load_config(path: Path) -> WatchConfig:
    """Load the sidecar and validate all existing immutable bindings."""
    config_path = _regular_file(str(path.absolute()), "watcher config")
    raw = _stable_bytes(config_path, "watcher config")
    payload = _read_json(config_path, "watcher config")
    if payload.get("schema_version") != SCHEMA:
        raise WatchError("unsupported watcher config schema")
    run_id = _text_field(payload.get("run_id"), "run_id")
    if RUN_ID_RE.fullmatch(run_id) is None:
        raise WatchError("run_id contains unsafe characters")
    capture_config_path = _regular_file(payload.get("capture_config_path"), "capture config")
    capture_config_sha256 = _hash_field(
        payload.get("capture_config_sha256"), "capture_config_sha256",
    )
    if _sha256_file(capture_config_path) != capture_config_sha256:
        raise WatchError("capture config hash mismatch")
    expected_execution_id = _text_field(payload.get("expected_execution_id"), "expected_execution_id")
    if expected_execution_id != EXPECTED_EXECUTION_ID or EXECUTION_ID_RE.fullmatch(expected_execution_id) is None:
        raise WatchError("expected_execution_id must be v1")
    plan_path = _regular_file(payload.get("expected_plan_path"), "expected plan")
    plan_sha256 = _hash_field(payload.get("expected_plan_sha256"), "expected_plan_sha256")
    challenges_path = _regular_file(payload.get("challenges_path"), "challenges")
    challenge_sha256 = _hash_field(payload.get("challenge_sha256"), "challenge_sha256")
    if _sha256_file(plan_path) != plan_sha256:
        raise WatchError("expected plan hash mismatch")
    if _sha256_file(challenges_path) != challenge_sha256:
        raise WatchError("challenge hash mismatch")
    output_root = _absolute_path(payload.get("output_root"), "output_root")
    declared_capture_output_root = None
    if payload.get("capture_output_root") is not None:
        declared_capture_output_root = _absolute_path(
            payload.get("capture_output_root"), "capture_output_root",
        )
    host = _text_field(payload.get("ssh_host"), "ssh_host")
    if host.startswith("-") or any(char.isspace() for char in host):
        raise WatchError("ssh_host contains unsafe whitespace or option syntax")
    key = _regular_file(payload.get("ssh_key"), "SSH key")
    dependency_hashes = _validate_dependency_hashes(payload.get("dependency_hashes"))
    poll_seconds = _finite_positive(payload.get("poll_seconds", DEFAULT_POLL_SECONDS), "poll_seconds")

    capture_raw = _stable_bytes(capture_config_path, "capture config")
    capture = _read_json(capture_config_path, "capture config")
    if capture.get("schema_version", CAPTURE_CONFIG_SCHEMA) != CAPTURE_CONFIG_SCHEMA:
        raise WatchError("unsupported capture config schema")
    capture_output_root = _absolute_path(capture.get("output_root"), "capture config output_root")
    if (declared_capture_output_root is not None
            and declared_capture_output_root != capture_output_root):
        raise WatchError("capture_output_root does not match capture config")
    if not _outside(capture_output_root, output_root):
        raise WatchError("watcher output_root must be disjoint from capture_output_root")
    expected_capture = {
        "run_id": run_id,
        "execution_id": expected_execution_id,
        "stage": "text",
        "plan_sha256": plan_sha256,
        "challenge_sha256": challenge_sha256,
        "output_root": str(capture_output_root),
        "plan_path": str(plan_path),
        "challenges_path": str(challenges_path),
        "ssh_host": host,
        "ssh_key": str(key),
    }
    for field, expected in expected_capture.items():
        if capture.get(field) != expected:
            raise WatchError(f"capture config binding mismatch for {field}")
    if capture.get("teacher_seconds", 0) != 0:
        raise WatchError("capture config charges teacher seconds")
    # Re-read from the same stable bytes so the config path/hash in the sidecar
    # cannot be changed between the hash check and this identity comparison.
    if _sha256_bytes(capture_raw) != capture_config_sha256:
        raise WatchError("capture config changed during validation")

    # The watcher config itself is immutable input.  Its canonical hash is
    # retained for status provenance, while its output tree remains mutable.
    return WatchConfig(
        config_path=config_path,
        config_sha256=_sha256_bytes(raw),
        run_id=run_id,
        capture_config_path=capture_config_path,
        capture_config_sha256=capture_config_sha256,
        execution_id=expected_execution_id,
        plan_path=plan_path,
        plan_sha256=plan_sha256,
        challenges_path=challenges_path,
        challenge_sha256=challenge_sha256,
        capture_output_root=capture_output_root,
        output_root=output_root,
        ssh_host=host,
        ssh_key=key,
        dependency_hashes=dependency_hashes,
        poll_seconds=poll_seconds,
    )


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.is_symlink() or _has_symlink(path.parent):
        raise WatchError(f"status path contains a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(dict(value), ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False).encode("utf-8") + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def _watch_lock(path: Path):
    """Own one sidecar output root at a time."""
    if _has_symlink(path):
        raise WatchError(f"watcher lock path contains a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = path.open("a+")
    except OSError as exc:
        raise WatchError(f"cannot open watcher lock: {path}") from exc
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise WatchError("another remote-clock watcher owns this output root") from exc
            raise WatchError("cannot acquire watcher lock") from exc
        yield handle
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _check_dependencies(config: WatchConfig) -> None:
    current = _validate_dependency_hashes(config.dependency_hashes)
    if current != config.dependency_hashes:
        raise WatchError("frozen dependency hashes changed")


def _validate_capture_execution(config: WatchConfig) -> Mapping[str, Any]:
    """Wait gate: accept snapshots only after exact EXECUTION validation."""
    if not config.execution_root.is_dir() or config.execution_root.is_symlink():
        raise WatchError("capture execution is not ready")
    execution_path = config.execution_root / "EXECUTION.json"
    if not execution_path.exists():
        # The collector creates the execution directory before publishing its
        # immutable binding.  Treat that short interval as queued rather than
        # turning a normal startup race into a permanent watcher error.
        raise WatchError("capture execution is not ready")
    if execution_path.is_symlink():
        raise WatchError("capture execution binding is a symlink")
    binding = _read_json(execution_path, "capture execution binding")
    expected = {
        "schema_version": CAPTURE_EXECUTION_SCHEMA,
        "run_id": config.run_id,
        "stage": "text",
        "execution_id": config.execution_id,
        "config_path": str(config.capture_config_path),
        "config_sha256": config.capture_config_sha256,
        "plan_path": str(config.plan_path),
        "plan_sha256": config.plan_sha256,
        "challenges_path": str(config.challenges_path),
        "challenge_sha256": config.challenge_sha256,
        "output_root": str(config.capture_output_root),
        "task_count": 15,
        "query_labels_read": False,
        "remote_writes": False,
        "model_feedback_sent": False,
    }
    for field, expected_value in expected.items():
        if binding.get(field) != expected_value:
            raise WatchError(f"capture execution binding mismatch for {field}")
    implementation = binding.get("implementation_sha256")
    if not isinstance(implementation, Mapping):
        raise WatchError("capture execution lacks implementation hashes")
    capture_names = FROZEN_CAPTURE_DEPENDENCIES[:-1]
    if {str(name) for name in implementation} != set(capture_names):
        raise WatchError("capture execution implementation hash set differs from frozen capture")
    for name in capture_names:
        expected_hash = config.dependency_hashes[name]
        if implementation.get(name) != expected_hash:
            raise WatchError(f"capture execution dependency hash mismatch for {name}")
    return binding


def _read_collector_status(config: WatchConfig) -> dict[str, Any]:
    path = config.capture_output_root / "STATUS.json"
    if not path.exists():
        return {"available": False, "path": str(path), "state": None,
                "final_scan": False}
    if path.is_symlink() or _has_symlink(path):
        raise WatchError("collector STATUS.json is a symlink")
    status = _read_json(path, "capture collector STATUS.json")
    expected = {
        "schema_version": CAPTURE_STATUS_SCHEMA,
        "run_id": config.run_id,
        "stage": "text",
        "execution_id": config.execution_id,
    }
    for field, expected_value in expected.items():
        if status.get(field) != expected_value:
            raise WatchError(f"collector STATUS binding mismatch for {field}")
    if status.get("state") not in {"waiting_for_started", "running", "complete", "capture_error"}:
        raise WatchError("collector STATUS has an invalid state")
    if not isinstance(status.get("final_scan"), bool):
        raise WatchError("collector STATUS final_scan is not boolean")
    for field in ("query_labels_read", "remote_writes", "scoring_performed"):
        if status.get(field) is not False:
            raise WatchError(f"collector STATUS violates {field}")
    return {
        "available": True,
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
        "state": status["state"],
        "final_scan": status["final_scan"],
        "generated_unix": status.get("generated_unix"),
    }


def _snapshot_markers(config: WatchConfig) -> list[Path]:
    root = config.snapshot_root
    if not root.exists():
        return []
    if root.is_symlink() or not root.is_dir() or _has_symlink(root):
        raise WatchError("capture prediction snapshot root is not a regular directory")
    result = []
    for child in sorted(root.iterdir(), key=lambda path: path.name):
        if child.is_symlink() or not child.is_dir():
            continue
        marker = child / "COMPLETE.json"
        if marker.is_symlink():
            raise WatchError(f"snapshot COMPLETE marker is a symlink: {marker}")
        if marker.is_file():
            result.append(marker)
    return result


def _read_ack(path: Path, *, config: WatchConfig, snapshot: Mapping[str, Any]) -> None:
    """Validate an existing receipt; never repair or replace it."""
    if path.is_symlink() or _has_symlink(path) or not path.is_file():
        raise WatchError(f"existing acknowledgement is not a regular file: {path}")
    data = _stable_bytes(path, "existing acknowledgement")
    try:
        receipt = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise WatchError(f"existing acknowledgement is invalid: {path}") from exc
    if not isinstance(receipt, Mapping) or receipt.get("schema_version") != acknowledger.SCHEMA:
        raise WatchError(f"existing acknowledgement schema is invalid: {path}")
    if receipt.get("status") != "complete":
        raise WatchError(f"existing acknowledgement is not complete: {path}")
    input_snapshot = receipt.get("input_snapshot")
    if not isinstance(input_snapshot, Mapping):
        raise WatchError(f"existing acknowledgement has no input snapshot: {path}")
    for field in ("snapshot_id", "complete_path", "complete_sha256", "manifest_sha256",
                  "submission_sha256", "receipt_sha256"):
        if input_snapshot.get(field) != snapshot.get(field):
            raise WatchError(f"existing acknowledgement input mismatch for {field}: {path}")
    clock = receipt.get("remote_clock_sample")
    if not isinstance(clock, Mapping) or clock.get("ssh_host") != config.ssh_host:
        raise WatchError(f"existing acknowledgement host mismatch: {path}")
    if clock.get("remote_writes") is not False or receipt.get("remote_writes") is not False:
        raise WatchError(f"existing acknowledgement permits remote writes: {path}")
    if receipt.get("query_labels_read") is not False or receipt.get("model_requests") != 0:
        raise WatchError(f"existing acknowledgement is not model/label-free: {path}")
    availability = receipt.get("availability")
    if (not isinstance(availability, Mapping)
            or availability.get("bound") != "upper_bound"
            or availability.get("wallclock_offset_assumed") is not False
            or availability.get("exact_snapshot_publication_time") is not False):
        raise WatchError(f"existing acknowledgement has invalid interpretation: {path}")
    actual_hash = receipt.get("ack_sha256")
    if not isinstance(actual_hash, str) or SHA256_RE.fullmatch(actual_hash) is None:
        raise WatchError(f"existing acknowledgement hash is malformed: {path}")
    without_hash = dict(receipt)
    without_hash.pop("ack_sha256", None)
    if _sha256_bytes(_json_bytes(without_hash)) != actual_hash:
        raise WatchError(f"existing acknowledgement hash mismatch: {path}")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _status(
    config: WatchConfig, state: str, *, observed_unix: float,
    collector: Mapping[str, Any], seen: int, acked: list[str],
    pending: list[str], errors: list[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "status": state,
        "run_id": config.run_id,
        "execution_id": config.execution_id,
        "watcher_config_path": str(config.config_path),
        "watcher_config_sha256": config.config_sha256,
        "capture_config_path": str(config.capture_config_path),
        "capture_config_sha256": config.capture_config_sha256,
        "plan_path": str(config.plan_path),
        "plan_sha256": config.plan_sha256,
        "challenges_path": str(config.challenges_path),
        "challenge_sha256": config.challenge_sha256,
        "capture_output_root": str(config.capture_output_root),
        "snapshot_root": str(config.snapshot_root),
        "output_root": str(config.output_root),
        "ssh_host": config.ssh_host,
        "observed_unix": observed_unix,
        "collector_status": dict(collector),
        "collector_final_scan_verified": bool(collector.get("final_scan")),
        "complete_markers_seen": seen,
        "acknowledged_snapshot_ids": list(acked),
        "pending_snapshot_ids": list(pending),
        "errors": [dict(error) for error in errors],
        "query_labels_read": False,
        "model_requests": 0,
        "remote_writes": False,
        "scoring_performed": False,
    }


def poll_once(
    config: WatchConfig,
    *,
    acknowledge_fn: Callable[..., Mapping[str, Any]] | None = None,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Perform one bounded watcher poll and publish mutable status."""
    try:
        _check_dependencies(config)
        _validate_capture_execution(config)
    except WatchError as exc:
        # A missing execution binding is a normal queued state.  Other binding
        # failures are errors; none can trigger an acknowledgement.
        state = "queued" if str(exc) == "capture execution is not ready" else "error"
        result = _status(
            config, state, observed_unix=now_fn(),
            collector={"available": False, "path": str(config.capture_output_root / "STATUS.json"),
                       "state": None, "final_scan": False},
            seen=0, acked=[], pending=[], errors=[{"error_type": type(exc).__name__, "error": str(exc)}],
        )
        _atomic_json(config.status_path, result)
        return result

    collector = _read_collector_status(config)
    markers = _snapshot_markers(config)
    acked: list[str] = []
    pending: list[str] = []
    errors: list[Mapping[str, Any]] = []
    acknowledge = acknowledger.acknowledge_snapshot if acknowledge_fn is None else acknowledge_fn
    for marker in markers:
        snapshot_id = marker.parent.name
        ack_path = config.ack_root / f"{snapshot_id}.json"
        try:
            snapshot = acknowledger.validate_snapshot(marker)
            if ack_path.exists() or ack_path.is_symlink():
                _read_ack(ack_path, config=config, snapshot=snapshot)
            else:
                acknowledge(
                    complete_path=marker, output_path=ack_path,
                    host=config.ssh_host, key=config.ssh_key,
                )
            acked.append(snapshot_id)
        except Exception as exc:
            # An earlier acknowledgement error is retryable on the next poll;
            # an existing malformed receipt remains an error and is never
            # overwritten by this sidecar.
            pending.append(snapshot_id)
            errors.append({
                "snapshot_id": snapshot_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    state = "error" if errors else "running"
    result = _status(
        config, state, observed_unix=now_fn(), collector=collector,
        seen=len(markers), acked=acked, pending=pending, errors=errors,
    )
    _atomic_json(config.status_path, result)
    return result


def run(
    config: WatchConfig, *, once: bool = False,
    acknowledge_fn: Callable[..., Mapping[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Watch until interrupted; ``once`` performs exactly one bounded poll."""
    _safe_directory(config.output_root, "watcher output_root", create=True)
    with _watch_lock(config.lock_path):
        while True:
            result = poll_once(config, acknowledge_fn=acknowledge_fn, now_fn=now_fn)
            if once:
                return result
            sleep_fn(config.poll_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--once", action="store_true", help="perform one bounded poll")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        result = run(config, once=args.once)
    except WatchError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
