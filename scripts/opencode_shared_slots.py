#!/usr/bin/env python3
"""Small cross-process admission pool for shared model-server task slots.

The pool deliberately owns admission only.  It does not know about ARC
queries, predictions, labels, or task results.  A lease is represented by a
Linux ``flock`` held on one slot file, so the kernel releases the capacity if
the owning process is killed.  Each pool instance writes its own JSONL event
file to avoid multi-writer append corruption.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
import uuid


SCHEMA = "opencode-shared-slot-pool-v1"
_POOL_METADATA = "pool.json"
_SLOTS_DIR = "slots"
_EVENTS_DIR = "events"
_POOL_LOCK = "pool.lock"


class SharedSlotPoolError(RuntimeError):
    """Base class for fail-closed pool errors."""


class PoolConfigError(SharedSlotPoolError):
    """Raised when a pool directory has a different immutable identity."""


class SlotAcquireCancelled(SharedSlotPoolError):
    """Raised when the caller's cancellation callback requests admission stop."""


class SlotAcquireTimeout(SharedSlotPoolError, TimeoutError):
    """Raised when a waiting admission deadline expires."""


@dataclass(frozen=True)
class SlotOwner:
    """Label-safe owner identity recorded in admission events."""

    run_id: str
    arm: str
    task_id: str
    session_id: str | None = None

    @classmethod
    def from_value(cls, value: SlotOwner | Mapping[str, Any]) -> SlotOwner:
        if isinstance(value, cls):
            owner = value
        elif isinstance(value, Mapping):
            allowed = {"run_id", "arm", "task_id", "session_id"}
            unknown = set(value) - allowed
            if unknown:
                raise ValueError(f"owner contains unsupported fields: {sorted(unknown)!r}")
            try:
                owner = cls(
                    run_id=value["run_id"],
                    arm=value["arm"],
                    task_id=value["task_id"],
                    session_id=value.get("session_id"),
                )
            except KeyError as exc:
                raise ValueError(f"owner is missing {exc.args[0]!r}") from exc
        else:
            raise TypeError("owner must be SlotOwner or a mapping of owner fields")

        for field in ("run_id", "arm", "task_id"):
            _validate_token(getattr(owner, field), field)
        if owner.session_id is not None:
            _validate_token(owner.session_id, "session_id")
        return owner

    def as_dict(self) -> dict[str, str | None]:
        return {
            "run_id": self.run_id,
            "arm": self.arm,
            "task_id": self.task_id,
            "session_id": self.session_id,
        }


def _validate_token(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise ValueError(f"{field} must be a nonempty string without control characters")
    return value


def _validate_capacity(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("capacity must be a positive integer")
    return value


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.set_inheritable(fd, False)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _open_cloexec(path: Path, flags: int, mode: int = 0o600) -> int:
    """Open a pool file and make the descriptor non-inheritable explicitly."""

    fd = os.open(path, flags | os.O_CLOEXEC, mode)
    os.set_inheritable(fd, False)
    return fd


def _reject_symlink(path: Path, label: str) -> None:
    try:
        if path.is_symlink():
            raise PoolConfigError(f"{label} may not be a symlink: {path}")
    except OSError as exc:
        raise PoolConfigError(f"cannot inspect {label}: {path}") from exc


class SlotLease:
    """A held slot lock.  Closing/releasing the descriptor returns capacity."""

    def __init__(
        self,
        pool: SharedSlotPool,
        slot_index: int,
        fd: int,
        owner: SlotOwner,
        acquired_unix: float,
        acquired_monotonic: float,
    ) -> None:
        self._pool = pool
        self._fd = fd
        self._released = False
        self.slot_index = slot_index
        self.slot_id = f"slot-{slot_index:04d}"
        self.owner = owner
        self.acquired_unix = acquired_unix
        self.acquired_monotonic = acquired_monotonic

    @property
    def released(self) -> bool:
        return self._released

    @property
    def fileno(self) -> int:
        return self._fd

    def release(self) -> None:
        if self._released:
            return
        event_error: BaseException | None = None
        try:
            self._pool._record_event(
                "released",
                self.owner,
                slot_id=self.slot_id,
                acquired_unix=self.acquired_unix,
                held_seconds=max(0.0, time.monotonic() - self.acquired_monotonic),
            )
        except BaseException as exc:  # release must still close the lock
            event_error = exc
        finally:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._released = True
        if event_error is not None:
            raise event_error

    def __enter__(self) -> SlotLease:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        try:
            self.release()
        except BaseException:
            if exc_type is None:
                raise
        return False

    def __del__(self) -> None:
        # The kernel already releases the flock on process death.  This best
        # effort path also prevents a forgotten lease from living until exit.
        with suppress(BaseException):
            self.release()


class SharedSlotPool:
    """A fixed-capacity, cross-process Linux flock admission pool.

    ``pool_id``, ``capacity``, ``model_identity``, and ``server_fingerprint``
    are immutable pool configuration.  The pool intentionally does not accept
    a panel, query, answer, or prediction payload: independent label-safe arms
    can share a server only when these server-level values match exactly.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        pool_id: str,
        capacity: int,
        model_identity: str,
        server_fingerprint: str,
    ) -> None:
        self.root = Path(root)
        self.pool_id = _validate_token(pool_id, "pool_id")
        self.capacity = _validate_capacity(capacity)
        self.model_identity = _validate_token(model_identity, "model_identity")
        self.server_fingerprint = _validate_token(server_fingerprint, "server_fingerprint")
        self._closed = False
        self._event_lock = threading.Lock()
        self._event_counter = 0
        self._owner_token = f"{os.getpid()}-{uuid.uuid4().hex}"
        self._event_path = self.root / _EVENTS_DIR / f"{self._owner_token}.jsonl"
        self._event_fd: int | None = None

        _reject_symlink(self.root, "pool root")
        self.root.mkdir(parents=True, exist_ok=True)
        self._slots_root = self.root / _SLOTS_DIR
        self._events_root = self.root / _EVENTS_DIR
        for path, label in ((self._slots_root, "slots directory"), (self._events_root, "events directory")):
            _reject_symlink(path, label)
            path.mkdir(exist_ok=True)
        pool_lock_path = self.root / _POOL_LOCK
        _reject_symlink(pool_lock_path, "pool lock")
        self._pool_lock_fd = _open_cloexec(pool_lock_path, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(self._pool_lock_fd, fcntl.LOCK_EX)
            self._initialize_or_validate_locked()
        finally:
            fcntl.flock(self._pool_lock_fd, fcntl.LOCK_UN)

    @property
    def owner_token(self) -> str:
        return self._owner_token

    @property
    def metadata_path(self) -> Path:
        return self.root / _POOL_METADATA

    @property
    def events_path(self) -> Path:
        return self._event_path

    def _expected_metadata(self, created_unix: float | None = None) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "pool_id": self.pool_id,
            "capacity": self.capacity,
            "model_identity": self.model_identity,
            "server_fingerprint": self.server_fingerprint,
            "created_unix": created_unix if created_unix is not None else 0.0,
        }

    def _initialize_or_validate_locked(self) -> None:
        metadata_path = self.metadata_path
        _reject_symlink(metadata_path, "pool metadata")
        if not metadata_path.exists():
            _atomic_write_bytes(metadata_path, _canonical_json(self._expected_metadata(time.time())))
        self._validate_metadata()
        for index in range(self.capacity):
            slot_path = self._slots_root / f"slot-{index:04d}.lock"
            _reject_symlink(slot_path, "slot lock")
            fd = _open_cloexec(slot_path, os.O_RDWR | os.O_CREAT)
            os.close(fd)

    def _validate_metadata(self) -> None:
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PoolConfigError(f"invalid shared-slot pool metadata: {self.metadata_path}") from exc
        if not isinstance(metadata, dict):
            raise PoolConfigError("shared-slot pool metadata must be an object")
        expected_keys = set(self._expected_metadata())
        if set(metadata) != expected_keys:
            raise PoolConfigError("shared-slot pool metadata schema differs")
        for key, expected in self._expected_metadata().items():
            if key == "created_unix":
                if not isinstance(metadata[key], (int, float)) or metadata[key] <= 0:
                    raise PoolConfigError("shared-slot pool creation timestamp is invalid")
                continue
            if metadata[key] != expected:
                raise PoolConfigError(f"shared-slot pool configuration mismatch for {key}")

    def _ensure_open(self) -> None:
        if self._closed:
            raise SharedSlotPoolError("shared-slot pool is closed")

    def _validate_before_admission(self) -> None:
        self._ensure_open()
        self._validate_metadata()

    def _slot_path(self, index: int) -> Path:
        return self._slots_root / f"slot-{index:04d}.lock"

    def _open_event_fd(self) -> int:
        if self._event_fd is None:
            _reject_symlink(self._event_path, "owner event file")
            self._event_fd = _open_cloexec(
                self._event_path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            )
        return self._event_fd

    def _record_event(self, event: str, owner: SlotOwner, **details: Any) -> None:
        _validate_token(event, "event")
        base = {
            "schema": SCHEMA,
            "event": event,
            "observed_unix": time.time(),
            "observed_monotonic": time.monotonic(),
            "owner_pid": os.getpid(),
            "owner_token": self._owner_token,
            "pool_id": self.pool_id,
            "capacity": self.capacity,
            "model_identity": self.model_identity,
            "server_fingerprint": self.server_fingerprint,
            **owner.as_dict(),
            **details,
        }
        data = _canonical_json(base)
        with self._event_lock:
            fd = self._open_event_fd()
            self._event_counter += 1
            base["event_index"] = self._event_counter
            data = _canonical_json(base)
            written = 0
            while written < len(data):
                written += os.write(fd, data[written:])

    def _try_acquire(
        self,
        owner: SlotOwner,
        *,
        wait_started_monotonic: float | None = None,
    ) -> SlotLease | None:
        self._validate_before_admission()
        for index in range(self.capacity):
            slot_path = self._slot_path(index)
            _reject_symlink(slot_path, "slot lock")
            try:
                fd = _open_cloexec(slot_path, os.O_RDWR)
            except FileNotFoundError as exc:
                raise PoolConfigError(f"slot lock is missing: {slot_path}") from exc
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            except BaseException:
                os.close(fd)
                raise
            acquired_unix = time.time()
            acquired_monotonic = time.monotonic()
            lease = SlotLease(self, index, fd, owner, acquired_unix, acquired_monotonic)
            try:
                self._record_event(
                    "acquired",
                    owner,
                    slot_id=lease.slot_id,
                    queue_wait_seconds=(
                        max(0.0, acquired_monotonic - wait_started_monotonic)
                        if wait_started_monotonic is not None
                        else 0.0
                    ),
                )
            except BaseException:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
                    lease._released = True
                raise
            return lease
        return None

    def try_acquire(self, owner: SlotOwner | Mapping[str, Any]) -> SlotLease | None:
        """Return a lease immediately, or ``None`` when every slot is busy."""

        normalized = SlotOwner.from_value(owner)
        return self._try_acquire(normalized)

    def acquire(
        self,
        owner: SlotOwner | Mapping[str, Any],
        *,
        deadline: float | None = None,
        cancel: Callable[[], bool] | None = None,
        poll_interval: float = 0.05,
    ) -> SlotLease:
        """Wait for a lease using a monotonic deadline and cancellation callback.

        ``deadline`` is a ``time.monotonic()`` value.  Waiting only gates new
        admissions; once returned, the lease has no task-generation timeout.
        """

        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        if deadline is not None and not isinstance(deadline, (int, float)):
            raise TypeError("deadline must be a monotonic timestamp")
        normalized = SlotOwner.from_value(owner)
        wait_started: float | None = None
        wait_logged = False
        while True:
            now = time.monotonic()
            if cancel is not None and cancel():
                if wait_logged:
                    self._record_event("wait_cancelled", normalized)
                raise SlotAcquireCancelled("shared-slot admission cancelled")
            if deadline is not None and now >= deadline:
                if wait_logged:
                    self._record_event("wait_timeout", normalized)
                raise SlotAcquireTimeout("shared-slot admission deadline expired")
            lease = self._try_acquire(normalized, wait_started_monotonic=wait_started)
            if lease is not None:
                return lease
            if wait_started is None:
                wait_started = time.monotonic()
            if not wait_logged:
                self._record_event("wait_started", normalized)
                wait_logged = True
            sleep_for = poll_interval
            if deadline is not None:
                sleep_for = min(sleep_for, max(0.0, deadline - time.monotonic()))
            if sleep_for > 0:
                time.sleep(sleep_for)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._event_fd is not None:
            os.close(self._event_fd)
            self._event_fd = None
        os.close(self._pool_lock_fd)

    def __enter__(self) -> SharedSlotPool:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        with suppress(BaseException):
            self.close()


__all__ = [
    "SCHEMA",
    "PoolConfigError",
    "SharedSlotPool",
    "SharedSlotPoolError",
    "SlotAcquireCancelled",
    "SlotAcquireTimeout",
    "SlotLease",
    "SlotOwner",
]
