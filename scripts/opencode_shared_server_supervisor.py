#!/usr/bin/env python3
"""Own a compatible shared model server while backfilling registered jobs.

This module is deliberately narrower than an ARC evaluator.  A caller
pre-registers complete subprocess jobs, each with its own output directory and
optional capture proxy.  The supervisor validates that every job names the
same model identity and server fingerprint, starts one owned server process,
and uses :mod:`opencode_shared_slots` for global task admission.  A slot is
held until the job process has exited and its optional capture-drain marker is
observed.

The normal path stops the owned server only after every admitted job and
capture proxy have drained.  A child failure freezes new admissions, preserves
all job directories, terminates only process groups launched by this
supervisor, and records the explicit failure policy.  It does not inspect or
interpret job output.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from typing import Any


try:
    from opencode_shared_slots import SharedSlotPool, SlotLease, SlotOwner
except ModuleNotFoundError:  # Repository-root imports use the package path.
    from scripts.opencode_shared_slots import SharedSlotPool, SlotLease, SlotOwner


SCHEMA = "opencode-shared-server-supervisor-v1"
FAILURE_POLICY = "stop_owned_descendants_preserve_peer_artifacts"


class SupervisorError(RuntimeError):
    """Base class for supervisor errors."""


class SupervisorConfigError(SupervisorError):
    """Raised before any server or job subprocess is launched."""


class SupervisorRunError(SupervisorError):
    """Raised internally for an owned server or job lifecycle failure."""


def _token(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise SupervisorConfigError(f"{field} must be a nonempty string without control characters")
    return value


def _argv(value: Sequence[str], field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not value:
        raise SupervisorConfigError(f"{field} must be a nonempty argument sequence")
    result = tuple(value)
    if any(not isinstance(arg, str) or "\x00" in arg for arg in result):
        raise SupervisorConfigError(f"{field} contains an invalid argument")
    return result


def _seconds(value: Any, field: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SupervisorConfigError(f"{field} must be numeric")
    if value < 0 or (value == 0 and not allow_zero):
        raise SupervisorConfigError(f"{field} must be positive")
    return float(value)


def _canonical(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Publish a small receipt atomically without following a symlink."""

    path = Path(path)
    if path.is_symlink():
        raise SupervisorConfigError(f"receipt path may not be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.set_inheritable(fd, False)
        with os.fdopen(fd, "wb") as handle:
            handle.write(_canonical(value))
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


def _resolve(path: Path) -> Path:
    # strict=False is important because all job roots are intentionally new.
    return path.expanduser().resolve(strict=False)


def _process_identity(pid: int) -> dict[str, int] | None:
    """Read Linux process identity fields needed for PID-reuse-safe cleanup."""

    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        return {
            "pid": pid,
            "ppid": int(fields[1]),
            "pgrp": int(fields[2]),
            "start_ticks": int(fields[19]),
        }
    except (OSError, ValueError, IndexError):
        return None


def _group_members(pgid: int) -> dict[int, dict[str, int]]:
    """Return current members of one process group, without reading command text."""

    members: dict[int, dict[str, int]] = {}
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return members
    for entry in entries:
        if not entry.name.isdigit():
            continue
        identity = _process_identity(int(entry.name))
        if identity is not None and identity["pgrp"] == pgid:
            members[identity["pid"]] = identity
    return members


def _track_descendants(parent_pid: int, tracked: dict[int, int]) -> None:
    """Remember descendant PID start ticks before a child can reparent/setsid."""

    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return
    table: dict[int, dict[str, int]] = {}
    for entry in entries:
        if entry.name.isdigit():
            identity = _process_identity(int(entry.name))
            if identity is not None:
                table[identity["pid"]] = identity
    owned = {parent_pid}
    while True:
        new = {pid for pid, identity in table.items() if identity["ppid"] in owned} - owned
        if not new:
            break
        owned.update(new)
    for pid in owned - {parent_pid}:
        tracked[pid] = table[pid]["start_ticks"]


def _tracked_members(tracked: Mapping[int, int]) -> set[int]:
    return {
        pid
        for pid, start_ticks in tracked.items()
        if (current := _process_identity(pid)) is not None and current["start_ticks"] == start_ticks
    }


def _signal_tracked(tracked: Mapping[int, int], sig: int) -> None:
    """Signal tracked descendants with pidfd/start-tick protection."""

    for pid, start_ticks in tracked.items():
        current = _process_identity(pid)
        if current is None or current["start_ticks"] != start_ticks:
            continue
        pidfd = None
        try:
            pidfd = os.pidfd_open(pid)
            signal.pidfd_send_signal(pidfd, sig)
        except (AttributeError, OSError, ProcessLookupError):
            try:
                current = _process_identity(pid)
                if current is not None and current["start_ticks"] == start_ticks:
                    os.kill(pid, sig)
            except (OSError, ProcessLookupError):
                pass
        finally:
            if pidfd is not None:
                os.close(pidfd)


def _remember_process_identity(process: subprocess.Popen[str]) -> None:
    # Popen objects are local to this module.  Keeping the start ticks beside
    # the handle prevents a late cleanup from signalling a reused leader PID.
    process._opencode_start_ticks = (  # type: ignore[attr-defined]
        _process_identity(process.pid) or {}
    ).get("start_ticks")


def _owned_group_is_current(process: subprocess.Popen[str]) -> bool:
    expected = getattr(process, "_opencode_start_ticks", None)
    current = _process_identity(process.pid)
    return current is not None and (expected is None or current["start_ticks"] == expected)


def _is_alive(process: subprocess.Popen[str] | None) -> bool:
    return process is not None and process.poll() is None


def _signal_group(
    process: subprocess.Popen[str] | None,
    sig: int,
    *,
    tracked: Mapping[int, int] | None = None,
) -> None:
    if process is None:
        return
    members = _group_members(process.pid)
    if not members and not _is_alive(process):
        return
    # If the leader is still present, its start ticks must match the launch
    # receipt.  If it already exited, a nonempty original process group is the
    # ownership evidence: a reused PID cannot retain that old process group.
    if _is_alive(process) and not _owned_group_is_current(process):
        return
    if not _is_alive(process) and tracked is not None and not _tracked_members(tracked):
        return
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return


def _stop_owned(
    process: subprocess.Popen[str] | None,
    *,
    timeout: float = 5.0,
    tracked: Mapping[int, int] | None = None,
) -> int | None:
    """Stop one process group created with ``start_new_session=True``."""

    if process is None:
        return None
    _signal_group(process, signal.SIGTERM, tracked=tracked)
    if tracked:
        _signal_tracked(tracked, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while process.poll() is None or _group_members(process.pid) or (tracked and _tracked_members(tracked)):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _signal_group(process, signal.SIGKILL, tracked=tracked)
            if tracked:
                _signal_tracked(tracked, signal.SIGKILL)
            break
        if process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=min(remaining, 0.05))
        else:
            time.sleep(min(remaining, 0.01))
    if process.poll() is None:
        process.wait(timeout=timeout)
    return process.returncode


def _open_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("w", encoding="utf-8")


@dataclass(frozen=True)
class RegisteredJob:
    """A complete subprocess job admitted to one compatible server."""

    job_id: str
    experiment_id: str
    arm: str
    task_id: str
    model_identity: str
    server_fingerprint: str
    argv: Sequence[str]
    output_root: Path
    proxy_argv: Sequence[str] = field(default_factory=tuple)
    proxy_ready_file: Path | None = None
    capture_drain_file: Path | None = None
    proxy_ready_timeout_seconds: float = 10.0
    capture_drain_timeout_seconds: float = 30.0
    cwd: Path | None = None
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("job_id", "experiment_id", "arm", "task_id", "model_identity", "server_fingerprint"):
            _token(getattr(self, name), name)
        object.__setattr__(self, "argv", _argv(self.argv, "argv"))
        proxy = tuple() if not self.proxy_argv else _argv(self.proxy_argv, "proxy_argv")
        object.__setattr__(self, "proxy_argv", proxy)
        object.__setattr__(self, "output_root", Path(self.output_root))
        if self.proxy_ready_file is not None:
            object.__setattr__(self, "proxy_ready_file", Path(self.proxy_ready_file))
        if self.capture_drain_file is not None:
            object.__setattr__(self, "capture_drain_file", Path(self.capture_drain_file))
        if self.cwd is not None:
            object.__setattr__(self, "cwd", Path(self.cwd))
        if not isinstance(self.env, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str) or "\x00" in key or "\x00" in value
            for key, value in self.env.items()
        ):
            raise SupervisorConfigError("env must map strings to strings without NUL bytes")
        object.__setattr__(self, "env", dict(self.env))
        _seconds(self.proxy_ready_timeout_seconds, "proxy_ready_timeout_seconds")
        _seconds(self.capture_drain_timeout_seconds, "capture_drain_timeout_seconds", allow_zero=True)

    @property
    def owner(self) -> SlotOwner:
        return SlotOwner(
            run_id=self.experiment_id,
            arm=self.arm,
            task_id=self.task_id,
        )

    def manifest(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "job_id": self.job_id,
            "experiment_id": self.experiment_id,
            "arm": self.arm,
            "task_id": self.task_id,
            "model_identity": self.model_identity,
            "server_fingerprint": self.server_fingerprint,
            "argv": list(self.argv),
            "proxy_argv": list(self.proxy_argv),
            "output_root": str(self.output_root),
            "proxy_ready_file": str(self.proxy_ready_file) if self.proxy_ready_file else None,
            "capture_drain_file": str(self.capture_drain_file) if self.capture_drain_file else None,
        }


@dataclass(frozen=True)
class SupervisorResult:
    """Label-free lifecycle result; job outputs remain in their directories."""

    status: str
    completed_job_ids: tuple[str, ...]
    failed_job_id: str | None
    unadmitted_job_ids: tuple[str, ...]
    failure_reason: str | None
    server_started_unix: float | None
    server_ready_unix: float | None
    server_stopped_unix: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "failure_policy": FAILURE_POLICY,
            "status": self.status,
            "completed_job_ids": list(self.completed_job_ids),
            "failed_job_id": self.failed_job_id,
            "unadmitted_job_ids": list(self.unadmitted_job_ids),
            "failure_reason": self.failure_reason,
            "server_started_unix": self.server_started_unix,
            "server_ready_unix": self.server_ready_unix,
            "server_stopped_unix": self.server_stopped_unix,
        }


@dataclass
class _ActiveJob:
    job: RegisteredJob
    lease: SlotLease
    proxy: subprocess.Popen[str] | None
    solver: subprocess.Popen[str]
    queued_unix: float
    admitted_unix: float
    proxy_started_unix: float | None
    solver_started_unix: float
    solver_descendants: dict[int, int] = field(default_factory=dict)
    proxy_descendants: dict[int, int] = field(default_factory=dict)


class SharedServerSupervisor:
    """Run preregistered compatible jobs under one owned server lifetime."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        supervisor_id: str,
        pool_root: Path,
        capacity: int,
        model_identity: str,
        server_fingerprint: str,
        server_argv: Sequence[str],
        output_root: Path,
        jobs: Sequence[RegisteredJob],
        server_ready_file: Path | None = None,
        server_shutdown_file: Path | None = None,
        server_ready_timeout_seconds: float | None = 30.0,
        server_env: Mapping[str, str] | None = None,
        poll_interval_seconds: float = 0.02,
        server_stop_timeout_seconds: float = 5.0,
    ) -> None:
        self.supervisor_id = _token(supervisor_id, "supervisor_id")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise SupervisorConfigError("capacity must be a positive integer")
        self.capacity = capacity
        self.pool_root = Path(pool_root)
        self.model_identity = _token(model_identity, "model_identity")
        self.server_fingerprint = _token(server_fingerprint, "server_fingerprint")
        self.server_argv = _argv(server_argv, "server_argv")
        self.output_root = Path(output_root)
        self.jobs = tuple(jobs)
        if not self.jobs:
            raise SupervisorConfigError("at least one registered job is required")
        self.server_ready_file = Path(server_ready_file) if server_ready_file is not None else None
        self.server_shutdown_file = (
            Path(server_shutdown_file) if server_shutdown_file is not None else None
        )
        if server_ready_timeout_seconds is not None:
            self.server_ready_timeout_seconds = _seconds(
                server_ready_timeout_seconds, "server_ready_timeout_seconds"
            )
        else:
            # Explicit opt-in for model servers that can remain live while
            # compiling/loading before publishing their readiness marker.
            # The historical positive default remains unchanged.
            self.server_ready_timeout_seconds = None
        self.server_env = dict(server_env or {})
        self.poll_interval_seconds = _seconds(poll_interval_seconds, "poll_interval_seconds")
        self.server_stop_timeout_seconds = _seconds(server_stop_timeout_seconds, "server_stop_timeout_seconds")
        self._validate_registration()

    def _validate_registration(self) -> None:  # noqa: PLR0912
        ids: set[str] = set()
        owners: set[tuple[str, str, str]] = set()
        roots: set[Path] = set()
        for job in self.jobs:
            if not isinstance(job, RegisteredJob):
                raise SupervisorConfigError("jobs must contain RegisteredJob values")
            if job.model_identity != self.model_identity:
                raise SupervisorConfigError(f"job {job.job_id} model identity differs from shared server")
            if job.server_fingerprint != self.server_fingerprint:
                raise SupervisorConfigError(f"job {job.job_id} server fingerprint differs from shared server")
            if job.job_id in ids:
                raise SupervisorConfigError(f"duplicate job_id: {job.job_id}")
            ids.add(job.job_id)
            owner_key = (job.experiment_id, job.arm, job.task_id)
            if owner_key in owners:
                raise SupervisorConfigError(f"duplicate slot owner: {owner_key!r}")
            owners.add(owner_key)
            root = _resolve(job.output_root)
            if root in roots:
                raise SupervisorConfigError(f"duplicate output_root: {root}")
            roots.add(root)
            if job.proxy_argv and job.capture_drain_file is None:
                raise SupervisorConfigError(f"job {job.job_id} has a proxy but no capture_drain_file")
        if self.server_ready_file is not None and self.server_ready_file.exists():
            raise SupervisorConfigError(f"server_ready_file already exists: {self.server_ready_file}")
        if self.server_shutdown_file is not None:
            if self.server_shutdown_file.is_symlink():
                raise SupervisorConfigError(
                    f"server_shutdown_file may not be a symlink: {self.server_shutdown_file}"
                )
            if self.server_shutdown_file.exists():
                raise SupervisorConfigError(
                    f"server_shutdown_file already exists: {self.server_shutdown_file}"
                )
        if self.output_root.is_symlink():
            raise SupervisorConfigError("supervisor output_root may not be a symlink")
        for job in self.jobs:
            if job.output_root.is_symlink():
                raise SupervisorConfigError(f"job output_root may not be a symlink: {job.output_root}")
            if job.output_root.exists() and any(job.output_root.iterdir()):
                raise SupervisorConfigError(f"job output_root is not empty: {job.output_root}")
            for path in (job.proxy_ready_file, job.capture_drain_file):
                if path is not None and path.exists():
                    raise SupervisorConfigError(f"job marker already exists: {path}")

    def _prepare_outputs(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        if self.server_ready_file is not None:
            self.server_ready_file.parent.mkdir(parents=True, exist_ok=True)
        for job in self.jobs:
            job.output_root.mkdir(parents=True, exist_ok=False)
            _write_json(job.output_root / "JOB_REGISTERED.json", job.manifest())

    def _start_process(
        self,
        argv: Sequence[str],
        *,
        log_path: Path,
        cwd: Path | None,
        env: Mapping[str, str],
    ) -> subprocess.Popen[str]:
        merged_env = dict(os.environ)
        merged_env.update(env)
        with _open_log(log_path) as log:
            process = subprocess.Popen(
                list(argv),
                cwd=str(cwd) if cwd is not None else None,
                env=merged_env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
        _remember_process_identity(process)
        return process

    @staticmethod
    def _wait_for_marker(
        marker: Path,
        process: subprocess.Popen[str],
        timeout_seconds: float | None,
        *,
        label: str,
        poll_interval: float,
    ) -> float:
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        while not marker.exists():
            if process.poll() is not None:
                raise SupervisorRunError(f"{label} exited before marker: {process.returncode}")
            if deadline is not None and time.monotonic() >= deadline:
                raise SupervisorRunError(f"{label} marker timeout: {marker}")
            time.sleep(poll_interval)
        return time.time()

    def _start_server(self, started_unix: float) -> tuple[subprocess.Popen[str], float]:
        server_dir = self.output_root / "server"
        server_dir.mkdir(parents=True, exist_ok=False)
        server = self._start_process(
            self.server_argv,
            log_path=server_dir / "server.log",
            cwd=None,
            env=self.server_env,
        )
        server_descendants: dict[int, int] = {}
        _track_descendants(server.pid, server_descendants)
        _write_json(
            server_dir / "SERVER_STARTED.json",
            {
                "schema": SCHEMA,
                "supervisor_id": self.supervisor_id,
                "pid": server.pid,
                "server_fingerprint": self.server_fingerprint,
                "model_identity": self.model_identity,
                "started_unix": started_unix,
            },
        )
        try:
            if self.server_ready_file is None:
                time.sleep(self.poll_interval_seconds)
                if server.poll() is not None:
                    raise SupervisorRunError(f"owned server exited before dispatch: {server.returncode}")
                ready_unix = time.time()
            else:
                ready_unix = self._wait_for_marker(
                    self.server_ready_file,
                    server,
                    self.server_ready_timeout_seconds,
                    label="owned server",
                    poll_interval=self.poll_interval_seconds,
                )
        except BaseException:
            _track_descendants(server.pid, server_descendants)
            _stop_owned(
                server,
                timeout=self.server_stop_timeout_seconds,
                tracked=server_descendants,
            )
            raise
        _write_json(
            server_dir / "SERVER_READY.json",
            {
                "schema": SCHEMA,
                "pid": server.pid,
                "ready_unix": ready_unix,
                "server_ready_file": str(self.server_ready_file) if self.server_ready_file else None,
            },
        )
        return server, ready_unix

    def _start_job(self, job: RegisteredJob, lease: SlotLease, queued_unix: float) -> _ActiveJob:
        admitted_unix = time.time()
        proxy: subprocess.Popen[str] | None = None
        solver: subprocess.Popen[str] | None = None
        proxy_descendants: dict[int, int] = {}
        solver_descendants: dict[int, int] = {}
        proxy_started: float | None = None
        try:
            if job.proxy_argv:
                proxy_started = time.time()
                proxy = self._start_process(
                    job.proxy_argv,
                    log_path=job.output_root / "proxy.log",
                    cwd=job.cwd or job.output_root,
                    env=job.env,
                )
                _track_descendants(proxy.pid, proxy_descendants)
                if job.proxy_ready_file is not None:
                    self._wait_for_marker(
                        job.proxy_ready_file,
                        proxy,
                        job.proxy_ready_timeout_seconds,
                        label=f"job {job.job_id} proxy",
                        poll_interval=self.poll_interval_seconds,
                    )
            solver_started = time.time()
            solver = self._start_process(
                job.argv,
                log_path=job.output_root / "solver.log",
                cwd=job.cwd or job.output_root,
                env=job.env,
            )
            _track_descendants(solver.pid, solver_descendants)
            _write_json(
                job.output_root / "JOB_DISPATCH.json",
                {
                    **job.manifest(),
                    "supervisor_id": self.supervisor_id,
                    "slot_id": lease.slot_id,
                    "queued_unix": queued_unix,
                    "admitted_unix": admitted_unix,
                    "proxy_started_unix": proxy_started,
                    "solver_started_unix": solver_started,
                    "solver_pid": solver.pid,
                    "proxy_pid": proxy.pid if proxy is not None else None,
                },
            )
            return _ActiveJob(
                job,
                lease,
                proxy,
                solver,
                queued_unix,
                admitted_unix,
                proxy_started,
                solver_started,
                solver_descendants,
                proxy_descendants,
            )
        except BaseException:
            if solver is not None:
                _track_descendants(solver.pid, solver_descendants)
            if proxy is not None:
                _track_descendants(proxy.pid, proxy_descendants)
            _stop_owned(solver, timeout=self.server_stop_timeout_seconds, tracked=solver_descendants)
            _stop_owned(proxy, timeout=self.server_stop_timeout_seconds, tracked=proxy_descendants)
            lease.release()
            raise

    def _drain_capture(self, active: _ActiveJob) -> tuple[float, float]:
        marker = active.job.capture_drain_file
        if marker is None:
            now = time.time()
            return now, 0.0
        start = time.monotonic()
        deadline = start + active.job.capture_drain_timeout_seconds
        while not marker.exists():
            if time.monotonic() >= deadline:
                raise SupervisorRunError(f"job {active.job.job_id} capture drain timeout: {marker}")
            time.sleep(self.poll_interval_seconds)
        return time.time(), max(0.0, time.monotonic() - start)

    def _finish_active(self, active: _ActiveJob) -> tuple[str, str | None]:
        job = active.job
        code = active.solver.returncode
        finished_unix = time.time()
        drain_unix = None
        drain_wait = None
        drain_error = None
        _track_descendants(active.solver.pid, active.solver_descendants)
        if active.proxy is not None:
            _track_descendants(active.proxy.pid, active.proxy_descendants)
        try:
            drain_unix, drain_wait = self._drain_capture(active)
        except SupervisorRunError as exc:
            drain_error = str(exc)
        _track_descendants(active.solver.pid, active.solver_descendants)
        if active.proxy is not None:
            _track_descendants(active.proxy.pid, active.proxy_descendants)
        surviving_solver_descendants = bool(
            _group_members(active.solver.pid) or _tracked_members(active.solver_descendants)
        )
        _stop_owned(
            active.solver,
            timeout=self.server_stop_timeout_seconds,
            tracked=active.solver_descendants,
        )
        if surviving_solver_descendants:
            drain_error = drain_error or "solver process group had surviving descendants"
        proxy_code = _stop_owned(
            active.proxy,
            timeout=self.server_stop_timeout_seconds,
            tracked=active.proxy_descendants,
        )
        try:
            active.lease.release()
        except Exception as exc:
            drain_error = drain_error or f"slot release failed: {exc}"
        status = (
            "completed"
            if code == 0 and drain_error is None and proxy_code in (None, 0, -signal.SIGTERM, -signal.SIGKILL)
            else "failed"
        )
        _write_json(
            job.output_root / "JOB_TERMINAL.json",
            {
                "schema": SCHEMA,
                "job_id": job.job_id,
                "status": status,
                "solver_exit_code": code,
                "proxy_exit_code": proxy_code,
                "finished_unix": finished_unix,
                "capture_drain_unix": drain_unix,
                "capture_drain_wait_seconds": drain_wait,
                "capture_drain_error": drain_error,
                "released_unix": time.time(),
                "active_seconds": max(0.0, finished_unix - active.admitted_unix),
            },
        )
        reason = drain_error or (f"solver exited {code}" if code != 0 else None)
        if proxy_code not in (None, 0, -signal.SIGTERM, -signal.SIGKILL):
            reason = reason or f"proxy exited {proxy_code}"
        return status, reason

    def _abort_active(self, active: Mapping[str, _ActiveJob], reason: str) -> None:
        for state in active.values():
            _track_descendants(state.solver.pid, state.solver_descendants)
            if state.proxy is not None:
                _track_descendants(state.proxy.pid, state.proxy_descendants)
            _stop_owned(
                state.solver,
                timeout=self.server_stop_timeout_seconds,
                tracked=state.solver_descendants,
            )
            _stop_owned(
                state.proxy,
                timeout=self.server_stop_timeout_seconds,
                tracked=state.proxy_descendants,
            )
            capture_observed = state.job.capture_drain_file is None or state.job.capture_drain_file.exists()
            with suppress(Exception):
                state.lease.release()
            _write_json(
                state.job.output_root / "JOB_ABORTED.json",
                {
                    "schema": SCHEMA,
                    "job_id": state.job.job_id,
                    "status": "aborted",
                    "reason": reason,
                    "capture_drain_observed": capture_observed,
                    "observed_unix": time.time(),
                    "failure_policy": FAILURE_POLICY,
                },
            )

    def _mark_unadmitted(self, jobs: Sequence[RegisteredJob], reason: str) -> None:
        for job in jobs:
            _write_json(
                job.output_root / "JOB_NOT_ADMITTED.json",
                {
                    "schema": SCHEMA,
                    "job_id": job.job_id,
                    "status": "not_admitted",
                    "reason": reason,
                    "observed_unix": time.time(),
                    "failure_policy": FAILURE_POLICY,
                },
            )

    def _stop_server(
        self,
        server: subprocess.Popen[str] | None,
        *,
        started_unix: float | None,
        ready_unix: float | None,
        status: str,
        descendants: dict[int, int] | None = None,
    ) -> float | None:
        if server is None:
            return None
        descendants = descendants if descendants is not None else {}
        _track_descendants(server.pid, descendants)
        code = _stop_owned(
            server,
            timeout=self.server_stop_timeout_seconds,
            tracked=descendants,
        )
        stopped_unix = time.time()
        shutdown_error: str | None = None
        shutdown_confirmed: bool | None = None
        if self.server_shutdown_file is not None:
            if code != 0:
                shutdown_error = f"owned server wrapper exited with code {code}"
            elif self.server_shutdown_file.is_symlink() or not self.server_shutdown_file.is_file():
                shutdown_error = (
                    "authoritative server shutdown receipt is missing or not a regular file: "
                    f"{self.server_shutdown_file}"
                )
            else:
                try:
                    receipt = json.loads(self.server_shutdown_file.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                    shutdown_error = f"authoritative server shutdown receipt is unreadable: {exc}"
                else:
                    shutdown_confirmed = (
                        receipt.get("shutdown_confirmed") is True if isinstance(receipt, Mapping) else False
                    )
                    if not shutdown_confirmed:
                        shutdown_error = (
                            "authoritative server shutdown receipt does not confirm shutdown: "
                            f"{self.server_shutdown_file}"
                        )
        self._server_shutdown_error = shutdown_error
        recorded_status = "failed" if shutdown_error is not None and status == "completed" else status
        _write_json(
            self.output_root / "server" / "SERVER_STOPPED.json",
            {
                "schema": SCHEMA,
                "supervisor_id": self.supervisor_id,
                "status": recorded_status,
                "pid": server.pid,
                "exit_code": code,
                "started_unix": started_unix,
                "ready_unix": ready_unix,
                "stopped_unix": stopped_unix,
                "failure_policy": FAILURE_POLICY if recorded_status == "failed" else None,
                "authoritative_shutdown_file": (
                    str(self.server_shutdown_file) if self.server_shutdown_file is not None else None
                ),
                "shutdown_confirmed": shutdown_confirmed,
                "shutdown_error": shutdown_error,
            },
        )
        return stopped_unix

    def run(self) -> SupervisorResult:  # noqa: PLR0912
        """Start the owned server and backfill jobs until completion/failure."""

        self._prepare_outputs()
        started_unix = time.time()
        server: subprocess.Popen[str] | None = None
        server_descendants: dict[int, int] = {}
        ready_unix: float | None = None
        active: dict[str, _ActiveJob] = {}
        pending = deque(self.jobs)
        completed: list[str] = []
        failed_job_id: str | None = None
        failure_reason: str | None = None
        stopped_unix: float | None = None
        self._server_shutdown_error: str | None = None

        # Pool construction is intentionally before server start, so an
        # incompatible existing pool fails closed without launching anything.
        with SharedSlotPool(
            self.pool_root,
            pool_id=self.server_fingerprint,
            capacity=self.capacity,
            model_identity=self.model_identity,
            server_fingerprint=self.server_fingerprint,
        ) as pool:
            try:
                _write_json(
                    self.output_root / "SUPERVISOR_PLAN.json",
                    {
                        "schema": SCHEMA,
                        "supervisor_id": self.supervisor_id,
                        "model_identity": self.model_identity,
                        "server_fingerprint": self.server_fingerprint,
                        "capacity": self.capacity,
                        "failure_policy": FAILURE_POLICY,
                        "server_argv": list(self.server_argv),
                        "jobs": [job.manifest() for job in self.jobs],
                    },
                )
                server, ready_unix = self._start_server(started_unix)
                _track_descendants(server.pid, server_descendants)
                while pending or active:
                    _track_descendants(server.pid, server_descendants)
                    if server.poll() is not None and (pending or active):
                        raise SupervisorRunError(f"owned server exited early: {server.returncode}")

                    # Complete/drain existing jobs before admitting another one.
                    for job_id, state in list(active.items()):
                        _track_descendants(state.solver.pid, state.solver_descendants)
                        if state.proxy is not None:
                            _track_descendants(state.proxy.pid, state.proxy_descendants)
                        if state.proxy is not None and state.proxy.poll() is not None and state.solver.poll() is None:
                            raise SupervisorRunError(f"job {job_id} proxy exited while solver was active")
                        if state.solver.poll() is None:
                            continue
                        status, reason = self._finish_active(state)
                        del active[job_id]
                        if status != "completed":
                            failed_job_id = job_id
                            failure_reason = reason or "job failed"
                            break
                        completed.append(job_id)
                    if failure_reason is not None:
                        break

                    # Admission is nonblocking; external supervisors can use
                    # the same flock pool and this owner simply backfills when
                    # one of their slots is released.
                    while pending:
                        job = pending[0]
                        lease = pool.try_acquire(job.owner)
                        if lease is None:
                            break
                        pending.popleft()
                        try:
                            active[job.job_id] = self._start_job(job, lease, started_unix)
                        except BaseException as exc:
                            failed_job_id = job.job_id
                            failure_reason = f"launch failed: {type(exc).__name__}: {exc}"
                            break
                    if failure_reason is not None:
                        break
                    if pending or active:
                        time.sleep(self.poll_interval_seconds)

                if failure_reason is not None:
                    unadmitted = tuple(job.job_id for job in pending)
                    self._abort_active(active, failure_reason)
                    self._mark_unadmitted(list(pending), failure_reason)
                    pending.clear()
                    stopped_unix = self._stop_server(
                        server,
                        started_unix=started_unix,
                        ready_unix=ready_unix,
                        status="failed",
                        descendants=server_descendants,
                    )
                    if self._server_shutdown_error is not None:
                        failure_reason = (
                            f"{failure_reason}; server shutdown validation failed: "
                            f"{self._server_shutdown_error}"
                        )
                    result = SupervisorResult(
                        status="failed",
                        completed_job_ids=tuple(completed),
                        failed_job_id=failed_job_id,
                        unadmitted_job_ids=unadmitted,
                        failure_reason=failure_reason,
                        server_started_unix=started_unix,
                        server_ready_unix=ready_unix,
                        server_stopped_unix=stopped_unix,
                    )
                else:
                    stopped_unix = self._stop_server(
                        server,
                        started_unix=started_unix,
                        ready_unix=ready_unix,
                        status="completed",
                        descendants=server_descendants,
                    )
                    if self._server_shutdown_error is not None:
                        result = SupervisorResult(
                            status="failed",
                            completed_job_ids=tuple(completed),
                            failed_job_id=None,
                            unadmitted_job_ids=(),
                            failure_reason=(
                                "server shutdown validation failed: "
                                f"{self._server_shutdown_error}"
                            ),
                            server_started_unix=started_unix,
                            server_ready_unix=ready_unix,
                            server_stopped_unix=stopped_unix,
                        )
                    else:
                        result = SupervisorResult(
                            status="completed",
                            completed_job_ids=tuple(completed),
                            failed_job_id=None,
                            unadmitted_job_ids=(),
                            failure_reason=None,
                            server_started_unix=started_unix,
                            server_ready_unix=ready_unix,
                            server_stopped_unix=stopped_unix,
                        )
            except BaseException as exc:
                reason = f"{type(exc).__name__}: {exc}"
                unadmitted = tuple(job.job_id for job in pending)
                self._abort_active(active, reason)
                self._mark_unadmitted(list(pending), reason)
                pending.clear()
                stopped_unix = self._stop_server(
                    server,
                    started_unix=started_unix,
                    ready_unix=ready_unix,
                    status="failed",
                    descendants=server_descendants,
                )
                if self._server_shutdown_error is not None:
                    reason = f"{reason}; server shutdown validation failed: {self._server_shutdown_error}"
                result = SupervisorResult(
                    status="failed",
                    completed_job_ids=tuple(completed),
                    failed_job_id=failed_job_id,
                    unadmitted_job_ids=unadmitted,
                    failure_reason=reason,
                    server_started_unix=started_unix,
                    server_ready_unix=ready_unix,
                    server_stopped_unix=stopped_unix,
                )

        _write_json(self.output_root / "SUPERVISOR_RESULT.json", result.as_dict())
        return result


__all__ = [
    "FAILURE_POLICY",
    "SCHEMA",
    "RegisteredJob",
    "SharedServerSupervisor",
    "SupervisorConfigError",
    "SupervisorError",
    "SupervisorResult",
    "SupervisorRunError",
]
