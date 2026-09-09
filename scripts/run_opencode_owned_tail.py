#!/usr/bin/env python3
"""Validate or run one frozen owned-server tail-backfill bundle.

Validation is the default and is read-only: it verifies the bundle manifest,
the four frozen JSON inputs, the predecessor contract, and the runtime's
constructed jobs without probing GPUs or starting processes.  ``--mode run``
waits for the declared predecessor and an empty GPU, revalidates the bundle,
then invokes :func:`build_owned_tail_supervisor` under an exclusive output
lock.  The supervisor owns all child cleanup; this process converts signals
to a caught interruption so Docker cleanup is not bypassed.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any


SCHEMA = "opencode-owned-tail-queue-v1"
REQUIRED_FILES = ("TAIL_PLAN.json", "GENERATION_PLANS.json", "SERVER_SPEC.json", "PLAN.json")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_MARKER = re.compile(r"^[A-Za-z0-9_.-]+$")


class TailQueueError(RuntimeError):
    """Raised when a frozen tail bundle cannot be safely used."""


class TailQueueInterrupted(KeyboardInterrupt):
    """Raised by the signal handler so the supervisor can clean up."""


CHECKPOINT_COLLECTOR_SCHEMA = "opencode-owned-tail-checkpoint-collector-v1"
CHECKPOINT_COLLECTOR_STATUS = "CHECKPOINT_COLLECTOR_STATUS.json"


def _prepare_bundle_imports(bundle: Path) -> None:
    """Make bundle-local ``scripts`` imports win over the checkout."""

    root = str(bundle.resolve())
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)


def _regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise TailQueueError(f"{label} must be a regular file: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise TailQueueError(f"receipt path may not be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.set_inheritable(descriptor, False)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(dict(payload), stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            directory = os.open(path.parent, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, value: str) -> None:
    # Keep the historical marker as a plain file.  The caller publishes the
    # corresponding ``NAME.json`` receipt separately and publishes this
    # marker last; a visible TERMINAL/COMPLETED marker therefore implies its
    # structured receipt exists.  Do not create a sidecar here: for a marker
    # named ``TERMINAL`` that would overwrite ``TERMINAL.json``.
    if path.is_symlink():
        raise TailQueueError(f"marker path may not be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.set_inheritable(descriptor, False)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            directory = os.open(path.parent, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _regular_file(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TailQueueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise TailQueueError(f"{label} must contain a JSON object")
    return value


def verify_manifest(bundle: Path, expected_sha256: str) -> dict[str, Any]:
    """Verify SHA256SUMS and every listed regular file without mutation."""

    if not _HEX64.fullmatch(expected_sha256):
        raise TailQueueError("expected manifest SHA-256 must be lowercase hexadecimal")
    manifest = _regular_file(bundle / "SHA256SUMS", "SHA256SUMS")
    actual_manifest_sha = _sha256(manifest)
    if actual_manifest_sha != expected_sha256:
        raise TailQueueError("SHA256SUMS does not match --expected-manifest-sha256")
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    for number, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not _HEX64.fullmatch(fields[0]):
            raise TailQueueError(f"SHA256SUMS line {number} is malformed")
        name = fields[1][1:] if fields[1].startswith("*") else fields[1]
        relative = Path(name)
        if not name or relative.is_absolute() or ".." in relative.parts or name == "SHA256SUMS":
            raise TailQueueError(f"SHA256SUMS line {number} escapes the bundle")
        if name in seen:
            raise TailQueueError(f"SHA256SUMS contains duplicate entry: {name}")
        seen.add(name)
        path = bundle / relative
        _regular_file(path, f"SHA256SUMS entry {name}")
        try:
            path.resolve().relative_to(bundle.resolve())
        except ValueError as exc:
            raise TailQueueError(f"SHA256SUMS entry escapes the bundle: {name}") from exc
        digest = _sha256(path)
        if digest != fields[0]:
            raise TailQueueError(f"SHA256SUMS hash mismatch: {name}")
        entries.append({"path": name, "sha256": digest})
    if not entries:
        raise TailQueueError("SHA256SUMS has no entries")
    required = set(REQUIRED_FILES)
    missing = required - seen
    if missing:
        raise TailQueueError(f"SHA256SUMS omits required files: {sorted(missing)}")
    return {"path": str(manifest), "sha256": actual_manifest_sha, "entries": entries}


def _safe_marker(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_MARKER.fullmatch(value):
        raise TailQueueError(f"{label} must be one path component")
    return value


def _resolve_declared_path(bundle: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise TailQueueError(f"{label} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = bundle / path
    return path.resolve(strict=False)


def predecessor_spec(queue_plan: Mapping[str, Any], bundle: Path) -> dict[str, Any]:
    raw = queue_plan.get("predecessor")
    if isinstance(raw, Mapping):
        path_value = raw.get("path")
        terminal_marker = raw.get("terminal_marker", "TERMINAL")
        success_marker = raw.get("success_marker", queue_plan.get("predecessor_success_marker"))
        policy = raw.get("failure_policy", queue_plan.get("predecessor_failure_policy"))
    else:
        path_value = raw or queue_plan.get("predecessor_path")
        terminal_marker = queue_plan.get("predecessor_terminal_marker", "TERMINAL")
        success_marker = queue_plan.get("predecessor_success_marker")
        policy = queue_plan.get("predecessor_failure_policy")
    path = _resolve_declared_path(bundle, path_value, "predecessor.path")
    terminal_marker = _safe_marker(terminal_marker, "predecessor.terminal_marker")
    success_marker = _safe_marker(success_marker, "predecessor.success_marker")
    if policy not in {"continue_independent_after_terminal", "require_success"}:
        raise TailQueueError("predecessor failure policy must be explicitly declared")
    if policy == "continue_independent_after_terminal" and (
        terminal_marker != "TERMINAL" or success_marker != "TERMINAL"
    ):
        raise TailQueueError("independent predecessor policy requires TERMINAL markers")
    if policy == "require_success" and success_marker not in {"COMPLETED", "GENERATION_EXIT_CODE"}:
        raise TailQueueError("require_success predecessor policy has an unsupported success marker")
    return {
        "path": path,
        "terminal_marker": terminal_marker,
        "success_marker": success_marker,
        "failure_policy": policy,
    }


def _declared_bundle_paths(queue_plan: Mapping[str, Any]) -> None:
    expected = {
        "tail_plan": "TAIL_PLAN.json",
        "tail_plan_path": "TAIL_PLAN.json",
        "generation_plans": "GENERATION_PLANS.json",
        "generation_plans_path": "GENERATION_PLANS.json",
        "server_spec": "SERVER_SPEC.json",
        "server_spec_path": "SERVER_SPEC.json",
        "queue_plan": "PLAN.json",
        "queue_plan_path": "PLAN.json",
    }
    for key, expected_name in expected.items():
        value = queue_plan.get(key)
        if value is not None and value != expected_name:
            raise TailQueueError(f"PLAN.json {key} is not bound to {expected_name}")
    bundle_files = queue_plan.get("bundle_files")
    if bundle_files is not None:
        if not isinstance(bundle_files, Mapping):
            raise TailQueueError("PLAN.json bundle_files must be an object")
        for key, expected_name in expected.items():
            short = key.removesuffix("_path")
            if short in bundle_files and bundle_files[short] != expected_name:
                raise TailQueueError(f"PLAN.json bundle_files.{short} is not bound to {expected_name}")


def _output_path(queue_plan: Mapping[str, Any], bundle: Path, override: Path | None) -> Path:
    value = queue_plan.get("output") or queue_plan.get("output_root")
    declared = _resolve_declared_path(bundle, value, "PLAN.json output")
    if declared == bundle or bundle in declared.parents:
        raise TailQueueError("run output must be outside the frozen bundle")
    if override is not None and override.resolve(strict=False) != declared:
        raise TailQueueError("--output does not match the frozen PLAN.json output")
    return declared


def validate_bundle(  # noqa: PLR0912
    bundle: Path,
    expected_manifest_sha256: str,
    *,
    output_override: Path | None = None,
    entrypoint_path: Path | None = None,
    build_supervisor: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Validate a tail bundle without creating output, locks, or processes."""

    bundle = Path(bundle).resolve()
    if bundle.is_symlink() or not bundle.is_dir():
        raise TailQueueError(f"bundle must be a regular directory: {bundle}")
    manifest = verify_manifest(bundle, expected_manifest_sha256)
    for name in REQUIRED_FILES:
        _regular_file(bundle / name, name)
    tail_plan = _load_json(bundle / "TAIL_PLAN.json", "TAIL_PLAN.json")
    generation_plans = _load_json(bundle / "GENERATION_PLANS.json", "GENERATION_PLANS.json")
    _load_json(bundle / "SERVER_SPEC.json", "SERVER_SPEC.json")
    queue_plan = _load_json(bundle / "PLAN.json", "PLAN.json")
    _declared_bundle_paths(queue_plan)
    if queue_plan.get("schema") not in {None, SCHEMA}:
        raise TailQueueError("PLAN.json has an unexpected schema")
    if queue_plan.get("run_id") not in {None, tail_plan.get("run_id")}:
        raise TailQueueError("PLAN.json run_id differs from TAIL_PLAN.json")
    for plan in (tail_plan, queue_plan):
        for key in ("bundle_manifest_sha256", "manifest_sha256"):
            if plan.get(key) is not None and plan[key] != expected_manifest_sha256:
                raise TailQueueError(f"{key} is not bound to the expected SHA256SUMS")
    if not isinstance(generation_plans.get("primary"), Mapping) or not isinstance(
        generation_plans.get("backfill"), Mapping
    ):
        raise TailQueueError("GENERATION_PLANS.json requires primary and backfill plans")
    output = _output_path(queue_plan, bundle, output_override)
    predecessor = predecessor_spec(queue_plan, bundle)
    _prepare_bundle_imports(bundle)
    if build_supervisor is None:
        from scripts.opencode_owned_tail_runtime import build_owned_tail_supervisor

        build_supervisor = build_owned_tail_supervisor
    try:
        supervisor = build_supervisor(
            tail_plan=tail_plan,
            generation_plans=generation_plans,
            server_spec_path=bundle / "SERVER_SPEC.json",
            bundle=bundle,
            output_root=output,
        )
    except Exception as exc:
        raise TailQueueError(f"owned tail runtime validation failed: {exc}") from exc
    if entrypoint_path is not None:
        entrypoint = Path(entrypoint_path).resolve()
        try:
            relative = entrypoint.relative_to(bundle)
        except ValueError as exc:
            raise TailQueueError("entrypoint is outside the frozen bundle") from exc
        entry_name = relative.as_posix()
        if entry_name not in {entry["path"] for entry in manifest["entries"]}:
            raise TailQueueError("entrypoint is not covered by SHA256SUMS")
    return {
        "schema": SCHEMA,
        "status": "validated",
        "bundle": str(bundle),
        "manifest": manifest,
        "run_id": tail_plan.get("run_id"),
        "output": str(output),
        "predecessor": {**predecessor, "path": str(predecessor["path"])},
        "job_count": len(getattr(supervisor, "jobs", ())),
        "server_fingerprint": tail_plan.get("server_fingerprint"),
        "query_outputs_on_remote": tail_plan.get("query_outputs_on_remote"),
        "query_solution_file_read": tail_plan.get("query_solution_file_read"),
    }


def _write_status(output: Path, run_id: str, state: str, **fields: Any) -> None:
    _atomic_json(
        output / "QUEUE_STATUS.json",
        {"schema": SCHEMA, "run_id": run_id, "state": state, "observed_unix": time.time(), **fields},
    )


def _gpu_pids(query: Callable[[], str] | None = None) -> list[int]:
    if query is None:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
    else:
        raw = query()
    pids: list[int] = []
    for line in str(raw).splitlines():
        value = line.strip()
        if not value or value.lower().rstrip(".") in {"no running processes found", "no running processes"}:
            continue
        if not value.isdigit():
            raise TailQueueError(f"nvidia-smi returned an invalid compute PID: {value!r}")
        pids.append(int(value))
    return pids


def wait_for_empty_gpu(
    output: Path,
    run_id: str,
    *,
    query: Callable[[], str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 5.0,
) -> list[int]:
    """Wait for an observed empty GPU without stopping another owner's work."""

    while True:
        try:
            pids = _gpu_pids(query)
        except TailQueueInterrupted:
            raise
        except Exception as exc:
            _write_status(output, run_id, "gpu_observation_error", error=f"{type(exc).__name__}: {exc}")
            sleep(poll_seconds)
            continue
        if not pids:
            _write_status(output, run_id, "gpu_empty", pids=[])
            return []
        _write_status(output, run_id, "waiting_for_gpu", pids=pids)
        sleep(poll_seconds)


def _predecessor_success(spec: Mapping[str, Any]) -> bool:
    path = Path(spec["path"])
    terminal = path / str(spec["terminal_marker"])
    if not terminal.is_file() or terminal.is_symlink():
        return False
    if spec["failure_policy"] == "continue_independent_after_terminal":
        return True
    marker = path / str(spec["success_marker"])
    if not marker.is_file() or marker.is_symlink():
        return False
    if spec["success_marker"] == "COMPLETED":
        return not (path / "FAILED").exists()
    return marker.read_text(encoding="utf-8").strip() == "0"


def wait_for_predecessor(
    spec: Mapping[str, Any],
    output: Path,
    run_id: str,
    *,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 5.0,
) -> dict[str, Any]:
    while not _predecessor_success(spec):
        path = Path(spec["path"])
        if (path / str(spec["terminal_marker"])).is_file():
            _write_status(output, run_id, "blocked_predecessor", predecessor=str(path))
            raise TailQueueError("declared predecessor reached terminal state without its frozen success policy")
        _write_status(output, run_id, "waiting_for_predecessor", predecessor=str(path))
        sleep(poll_seconds)
    _write_status(output, run_id, "predecessor_ready", predecessor=str(spec["path"]))
    return {"path": str(spec["path"]), "success_policy": spec["failure_policy"]}


@contextmanager
def _run_lock(output: Path):
    if output.is_symlink():
        raise TailQueueError(f"run output may not be a symlink: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise TailQueueError(f"run output may not be a symlink: {output}")
    lock_path = output / "RUN.lock"
    try:
        descriptor = os.open(
            lock_path,
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
        )
    except OSError as exc:
        raise TailQueueError(f"run lock must be a regular non-symlink file: {lock_path}") from exc
    handle = os.fdopen(descriptor, "r+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise TailQueueError(f"another owned-tail process holds the run lock: {output}") from exc
        yield handle
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _result_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "as_dict"):
        value = result.as_dict()
    elif isinstance(result, Mapping):
        value = dict(result)
    else:
        value = {"status": getattr(result, "status", "unknown"), "repr": repr(result)}
    return value if isinstance(value, dict) else {"status": "unknown", "value": repr(value)}


def _aggregate_registered_tasks(jobs_root: Path) -> list[dict[str, Any]]:
    """Load the bundle-local checkpoint aggregator and scan registered jobs.

    This import is deliberately lazy.  The queue entrypoint is copied into a
    frozen runtime bundle, where the bundle-local ``scripts`` package must
    win over the checkout package.  It also keeps ``--mode validate`` free of
    any output-tree imports or writes.
    """

    try:
        from scripts.opencode_tail_task_checkpoints import aggregate_tail_task_checkpoints
    except ModuleNotFoundError:
        from opencode_tail_task_checkpoints import aggregate_tail_task_checkpoints

    # The collector must not let one malformed JOB_REGISTERED.json starve
    # healthy peer jobs.  Direct aggregator callers remain strict by default;
    # this explicit opt-in returns one visible error item per bad job.
    return aggregate_tail_task_checkpoints(jobs_root, isolate_errors=True)


class TailCheckpointCollector:
    """Periodically project registered jobs into immutable task checkpoints.

    The collector is intentionally a small local thread around the supervisor
    rather than a second worker or scheduler.  It only reads the per-job
    ``pilot`` pair and writes the aggregator's label-free checkpoint files
    inside that job's output tree.  A missing ``jobs`` directory or incomplete
    pilot pair is normal while a job is starting; identity and integrity
    failures remain visible in ``CHECKPOINT_COLLECTOR_STATUS.json``.
    """

    def __init__(
        self,
        output_root: Path,
        run_id: str,
        *,
        interval_seconds: float = 5.0,
        aggregate: Callable[[Path], list[dict[str, Any]]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.output_root = Path(output_root)
        self.jobs_root = self.output_root / "jobs"
        self.run_id = run_id
        self.interval_seconds = max(0.01, float(interval_seconds))
        self.aggregate = aggregate or _aggregate_registered_tasks
        self.clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._scan_count = 0
        self._error_count = 0
        self._last_error: str | None = None
        self._last_good_scan: dict[str, Any] | None = None

    @property
    def thread(self) -> threading.Thread | None:
        """Expose the thread for lifecycle tests without making it public API."""

        return self._thread

    def _status(self, state: str, *, final: bool, **fields: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": CHECKPOINT_COLLECTOR_SCHEMA,
            "run_id": self.run_id,
            "state": state,
            "final": final,
            "observed_unix": self.clock(),
            "poll_interval_seconds": self.interval_seconds,
            "jobs_root": str(self.jobs_root),
            "scan_count": self._scan_count,
            "error_count": self._error_count,
            "last_error": self._last_error,
            "last_good_scan": self._last_good_scan,
        }
        payload.update(fields)
        return payload

    def _publish_status(self, state: str, *, final: bool, **fields: Any) -> None:
        """Publish collector state without allowing status I/O to stop a run."""

        payload = self._status(state, final=final, **fields)
        try:
            _atomic_json(self.output_root / CHECKPOINT_COLLECTOR_STATUS, payload)
        except Exception as exc:  # pragma: no cover - disk failure is environment-specific
            # The checkpoint scan must never kill the model supervisor because
            # a status receipt could not be written.  Keep the in-memory error
            # so a later successful status write exposes it.
            self._error_count += 1
            self._last_error = f"status_write:{type(exc).__name__}: {exc}"

    @staticmethod
    def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
        published = [item for item in results if item.get("status") == "complete"]
        complete = [
            item
            for item in published
            if isinstance(item.get("payload"), Mapping)
            and item["payload"].get("task_status") == "complete"
        ]
        partial = [
            item
            for item in published
            if isinstance(item.get("payload"), Mapping)
            and item["payload"].get("task_status") == "partial"
        ]
        not_ready = [item for item in results if item.get("status") == "not_ready"]
        errors = [item for item in results if item.get("status") == "error"]
        reasons: dict[str, int] = {}
        for item in not_ready:
            reason = item.get("reason", "unknown")
            key = reason if isinstance(reason, str) and reason else "unknown"
            reasons[key] = reasons.get(key, 0) + 1
        return {
            "registered_jobs": len(results),
            "published_jobs": len(published),
            "complete_jobs": len(complete),
            "partial_jobs": len(partial),
            "not_ready_jobs": len(not_ready),
            "error_jobs": len(errors),
            "not_ready_reasons": reasons,
            "job_errors": [
                {
                    "job_root": item.get("job_root"),
                    "identity": item.get("identity"),
                    "reason": item.get("reason"),
                }
                for item in errors
            ],
            "last_checkpoint_jobs": sum(
                1 for item in not_ready if isinstance(item.get("last_checkpoint_path"), str)
            ),
        }

    def scan(self, *, final: bool = False) -> dict[str, Any]:
        """Run one scan, preserving prior immutable checkpoints on failures."""

        self._scan_count += 1
        if self.jobs_root.is_symlink():
            self._error_count += 1
            self._last_error = f"jobs root may not be a symlink: {self.jobs_root}"
            summary = {
                "registered_jobs": 0,
                "published_jobs": 0,
                "complete_jobs": 0,
                "partial_jobs": 0,
                "not_ready_jobs": 0,
                "error_jobs": 0,
                "not_ready_reasons": {},
                "job_errors": [],
                "last_checkpoint_jobs": 0,
            }
            self._publish_status("error", final=final, **summary)
            return summary
        if not self.jobs_root.exists():
            summary = {
                "registered_jobs": 0,
                "published_jobs": 0,
                "complete_jobs": 0,
                "partial_jobs": 0,
                "not_ready_jobs": 0,
                "error_jobs": 0,
                "not_ready_reasons": {"jobs_root_missing": 1},
                "job_errors": [],
                "last_checkpoint_jobs": 0,
            }
            self._publish_status("final_incomplete" if final else "waiting_for_jobs", final=final, **summary)
            return summary
        if not self.jobs_root.is_dir():
            self._error_count += 1
            self._last_error = f"jobs root is not a directory: {self.jobs_root}"
            summary = {
                "registered_jobs": 0,
                "published_jobs": 0,
                "complete_jobs": 0,
                "partial_jobs": 0,
                "not_ready_jobs": 0,
                "error_jobs": 0,
                "not_ready_reasons": {},
                "job_errors": [],
                "last_checkpoint_jobs": 0,
            }
            self._publish_status("error", final=final, **summary)
            return summary
        try:
            results = self.aggregate(self.jobs_root)
        except (FileNotFoundError, NotADirectoryError) as exc:
            # A job directory can be created or removed concurrently with the
            # first scan.  Treat a vanished startup tree as normal; a final
            # scan still records that the output was incomplete.
            if not self.jobs_root.exists():
                summary = {
                    "registered_jobs": 0,
                    "published_jobs": 0,
                    "complete_jobs": 0,
                    "partial_jobs": 0,
                    "not_ready_jobs": 0,
                    "error_jobs": 0,
                    "not_ready_reasons": {"jobs_root_missing": 1},
                    "job_errors": [],
                    "last_checkpoint_jobs": 0,
                }
                self._publish_status(
                    "final_incomplete" if final else "waiting_for_jobs", final=final, **summary
                )
                return summary
            self._error_count += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            summary = {
                "registered_jobs": 0,
                "published_jobs": 0,
                "complete_jobs": 0,
                "partial_jobs": 0,
                "not_ready_jobs": 0,
                "error_jobs": 0,
                "not_ready_reasons": {},
                "job_errors": [],
                "last_checkpoint_jobs": 0,
            }
            self._publish_status("error", final=final, **summary)
            return summary
        except Exception as exc:
            # TailCheckpointError and all unexpected aggregator errors are
            # genuine integrity/observation failures.  The aggregator itself
            # leaves last-good immutable files untouched; this receipt makes
            # the failure visible without failing the model run.
            self._error_count += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            summary = {
                "registered_jobs": 0,
                "published_jobs": 0,
                "complete_jobs": 0,
                "partial_jobs": 0,
                "not_ready_jobs": 0,
                "error_jobs": 0,
                "not_ready_reasons": {},
                "job_errors": [],
                "last_checkpoint_jobs": 0,
            }
            self._publish_status("error", final=final, **summary)
            return summary

        summary = self._summary(results)
        if summary["error_jobs"] == 0:
            self._last_good_scan = dict(summary)
        if final:
            state = (
                "final"
                if summary["registered_jobs"] > 0
                and summary["complete_jobs"] == summary["registered_jobs"]
                and summary["error_jobs"] == 0
                else "final_incomplete"
            )
        elif summary["error_jobs"]:
            state = "error"
        elif summary["registered_jobs"]:
            state = "running"
        else:
            state = "waiting_for_jobs"
        self._publish_status(state, final=final, **summary)
        return summary

    def _run(self) -> None:
        self.scan()
        while not self._stop.wait(self.interval_seconds):
            self.scan()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("checkpoint collector already started")
        self._publish_status("starting", final=False)
        self._thread = threading.Thread(
            target=self._run,
            name=f"owned-tail-checkpoints-{self.run_id}",
            daemon=False,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self) -> None:
        thread = self._thread
        if thread is not None:
            thread.join()


def _install_signal_handlers() -> tuple[dict[int, Any], dict[str, bool]]:
    previous: dict[int, Any] = {}
    state = {"interrupted": False}

    def stop(signum: int, _frame: Any) -> None:
        # Do not interrupt the supervisor's cleanup a second time.  A second
        # SIGTERM must not strand a wrapper/container that the first signal
        # already asked SharedServerSupervisor to clean up.
        if state["interrupted"]:
            return
        state["interrupted"] = True
        raise TailQueueInterrupted(f"received signal {signal.Signals(signum).name}")

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, stop)
    return previous, state


def _restore_signal_handlers(previous: Mapping[int, Any]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def _lifecycle_markers(output: Path) -> set[str]:
    return {
        name
        for name in ("STARTED", "TERMINAL", "COMPLETED", "FAILED")
        if (output / name).exists() or (output / f"{name}.json").exists()
    }


def _publish_failure(
    output: Path,
    run_id: str,
    expected_manifest_sha256: str,
    exc: BaseException,
) -> bool:
    """Publish one failure terminal, without overwriting another attempt.

    This is called only while this invocation holds ``RUN.lock``.  It still
    checks terminal markers because a partial receipt write or an unexpected
    peer handoff must never be repaired by overwriting evidence.
    """

    if output.is_symlink():
        return False
    markers = _lifecycle_markers(output)
    if {"COMPLETED", "FAILED", "TERMINAL"} & markers:
        return False
    finished = time.time()
    failed = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "failed",
        "manifest_sha256": expected_manifest_sha256,
        "finished_unix": finished,
        "error": f"{type(exc).__name__}: {exc}",
    }
    _atomic_json(output / "FAILED.json", failed)
    _atomic_text(output / "FAILED", str(finished))
    _atomic_json(output / "TERMINAL.json", failed)
    _atomic_text(output / "TERMINAL", str(finished))
    return True


def run_tail(
    bundle: Path,
    expected_manifest_sha256: str,
    *,
    output_override: Path | None = None,
    entrypoint_path: Path | None = Path(__file__),
    build_supervisor: Callable[..., Any] | None = None,
    gpu_query: Callable[[], str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 5.0,
) -> dict[str, Any]:
    """Run one frozen tail under a lock and return its lifecycle receipt."""

    initial = validate_bundle(
        bundle,
        expected_manifest_sha256,
        output_override=output_override,
        entrypoint_path=entrypoint_path,
        build_supervisor=build_supervisor,
    )
    bundle = Path(initial["bundle"])
    output = Path(initial["output"])
    run_id = str(initial["run_id"])
    tail_plan = _load_json(bundle / "TAIL_PLAN.json", "TAIL_PLAN.json")
    generation_plans = _load_json(bundle / "GENERATION_PLANS.json", "GENERATION_PLANS.json")
    predecessor = predecessor_spec(_load_json(bundle / "PLAN.json", "PLAN.json"), bundle)
    previous_handlers, _signal_state = _install_signal_handlers()
    lock_acquired = False
    attempt_active = False
    collector: TailCheckpointCollector | None = None
    try:
        try:
            with _run_lock(output):
                lock_acquired = True
                markers = _lifecycle_markers(output)
                if markers:
                    raise TailQueueError(
                        "refusing to restart an output with lifecycle markers: "
                        f"{sorted(markers)}"
                    )
                # From this point onward this invocation owns a fresh output
                # attempt and may publish its own failure terminal.  A
                # restart refusal above must remain read-only.
                attempt_active = True
                _write_status(output, run_id, "queued", manifest_sha256=expected_manifest_sha256)
                wait_for_predecessor(
                    predecessor, output, run_id, sleep=sleep, poll_seconds=poll_seconds
                )
                wait_for_empty_gpu(output, run_id, query=gpu_query, sleep=sleep, poll_seconds=poll_seconds)
                latest = validate_bundle(
                    bundle,
                    expected_manifest_sha256,
                    output_override=output,
                    build_supervisor=build_supervisor,
                )
                if latest["manifest"]["sha256"] != initial["manifest"]["sha256"]:
                    raise TailQueueError("bundle manifest changed while waiting to run")
                started = time.time()
                _atomic_json(
                    output / "STARTED.json",
                    {
                        "schema": SCHEMA,
                        "run_id": run_id,
                        "started_unix": started,
                        "manifest_sha256": expected_manifest_sha256,
                    },
                )
                _atomic_text(output / "STARTED", str(started))
                _write_status(output, run_id, "running", started_unix=started)
                if build_supervisor is None:
                    _prepare_bundle_imports(bundle)
                    from scripts.opencode_owned_tail_runtime import build_owned_tail_supervisor

                    build_supervisor = build_owned_tail_supervisor
                supervisor = build_supervisor(
                    tail_plan=tail_plan,
                    generation_plans=generation_plans,
                    server_spec_path=bundle / "SERVER_SPEC.json",
                    bundle=bundle,
                    output_root=output,
                )
                # Start only after RUN.lock is held and this attempt has
                # published its own running marker.  Before that point a
                # collector could mutate a peer's output tree.  Startup
                # scans intentionally tolerate the jobs directory not yet
                # existing; the supervisor registers jobs as it admits them.
                collector = TailCheckpointCollector(
                    output,
                    run_id,
                    interval_seconds=poll_seconds,
                )
                collector.start()
                try:
                    result = _result_dict(supervisor.run())
                finally:
                    # The collector is read-only with respect to model
                    # execution, but it owns a non-daemon thread.  Always
                    # stop and join it before publishing the run terminal,
                    # including signal/interruption and supervisor failure.
                    collector.stop()
                    collector.join()
                    # Capture a final coherent pair after all supervisor
                    # writes have drained.  Aggregator errors remain in the
                    # status receipt and never replace a last-good checkpoint.
                    collector.scan(final=True)
                status = result.get("status")
                terminal = {
                    "schema": SCHEMA,
                    "run_id": run_id,
                    "status": "completed" if status == "completed" else "failed",
                    "manifest_sha256": expected_manifest_sha256,
                    "started_unix": started,
                    "finished_unix": time.time(),
                    "supervisor_result": result,
                }
                if status == "completed":
                    _atomic_json(output / "COMPLETED.json", terminal)
                    _atomic_text(output / "COMPLETED", str(terminal["finished_unix"]))
                else:
                    _atomic_json(output / "FAILED.json", terminal)
                    _atomic_text(output / "FAILED", str(terminal["finished_unix"]))
                _atomic_json(output / "TERMINAL.json", terminal)
                _atomic_text(output / "TERMINAL", str(terminal["finished_unix"]))
                return terminal
        except TailQueueInterrupted as exc:
            if lock_acquired and attempt_active:
                _publish_failure(output, run_id, expected_manifest_sha256, exc)
            raise TailQueueError(str(exc)) from exc
        except Exception as exc:
            # Only the invocation that acquired RUN.lock may publish failure
            # receipts.  In particular, lock contention and restart refusal
            # must not overwrite a peer's active or completed run.
            if lock_acquired and attempt_active:
                _publish_failure(output, run_id, expected_manifest_sha256, exc)
            raise
    finally:
        _restore_signal_handlers(previous_handlers)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("validate", "run"), default="validate")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.mode == "validate":
            result = validate_bundle(
                args.bundle,
                args.expected_manifest_sha256,
                output_override=args.output,
                entrypoint_path=Path(__file__),
            )
        else:
            result = run_tail(
                args.bundle,
                args.expected_manifest_sha256,
                output_override=args.output,
            )
    except (TailQueueError, ValueError, OSError) as exc:
        print(f"owned tail failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") in {"completed", "validated"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
