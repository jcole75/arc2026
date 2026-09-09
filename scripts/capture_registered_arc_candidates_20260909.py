#!/usr/bin/env python3
"""Host-only capture for one registered ARC run and one fixed stage.

The runner consumes a pinned JSON configuration for a prepared control or
treatment arm.  It waits for an explicit local ``STARTED`` timestamp, scans
the configured remote scratch/records paths through the existing read-only
scan source, executes only immutable label-free source snapshots through the
existing worker, and publishes immutable top-two prediction checkpoints.  A
local ``TERMINAL`` timestamp requests one final scan before the process exits.

This module does not launch a model, write to the remote host, open solutions,
score candidates, or select work using query results.  Missing remote records
are represented as unknown scan metadata and never imply that the run is
active or terminal.  The two native-compaction arms use separate output roots
and configs, so the runner has no arm-specific or historical path constants.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any


try:
    from scripts import capture_opencode_rlm_early_sources as capture_source
    from scripts.opencode_early_answer_worker import (
        WorkerConfig,
        publish_immutable,
        run_queued_request,
    )
    from scripts.opencode_early_snapshot_queue import (
        create_task_sink,
        iter_complete_requests,
        sanitize_task,
    )
    from scripts.opencode_early_submission import publish_submission
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    import capture_opencode_rlm_early_sources as capture_source
    from opencode_early_answer_worker import WorkerConfig, publish_immutable, run_queued_request
    from opencode_early_snapshot_queue import create_task_sink, iter_complete_requests, sanitize_task
    from opencode_early_submission import publish_submission


CONFIG_SCHEMA = "opencode-registered-arc-capture-config-v1"
EXECUTION_SCHEMA = "opencode-registered-arc-capture-execution-v1"
STATUS_SCHEMA = "opencode-registered-arc-capture-status-v1"
SCAN_SCHEMA = "opencode-registered-arc-capture-scan-v1"
STAGE = "text"
EXECUTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TASK_ID_RE = re.compile(r"^[0-9a-f]{8}$")
TASK_COUNT = 15
DEFAULT_EXECUTION_ID = "v1"
DEFAULT_POLL_SECONDS = 45.0
SSH_TIMEOUT_SECONDS = 50.0
APPROVED_STORAGE_ROOT = Path("/media/jcole75/8T")


class CaptureError(RuntimeError):
    """A pinned capture contract or immutable capture operation failed."""


@dataclass(frozen=True)
class CaptureConfig:
    schema_version: str
    run_id: str
    stage: str
    plan_path: Path
    plan_sha256: str
    challenges_path: Path
    challenge_sha256: str
    archive_root: Path
    remote_scratch_root: str
    remote_records_path: str
    start_marker: Path
    terminal_marker: Path
    output_root: Path
    ssh_host: str
    ssh_key: Path
    execution_id: str
    poll_seconds: float
    teacher_seconds: float
    config_path: Path
    config_sha256: str


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise CaptureError("value is not finite JSON") from exc


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _utc(unix: float) -> str:
    return datetime.fromtimestamp(float(unix), timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _regular_file(path: Path, label: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise CaptureError(f"{label} must be an existing regular file: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise CaptureError(f"{label} has a symlinked parent: {path}")
    return path.resolve()


def _future_file(path: Path, label: str) -> Path:
    if not path.is_absolute() or path.is_symlink():
        raise CaptureError(f"{label} must be an absolute non-symlink path: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise CaptureError(f"{label} has a symlinked parent: {path}")
    return path.resolve(strict=False)


def _safe_directory(path: Path, label: str, *, create: bool) -> Path:
    if not path.is_absolute() or path.is_symlink():
        raise CaptureError(f"{label} must be an absolute non-symlink directory: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise CaptureError(f"{label} has a symlinked parent: {path}")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise CaptureError(f"{label} is not a real directory: {path}")
    return path.resolve()


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise CaptureError(f"{label} must be a non-empty string")
    return value


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise CaptureError(f"{label} must be a lowercase SHA-256 hash")
    return value


def _finite_nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CaptureError(f"{label} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise CaptureError(f"{label} must be a finite non-negative number")
    return result


def _absolute_remote_path(value: Any, label: str) -> str:
    text = _text(value, label)
    path = Path(text)
    if not path.is_absolute() or ".." in path.parts:
        raise CaptureError(f"{label} must be an absolute remote path without traversal")
    return text


def _assert_storage(path: Path, label: str, approved_root: Path) -> Path:
    resolved = path.resolve(strict=False)
    root = approved_root.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise CaptureError(f"{label} must be on approved storage {root}: {path}")
    return resolved


def _validate_plan_and_panel(config: CaptureConfig) -> None:  # noqa: PLR0912
    plan_raw = config.plan_path.read_bytes()
    if _sha_bytes(plan_raw) != config.plan_sha256:
        raise CaptureError("pinned plan hash mismatch")
    plan = json.loads(plan_raw.decode("utf-8"))
    if not isinstance(plan, Mapping) or plan.get("run_id") != config.run_id:
        raise CaptureError("pinned plan run_id mismatch")
    if plan.get("challenge_sha256") not in (None, config.challenge_sha256):
        raise CaptureError("pinned plan challenge hash mismatch")
    if plan.get("task_count") not in (None, TASK_COUNT):
        raise CaptureError("pinned plan is not the required 15-task panel")
    declared_task_ids = plan.get("task_ids")
    if declared_task_ids is not None and (
        not isinstance(declared_task_ids, list)
        or len(declared_task_ids) != TASK_COUNT
        or any(not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id)
               for task_id in declared_task_ids)
        or len(set(declared_task_ids)) != TASK_COUNT
    ):
        raise CaptureError("pinned plan task_ids are not a unique 15-task panel")
    for key in ("query_solution_file_read", "query_labels_read", "solutions_read"):
        if key in plan and plan.get(key) is not False:
            raise CaptureError(f"pinned plan enables forbidden label access: {key}")

    challenges_raw = config.challenges_path.read_bytes()
    if _sha_bytes(challenges_raw) != config.challenge_sha256:
        raise CaptureError("pinned challenge hash mismatch")
    challenges = json.loads(challenges_raw.decode("utf-8"))
    if not isinstance(challenges, dict) or len(challenges) != TASK_COUNT:
        raise CaptureError("pinned challenge panel must contain exactly 15 tasks")
    if declared_task_ids is not None and set(declared_task_ids) != set(challenges):
        raise CaptureError("pinned plan task_ids differ from challenge panel")
    for task_id, task in challenges.items():
        if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
            raise CaptureError("pinned challenge panel contains an invalid task ID")
        try:
            sanitize_task(task)
        except (ValueError, TypeError) as exc:
            raise CaptureError(f"pinned challenge panel is not label-safe for {task_id}") from exc


def load_config(path: Path, *, approved_storage_root: Path = APPROVED_STORAGE_ROOT) -> CaptureConfig:
    """Load and verify a complete arm config before creating output files."""
    config_path = _regular_file(Path(path), "capture config")
    raw = config_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema_version", CONFIG_SCHEMA) != CONFIG_SCHEMA:
        raise CaptureError("unsupported capture config schema")
    run_id = _text(payload.get("run_id"), "run_id")
    if not RUN_ID_RE.fullmatch(run_id):
        raise CaptureError("run_id contains unsafe characters")
    stage = _text(payload.get("stage"), "stage")
    if stage != STAGE:
        raise CaptureError(f"capture stage must be {STAGE!r}")
    execution_id = _text(payload.get("execution_id", DEFAULT_EXECUTION_ID), "execution_id")
    if not EXECUTION_ID_RE.fullmatch(execution_id):
        raise CaptureError("execution_id contains unsafe characters")
    archive_root = _assert_storage(
        Path(_text(payload.get("archive_root"), "archive_root")).expanduser(),
        "archive_root", approved_storage_root,
    )
    output_root = _assert_storage(
        Path(_text(payload.get("output_root"), "output_root")).expanduser(),
        "output_root", approved_storage_root,
    )
    if output_root == archive_root or output_root in archive_root.parents or archive_root in output_root.parents:
        raise CaptureError("output_root and archive_root must be separate roots")
    plan_path = _regular_file(Path(_text(payload.get("plan_path"), "plan_path")).expanduser(), "plan_path")
    challenges_path = _regular_file(
        Path(_text(payload.get("challenges_path"), "challenges_path")).expanduser(),
        "challenges_path",
    )
    start_marker = _future_file(Path(_text(payload.get("start_marker"), "start_marker")).expanduser(), "start_marker")
    terminal_marker = _future_file(
        Path(_text(payload.get("terminal_marker"), "terminal_marker")).expanduser(), "terminal_marker",
    )
    ssh_key = _regular_file(Path(_text(payload.get("ssh_key"), "ssh_key")).expanduser(), "ssh_key")
    ssh_host = _text(payload.get("ssh_host"), "ssh_host")
    if any(char.isspace() for char in ssh_host) or "\x00" in ssh_host:
        raise CaptureError("ssh_host contains whitespace or NUL")
    plan_sha256 = _sha(payload.get("plan_sha256"), "plan_sha256")
    challenge_sha256 = _sha(payload.get("challenge_sha256"), "challenge_sha256")
    poll_seconds = _finite_nonnegative(payload.get("poll_seconds", DEFAULT_POLL_SECONDS), "poll_seconds")
    if poll_seconds <= 0:
        raise CaptureError("poll_seconds must be positive")
    teacher_seconds = _finite_nonnegative(payload.get("teacher_seconds", 0), "teacher_seconds")
    if teacher_seconds != 0:
        raise CaptureError("registered native-compaction capture must charge zero teacher seconds")
    config = CaptureConfig(
        schema_version=CONFIG_SCHEMA,
        run_id=run_id,
        stage=stage,
        plan_path=plan_path,
        plan_sha256=plan_sha256,
        challenges_path=challenges_path,
        challenge_sha256=challenge_sha256,
        archive_root=archive_root,
        remote_scratch_root=_absolute_remote_path(payload.get("remote_scratch_root"), "remote_scratch_root"),
        remote_records_path=_absolute_remote_path(payload.get("remote_records_path"), "remote_records_path"),
        start_marker=start_marker,
        terminal_marker=terminal_marker,
        output_root=output_root,
        ssh_host=ssh_host,
        ssh_key=ssh_key,
        execution_id=execution_id,
        poll_seconds=poll_seconds,
        teacher_seconds=teacher_seconds,
        config_path=config_path,
        config_sha256=_sha_bytes(raw),
    )
    _validate_plan_and_panel(config)
    return config


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory = os.open(path.parent, os.O_RDONLY)
        except OSError:
            directory = None
        if directory is not None:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()


def _paths(config: CaptureConfig) -> dict[str, Path]:
    execution = config.output_root / "executions" / config.execution_id
    return {
        "execution": execution,
        "queue": execution / "source_queue",
        "worker": execution / "worker",
        "predictions": execution / "predictions",
        "status": config.output_root / "STATUS.json",
        "latest": execution / "LATEST.json",
    }


def _implementation_sha256() -> dict[str, str]:
    names = (
        Path(__file__).name,
        "capture_opencode_rlm_early_sources.py",
        "opencode_early_answer_worker.py",
        "opencode_early_snapshot_queue.py",
        "opencode_early_submission.py",
        "opencode_early_candidate_selection.py",
    )
    return {name: _sha_file(Path(__file__).with_name(name)) for name in names}


def _execution_binding(config: CaptureConfig, worker_config: WorkerConfig) -> dict[str, Any]:
    return {
        "schema_version": EXECUTION_SCHEMA,
        "run_id": config.run_id,
        "stage": config.stage,
        "execution_id": config.execution_id,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "plan_path": str(config.plan_path),
        "plan_sha256": config.plan_sha256,
        "challenges_path": str(config.challenges_path),
        "challenge_sha256": config.challenge_sha256,
        "archive_root": str(config.archive_root),
        "output_root": str(config.output_root),
        "remote_scratch_root": config.remote_scratch_root,
        "remote_records_path": config.remote_records_path,
        "start_marker": str(config.start_marker),
        "terminal_marker": str(config.terminal_marker),
        "ssh_host": config.ssh_host,
        "ssh_key_path": str(config.ssh_key),
        "teacher_seconds_charged_separately": config.teacher_seconds,
        "worker_config": asdict(worker_config),
        "implementation_sha256": _implementation_sha256(),
        "task_count": TASK_COUNT,
        "query_labels_read": False,
        "remote_writes": False,
        "scoring_performed": False,
        "model_feedback_sent": False,
    }


def _prepare(config: CaptureConfig, worker_config: WorkerConfig) -> dict[str, Path]:
    # The generation archive is frozen evidence.  Validate it, but never
    # create or write inside it; host capture artifacts belong under output_root.
    _safe_directory(config.archive_root, "archive_root", create=False)
    _safe_directory(config.output_root, "output_root", create=True)
    paths = _paths(config)
    paths["execution"].mkdir(parents=True, exist_ok=True)
    if paths["execution"].is_symlink():
        raise CaptureError("execution root is a symlink")
    publish_immutable(
        paths["execution"] / "EXECUTION.json",
        _json_bytes(_execution_binding(config, worker_config)),
    )
    return paths


@contextmanager
def _single_watcher_lock(path: Path):
    """Allow only one host watcher to own an execution output root."""
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise CaptureError("watcher lock path contains a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = path.open("a+")
    except OSError as exc:
        raise CaptureError(f"cannot open watcher lock: {path}") from exc
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise CaptureError("another host watcher already owns this execution") from exc
            raise CaptureError(f"cannot acquire watcher lock: {path}") from exc
        yield handle
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _verify_binding(config: CaptureConfig, paths: Mapping[str, Path], worker_config: WorkerConfig) -> None:
    """Fail closed if config, frozen inputs, or implementation changed mid-run."""
    if _sha_file(config.config_path) != config.config_sha256:
        raise CaptureError("capture config changed after execution binding")
    if _sha_file(config.plan_path) != config.plan_sha256:
        raise CaptureError("pinned plan changed after execution binding")
    if _sha_file(config.challenges_path) != config.challenge_sha256:
        raise CaptureError("pinned challenge panel changed after execution binding")
    binding_path = paths["execution"] / "EXECUTION.json"
    if binding_path.is_symlink() or not binding_path.is_file():
        raise CaptureError("execution binding is missing or not a regular file")
    try:
        bound = json.loads(binding_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CaptureError("execution binding is unreadable") from exc
    expected = _execution_binding(config, worker_config)
    if bound != expected:
        raise CaptureError("execution binding differs from current config or implementation")


def _marker_time(path: Path, label: str) -> float | None:
    if path.is_symlink():
        raise CaptureError(f"{label} marker is not a regular file")
    if not path.exists():
        return None
    if not path.is_file():
        raise CaptureError(f"{label} marker is not a regular file")
    raw = path.read_text(encoding="utf-8").strip()
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"{label} marker is not a timestamp") from exc
    if not math.isfinite(value) or value < 0:
        raise CaptureError(f"{label} marker timestamp is invalid")
    return value


def _load_challenges(config: CaptureConfig) -> dict[str, Any]:
    value = json.loads(config.challenges_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or len(value) != TASK_COUNT:
        raise CaptureError("challenge panel is not the fixed 15-task mapping")
    return value


def _known_hashes(queue_root: Path, task_ids: list[str]) -> dict[str, list[str]]:
    known = {task_id: [] for task_id in task_ids}
    for saved in iter_complete_requests(queue_root):
        request = saved.get("request")
        if not isinstance(request, Mapping) or request.get("task_id") not in known:
            raise CaptureError("queued request is outside the pinned 15-task panel")
        source_sha = request.get("source_sha256")
        if not isinstance(source_sha, str) or not SHA256_RE.fullmatch(source_sha):
            raise CaptureError("queued request source hash is invalid")
        known[request["task_id"]].append(source_sha)
    return known


def _remote_scan(
    config: CaptureConfig,
    task_ids: list[str],
    known_hashes: Mapping[str, list[str]],
    expected_query_counts: Mapping[str, int],
) -> dict[str, Any]:
    request = {
        "scratch_root": config.remote_scratch_root,
        "records_path": config.remote_records_path,
        "task_ids": task_ids,
        "known_hashes": {key: sorted(set(value)) for key, value in known_hashes.items()},
        "expected_query_counts": dict(expected_query_counts),
        "max_source_bytes": capture_source.MAX_SOURCE_BYTES,
    }
    encoded = base64.b64encode(_json_bytes(request)).decode("ascii")
    source = capture_source._REMOTE_SCAN_SOURCE.replace("__PAYLOAD__", encoded)
    command = [
        "ssh", "-i", str(config.ssh_key), "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10", config.ssh_host,
        "sudo", "-n", "python3", "-",
    ]
    try:
        completed = subprocess.run(
            command, input=source, text=True, capture_output=True,
            timeout=SSH_TIMEOUT_SECONDS, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CaptureError(f"remote source scan invocation failed: {type(exc).__name__}") from exc
    if completed.returncode:
        raise CaptureError(f"remote source scan failed: {completed.stderr[-500:]}".strip())
    try:
        response = json.loads(completed.stdout)
    except (ValueError, TypeError) as exc:
        raise CaptureError("remote source scan returned invalid JSON") from exc
    if not isinstance(response, Mapping) or response.get("ok") is not True:
        detail = response.get("error") if isinstance(response, Mapping) else "invalid response"
        raise CaptureError(f"remote source scan failed: {detail}")
    candidates = response.get("candidates")
    if not isinstance(candidates, list):
        raise CaptureError("remote source scan candidates are not a list")
    return dict(response)


def _candidate_source(item: Mapping[str, Any]) -> tuple[str, bytes | None]:
    task_id = item.get("task_id")
    source_sha = item.get("source_sha256")
    if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
        raise CaptureError("remote source scan returned an invalid task ID")
    if not isinstance(source_sha, str) or not SHA256_RE.fullmatch(source_sha):
        raise CaptureError("remote source scan returned an invalid source hash")
    encoded = item.get("source_b64")
    if encoded is None:
        return source_sha, None
    if not isinstance(encoded, str) or not encoded:
        raise CaptureError("remote source scan returned an empty source payload")
    try:
        source = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise CaptureError("remote source scan returned invalid source bytes") from exc
    if not source or _sha_bytes(source) != source_sha:
        raise CaptureError("remote source scan source hash mismatch")
    if len(source) > capture_source.MAX_SOURCE_BYTES:
        raise CaptureError("remote source exceeds the capture source bound")
    return source_sha, source


def _sink_for(
    config: CaptureConfig,
    paths: Mapping[str, Path],
    challenges: Mapping[str, Any],
    task_id: str,
) -> Callable[[bytes, Mapping[str, Any]], dict[str, Any]]:
    return create_task_sink(
        queue_root=paths["queue"], task_id=task_id, task=challenges[task_id],
        challenge_path=config.challenges_path, challenge_sha256=config.challenge_sha256,
        provenance_path=config.plan_path, provenance_sha256=config.plan_sha256,
        provenance={
            "run_id": config.run_id,
            "stage": config.stage,
            "execution_id": config.execution_id,
            "capture_mode": "registered_host_only",
            "query_data_policy": "inputs_only",
            "remote_write_policy": "none",
        },
        run_id=config.run_id,
        max_source_bytes=capture_source.MAX_SOURCE_BYTES,
    )


def _capture_pass(
    config: CaptureConfig,
    paths: Mapping[str, Path],
    challenges: Mapping[str, Any],
    started_unix: float,
    *,
    scan_fn: Callable[..., dict[str, Any]] | None = None,
    now_fn: Callable[[], float] = time.time,
    worker_config: WorkerConfig | None = None,
) -> dict[str, Any]:
    worker_config = worker_config or WorkerConfig()
    task_ids = sorted(challenges)
    known = _known_hashes(paths["queue"], task_ids)
    expected = {task_id: len(challenges[task_id]["test"]) for task_id in task_ids}
    scanner = _remote_scan if scan_fn is None else scan_fn
    response = scanner(config, task_ids, known, expected)
    candidates = response.get("candidates") if isinstance(response, Mapping) else None
    if not isinstance(candidates, list):
        raise CaptureError("scan result candidates are not a list")
    sinks: dict[str, Callable[..., dict[str, Any]]] = {}
    new_sources = 0
    source_count = 0
    for item in candidates:
        if not isinstance(item, Mapping):
            raise CaptureError("remote source scan candidate is not an object")
        task_id = item.get("task_id")
        if task_id not in challenges:
            raise CaptureError("remote source scan returned a task outside the pinned panel")
        source_sha, source = _candidate_source(item)
        source_count += 1
        if source is None:
            if source_sha not in known.get(task_id, []):
                raise CaptureError("remote omitted bytes for an unknown source")
            continue
        metadata = item.get("remote_records_metadata")
        if not isinstance(metadata, Mapping):
            metadata = {}
        terminal = metadata.get("terminal") if isinstance(metadata.get("terminal"), bool) else None
        activity = metadata.get("status") if isinstance(metadata.get("status"), str) else "unknown"
        remote_observed = item.get("remote_observed_unix")
        event = {
            "observed_unix": now_fn(),
            "remote_observed_unix": remote_observed if isinstance(remote_observed, (int, float)) else None,
            "source_sha256": source_sha,
            "source_bytes": len(source),
            "lifecycle_evidence": "read_only_remote_source_scan",
            "stage_returned_at_observation": None,
            "remote_task_terminal_at_observation": terminal,
            "remote_task_activity": activity,
        }
        sink = sinks.get(task_id)
        if sink is None:
            sink = _sink_for(config, paths, challenges, task_id)
            sinks[task_id] = sink
        result = sink(source, event)
        if result.get("status") == "queued":
            new_sources += 1

    worker_rows: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    for saved in iter_complete_requests(paths["queue"]):
        request = saved.get("request")
        if not isinstance(request, Mapping) or request.get("task_id") not in challenges:
            raise CaptureError("queued request is outside the pinned panel")
        request_path = paths["queue"] / saved["paths"]["request"]
        result = run_queued_request(request_path, paths["worker"], worker_config)
        worker_rows.append({
            "task_id": request["task_id"],
            "source_sha256": request["source_sha256"],
            "status": result.get("status"),
            "candidate_id": result.get("candidate_id"),
            "failure_kind": result.get("failure_kind"),
            "error": result.get("error"),
        })
        if result.get("candidate_published") or result.get("status") == "published":
            checkpoints.append(publish_submission(
                worker_root=paths["worker"], output_root=paths["predictions"],
                challenges_path=config.challenges_path, run_id=config.run_id,
                run_started_unix=started_unix,
            ))
    receipt = publish_submission(
        worker_root=paths["worker"], output_root=paths["predictions"],
        challenges_path=config.challenges_path, run_id=config.run_id,
        run_started_unix=started_unix,
    )
    observed = now_fn()
    summary = {
        "schema_version": SCAN_SCHEMA,
        "run_id": config.run_id,
        "stage": config.stage,
        "execution_id": config.execution_id,
        "observed_unix": observed,
        "tasks_scanned": TASK_COUNT,
        "source_count": source_count,
        "new_source_count": new_sources,
        "worker_results": worker_rows,
        "prediction_receipt": receipt,
        "published_checkpoints": checkpoints,
        "infrastructure_failures": sum(row.get("failure_kind") == "infrastructure_error" for row in worker_rows),
        "execution_valid": all(row.get("failure_kind") in {None, "candidate_rejection"} for row in worker_rows),
        "teacher_seconds_charged_separately": config.teacher_seconds,
        "query_labels_read": False,
        "remote_writes": False,
        "scoring_performed": False,
        "model_feedback_sent": False,
        "frozen_submission_modified": False,
        "timestamp_basis": "host_observed_durable_submission",
    }
    scan_path = paths["execution"] / "scans" / f"{time.time_ns()}.json"
    _atomic_json(scan_path, summary)
    _atomic_json(paths["latest"], summary)
    return summary


def _status(config: CaptureConfig, state: str, *, started_unix: float | None,
            terminal_unix: float | None, scan_count: int, final_scan: bool,
            error: str | None = None) -> dict[str, Any]:
    now = time.time()
    return {
        "schema_version": STATUS_SCHEMA,
        "run_id": config.run_id,
        "stage": config.stage,
        "execution_id": config.execution_id,
        "state": state,
        "generated_unix": now,
        "started_unix": started_unix,
        "terminal_unix": terminal_unix,
        "scan_count": scan_count,
        "final_scan": final_scan,
        "teacher_seconds_charged_separately": config.teacher_seconds,
        "query_labels_read": False,
        "remote_writes": False,
        "scoring_performed": False,
        "error": error,
    }


def run(
    config: CaptureConfig,
    *,
    once: bool = False,
    scan_fn: Callable[..., dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
    worker_config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Run one registered host capture until explicit terminal evidence."""
    worker_config = worker_config or WorkerConfig()
    paths = _paths(config)
    with _single_watcher_lock(paths["execution"] / "CAPTURE.lock"):
        paths = _prepare(config, worker_config)
        challenges = _load_challenges(config)
        started_unix: float | None = None
        terminal_unix: float | None = None
        scan_count = 0
        while started_unix is None:
            _verify_binding(config, paths, worker_config)
            started_unix = _marker_time(config.start_marker, "STARTED")
            if started_unix is None:
                _atomic_json(paths["status"], _status(
                    config, "waiting_for_started", started_unix=None, terminal_unix=None,
                    scan_count=scan_count, final_scan=False,
                ))
                if once:
                    return _status(config, "waiting_for_started", started_unix=None,
                                   terminal_unix=None, scan_count=scan_count, final_scan=False)
                sleep_fn(config.poll_seconds)
        if started_unix > now_fn():
            raise CaptureError("STARTED timestamp is in the future")
        while True:
            _verify_binding(config, paths, worker_config)
            terminal_before = _marker_time(config.terminal_marker, "TERMINAL")
            if terminal_before is not None and terminal_before < started_unix:
                raise CaptureError("TERMINAL timestamp precedes STARTED")
            try:
                summary = _capture_pass(
                    config, paths, challenges, started_unix,
                    scan_fn=scan_fn, now_fn=now_fn, worker_config=worker_config,
                )
            except Exception as exc:
                _atomic_json(paths["status"], _status(
                    config, "capture_error", started_unix=started_unix,
                    terminal_unix=terminal_before, scan_count=scan_count,
                    final_scan=False, error=f"{type(exc).__name__}: {exc}",
                ))
                if terminal_before is not None:
                    raise
                if once:
                    raise
                sleep_fn(config.poll_seconds)
                continue
            scan_count += 1
            terminal_after = _marker_time(config.terminal_marker, "TERMINAL")
            if terminal_after is not None and terminal_after < started_unix:
                raise CaptureError("TERMINAL timestamp precedes STARTED")
            if terminal_before is None and terminal_after is not None:
                # The marker appeared during the scan.  Take a second scan so all
                # sources durable before terminal observation are included.
                _verify_binding(config, paths, worker_config)
                summary = _capture_pass(
                    config, paths, challenges, started_unix,
                    scan_fn=scan_fn, now_fn=now_fn, worker_config=worker_config,
                )
                scan_count += 1
            terminal_unix = terminal_before if terminal_before is not None else terminal_after
            final = terminal_unix is not None
            _atomic_json(paths["status"], _status(
                config, "complete" if final else "running", started_unix=started_unix,
                terminal_unix=terminal_unix, scan_count=scan_count, final_scan=final,
            ))
            if final or once:
                return summary
            sleep_fn(config.poll_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--once", action="store_true", help="perform one capture pass after STARTED")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    result = run(config, once=args.once)
    print(json.dumps({key: value for key, value in result.items() if key not in {"worker_results"}},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
