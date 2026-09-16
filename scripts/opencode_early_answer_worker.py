#!/usr/bin/env python3
"""Host-only execution and publication of early ARC code answers.

The evaluator-facing producer is intentionally outside this module.  It hands
the worker one immutable source snapshot, sanitized test inputs, explicit query
indices, and training-only provenance.  The worker executes that source in a
new networkless sandbox fixture for each query (bubblewrap by default, with an
opt-in Landlock backend), then publishes a
source/challenge/policy-bound candidate and receipt.  It never imports a
solution file or a scorer and never sends anything back to a model process.
"""

from __future__ import annotations

import argparse
import ast
import base64
from collections.abc import Mapping, Sequence
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import secrets
import shutil
import signal
import site
import subprocess
import tempfile
import time
from typing import Any


SCHEMA_VERSION = "opencode-early-answer-worker-v1"
REQUEST_SCHEMA_VERSION = "opencode-early-answer-request-v1"
CANDIDATE_SCHEMA_VERSION = "opencode-early-answer-candidate-v1"
MAX_SOURCE_BYTES = 200_000
MAX_QUERIES = 128
MAX_GRID_SIDE = 256
MAX_ERROR_CHARS = 600
MAX_RESULT_PARSE_BYTES = 2 * 1024 * 1024
DRIVER_RESULT_PREFIX = "OPENCODE_EARLY_DRIVER_V1="
DRIVER_START_PREFIX = "OPENCODE_EARLY_DRIVER_START_V1="
TASK_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SANDBOX_BACKENDS = frozenset({"bubblewrap", "landlock"})
LANDLOCK_MIN_ABI = 4
FAILURE_KINDS = frozenset({
    "candidate_rejection",
    "infrastructure_error",
    "integrity_error",
    "unknown_error",
})


class WorkerError(RuntimeError):
    """A request or isolated execution cannot produce a candidate.

    Subclasses carry a closed failure taxonomy.  A bare WorkerError is
    deliberately ``unknown_error`` so an unclassified failure can never be
    mistaken for an expected candidate rejection by the queue consumer.
    """

    failure_kind = "unknown_error"


class CandidateRejectionError(WorkerError):
    """The submitted program is invalid, incomplete, or produced no answer."""

    failure_kind = "candidate_rejection"


class InfrastructureError(WorkerError):
    """The worker sandbox or host execution infrastructure failed."""

    failure_kind = "infrastructure_error"


class IntegrityError(WorkerError):
    """An immutable request, artifact, or provenance binding was invalid."""

    failure_kind = "integrity_error"


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _default_python_site_packages() -> str | None:
    try:
        value = site.getusersitepackages()
    except (AttributeError, OSError):
        return None
    return value if isinstance(value, str) and Path(value).is_dir() else None


def _utc(unix: float) -> str:
    return datetime.fromtimestamp(float(unix), timezone.utc).isoformat()


def _finite_time(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IntegrityError(f"{label} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise IntegrityError(f"{label} must be a finite non-negative number")
    return result


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not TASK_ID_RE.fullmatch(value):
        raise IntegrityError(f"{label} is not a safe identifier")
    return value


def _sha(value: Any, label: str, *, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise IntegrityError(f"{label} must be a lowercase SHA-256 hex string")
    return value


def _grid(value: Any, label: str, max_side: int = MAX_GRID_SIDE) -> list[list[int]]:
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side <= 0:
        raise IntegrityError("max_grid_side must be a positive integer")
    if not isinstance(value, list) or not value or len(value) > max_side:
        raise IntegrityError(f"{label} must be a non-empty grid")
    if not all(isinstance(row, list) and row for row in value):
        raise IntegrityError(f"{label} must contain non-empty list rows")
    width = len(value[0])
    if width > max_side:
        raise IntegrityError(f"{label} is wider than the worker limit")
    normalized: list[list[int]] = []
    for row_index, row in enumerate(value):
        if len(row) != width:
            raise IntegrityError(f"{label} is ragged at row {row_index}")
        normalized_row: list[int] = []
        for col_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise IntegrityError(
                    f"{label}[{row_index}][{col_index}] must be an ARC color integer"
                )
            normalized_row.append(cell)
        normalized.append(normalized_row)
    return normalized


def _grid_with_limit(value: Any, label: str, max_side: int) -> list[list[int]]:
    """Validate a grid against the execution policy's side limit."""
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side <= 0:
        raise IntegrityError("max_grid_side must be a positive integer")
    return _grid(value, label, max_side)


def _is_transform_stub(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Reject only an actual one-statement stub, not a valid branch mention."""
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(getattr(body[0], "value", None), ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if len(body) != 1:
        return False
    statement = body[0]
    if isinstance(statement, ast.Pass) or (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and statement.value.value is Ellipsis
    ):
        return True
    if isinstance(statement, ast.Raise) and isinstance(statement.exc, ast.Call):
        constructor = statement.exc.func
        return isinstance(constructor, ast.Name) and constructor.id == "NotImplementedError"
    return False


def challenge_projection(task_id: str, query_specs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the exact label-free challenge projection bound to a candidate."""
    return {
        "task_id": task_id,
        "queries": [
            {"test_index": int(spec["test_index"]), "input": spec["input"]}
            for spec in sorted(query_specs, key=lambda item: int(item["test_index"]))
        ],
    }


def challenge_projection_sha256(task_id: str, query_specs: Sequence[Mapping[str, Any]]) -> str:
    return sha256_bytes(_json_bytes(challenge_projection(task_id, query_specs)))


@dataclass(frozen=True)
class WorkerConfig:
    """Execution policy.  Its hash is part of every candidate identity."""

    timeout_seconds: float = 15.0
    max_source_bytes: int = MAX_SOURCE_BYTES
    max_grid_side: int = MAX_GRID_SIDE
    bwrap_bin: str = "/usr/bin/bwrap"
    python_site_packages: str | None = None
    # Landlock is opt-in because it does not create a mount or network
    # namespace.  The default remains the existing bubblewrap policy.
    sandbox_backend: str = "bubblewrap"

    def __post_init__(self) -> None:
        if self.sandbox_backend not in SANDBOX_BACKENDS:
            raise ValueError(
                f"sandbox_backend must be one of {sorted(SANDBOX_BACKENDS)!r}"
            )

    def policy_record(self) -> dict[str, Any]:
        backend = self.sandbox_backend
        return {
            "schema_version": "opencode-early-answer-execution-policy-v1",
            "sandbox_backend": backend,
            "sandbox": (
                "existing_eval_solver_bwrap"
                if backend == "bubblewrap"
                else "runner_landlock_path_and_network_abi4"
            ),
            "landlock_minimum_abi": LANDLOCK_MIN_ABI if backend == "landlock" else None,
            "network": "unshare-net" if backend == "bubblewrap" else "landlock-no-network",
            "fresh_fixture_per_query": True,
            "source_mount": "read-only",
            "query_input_mount": "read-only",
            "solution_files_mounted": False,
            "scoring_modules_imported": False,
            "timeout_seconds": float(self.timeout_seconds),
            "max_source_bytes": int(self.max_source_bytes),
            "max_grid_side": int(self.max_grid_side),
            "bwrap_bin": str(self.bwrap_bin),
            "python_site_packages": self.python_site_packages or _default_python_site_packages(),
            "numerical_thread_env": {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
        }

    def sha256(self) -> str:
        return sha256_bytes(_json_bytes(self.policy_record()))


@dataclass(frozen=True)
class EarlyAnswerRequest:
    run_id: str
    task_id: str
    snapshot_ordinal: int
    source_state: str
    source_bytes: bytes
    source_sha256: str
    training_metrics: dict[str, int]
    training_metrics_provenance: dict[str, Any] | None
    training_verifier_sha256: str | None
    challenge_manifest_sha256: str
    query_specs: tuple[dict[str, Any], ...]
    source_observed_unix: float
    task_terminal_at_source_observation: bool | None
    authoritative_task_terminal_unix: float | None
    lifecycle_evidence: str
    execution_policy_sha256: str | None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], config: WorkerConfig) -> EarlyAnswerRequest:  # noqa: PLR0912, PLR0915
        if not isinstance(raw, Mapping):
            raise IntegrityError("request must be an object")
        if raw.get("schema_version", REQUEST_SCHEMA_VERSION) != REQUEST_SCHEMA_VERSION:
            raise IntegrityError("request schema_version is unsupported")
        run_id = _identifier(raw.get("run_id"), "run_id")
        task_id = _identifier(raw.get("task_id"), "task_id")
        snapshot = raw.get("snapshot_ordinal", raw.get("snapshot_index"))
        if isinstance(snapshot, bool) or not isinstance(snapshot, int) or snapshot < 0:
            raise IntegrityError("snapshot_ordinal must be a non-negative integer")
        source_state = raw.get("source_state", "nonstub_executable")
        if source_state != "nonstub_executable":
            raise CandidateRejectionError("source_state must be nonstub_executable")

        source_value = raw.get("source_bytes")
        if source_value is None:
            source_value = raw.get("source_bytes_data")
        if source_value is None and raw.get("source_bytes_b64") is not None:
            try:
                source_value = base64.b64decode(str(raw["source_bytes_b64"]), validate=True)
            except (ValueError, TypeError) as exc:
                raise CandidateRejectionError("source_bytes_b64 is not valid base64") from exc
        if isinstance(source_value, bytearray):
            source_value = bytes(source_value)
        if not isinstance(source_value, bytes) or not source_value:
            raise CandidateRejectionError("source_bytes must be non-empty bytes")
        if len(source_value) > config.max_source_bytes:
            raise CandidateRejectionError("source_bytes exceeds worker limit")
        source_sha = _sha(raw.get("source_sha256"), "source_sha256")
        assert source_sha is not None
        if sha256_bytes(source_value) != source_sha:
            raise IntegrityError("source_bytes hash does not match source_sha256")
        try:
            source_text = source_value.decode("utf-8")
            tree = ast.parse(source_text, filename="solver.py")
        except (UnicodeDecodeError, SyntaxError) as exc:
            raise CandidateRejectionError(
                f"source is not executable UTF-8 Python: {type(exc).__name__}"
            ) from exc
        transform_nodes = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "transform"
        ]
        if not transform_nodes:
            raise CandidateRejectionError("source has no top-level transform function")
        if all(_is_transform_stub(node) for node in transform_nodes):
            raise CandidateRejectionError("source is still a stub")

        metrics = raw.get("training_metrics")
        if not isinstance(metrics, Mapping):
            raise IntegrityError("training_metrics must be an object")
        metric_keys = {"exact_pairs", "pair_count", "cell_correct", "cell_count"}
        if set(metrics) != metric_keys:
            raise IntegrityError("training_metrics must contain exactly the four training-only counts")
        normalized_metrics: dict[str, int] = {}
        for key in sorted(metric_keys):
            value = metrics[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise IntegrityError(f"training_metrics.{key} must be a non-negative integer")
            normalized_metrics[key] = value
        if normalized_metrics["pair_count"] <= 0 or normalized_metrics["cell_count"] <= 0:
            raise IntegrityError("training metric denominators must be positive")
        if normalized_metrics["exact_pairs"] > normalized_metrics["pair_count"]:
            raise IntegrityError("exact_pairs exceeds pair_count")
        if normalized_metrics["cell_correct"] > normalized_metrics["cell_count"]:
            raise IntegrityError("cell_correct exceeds cell_count")

        metrics_provenance = raw.get("training_metrics_provenance")
        if metrics_provenance is not None:
            if not isinstance(metrics_provenance, Mapping):
                raise IntegrityError("training_metrics_provenance must be an object or null")
            allowed_provenance = {
                "mode", "challenge_manifest_sha256", "training_pair_count",
                "task_fixture_sha256", "challenge_path", "challenge_hash_verified",
                "queue_request_id", "execution_policy_sha256", "query_labels_loaded",
            }
            if set(metrics_provenance) != allowed_provenance:
                raise IntegrityError("training_metrics_provenance has an unsupported schema")
            if metrics_provenance.get("mode") != "worker_recomputed_from_training_only":
                raise IntegrityError("training_metrics_provenance mode is unsupported")
            _sha(
                metrics_provenance.get("challenge_manifest_sha256"),
                "training_metrics_provenance.challenge_manifest_sha256",
            )
            _sha(
                metrics_provenance.get("execution_policy_sha256"),
                "training_metrics_provenance.execution_policy_sha256",
            )
            if "task_fixture_sha256" in metrics_provenance:
                _sha(metrics_provenance.get("task_fixture_sha256"), "training_metrics_provenance.task_fixture_sha256")
            if (
                "challenge_hash_verified" in metrics_provenance
                and metrics_provenance["challenge_hash_verified"] not in (True, False, None)
            ):
                raise IntegrityError("training_metrics_provenance.challenge_hash_verified must be bool or null")
            if "challenge_path" in metrics_provenance and not isinstance(metrics_provenance["challenge_path"], str):
                raise IntegrityError("training_metrics_provenance.challenge_path must be a string")
            if "queue_request_id" in metrics_provenance:
                _sha(metrics_provenance["queue_request_id"], "training_metrics_provenance.queue_request_id")
            pair_count = metrics_provenance.get("training_pair_count")
            if isinstance(pair_count, bool) or not isinstance(pair_count, int) or pair_count <= 0:
                raise IntegrityError("training_metrics_provenance.training_pair_count must be positive")
            if metrics_provenance.get("query_labels_loaded") is not False:
                raise IntegrityError("training_metrics_provenance.query_labels_loaded must be false")
            metrics_provenance = {str(key): metrics_provenance[key] for key in sorted(metrics_provenance)}

        verifier_sha = _sha(raw.get("training_verifier_sha256"), "training_verifier_sha256", allow_none=True)
        challenge_sha = _sha(raw.get("challenge_manifest_sha256"), "challenge_manifest_sha256")
        assert challenge_sha is not None
        raw_specs = raw.get("query_specs")
        if not isinstance(raw_specs, list) or not raw_specs or len(raw_specs) > MAX_QUERIES:
            raise IntegrityError("query_specs must be a non-empty list")
        specs: list[dict[str, Any]] = []
        seen: set[int] = set()
        for position, item in enumerate(raw_specs):
            if not isinstance(item, Mapping) or set(item) != {"test_index", "input"}:
                raise IntegrityError(f"query_specs[{position}] must contain only test_index and input")
            index = item["test_index"]
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise IntegrityError(f"query_specs[{position}].test_index must be non-negative integer")
            if index in seen:
                raise IntegrityError(f"duplicate test_index {index}")
            seen.add(index)
            specs.append({
                "test_index": index,
                "input": _grid_with_limit(
                    item["input"], f"query_specs[{position}].input", config.max_grid_side
                ),
            })
        specs.sort(key=lambda item: item["test_index"])

        observed_value = raw.get("source_observed_unix", raw.get("observed_unix"))
        observed = _finite_time(observed_value, "source_observed_unix")
        terminal = raw.get("task_terminal_at_source_observation", raw.get("task_terminal_at_enqueue"))
        if terminal is not None and not isinstance(terminal, bool):
            raise IntegrityError("task_terminal_at_source_observation must be bool or null")
        lifecycle = raw.get("lifecycle_evidence", "unknown")
        if not isinstance(lifecycle, str) or not lifecycle:
            raise IntegrityError("lifecycle_evidence must be a non-empty string")
        authoritative_terminal = raw.get("authoritative_task_terminal_unix")
        if authoritative_terminal is not None:
            authoritative_terminal = _finite_time(
                authoritative_terminal, "authoritative_task_terminal_unix"
            )
            if not lifecycle.startswith("in_process_"):
                raise IntegrityError(
                    "authoritative_task_terminal_unix requires in-process lifecycle evidence"
                )
            # A worker cannot use a deadline or a predicted future time to
            # prove preterminal publication.  A terminal timestamp supplied
            # here must already have been observed by the producer.  A
            # terminal event that occurs after publication belongs in a
            # separate immutable lifecycle annotation.
            if authoritative_terminal > time.time():
                raise IntegrityError(
                    "authoritative_task_terminal_unix must be an observed past event"
                )
        policy_sha = _sha(raw.get("execution_policy_sha256"), "execution_policy_sha256", allow_none=True)
        if policy_sha is not None and policy_sha != config.sha256():
            raise IntegrityError("execution_policy_sha256 does not match worker policy")
        return cls(
            run_id=run_id,
            task_id=task_id,
            snapshot_ordinal=snapshot,
            source_state=source_state,
            source_bytes=source_value,
            source_sha256=source_sha,
            training_metrics=normalized_metrics,
            training_metrics_provenance=metrics_provenance,
            training_verifier_sha256=verifier_sha,
            challenge_manifest_sha256=challenge_sha,
            query_specs=tuple(specs),
            source_observed_unix=observed,
            task_terminal_at_source_observation=terminal,
            authoritative_task_terminal_unix=authoritative_terminal,
            lifecycle_evidence=lifecycle,
            execution_policy_sha256=policy_sha or config.sha256(),
        )

    @property
    def query_indices(self) -> tuple[int, ...]:
        return tuple(int(spec["test_index"]) for spec in self.query_specs)

    @property
    def challenge_projection_sha256(self) -> str:
        return challenge_projection_sha256(self.task_id, self.query_specs)

    @property
    def source_observed_before_task_terminal(self) -> bool | None:
        # Only the evaluator lifecycle event can establish this ordering.  Do
        # not compare timestamps or infer it from local filesystem state.
        if not self.lifecycle_evidence.startswith("in_process_"):
            return None
        if self.task_terminal_at_source_observation is None:
            return None
        return not self.task_terminal_at_source_observation


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_immutable(path: Path, data: bytes) -> Path:
    """Publish a complete immutable file using an fsynced hard link."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise IntegrityError(f"immutable publication collision: {path}")
        return path
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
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
                raise IntegrityError(f"immutable publication collision: {path}") from None
        else:
            _fsync_directory(path.parent)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()
    return path


def _limit_child_process(timeout_seconds: float) -> None:
    try:
        cpu = max(1, math.ceil(timeout_seconds) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except (OSError, ValueError):
        pass


def _landlock_abi_version() -> int:
    """Return the runner's numeric Landlock ABI probe result.

    The import stays lazy so the default bubblewrap worker does not acquire
    any runner dependencies.  Keeping this wrapper local also lets the
    worker's unsupported-ABI path be tested without changing the host kernel.
    """
    try:
        from src.modules.opencode_arc_runner import landlock_abi_version
    except ModuleNotFoundError:
        try:
            from modules.opencode_arc_runner import landlock_abi_version
        except ModuleNotFoundError as exc:
            raise InfrastructureError("the runner Landlock helper is unavailable") from exc
    try:
        return int(landlock_abi_version())
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise InfrastructureError(f"unable to probe Landlock ABI: {type(exc).__name__}") from exc


def _runner_landlock_builder():
    """Resolve the runner's canonical Landlock command builder lazily."""
    try:
        from src.modules.opencode_arc_runner import build_landlock_sandbox_command
    except ModuleNotFoundError:
        try:
            from modules.opencode_arc_runner import build_landlock_sandbox_command
        except ModuleNotFoundError as exc:
            raise InfrastructureError("the runner Landlock command builder is unavailable") from exc
    return build_landlock_sandbox_command


def _landlock_sandbox_command(
    fixture: Path,
    command: list[str],
    config: WorkerConfig,
    *,
    extra_env: Mapping[str, str] | None = None,
    runtime_dir: Path | None = None,
) -> list[str]:
    """Build the opt-in worker Landlock command.

    Landlock does not provide a mount namespace, so the command uses a fresh
    writable runtime directory and grants the solver read-only access to the
    fixture and trusted Python runtime.  No TCP port is whitelisted.  The
    driver and fixture inputs are therefore readable by absolute path while
    all other host paths remain outside the ruleset.
    """
    abi = _landlock_abi_version()
    if abi < LANDLOCK_MIN_ABI:
        raise InfrastructureError(
            f"Landlock backend requires ABI >= {LANDLOCK_MIN_ABI} (got {abi})"
        )
    fixture = Path(fixture)
    if fixture.is_symlink() or not fixture.is_dir():
        raise InfrastructureError("Landlock fixture must be a regular directory")
    if runtime_dir is None:
        runtime_dir = fixture.parent / f".landlock-runtime-{secrets.token_hex(8)}"
    runtime_dir = Path(runtime_dir)
    if runtime_dir.is_symlink():
        raise InfrastructureError("Landlock runtime directory must not be a symlink")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    if not runtime_dir.is_dir():
        raise InfrastructureError("Landlock runtime directory is unavailable")

    site_packages = config.python_site_packages or _default_python_site_packages()
    read_only: list[Path] = [fixture.resolve()]
    env: dict[str, str] = {
        "PATH": "/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
    }
    if site_packages:
        site_path = Path(site_packages)
        if site_path.is_symlink() or not site_path.is_dir():
            raise InfrastructureError("configured Python site-packages path is unavailable or a symlink")
        read_only.append(site_path.resolve())
        env["PYTHONPATH"] = str(site_path.resolve())
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })
    if extra_env:
        for name, value in extra_env.items():
            if not isinstance(name, str) or not name or not isinstance(value, str):
                raise InfrastructureError("extra sandbox environment must contain string names and values")
            env[name] = value
    builder = _runner_landlock_builder()
    try:
        return builder(
            scratch_dir=runtime_dir,
            command=command,
            allow_connect_ports=(),
            extra_read_only=tuple(read_only),
            env=env,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise InfrastructureError(f"unable to build Landlock sandbox: {exc}") from exc


def build_sandbox_command(
    fixture: Path,
    command: list[str],
    config: WorkerConfig,
    *,
    extra_env: Mapping[str, str] | None = None,
    runtime_dir: Path | None = None,
) -> list[str]:
    """Reuse the evaluator's existing isolated solver sandbox builder."""
    if config.sandbox_backend == "landlock":
        return _landlock_sandbox_command(
            fixture, command, config, extra_env=extra_env, runtime_dir=runtime_dir
        )
    if config.sandbox_backend != "bubblewrap":
        raise InfrastructureError(f"unsupported sandbox backend: {config.sandbox_backend!r}")
    bwrap = shutil.which(config.bwrap_bin) if "/" not in config.bwrap_bin else config.bwrap_bin
    if not bwrap or not Path(bwrap).is_file():
        raise InfrastructureError("bubblewrap is unavailable; refusing unsandboxed execution")
    # Lazy import avoids a module cycle when the future evaluator integration
    # imports this worker from the evaluator module.
    try:
        from eval_opencode_precommit_reconcile_arc2 import _solver_bwrap_command
    except ModuleNotFoundError:
        # Library callers commonly import this module as
        # ``scripts.opencode_early_answer_worker`` from the repository root.
        from scripts.eval_opencode_precommit_reconcile_arc2 import _solver_bwrap_command

    full_command = _solver_bwrap_command(fixture, command, str(bwrap), network_mode="isolated")
    site_packages = config.python_site_packages or _default_python_site_packages()
    if site_packages:
        site_path = Path(site_packages)
        if site_path.is_symlink() or not site_path.is_dir():
            raise InfrastructureError("configured Python site-packages path is unavailable or a symlink")
        clearenv = full_command.index("--clearenv")
        full_command[clearenv:clearenv] = [
            "--dir", "/opt/arc-runtime/site-packages",
            "--ro-bind", str(site_path.resolve()), "/opt/arc-runtime/site-packages",
        ]
        python_path = full_command.index("PYTHONPATH") + 1
        full_command[python_path] = "/opt/arc-runtime:/opt/arc-runtime/site-packages"
    thread_env = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    if extra_env:
        for name, value in extra_env.items():
            if not isinstance(name, str) or not name or not isinstance(value, str):
                raise InfrastructureError("extra sandbox environment must contain string names and values")
            thread_env[name] = value
    chdir = full_command.index("--chdir")
    env_args: list[str] = []
    for name, value in thread_env.items():
        env_args.extend(["--setenv", name, value])
    full_command[chdir:chdir] = env_args
    return full_command


_DRIVER_SOURCE = r'''import copy
import json
import os
from pathlib import Path

payload = json.loads(
    Path(__file__).resolve().with_name("test_input.json").read_text(encoding="utf-8")
)
index = payload["test_index"]
nonce = os.environ["OPENCODE_EARLY_DRIVER_NONCE"]
start_prefix = "OPENCODE_EARLY_DRIVER_START_V1=" + nonce + ":"
print(start_prefix + json.dumps({
    "status": "started",
    "test_index": index,
}, sort_keys=True, separators=(",", ":")), flush=True)

# Keep the start handshake before importing the submitted source.  A sandbox
# that fails before Python reaches this line is infrastructure failure; an
# import/solver failure after it is a candidate failure.
from solver import transform

prefix = "OPENCODE_EARLY_DRIVER_V1=" + nonce + ":"
original_input = copy.deepcopy(payload["input"])
call_input = copy.deepcopy(original_input)
try:
    value = transform(call_input)
except BaseException as exc:
    print(prefix + json.dumps({
        "status": "error",
        "test_index": index,
        "error_type": type(exc).__name__,
        "error": str(exc)[:600],
    }, sort_keys=True, separators=(",", ":")), flush=True)
    raise SystemExit(3)
if call_input != original_input:
    print(prefix + json.dumps({
        "status": "error",
        "test_index": index,
        "error_type": "InputMutation",
        "error": "transform mutated its input grid",
    }, sort_keys=True, separators=(",", ":")), flush=True)
    raise SystemExit(3)
print(prefix + json.dumps({
    "status": "ok",
    "test_index": index,
    "grid": value,
}, sort_keys=True, separators=(",", ":")), flush=True)
'''


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


def _parse_driver_start(stdout: bytes, nonce: str, expected_index: int) -> dict[str, Any] | None:
    marker = f"{DRIVER_START_PREFIX}{nonce}:"
    matches: list[dict[str, Any]] = []
    for line in stdout.decode("utf-8", "replace").splitlines():
        if not line.startswith(marker):
            continue
        try:
            value = json.loads(line[len(marker):])
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            matches.append(value)
    # The driver emits exactly one start record before importing solver.py.
    # Requiring one nonce-bound record prevents submitted source or unrelated
    # launcher output from manufacturing a successful start observation.
    if len(matches) != 1:
        return None
    value = matches[0]
    if value.get("status") != "started" or value.get("test_index") != expected_index:
        return None
    return value


def _parse_driver_result(stdout: bytes, nonce: str) -> dict[str, Any] | None:
    marker = f"{DRIVER_RESULT_PREFIX}{nonce}:"
    matches: list[dict[str, Any]] = []
    for line in reversed(stdout.decode("utf-8", "replace").splitlines()):
        if not line.startswith(marker):
            continue
        try:
            value = json.loads(line[len(marker):])
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            matches.append(value)
    # The nonce prevents unrelated output from being mistaken for the driver
    # record, while the single-record rule prevents a solver's atexit hook
    # (which can read the process environment) from replacing the driver's
    # result after it has been printed.
    return matches[0] if len(matches) == 1 else None


def _capture_file(path: Path) -> tuple[str, bytes, str]:
    """Hash a child stream while retaining only bounded parse and display tails."""
    digest = hashlib.sha256()
    parse_tail = bytearray()
    display_tail = bytearray()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(64 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            parse_tail.extend(chunk)
            if len(parse_tail) > MAX_RESULT_PARSE_BYTES:
                del parse_tail[:-MAX_RESULT_PARSE_BYTES]
            display_tail.extend(chunk)
            if len(display_tail) > MAX_ERROR_CHARS:
                del display_tail[:-MAX_ERROR_CHARS]
    return digest.hexdigest(), bytes(parse_tail), bytes(display_tail).decode("utf-8", "replace")


def _execute_query(source_bytes: bytes, spec: Mapping[str, Any], fixture_parent: Path,
                   config: WorkerConfig) -> dict[str, Any]:
    index = int(spec["test_index"])
    started = time.time()
    fixture_parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=f"query-{index}-", dir=fixture_parent) as name:
            fixture = Path(name)
            (fixture / "solver.py").write_bytes(source_bytes)
            (fixture / "test_input.json").write_bytes(_json_bytes({"test_index": index, "input": spec["input"]}))
            (fixture / "driver.py").write_text(_DRIVER_SOURCE, encoding="utf-8")
            stdout_path = fixture / "stdout.bin"
            stderr_path = fixture / "stderr.bin"
            for path in (fixture / "solver.py", fixture / "test_input.json", fixture / "driver.py"):
                path.chmod(0o444)
            nonce = secrets.token_hex(16)
            runtime_scope = (
                tempfile.TemporaryDirectory(prefix="landlock-runtime-", dir=fixture_parent)
                if config.sandbox_backend == "landlock"
                else nullcontext(None)
            )
            with runtime_scope as runtime_name:
                runtime_dir = Path(runtime_name) if runtime_name is not None else None
                driver_path = (
                    str(fixture / "driver.py")
                    if config.sandbox_backend == "landlock"
                    else "driver.py"
                )
                command = build_sandbox_command(
                    fixture,
                    ["/usr/bin/python3", driver_path],
                    config,
                    extra_env={"OPENCODE_EARLY_DRIVER_NONCE": nonce},
                    runtime_dir=runtime_dir,
                )
                with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
                    process = subprocess.Popen(
                        command,
                        cwd="/",
                        env={
                            "PATH": "/usr/bin:/bin",
                            "HOME": "/tmp",
                            "PYTHONDONTWRITEBYTECODE": "1",
                            "LANG": "C.UTF-8",
                            "OPENCODE_EARLY_DRIVER_NONCE": nonce,
                        },
                        stdin=subprocess.DEVNULL,
                        stdout=stdout_handle,
                        stderr=stderr_handle,
                        start_new_session=True,
                        preexec_fn=lambda: _limit_child_process(config.timeout_seconds),
                    )
                    timed_out = False
                    try:
                        process.wait(timeout=max(0.05, float(config.timeout_seconds)))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        _kill_process_group(process)
            stdout_sha, stdout_for_parse, stdout_tail = _capture_file(stdout_path)
            stderr_sha, _stderr_for_parse, stderr_tail = _capture_file(stderr_path)
            finished = time.time()
            driver_started = _parse_driver_start(stdout_for_parse, nonce, index)
            parsed = _parse_driver_result(stdout_for_parse, nonce)
            base = {
                "test_index": index,
                "started_unix": started,
                "finished_unix": finished,
                "elapsed_seconds": max(0.0, finished - started),
                "returncode": process.returncode,
                "timed_out": timed_out,
                "stdout_sha256": stdout_sha,
                "stderr_sha256": stderr_sha,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
                "driver_started": driver_started is not None,
            }
            if driver_started is None:
                return {
                    **base,
                    "status": "sandbox_error",
                    "grid": None,
                    "error": "sandbox exited before driver start handshake",
                }
            if timed_out:
                return {**base, "status": "timeout", "grid": None, "error": "query timeout"}
            if parsed is not None and parsed.get("status") == "error":
                error = f"{parsed.get('error_type', 'Error')}: {str(parsed.get('error', ''))[:MAX_ERROR_CHARS]}"
                return {**base, "status": "error", "grid": None, "error": error}
            if process.returncode != 0:
                return {
                    **base,
                    "status": "error",
                    "grid": None,
                    "error": f"sandbox exited with returncode {process.returncode}",
                }
            if parsed is None:
                return {**base, "status": "error", "grid": None,
                        "error": "sandbox exited without a valid result marker"}
            if parsed.get("status") != "ok":
                return {**base, "status": "error", "grid": None,
                        "error": "driver result marker has an unsupported status"}
            try:
                grid = _grid(parsed.get("grid"), f"query {index} output", config.max_grid_side)
            except WorkerError as exc:
                return {**base, "status": "invalid_output", "grid": None, "error": str(exc)}
            if parsed.get("test_index") != index:
                return {**base, "status": "error", "grid": None, "error": "result test_index mismatch"}
            return {**base, "status": "ok", "grid": grid, "error": None}
    except (OSError, WorkerError, subprocess.SubprocessError) as exc:
        finished = time.time()
        return {
            "test_index": index,
            "started_unix": started,
            "finished_unix": finished,
            "elapsed_seconds": max(0.0, finished - started),
            "returncode": None,
            "timed_out": False,
            "stdout_sha256": None,
            "stderr_sha256": None,
            "stdout_tail": "",
            "stderr_tail": "",
            "status": "sandbox_error",
            "grid": None,
            "error": f"{type(exc).__name__}: {str(exc)[:MAX_ERROR_CHARS]}",
        }


def _source_observation_fields(request: EarlyAnswerRequest) -> dict[str, Any]:
    return {
        "source_observed_unix": request.source_observed_unix,
        "source_observed_utc": _utc(request.source_observed_unix),
        "task_terminal_at_source_observation": request.task_terminal_at_source_observation,
        "source_observed_before_task_terminal": request.source_observed_before_task_terminal,
        "source_terminality_evidence": request.lifecycle_evidence,
    }


def _request_binding(request: EarlyAnswerRequest) -> dict[str, Any]:
    """Return the execution identity before query outputs exist."""
    return {
        "run_id": request.run_id,
        "task_id": request.task_id,
        "source_sha256": request.source_sha256,
        "challenge_manifest_sha256": request.challenge_manifest_sha256,
        "challenge_projection_sha256": request.challenge_projection_sha256,
        "execution_policy_sha256": request.execution_policy_sha256,
        "snapshot_ordinal": request.snapshot_ordinal,
        "query_indices": list(request.query_indices),
        "training_metrics": request.training_metrics,
        "training_metrics_provenance": request.training_metrics_provenance,
    }


def _request_binding_sha256(request: EarlyAnswerRequest) -> str:
    return sha256_bytes(_json_bytes(_request_binding(request)))


def _path_under(root: Path, value: Any) -> Path | None:
    if not isinstance(value, str):
        return None
    path = Path(value)
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return path


def _load_completed_request(root: Path, path: Path, binding_sha256: str) -> dict[str, Any] | None:
    """Return a verified prior receipt, or None when replay must continue."""
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("request_binding_sha256") != binding_sha256:
            raise IntegrityError("completed request binding mismatch")
        candidate_path = _path_under(root, record.get("candidate_path"))
        receipt_path = _path_under(root, record.get("receipt_path"))
        marker_path = _path_under(root, record.get("marker_path"))
        if not candidate_path or not receipt_path or not marker_path:
            raise IntegrityError("completed request path escaped output root")
        candidate_bytes = candidate_path.read_bytes()
        receipt_bytes = receipt_path.read_bytes()
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if (
            sha256_bytes(candidate_bytes) != record.get("candidate_sha256")
            or sha256_bytes(receipt_bytes) != record.get("receipt_sha256")
            or marker.get("status") != "complete"
            or marker.get("request_binding_sha256") != binding_sha256
            or marker.get("candidate_id") != record.get("candidate_id")
            or marker.get("candidate_sha256") != record.get("candidate_sha256")
            or marker.get("receipt_sha256") != record.get("receipt_sha256")
        ):
            raise IntegrityError("completed request artifact hash mismatch")
        receipt = json.loads(receipt_bytes.decode("utf-8"))
        if receipt.get("candidate_id") != record.get("candidate_id"):
            raise IntegrityError("completed request receipt identity mismatch")
        return receipt
    except IntegrityError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, TypeError, WorkerError) as exc:
        # An existing completion index is immutable state.  Do not silently
        # replay a request after its binding or artifact hashes fail.
        raise IntegrityError("completed request artifact is invalid") from exc


def _publish_completed_request(
    root: Path,
    request: EarlyAnswerRequest,
    candidate_id: str,
    candidate_path: Path,
    receipt_path: Path,
    marker_path: Path,
    candidate_bytes: bytes,
    receipt_bytes: bytes,
) -> None:
    binding_sha256 = _request_binding_sha256(request)
    record = {
        "schema_version": "opencode-early-answer-request-complete-v1",
        "request_binding_sha256": binding_sha256,
        "candidate_id": candidate_id,
        "candidate_sha256": sha256_bytes(candidate_bytes),
        "receipt_sha256": sha256_bytes(receipt_bytes),
        "candidate_path": str(candidate_path),
        "receipt_path": str(receipt_path),
        "marker_path": str(marker_path),
    }
    path = root / "completed_requests" / request.task_id / f"{binding_sha256}.json"
    publish_immutable(path, _json_bytes(record))


def _recover_completed_candidate(
    root: Path, request: EarlyAnswerRequest, binding_sha256: str
) -> dict[str, Any] | None:
    """Recover a durable candidate if the tiny completed-index write was interrupted."""
    candidate_dir = root / "candidates" / request.task_id
    if not candidate_dir.is_dir():
        return None
    for receipt_path in sorted(candidate_dir.glob("*.receipt.json")):
        try:
            receipt_bytes = receipt_path.read_bytes()
            receipt = json.loads(receipt_bytes.decode("utf-8"))
            if not isinstance(receipt, Mapping) or receipt.get("request_binding_sha256") != binding_sha256:
                continue
            candidate_id = receipt.get("candidate_id")
            if not isinstance(candidate_id, str):
                raise IntegrityError("durable candidate receipt has no candidate_id")
            candidate_path = candidate_dir / f"{candidate_id}.candidate.json"
            marker_path = candidate_dir / f"{candidate_id}.COMPLETE.json"
            # A missing candidate or COMPLETE marker can reflect an interrupted
            # publication and is repaired by the normal run_worker path.  Once
            # all immutable artifacts exist, however, a binding/hash mismatch
            # is an integrity failure and must not be silently replayed.
            if not candidate_path.is_file() or not marker_path.is_file():
                continue
            candidate_bytes = candidate_path.read_bytes()
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if (
                receipt_path.name != f"{candidate_id}.receipt.json"
                or receipt.get("candidate_sha256") != sha256_bytes(candidate_bytes)
                or marker.get("status") != "complete"
                or marker.get("candidate_id") != candidate_id
                or marker.get("candidate_sha256") != sha256_bytes(candidate_bytes)
                or marker.get("receipt_sha256") != sha256_bytes(receipt_bytes)
                or marker.get("request_binding_sha256") != binding_sha256
            ):
                continue
            _publish_completed_request(
                root, request, candidate_id, candidate_path, receipt_path,
                marker_path, candidate_bytes, receipt_bytes,
            )
            return dict(receipt)
        except IntegrityError:
            raise
        except (OSError, UnicodeDecodeError, ValueError, TypeError, WorkerError) as exc:
            raise IntegrityError("durable candidate artifact is invalid") from exc
    return None


def _publication_terminal_fields(
    request: EarlyAnswerRequest,
    *,
    candidate_published_unix: float,
    execution_finished_unix: float,
) -> dict[str, Any]:
    # The request parser admits only a terminal event already observed at
    # ingestion.  A post-publication terminal event must be annotated outside
    # this immutable receipt once the evaluator observes it.
    terminal = request.authoritative_task_terminal_unix
    if terminal is None:
        return {
            "authoritative_task_terminal_unix": None,
            "authoritative_task_terminal_utc": None,
            "task_terminal_at_execution_finish": "unknown",
            "prediction_published_before_task_terminal": "unknown",
        }
    return {
        "authoritative_task_terminal_unix": terminal,
        "authoritative_task_terminal_utc": _utc(terminal),
        "task_terminal_at_execution_finish": terminal <= execution_finished_unix,
        "prediction_published_before_task_terminal": candidate_published_unix < terminal,
    }


def _marker_terminal_fields(
    request: EarlyAnswerRequest, *, marker_published_unix: float
) -> dict[str, Any]:
    terminal = request.authoritative_task_terminal_unix
    if terminal is None:
        return {
            "authoritative_task_terminal_unix": None,
            "prediction_complete_before_task_terminal": "unknown",
        }
    return {
        "authoritative_task_terminal_unix": terminal,
        "prediction_complete_before_task_terminal": marker_published_unix < terminal,
    }


def _failure_kind(error: BaseException | str, explicit: str | None = None) -> str:
    """Return a known failure kind, failing closed for untyped errors."""
    candidate = explicit if explicit is not None else getattr(error, "failure_kind", None)
    return candidate if candidate in FAILURE_KINDS else "unknown_error"


def _publish_failure(output_root: Path, request_hint: Mapping[str, Any] | None,
                     error: BaseException | str, *, query_results: list[dict[str, Any]] | None = None,
                     failure_kind: str | None = None,
                     execution_started_unix: float | None = None,
                     execution_finished_unix: float | None = None) -> dict[str, Any]:
    hint = request_hint if isinstance(request_hint, Mapping) else {}
    run_id = str(hint.get("run_id") or "unknown")
    task_id = str(hint.get("task_id") or "unknown")
    kind = _failure_kind(error, failure_kind)
    error_text = str(error)
    binding = {
        "run_id": run_id,
        "task_id": task_id,
        "source_sha256": hint.get("source_sha256"),
        "challenge_manifest_sha256": hint.get("challenge_manifest_sha256"),
        "failure_kind": kind,
        "error": error_text,
        "query_results": query_results or [],
    }
    failure_id = sha256_bytes(_json_bytes(binding))
    receipt = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "candidate_kind": "preterminal_host_prediction",
        "status": "rejected",
        "failure_id": failure_id,
        "run_id": run_id,
        "task_id": task_id,
        "source_sha256": hint.get("source_sha256"),
        "challenge_manifest_sha256": hint.get("challenge_manifest_sha256"),
        "execution_policy_sha256": hint.get("execution_policy_sha256"),
        "failure_kind": kind,
        "error": error_text[:MAX_ERROR_CHARS],
        "query_results": query_results or [],
        "execution_started_unix": execution_started_unix,
        "execution_finished_unix": execution_finished_unix,
        "test_inputs_executed_by_host": bool(query_results),
        "model_feedback_sent": False,
        # Failure receipts are still label-free evidence.  Emit the explicit
        # sentinel on every new receipt so a downstream loader never has to
        # interpret a missing key as an unknown policy.
        "query_labels_or_solutions_loaded": False,
        "scoring_performed": False,
        "candidate_published": False,
        "prediction_published_before_task_terminal": "unknown",
    }
    path = Path(output_root) / "failures" / f"{failure_id}.receipt.json"
    publish_immutable(path, _json_bytes(receipt))
    receipt["receipt_path"] = str(path)
    return receipt


def _classify_query_failure(query_results: Sequence[Mapping[str, Any]]) -> WorkerError:
    """Classify an execution with no usable grid without parsing error text."""
    statuses = [item.get("status") for item in query_results]
    if not statuses:
        return WorkerError("no query results were produced")
    if any(status == "sandbox_error" for status in statuses):
        return InfrastructureError("sandbox infrastructure failed before a valid output")
    candidate_statuses = {"error", "timeout", "invalid_output"}
    if all(status in candidate_statuses for status in statuses):
        return CandidateRejectionError("no valid query outputs")
    # Never guess that an unfamiliar status is a normal solver rejection.
    return WorkerError("query results contained an unclassified failure status")


QUEUED_REQUEST_SCHEMA_VERSION = "opencode-early-snapshot-request-v1"
TRAINING_METRICS_SCHEMA_VERSION = "opencode-early-answer-training-metrics-v2"


def _read_stable_file(path: Path, label: str) -> bytes:
    """Read one producer-published regular file without following a symlink."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise IntegrityError(f"{label} must be a regular non-symlink file")
    try:
        first = path.read_bytes()
        second = path.read_bytes()
    except OSError as exc:
        raise IntegrityError(f"unable to read {label}: {exc}") from exc
    if first != second:
        raise IntegrityError(f"{label} changed while being read")
    return first


def _read_json(path: Path) -> tuple[Any, bytes] | None:
    try:
        data = _read_stable_file(path, "JSON artifact")
        return json.loads(data.decode("utf-8")), data
    except (OSError, UnicodeDecodeError, ValueError, WorkerError):
        return None


def _queued_path(request_path: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise IntegrityError(f"{label} must be a non-empty path")
    path = Path(value)
    if not path.is_absolute():
        path = request_path.parent / path
    return path


def _queued_queue_path(queue_root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise IntegrityError(f"{label} must be a non-empty relative queue path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise IntegrityError(f"{label} must stay inside the queue root")
    path = queue_root / relative
    try:
        path.resolve().relative_to(queue_root.resolve())
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"{label} escapes the queue root") from exc
    return path


def _training_counts(
    results: Sequence[Mapping[str, Any]], expected: Sequence[list[list[int]]]
) -> dict[str, int]:
    pair_count = len(expected)
    exact_pairs = 0
    cell_count = sum(len(row) for grid in expected for row in grid)
    cell_correct = 0
    for result, target in zip(results, expected, strict=True):
        actual = result.get("grid") if result.get("status") == "ok" else None
        if actual == target:
            exact_pairs += 1
        if not isinstance(actual, list):
            continue
        for row_index, target_row in enumerate(target):
            if row_index >= len(actual) or not isinstance(actual[row_index], list):
                continue
            for col_index, target_cell in enumerate(target_row):
                if col_index < len(actual[row_index]) and actual[row_index][col_index] == target_cell:
                    cell_correct += 1
    return {
        "exact_pairs": exact_pairs,
        "pair_count": pair_count,
        "cell_correct": cell_correct,
        "cell_count": cell_count,
    }


def _ensure_training_execution_usable(results: Sequence[Mapping[str, Any]]) -> None:
    """Reject infrastructure failures before deriving or caching training fit."""
    statuses = [item.get("status") for item in results]
    if any(status == "sandbox_error" for status in statuses):
        raise InfrastructureError("training sandbox infrastructure failed")
    known = {"ok", "error", "timeout", "invalid_output"}
    if any(status not in known for status in statuses):
        # Training metrics must never turn an unfamiliar execution state into
        # an apparently valid zero-fit record.
        raise WorkerError("training execution contained an unclassified status")


def _training_metrics_record_path(
    output_root: Path, task_id: str, request_id: str, policy_sha256: str
) -> Path:
    return output_root / "training_metrics" / task_id / f"{request_id}.{policy_sha256}.json"


def _load_training_metrics_record(
    path: Path,
    *,
    request_id: str,
    source_sha256: str,
    task_sha256: str,
    challenge_sha256: str,
    policy_sha256: str,
) -> tuple[dict[str, int], dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(_read_stable_file(path, "training metrics record").decode("utf-8"))
        if not isinstance(loaded, Mapping) or set(loaded) != {
            "schema_version", "request_id", "source_sha256", "task_sha256",
            "challenge_manifest_sha256", "execution_policy_sha256", "training_metrics",
            "training_metrics_provenance", "execution_statuses",
        }:
            raise IntegrityError("training metrics record schema is invalid")
        if (
            loaded.get("schema_version") != TRAINING_METRICS_SCHEMA_VERSION
            or loaded.get("request_id") != request_id
            or loaded.get("source_sha256") != source_sha256
            or loaded.get("task_sha256") != task_sha256
            or loaded.get("challenge_manifest_sha256") != challenge_sha256
            or loaded.get("execution_policy_sha256") != policy_sha256
        ):
            raise IntegrityError("training metrics record binding is invalid")
        metrics = loaded["training_metrics"]
        provenance = loaded["training_metrics_provenance"]
        if not isinstance(metrics, Mapping) or not isinstance(provenance, Mapping):
            raise IntegrityError("training metrics record values are invalid")
        # Reuse the request parser's closed metric/provenance validation by
        # checking the same exact keys and scalar bounds here before replay.
        if set(metrics) != {"exact_pairs", "pair_count", "cell_correct", "cell_count"}:
            raise IntegrityError("training metrics record counts are invalid")
        normalized = {}
        for key in sorted(metrics):
            value = metrics[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise IntegrityError("training metrics record count is invalid")
            normalized[key] = value
        if normalized["pair_count"] <= 0 or normalized["cell_count"] <= 0:
            raise IntegrityError("training metrics record denominator is invalid")
        if (
            normalized["exact_pairs"] > normalized["pair_count"]
            or normalized["cell_correct"] > normalized["cell_count"]
        ):
            raise IntegrityError("training metrics record numerator is invalid")
        statuses = loaded["execution_statuses"]
        if not isinstance(statuses, list) or len(statuses) != normalized["pair_count"]:
            raise IntegrityError("training metrics execution status count is invalid")
        if any(status not in {"ok", "error", "timeout", "invalid_output"} for status in statuses):
            raise IntegrityError("training metrics execution status is not candidate-safe")
        return normalized, dict(provenance)
    except IntegrityError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, TypeError, WorkerError) as exc:
        raise IntegrityError("training metrics cache is invalid") from exc


def _publish_training_metrics_record(
    path: Path,
    *,
    request_id: str,
    source_sha256: str,
    task_sha256: str,
    challenge_sha256: str,
    policy_sha256: str,
    metrics: Mapping[str, int],
    provenance: Mapping[str, Any],
    execution_statuses: Sequence[str],
) -> None:
    record = {
        "schema_version": TRAINING_METRICS_SCHEMA_VERSION,
        "request_id": request_id,
        "source_sha256": source_sha256,
        "task_sha256": task_sha256,
        "challenge_manifest_sha256": challenge_sha256,
        "execution_policy_sha256": policy_sha256,
        "training_metrics": dict(metrics),
        "training_metrics_provenance": dict(provenance),
        "execution_statuses": list(execution_statuses),
    }
    publish_immutable(path, _json_bytes(record))


def run_queued_request(  # noqa: PLR0912, PLR0915
    request_path: Path,
    output_root: Path,
    config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Consume the canonical ``opencode-early-snapshot`` queue contract.

    The producer owns only immutable source/task publication.  This adapter
    verifies the request and its COMPLETE marker, re-hashes the source and
    sanitized task fixture, derives training fit in the isolated fixture, and
    delegates test execution/publication to :func:`run_worker`.  The queue's
    full challenge path/hash remains provenance; the local task fixture is the
    label-safe ``train``/``test`` projection used by this worker.
    """
    config = config or WorkerConfig()
    request_path = Path(request_path).resolve()
    output_root = Path(output_root).resolve()
    raw: Mapping[str, Any] | None = None
    try:
        raw_bytes = _read_stable_file(request_path, "queued request")
        loaded = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(loaded, Mapping) or loaded.get("schema_version") != QUEUED_REQUEST_SCHEMA_VERSION:
            raise IntegrityError("queued request schema_version is unsupported")
        raw = loaded
        required = {
            "schema_version", "status", "request_id", "run_id", "task_id", "source_sha256",
            "source_bytes", "source_path", "task_sha256", "task_path", "challenge_sha256",
            "challenge_path", "provenance_sha256", "provenance_path", "provenance",
            "original_stage_event", "original_stage_event_sha256", "observed_unix",
            "observed_utc", "snapshot_ordinal", "request_path", "query_execution_performed",
            "scoring_performed", "worker_invoked",
        }
        if set(raw) != required:
            raise IntegrityError("queued request has an unsupported field set")
        if raw["status"] != "queued" or any(raw[key] is not False for key in (
            "query_execution_performed", "scoring_performed", "worker_invoked")):
            raise IntegrityError("queued request is not an untouched producer record")
        request_id = _sha(raw["request_id"], "request_id")
        source_sha = _sha(raw["source_sha256"], "source_sha256")
        task_sha = _sha(raw["task_sha256"], "task_sha256")
        challenge_sha = _sha(raw["challenge_sha256"], "challenge_sha256")
        provenance_sha = _sha(raw["provenance_sha256"], "provenance_sha256")
        assert request_id and source_sha and task_sha and challenge_sha and provenance_sha
        if (
            not isinstance(raw["source_bytes"], int)
            or isinstance(raw["source_bytes"], bool)
            or raw["source_bytes"] <= 0
        ):
            raise IntegrityError("source_bytes must be a positive integer")
        if not isinstance(raw["original_stage_event"], Mapping):
            raise IntegrityError("original_stage_event must be an object")
        if sha256_bytes(_json_bytes(raw["original_stage_event"])) != raw["original_stage_event_sha256"]:
            raise IntegrityError("original_stage_event hash does not match queued request")
        queue_root = request_path.parent.parent.parent
        if request_path.parent.parent.name != "requests":
            raise IntegrityError("queued request is outside the canonical requests directory")
        source_path = _queued_queue_path(queue_root, raw["source_path"], "source_path")
        task_path = _queued_queue_path(queue_root, raw["task_path"], "task_path")
        expected_request_rel = request_path.relative_to(queue_root).as_posix()
        if raw["request_path"] != expected_request_rel:
            raise IntegrityError("queued request path does not match its location")
        source_bytes = _read_stable_file(source_path, "source escrow")
        task_bytes = _read_stable_file(task_path, "sanitized task fixture")
        if len(source_bytes) != raw["source_bytes"] or sha256_bytes(source_bytes) != source_sha:
            raise IntegrityError("source escrow size/hash does not match queued request")
        if sha256_bytes(task_bytes) != task_sha:
            raise IntegrityError("sanitized task hash does not match queued request")
        marker_path = request_path.with_name(f"{source_sha}.COMPLETE.json")
        marker_pair = _read_json(marker_path)
        if marker_pair is None or not isinstance(marker_pair[0], Mapping):
            raise IntegrityError("queued request COMPLETE marker is missing or invalid")
        marker = marker_pair[0]
        if (
            marker.get("schema_version") != "opencode-early-snapshot-queue-marker-v1"
            or marker.get("status") != "complete"
            or marker.get("task_id") != raw["task_id"]
            or marker.get("task_sha256") != task_sha
            or marker.get("source_sha256") != source_sha
            or marker.get("request_id") != request_id
            or marker.get("request_sha256") != sha256_bytes(raw_bytes)
            or marker.get("query_execution_performed") is not False
            or marker.get("scoring_performed") is not False
            or marker.get("worker_invoked") is not False
        ):
            raise IntegrityError("queued request COMPLETE marker binding is invalid")
        challenge_path_value = raw["challenge_path"]
        if not isinstance(challenge_path_value, str) or not challenge_path_value:
            raise IntegrityError("challenge_path provenance is invalid")
        challenge_hash_verified: bool | None = None
        challenge_path = Path(challenge_path_value)
        if challenge_path.is_file() and not challenge_path.is_symlink():
            challenge_bytes = _read_stable_file(challenge_path, "challenge manifest provenance")
            if sha256_bytes(challenge_bytes) != challenge_sha:
                raise IntegrityError("challenge manifest provenance hash does not match queued request")
            challenge_hash_verified = True
        task = json.loads(task_bytes.decode("utf-8"))
        if not isinstance(task, Mapping) or set(task) != {"train", "test"}:
            raise IntegrityError("sanitized task fixture must contain only train and test")
        train_raw = task["train"]
        test_raw = task["test"]
        if not isinstance(train_raw, list) or not train_raw or not isinstance(test_raw, list) or not test_raw:
            raise IntegrityError("sanitized task fixture must have non-empty train and test lists")
        train: list[dict[str, Any]] = []
        expected: list[list[list[int]]] = []
        for index, pair in enumerate(train_raw):
            if not isinstance(pair, Mapping) or set(pair) != {"input", "output"}:
                raise IntegrityError(f"task train[{index}] must contain only input and output")
            train_input = _grid_with_limit(pair["input"], f"task train[{index}].input", config.max_grid_side)
            train_output = _grid_with_limit(pair["output"], f"task train[{index}].output", config.max_grid_side)
            train.append({"input": train_input, "output": train_output})
            expected.append(train_output)
        tests: list[list[list[int]]] = []
        for index, item in enumerate(test_raw):
            if not isinstance(item, Mapping) or set(item) != {"input"}:
                raise IntegrityError(f"task test[{index}] must contain only input")
            tests.append(_grid_with_limit(item["input"], f"task test[{index}].input", config.max_grid_side))
        query_indices = list(range(len(tests)))
        if len(query_indices) > MAX_QUERIES:
            raise IntegrityError("task has more test queries than the worker limit")
        task_id = _identifier(raw["task_id"], "task_id")
        run_id_value = raw["run_id"]
        run_id = _identifier(run_id_value, "run_id") if isinstance(run_id_value, str) else f"queue-{request_id[:16]}"
        stage_event = raw["original_stage_event"]
        lifecycle = stage_event.get("lifecycle_evidence", "unknown")
        if not isinstance(lifecycle, str) or not lifecycle:
            raise IntegrityError("original_stage_event lifecycle_evidence is invalid")
        terminal = stage_event.get("stage_returned_at_observation")
        if terminal is not None and not isinstance(terminal, bool):
            raise IntegrityError("original_stage_event stage_returned_at_observation is invalid")
        source_observed = _finite_time(raw["observed_unix"], "observed_unix")
        policy_sha = config.sha256()
        metrics_path = _training_metrics_record_path(output_root, task_id, request_id, policy_sha)
        # Serialize the cache miss path so two queue consumers racing on the
        # same immutable request do not both execute every training pair.
        # The lock is advisory within this host; the immutable record remains
        # the source of truth after the first process publishes it.
        training_root = output_root / ".worker_tmp" / "training" / task_id
        training_root.mkdir(parents=True, exist_ok=True)
        metrics_lock_path = training_root / f"{request_id}.{policy_sha}.lock"
        with metrics_lock_path.open("a+b") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                cached_metrics = _load_training_metrics_record(
                    metrics_path,
                    request_id=request_id,
                    source_sha256=source_sha,
                    task_sha256=task_sha,
                    challenge_sha256=challenge_sha,
                    policy_sha256=policy_sha,
                )
                if cached_metrics is None:
                    training_parent = Path(tempfile.mkdtemp(prefix="metrics-", dir=training_root))
                    training_results: list[dict[str, Any]] = []
                    try:
                        for index, pair in enumerate(train):
                            training_results.append(_execute_query(
                                source_bytes,
                                {"test_index": index, "input": pair["input"]},
                                training_parent,
                                config,
                            ))
                    finally:
                        shutil.rmtree(training_parent, ignore_errors=True)
                    _ensure_training_execution_usable(training_results)
                    metrics = _training_counts(training_results, expected)
                    metrics_provenance = {
                        "mode": "worker_recomputed_from_training_only",
                        "challenge_manifest_sha256": challenge_sha,
                        "task_fixture_sha256": task_sha,
                        "challenge_path": challenge_path_value,
                        "challenge_hash_verified": challenge_hash_verified,
                        "queue_request_id": request_id,
                        "training_pair_count": len(train),
                        "execution_policy_sha256": policy_sha,
                        "query_labels_loaded": False,
                    }
                    _publish_training_metrics_record(
                        metrics_path,
                        request_id=request_id,
                        source_sha256=source_sha,
                        task_sha256=task_sha,
                        challenge_sha256=challenge_sha,
                        policy_sha256=policy_sha,
                        metrics=metrics,
                        provenance=metrics_provenance,
                        execution_statuses=[str(item.get("status")) for item in training_results],
                    )
                else:
                    metrics, metrics_provenance = cached_metrics
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        event = {
            "schema_version": REQUEST_SCHEMA_VERSION,
            "run_id": run_id,
            "task_id": task_id,
            "snapshot_ordinal": raw["snapshot_ordinal"],
            "source_state": "nonstub_executable",
            "source_bytes": source_bytes,
            "source_sha256": source_sha,
            "training_metrics": metrics,
            "training_metrics_provenance": metrics_provenance,
            "training_verifier_sha256": None,
            "challenge_manifest_sha256": challenge_sha,
            "query_specs": [{"test_index": index, "input": tests[index]} for index in query_indices],
            "source_observed_unix": source_observed,
            "task_terminal_at_source_observation": terminal,
            "lifecycle_evidence": lifecycle,
            "execution_policy_sha256": policy_sha,
        }
        return run_worker(event, output_root, config)
    except WorkerError as exc:
        return _publish_failure(output_root, raw, exc)
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        return _publish_failure(output_root, raw, IntegrityError(str(exc)))
    except OSError as exc:
        return _publish_failure(output_root, raw, InfrastructureError(str(exc)))


def run_worker(  # noqa: PLR0912
    event: Mapping[str, Any], output_root: Path,
    config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Execute one immutable event and publish a candidate or failed receipt."""
    config = config or WorkerConfig()
    output_root = Path(output_root).resolve()
    try:
        request = EarlyAnswerRequest.from_mapping(event, config)
    except WorkerError as exc:
        return _publish_failure(output_root, event if isinstance(event, Mapping) else None, exc)

    escrow_path = output_root / "source_escrow" / request.task_id / f"{request.source_sha256}.solver.py"
    try:
        publish_immutable(escrow_path, request.source_bytes)
    except WorkerError as exc:
        return _publish_failure(output_root, event, exc)

    request_binding_sha256 = _request_binding_sha256(request)
    completed_request_path = (
        output_root / "completed_requests" / request.task_id / f"{request_binding_sha256}.json"
    )
    try:
        prior = _load_completed_request(output_root, completed_request_path, request_binding_sha256)
        if prior is not None:
            return prior
        prior = _recover_completed_candidate(output_root, request, request_binding_sha256)
        if prior is not None:
            return prior
    except WorkerError as exc:
        return _publish_failure(output_root, event, exc)

    execution_started = time.time()
    # Every invocation owns a distinct fixture parent.  A retry or a second
    # stable source event must never remove another worker's live child.
    fixture_root = output_root / ".worker_tmp" / request.task_id
    fixture_root.mkdir(parents=True, exist_ok=True)
    fixture_parent = Path(tempfile.mkdtemp(
        prefix=f"{request_binding_sha256[:16]}-",
        dir=fixture_root,
    ))
    query_results: list[dict[str, Any]] = []
    try:
        for spec in request.query_specs:
            query_results.append(_execute_query(request.source_bytes, spec, fixture_parent, config))
    finally:
        shutil.rmtree(fixture_parent, ignore_errors=True)
    execution_finished = time.time()
    valid = [item for item in query_results if item.get("status") == "ok" and item.get("grid") is not None]
    if any(item.get("status") == "sandbox_error" for item in query_results):
        return _publish_failure(
            output_root,
            {**dict(event), "source_sha256": request.source_sha256,
             "challenge_manifest_sha256": request.challenge_manifest_sha256,
             "execution_policy_sha256": request.execution_policy_sha256},
            InfrastructureError("sandbox infrastructure failed before all queries completed"),
            query_results=query_results,
            execution_started_unix=execution_started,
            execution_finished_unix=execution_finished,
        )
    if not valid:
        failure = _classify_query_failure(query_results)
        return _publish_failure(
            output_root,
            {**dict(event), "source_sha256": request.source_sha256,
             "challenge_manifest_sha256": request.challenge_manifest_sha256,
             "execution_policy_sha256": request.execution_policy_sha256},
            failure,
            query_results=query_results,
            execution_started_unix=execution_started,
            execution_finished_unix=execution_finished,
        )

    predictions = [
        {"test_index": int(item["test_index"]), "grid": item.get("grid")}
        for item in query_results
    ]
    candidate_binding = {
        "run_id": request.run_id,
        "task_id": request.task_id,
        "source_sha256": request.source_sha256,
        "challenge_manifest_sha256": request.challenge_manifest_sha256,
        "challenge_projection_sha256": request.challenge_projection_sha256,
        "execution_policy_sha256": request.execution_policy_sha256,
        "snapshot_ordinal": request.snapshot_ordinal,
        "query_indices": list(request.query_indices),
        "training_metrics": request.training_metrics,
        "training_metrics_provenance": request.training_metrics_provenance,
        "predictions": predictions,
    }
    candidate_id = sha256_bytes(_json_bytes(candidate_binding))
    candidate = {
        "candidate_id": candidate_id,
        "task_id": request.task_id,
        "source_sha256": request.source_sha256,
        "source_state": request.source_state,
        "snapshot_ordinal": request.snapshot_ordinal,
        "observed_unix": request.source_observed_unix,
        "training_metrics": request.training_metrics,
        "predictions": predictions,
    }
    candidate_bytes = _json_bytes(candidate)
    candidate_path = output_root / "candidates" / request.task_id / f"{candidate_id}.candidate.json"
    receipt_path = output_root / "candidates" / request.task_id / f"{candidate_id}.receipt.json"
    marker_path = output_root / "candidates" / request.task_id / f"{candidate_id}.COMPLETE.json"

    # An exact replay is idempotent.  The original receipt retains its real
    # timings instead of being rewritten with a later observation time.
    if candidate_path.is_file() and receipt_path.is_file() and marker_path.is_file():
        try:
            existing = json.loads(receipt_path.read_text(encoding="utf-8"))
            if candidate_path.read_bytes() == candidate_bytes and existing.get("candidate_id") == candidate_id:
                _publish_completed_request(
                    output_root, request, candidate_id, candidate_path, receipt_path,
                    marker_path, candidate_bytes, receipt_path.read_bytes(),
                )
                return existing
        except (OSError, ValueError, UnicodeDecodeError):
            pass

    publication_started = time.time()
    publish_immutable(candidate_path, candidate_bytes)
    candidate_durable_unix = time.time()
    receipt = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "candidate_kind": "preterminal_host_prediction",
        "status": "published_partial" if len(valid) < len(query_results) else "published",
        "candidate_id": candidate_id,
        "run_id": request.run_id,
        "task_id": request.task_id,
        "snapshot_ordinal": request.snapshot_ordinal,
        "source_sha256": request.source_sha256,
        "source_escrow_path": str(escrow_path),
        "training_metrics": request.training_metrics,
        "training_metrics_provenance": request.training_metrics_provenance,
        "training_verifier_sha256": request.training_verifier_sha256,
        "challenge_manifest_sha256": request.challenge_manifest_sha256,
        "challenge_projection_sha256": request.challenge_projection_sha256,
        "execution_policy_sha256": request.execution_policy_sha256,
        "query_indices": list(request.query_indices),
        "query_results": query_results,
        "submission_candidate_path": str(candidate_path),
        "candidate_sha256": sha256_bytes(candidate_bytes),
        "execution_started_unix": execution_started,
        "execution_finished_unix": execution_finished,
        "publication_started_unix": publication_started,
        "candidate_published_unix": candidate_durable_unix,
        "request_binding_sha256": request_binding_sha256,
        "source_observed_before_task_terminal": request.source_observed_before_task_terminal,
        "task_terminal_at_source_observation": request.task_terminal_at_source_observation,
        **_publication_terminal_fields(
            request,
            candidate_published_unix=candidate_durable_unix,
            execution_finished_unix=execution_finished,
        ),
        "test_inputs_executed_by_host": True,
        "model_feedback_sent": False,
        "query_labels_or_solutions_loaded": False,
        "scoring_performed": False,
        "candidate_published": True,
        "receipt_path": str(receipt_path),
    }
    receipt_bytes = _json_bytes(receipt)

    # A crash can occur after the receipt is linked but before COMPLETE is
    # linked.  Treat that state as a successful prior publication and restore
    # only the missing marker.  Recomputing a fresh receipt here would collide
    # with the immutable receipt because its timing fields necessarily differ.
    if receipt_path.is_file():
        try:
            existing_bytes = receipt_path.read_bytes()
            existing = json.loads(existing_bytes.decode("utf-8"))
            candidate_hash = sha256_bytes(candidate_bytes)
            if (
                candidate_path.read_bytes() == candidate_bytes
                and existing.get("candidate_id") == candidate_id
                and existing.get("candidate_sha256") == candidate_hash
            ):
                if not marker_path.exists():
                    marker_published_unix = time.time()
                    existing_marker = {
                        "schema_version": "opencode-early-answer-complete-v1",
                        "status": "complete",
                        "candidate_id": candidate_id,
                        "candidate_sha256": candidate_hash,
                        "receipt_sha256": sha256_bytes(existing_bytes),
                        "published_unix": marker_published_unix,
                        "candidate_path": str(candidate_path),
                        "receipt_path": str(receipt_path),
                        "request_binding_sha256": request_binding_sha256,
                        **_marker_terminal_fields(
                            request, marker_published_unix=marker_published_unix
                        ),
                    }
                    publish_immutable(marker_path, _json_bytes(existing_marker))
                    _publish_completed_request(
                        output_root, request, candidate_id, candidate_path, receipt_path,
                        marker_path, candidate_bytes, existing_bytes,
                    )
                else:
                    _publish_completed_request(
                        output_root, request, candidate_id, candidate_path, receipt_path,
                        marker_path, candidate_bytes, existing_bytes,
                    )
                return existing
        except (OSError, ValueError, UnicodeDecodeError, WorkerError):
            pass

    publish_immutable(receipt_path, receipt_bytes)
    marker_published_unix = time.time()
    marker = {
        "schema_version": "opencode-early-answer-complete-v1",
        "status": "complete",
        "candidate_id": candidate_id,
        "candidate_sha256": sha256_bytes(candidate_bytes),
        "receipt_sha256": sha256_bytes(receipt_bytes),
        "published_unix": marker_published_unix,
        "candidate_path": str(candidate_path),
        "receipt_path": str(receipt_path),
        "request_binding_sha256": request_binding_sha256,
        **_marker_terminal_fields(request, marker_published_unix=marker_published_unix),
    }
    publish_immutable(marker_path, _json_bytes(marker))
    _publish_completed_request(
        output_root, request, candidate_id, candidate_path, receipt_path,
        marker_path, candidate_bytes, receipt_bytes,
    )
    return receipt


def _smoke_event(config: WorkerConfig) -> dict[str, Any]:
    source = (
        b"def transform(grid):\n"
        b"    return [[(cell + 1) % 10 for cell in row] for row in grid]\n"
    )
    queries = [
        {"test_index": 2, "input": [[1, 2], [3, 4]]},
        {"test_index": 7, "input": [[9]]},
    ]
    return {
        "schema_version": REQUEST_SCHEMA_VERSION,
        "run_id": "smoke-run",
        "task_id": "smoke-task",
        "snapshot_index": 0,
        "source_state": "nonstub_executable",
        "source_bytes": source,
        "source_sha256": sha256_bytes(source),
        "training_metrics": {"exact_pairs": 1, "pair_count": 2, "cell_correct": 4, "cell_count": 4},
        "training_verifier_sha256": None,
        "challenge_manifest_sha256": "0" * 64,
        "query_specs": queries,
        "source_observed_unix": time.time(),
        "task_terminal_at_source_observation": False,
        "lifecycle_evidence": "in_process_evaluator_event",
        "execution_policy_sha256": config.sha256(),
    }


def _numeric_smoke_event(config: WorkerConfig) -> dict[str, Any]:
    source = (
        b"import numpy as np\n"
        b"from scipy import ndimage\n"
        b"def transform(grid):\n"
        b"    array = np.asarray(grid, dtype=np.int64)\n"
        b"    return ndimage.rotate(array, 180, reshape=False).astype(int).tolist()\n"
    )
    query = {"test_index": 0, "input": [[1, 2], [3, 4]]}
    event = _smoke_event(config)
    event.update({
        "run_id": "numeric-smoke-run",
        "task_id": "numeric-smoke-task",
        "source_bytes": source,
        "source_sha256": sha256_bytes(source),
        "query_specs": [query],
    })
    return event


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/tmp/opencode-early-answer-worker"))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true", help="run a local synthetic sandbox smoke")
    modes.add_argument("--numeric-smoke", action="store_true", help="run a NumPy/SciPy sandbox smoke")
    modes.add_argument("--request-path", type=Path, help="consume one persisted queued request")
    args = parser.parse_args()
    config = WorkerConfig()
    result = (
        run_worker(_smoke_event(config), args.output_root, config)
        if args.smoke else (
            run_worker(_numeric_smoke_event(config), args.output_root, config)
            if args.numeric_smoke else run_queued_request(args.request_path, args.output_root, config)
        )
    )
    print(json.dumps({
        "status": result.get("status"),
        "candidate_id": result.get("candidate_id"),
        "query_indices": result.get("query_indices"),
        "output_root": str(args.output_root.resolve()),
    }, sort_keys=True))
    return 0 if result.get("status") in {"published", "published_partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
