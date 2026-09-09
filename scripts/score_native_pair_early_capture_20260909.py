#!/usr/bin/env python3
"""Host-only scorer for the registered native-pair early captures.

The capture workers publish immutable top-two prediction snapshots under each
arm's execution directory.  This module reads those snapshots, validates the
run/panel/execution binding, delegates the label comparison to the existing
``score_checkpoint`` implementation, and writes a mutable dashboard curve
outside the prediction tree.  It never executes a candidate, contacts a
remote host, sends feedback, or changes an immutable snapshot.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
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
    from scripts.opencode_early_snapshot_queue import sanitize_task
    from scripts.score_opencode_early_submission import score_checkpoint
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    from opencode_early_snapshot_queue import sanitize_task
    from score_opencode_early_submission import score_checkpoint


SCHEMA = "opencode-native-pair-early-host-score-curve-v1"
EXECUTION_SCHEMA = "opencode-registered-arc-capture-execution-v1"
TASK_COUNT = 15
CONFIG_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")
EXECUTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
APPROVED_STORAGE_ROOT = Path("/media/jcole75/8T")


class NativeScoreError(RuntimeError):
    """A native-pair binding or host-score contract failed."""


@dataclass(frozen=True)
class ArmConfig:
    arm: str
    config_path: Path
    config_sha256: str
    run_id: str
    execution_id: str
    stage: str
    plan_path: Path
    plan_sha256: str
    challenges_path: Path
    challenge_sha256: str
    archive_root: Path
    output_root: Path


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    try:
        return _sha_bytes(path.read_bytes())
    except OSError as exc:
        raise NativeScoreError(f"cannot hash {path}: {exc}") from exc


def _regular_file(path: Path, label: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise NativeScoreError(f"{label} must be an existing regular file: {path}")
    if any(parent.is_symlink() for parent in path.parents):
        raise NativeScoreError(f"{label} has a symlinked parent: {path}")
    return path.resolve()


def _storage_path(path: Path, label: str, root: Path) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    approved = root.expanduser().resolve(strict=False)
    if not resolved.is_relative_to(approved):
        raise NativeScoreError(f"{label} must be on approved storage {approved}: {path}")
    return resolved


def _hash_field(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise NativeScoreError(f"{label} must be a lowercase SHA-256 hash")
    return value


def _text_field(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise NativeScoreError(f"{label} must be a non-empty string")
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Publish one complete dashboard projection with same-directory replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise NativeScoreError(f"score projection path contains a symlink: {path}")
    payload = json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_DIRECTORY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _error(snapshot_id: str | None, exc: BaseException) -> dict[str, Any]:
    # Deliberately omit point fields: an unavailable score is not a zero.
    return {
        "status": "unavailable",
        "snapshot_id": snapshot_id,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def load_arm_config(
    path: Path,
    *,
    approved_storage_root: Path = APPROVED_STORAGE_ROOT,
) -> ArmConfig:
    """Load and bind one existing native-pair CONFIG.json.

    The registered configs predate the newer capture-config schema, so this
    loader validates their concrete fields without silently accepting a
    different run, panel, or execution.
    """
    config_path = _regular_file(Path(path), "native arm config")
    raw = config_path.read_bytes()
    payload = _read_json(config_path)
    if not isinstance(payload, Mapping):
        raise NativeScoreError("native arm config is not a JSON object")
    arm = config_path.parent.name
    if arm not in {"control", "treatment"}:
        raise NativeScoreError(f"native arm config must be in control or treatment: {config_path}")
    run_id = _text_field(payload.get("run_id"), "run_id")
    if not CONFIG_RUN_ID_RE.fullmatch(run_id):
        raise NativeScoreError("run_id contains unsafe characters")
    execution_id = _text_field(payload.get("execution_id"), "execution_id")
    if not EXECUTION_ID_RE.fullmatch(execution_id):
        raise NativeScoreError("execution_id contains unsafe characters")
    stage = _text_field(payload.get("stage"), "stage")
    plan_path = _regular_file(Path(_text_field(payload.get("plan_path"), "plan_path")), "plan")
    challenges_path = _regular_file(
        Path(_text_field(payload.get("challenges_path"), "challenges_path")), "challenges",
    )
    archive_root = _storage_path(
        Path(_text_field(payload.get("archive_root"), "archive_root")),
        "archive_root", approved_storage_root,
    )
    output_root = _storage_path(
        Path(_text_field(payload.get("output_root"), "output_root")),
        "output_root", approved_storage_root,
    )
    plan_sha256 = _hash_field(payload.get("plan_sha256"), "plan_sha256")
    challenge_sha256 = _hash_field(payload.get("challenge_sha256"), "challenge_sha256")
    if _sha_file(plan_path) != plan_sha256:
        raise NativeScoreError("pinned plan hash mismatch")
    if _sha_file(challenges_path) != challenge_sha256:
        raise NativeScoreError("pinned challenge hash mismatch")
    plan = _read_json(plan_path)
    challenges = _read_json(challenges_path)
    if not isinstance(plan, Mapping) or plan.get("run_id") != run_id:
        raise NativeScoreError("pinned plan run_id mismatch")
    if plan.get("task_count") not in (None, TASK_COUNT):
        raise NativeScoreError("pinned plan is not a 15-task panel")
    if plan.get("challenge_sha256") not in (None, challenge_sha256):
        raise NativeScoreError("pinned plan challenge hash mismatch")
    if not isinstance(challenges, Mapping) or len(challenges) != TASK_COUNT:
        raise NativeScoreError("pinned challenge panel must contain exactly 15 tasks")
    for task_id, task in challenges.items():
        if not isinstance(task_id, str) or not re.fullmatch(r"[0-9a-f]{8}", task_id):
            raise NativeScoreError(f"invalid task ID in pinned panel: {task_id!r}")
        try:
            sanitize_task(task)
        except (TypeError, ValueError) as exc:
            raise NativeScoreError(f"pinned panel is not label-safe for {task_id}") from exc
    if plan.get("query_solution_file_read") not in (None, False):
        raise NativeScoreError("pinned plan permits query-solution access")
    return ArmConfig(
        arm=arm, config_path=config_path, config_sha256=_sha_bytes(raw),
        run_id=run_id, execution_id=execution_id, stage=stage,
        plan_path=plan_path, plan_sha256=plan_sha256,
        challenges_path=challenges_path, challenge_sha256=challenge_sha256,
        archive_root=archive_root, output_root=output_root,
    )


def _execution_root(config: ArmConfig) -> Path:
    return config.output_root / "executions" / config.execution_id


def _challenge_ids_and_query_count(config: ArmConfig) -> tuple[set[str], int]:
    challenges = _read_json(config.challenges_path)
    if not isinstance(challenges, Mapping):
        raise NativeScoreError("pinned challenges are unreadable")
    return set(challenges), sum(len((task.get("test") or [])) for task in challenges.values())


def _validate_execution(config: ArmConfig) -> tuple[Path, set[str], int]:
    execution = _execution_root(config)
    binding_path = execution / "EXECUTION.json"
    binding = _read_json(binding_path)
    if not isinstance(binding, Mapping):
        raise NativeScoreError("execution binding is missing or invalid")
    expected = {
        "schema_version": EXECUTION_SCHEMA,
        "run_id": config.run_id,
        "stage": config.stage,
        "execution_id": config.execution_id,
        "config_sha256": config.config_sha256,
        "archive_root": str(config.archive_root),
        "output_root": str(config.output_root),
        "plan_path": str(config.plan_path),
        "plan_sha256": config.plan_sha256,
        "challenges_path": str(config.challenges_path),
        "challenge_sha256": config.challenge_sha256,
        "task_count": TASK_COUNT,
        "query_labels_read": False,
        "remote_writes": False,
        "model_feedback_sent": False,
    }
    for key, value in expected.items():
        if binding.get(key) != value:
            raise NativeScoreError(f"execution binding mismatch for {key}")
    ids, query_count = _challenge_ids_and_query_count(config)
    return execution, ids, query_count


def _completed_snapshots(snapshot_root: Path) -> list[Path]:
    if not snapshot_root.is_dir() or snapshot_root.is_symlink():
        return []
    return sorted(
        (candidate for candidate in snapshot_root.iterdir()
         if candidate.is_dir() and not candidate.is_symlink()
         and (candidate / "COMPLETE.json").is_file()),
        key=lambda candidate: candidate.name,
    )


def _validate_snapshot_binding(
    checkpoint: Path,
    config: ArmConfig,
    task_ids: set[str],
    expected_queries: int,
) -> None:
    marker = _read_json(checkpoint / "COMPLETE.json")
    if not isinstance(marker, Mapping) or marker.get("status") != "complete":
        raise NativeScoreError("snapshot completion marker is invalid")
    if marker.get("snapshot_id") != checkpoint.name:
        raise NativeScoreError("snapshot identity does not match its directory")
    manifest = _read_json(checkpoint / "manifest.json")
    if not isinstance(manifest, Mapping):
        raise NativeScoreError("snapshot manifest is missing")
    expected = {
        "run_id": config.run_id,
        "challenge_sha256": config.challenge_sha256,
        "expected_tasks": TASK_COUNT,
        "expected_queries": expected_queries,
        "selection_uses_query_labels": False,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise NativeScoreError(f"snapshot binding mismatch for {key}")
    selection = manifest.get("selection")
    if not isinstance(selection, Mapping) or set(selection) != task_ids:
        raise NativeScoreError("snapshot selection does not cover the bound 15-task panel")


def _curve_row(score: Mapping[str, Any], snapshot_id: str) -> dict[str, Any]:
    binding = score.get("binding")
    if not isinstance(binding, Mapping) or binding.get("checkpoint_id") != snapshot_id:
        raise NativeScoreError("score receipt checkpoint binding mismatch")
    if score.get("expected_tasks") != TASK_COUNT:
        raise NativeScoreError("score receipt does not use the full 15-task denominator")
    numeric = (
        "startup_inclusive_seconds", "submission_durable_unix",
        "top1_points", "top2_points", "official_equivalent_top1",
        "official_equivalent_top2",
    )
    for key in numeric:
        value = score.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise NativeScoreError(f"score receipt has unavailable metric {key}")
    if float(score["startup_inclusive_seconds"]) < 0:
        raise NativeScoreError("score receipt has negative startup-inclusive time")
    return {
        "snapshot_id": snapshot_id,
        "startup_inclusive_seconds": float(score["startup_inclusive_seconds"]),
        "available_queries": score.get("available_queries"),
        "top1_points": float(score["top1_points"]),
        "top2_points": float(score["top2_points"]),
        "official_equivalent_top1": float(score["official_equivalent_top1"]),
        "official_equivalent_top2": float(score["official_equivalent_top2"]),
        "submission_durable_unix": float(score["submission_durable_unix"]),
        "score_status": score.get("score_status"),
    }


def _unavailable_curve(config: ArmConfig, generated_unix: float, exc: BaseException) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "arm": config.arm,
        "run_id": config.run_id,
        "execution_id": config.execution_id,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "plan_sha256": config.plan_sha256,
        "challenge_sha256": config.challenge_sha256,
        "generated_unix": generated_unix,
        "generated_utc": datetime.fromtimestamp(generated_unix, timezone.utc).isoformat(),
        "status": "unavailable",
        "denominator_tasks": TASK_COUNT,
        "curve": [],
        "latest_scored_snapshot_id": None,
        "errors": [_error(None, exc)],
        "selection_or_scheduling_feedback": False,
        # The capture contract is label-free.  This sidecar is a host scorer,
        # however, so its label provenance must not be represented by the
        # capture-side ``query_labels_read`` flag.  No labels were read when
        # validation failed before a checkpoint could be scored.
        "generation_query_labels_read": False,
        "host_solutions_read": False,
        "query_labels_read": False,
        "remote_writes": False,
        "model_feedback_sent": False,
        "scoring_performed": False,
    }


def score_arm(
    config: ArmConfig,
    *,
    solutions_path: Path,
    score_fn: Callable[..., Mapping[str, Any]] | None = None,
    generated_unix: float | None = None,
) -> dict[str, Any]:
    """Score all complete immutable checkpoints for one validated arm."""
    generated = time.time() if generated_unix is None else float(generated_unix)
    execution = _execution_root(config)
    curve_path = execution / "HOST_SCORE_CURVE.json"
    try:
        execution, task_ids, expected_queries = _validate_execution(config)
        snapshot_root = execution / "predictions" / "snapshots"
        score_root = execution / "host_scores"
        if score_root.resolve() == snapshot_root.resolve() or snapshot_root.resolve() in score_root.resolve().parents:
            raise NativeScoreError("host score root is inside immutable predictions")
        scorer = score_checkpoint if score_fn is None else score_fn
        rows: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        host_solutions_read = False
        for checkpoint in _completed_snapshots(snapshot_root):
            snapshot_id = checkpoint.name
            try:
                _validate_snapshot_binding(checkpoint, config, task_ids, expected_queries)
                score = scorer(
                    checkpoint_dir=checkpoint,
                    solutions_path=Path(solutions_path),
                    output_root=score_root,
                )
                # score_checkpoint is the only point at which this process
                # reads host-held query solutions.  Capture workers remain
                # label-free; the distinction is preserved in the receipt.
                host_solutions_read = True
                rows.append(_curve_row(score, snapshot_id))
            except Exception as exc:  # one bad checkpoint must not become zero
                errors.append(_error(snapshot_id, exc))
        rows.sort(key=lambda row: (row["startup_inclusive_seconds"], row["submission_durable_unix"], row["snapshot_id"]))
        if rows:
            latest = max(rows, key=lambda row: (row["submission_durable_unix"], row["snapshot_id"]))
            status = "partial" if errors else "ok"
            latest_id = latest["snapshot_id"]
        else:
            status = "unavailable"
            latest_id = None
            if not errors:
                errors.append(_error(None, NativeScoreError("no complete prediction checkpoints")))
        result = {
            "schema_version": SCHEMA,
            "arm": config.arm,
            "run_id": config.run_id,
            "execution_id": config.execution_id,
            "config_path": str(config.config_path),
            "config_sha256": config.config_sha256,
            "plan_sha256": config.plan_sha256,
            "challenge_sha256": config.challenge_sha256,
            "generated_unix": generated,
            "generated_utc": datetime.fromtimestamp(generated, timezone.utc).isoformat(),
            "status": status,
            "denominator_tasks": TASK_COUNT,
            "expected_queries": expected_queries,
            "curve": rows,
            "latest_scored_snapshot_id": latest_id,
            "errors": errors,
            "selection_or_scheduling_feedback": False,
            "generation_query_labels_read": False,
            "host_solutions_read": host_solutions_read,
            "query_labels_read": host_solutions_read,
            "remote_writes": False,
            "model_feedback_sent": False,
            "scoring_performed": True,
        }
    except Exception as exc:
        result = _unavailable_curve(config, generated, exc)
    _atomic_json(curve_path, result)
    return result


def score_native_pair(
    control_config: Path,
    treatment_config: Path,
    *,
    solutions_path: Path,
    approved_storage_root: Path = APPROVED_STORAGE_ROOT,
    score_fn: Callable[..., Mapping[str, Any]] | None = None,
    generated_unix: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate both panel bindings, then publish independent arm curves."""
    control = load_arm_config(control_config, approved_storage_root=approved_storage_root)
    treatment = load_arm_config(treatment_config, approved_storage_root=approved_storage_root)
    if control.challenge_sha256 != treatment.challenge_sha256:
        raise NativeScoreError("control and treatment panels have different challenge hashes")
    return {
        control.arm: score_arm(control, solutions_path=solutions_path,
                               score_fn=score_fn, generated_unix=generated_unix),
        treatment.arm: score_arm(treatment, solutions_path=solutions_path,
                                 score_fn=score_fn, generated_unix=generated_unix),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-config", type=Path, required=True)
    parser.add_argument("--treatment-config", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(score_native_pair(
        args.control_config, args.treatment_config, solutions_path=args.solutions,
    ), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
