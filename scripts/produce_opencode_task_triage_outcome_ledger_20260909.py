#!/usr/bin/env python3
"""Produce a label-safe host-only outcome ledger for triage measurements.

The producer consumes only frozen run metadata, the telemetry-only admission
markers/checkpoint receipts written by the CLOCKFIX2 adapter, and a host-side
solutions file.  It never runs a solver, sends data to a model, edits a run,
or participates in scheduling.  A task receives an observed score only when
an immutable task checkpoint was published no later than that task's
``admitted_unix + solver_budget_seconds`` horizon.  A later checkpoint is
evidence of progress, not permission to backdate a result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Mapping, Sequence


OUTCOME_SCHEMA = "arc2-shadow-screen-outcome-ledger-v1"
PANEL_SCHEMA = "opencode-triage-development-panel-v1"
PLAN_SCHEMA = "opencode-task-triage-solver-measurement-v1"
ADMISSION_SCHEMA = "opencode-task-triage-admission-adapter-v1"
PUBLICATION_SCHEMA = "opencode-task-triage-publication-adapter-v1"
OBSERVATION_SCHEMA = "opencode-task-triage-host-observation-v1"
OBSERVATION_POLICIES = {"conservative", "canonical_terminal"}

# Optional registered-capture input.  The capture worker is label-free and
# publishes immutable snapshots under ``predictions/snapshots``.  It uses a
# host-side clock, while CLOCKFIX2 admissions use the remote solver clock, so
# this path is deliberately separate from the ordinary checkpoint adapter.
CAPTURE_CONFIG_SCHEMA = "opencode-registered-arc-capture-config-v1"
CAPTURE_EXECUTION_SCHEMA = "opencode-registered-arc-capture-execution-v1"
CAPTURE_COMPLETE_SCHEMA = "opencode-early-submission-complete-v1"
CAPTURE_MANIFEST_SCHEMA = "opencode-early-submission-v1"
CAPTURE_RECEIPT_SCHEMA = "opencode-early-submission-receipt-v1"
CAPTURE_CLOCK_SCHEMA = "opencode-task-triage-registered-capture-clock-v1"
CAPTURE_ACK_SCHEMA = "arc-early-snapshot-remote-clock-ack-v1"

_CHECKPOINT_NAME = re.compile(r"^(?P<task>[^/]+)-(?P<sequence>[0-9]+)\.json$")
_SOURCE_HASH_KEYS = (
    "source_sha256",
    "source_driver_sha256",
    "source_bundle_sums_sha256",
    "source_runtime_receipt_sha256",
    "source_manifest_sha256",
    "source_image_sha256",
    "frozen_source_manifest_sha256",
)
_MODEL_IDENTITY_KEYS = (
    "model",
    "model_id",
    "quantization",
    "source_container",
    "source_image",
    "expected_source_image",
    "server_context_limit",
    "root_context_size",
    "root_output_limit",
    "kv_cache_bytes",
    "concurrency",
    "compaction_policy",
    "native_compaction_continue",
    "root_thinking_preserved",
    "expected_source_command_sha256",
)


class OutcomeLedgerError(ValueError):
    """Raised when an outcome ledger cannot be established safely."""


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_bytes(value: Any) -> bytes:
    # Match the frozen fallback's _canonical_sha256 implementation exactly.
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def canonical_sha256(value: Any) -> str:
    return _sha256_bytes(_canonical_bytes(value))


def _read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise OutcomeLedgerError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OutcomeLedgerError(f"invalid {label}: {path}: {exc}") from exc


def _regular_file(path: Path, label: str) -> Path:
    path = Path(path).expanduser()
    if path.is_symlink() or not path.is_file():
        raise OutcomeLedgerError(f"{label} must be a regular file: {path}")
    return path.resolve()


def _directory(path: Path, label: str) -> Path:
    path = Path(path).expanduser()
    if path.is_symlink() or not path.is_dir():
        raise OutcomeLedgerError(f"{label} must be a regular directory: {path}")
    return path.resolve()


def _nonnegative(value: Any, label: str) -> float:
    if not _finite(value) or float(value) < 0:
        raise OutcomeLedgerError(f"{label} must be finite and nonnegative")
    return float(value)


def _hash_path_or_none(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() and not path.is_symlink() else None


def load_panel_manifest(path: Path) -> dict[str, Any]:
    """Load panel metadata without opening the challenge or solution data."""
    path = _regular_file(path, "panel manifest")
    manifest = _read_json(path, "panel manifest")
    if not isinstance(manifest, Mapping) or manifest.get("schema") != PANEL_SCHEMA:
        raise OutcomeLedgerError("unsupported panel manifest schema")
    task_ids = manifest.get("task_ids")
    if (
        not isinstance(task_ids, list)
        or not task_ids
        or any(type(task_id) is not str or not task_id.strip() for task_id in task_ids)
        or len(set(task_ids)) != len(task_ids)
    ):
        raise OutcomeLedgerError("panel manifest task_ids must be a unique nonempty string list")
    if manifest.get("task_count") != len(task_ids):
        raise OutcomeLedgerError("panel manifest task_count does not match task_ids")
    expected_queries = manifest.get("expected_queries")
    if type(expected_queries) is not int or expected_queries < 0:
        raise OutcomeLedgerError("panel manifest expected_queries must be a nonnegative integer")
    challenge_sha = manifest.get("challenge_sha256")
    if type(challenge_sha) is not str or not re.fullmatch(r"[0-9a-f]{64}", challenge_sha):
        raise OutcomeLedgerError("panel manifest challenge_sha256 is malformed")
    return {
        "path": str(path),
        "manifest_sha256": sha256_file(path),
        "challenge_sha256": challenge_sha,
        "schema": manifest["schema"],
        "task_ids": list(task_ids),
        "task_count": len(task_ids),
        "expected_queries": expected_queries,
    }


def _load_solutions(path: Path, panel: Mapping[str, Any]) -> tuple[dict[str, list[Any]], str]:
    """Read labels only in this host process and retain only their hash/output shape."""
    path = _regular_file(path, "host solution file")
    try:
        solutions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OutcomeLedgerError(f"invalid host solution file: {path}: {exc}") from exc
    if not isinstance(solutions, Mapping):
        raise OutcomeLedgerError("host solution file must contain a task mapping")
    selected: dict[str, list[Any]] = {}
    for task_id in panel["task_ids"]:
        targets = solutions.get(task_id)
        if not isinstance(targets, list) or not targets:
            raise OutcomeLedgerError(f"host solutions are incomplete for panel task {task_id}")
        selected[task_id] = list(targets)
    query_count = sum(len(targets) for targets in selected.values())
    if query_count != panel["expected_queries"]:
        raise OutcomeLedgerError(
            f"host solution query count {query_count} does not match panel expected_queries "
            f"{panel['expected_queries']}"
        )
    return selected, sha256_file(path)


def _expected_plan_path(run_root: Path) -> Path:
    candidates = (run_root / "PLAN.json", run_root / "text" / "PLAN.json", run_root / "text" / "pilot" / "PLAN.json")
    present = [candidate for candidate in candidates if candidate.exists()]
    if len(present) != 1:
        raise OutcomeLedgerError(
            f"run root must have exactly one discoverable PLAN.json (found {len(present)}): {run_root}"
        )
    return present[0]


def _find_pilot_root(run_root: Path) -> Path:
    candidates = (run_root, run_root / "text" / "pilot", run_root / "pilot", run_root / "text")
    for candidate in candidates:
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        if (candidate / "host_admissions").exists() or (candidate / "host_checkpoints").exists():
            return candidate.resolve()
    # A run with no telemetry yet is still a valid input: it produces unknown
    # records rather than turning a missing directory into a known failure.
    return (run_root / "text" / "pilot").resolve()


def _source_bindings(plan: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    values: dict[str, Any] = {}
    for key in _SOURCE_HASH_KEYS:
        value = plan.get(key)
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            values[key] = value
    snapshot = plan.get("source_snapshot")
    if isinstance(snapshot, Mapping):
        # A source snapshot may be the only place where frozen file hashes are
        # recorded.  Hash its canonical metadata; do not read source files.
        values["source_snapshot_metadata_sha256"] = canonical_sha256(snapshot)
    if not values:
        raise OutcomeLedgerError("plan has no verifiable source hash binding")
    return values, canonical_sha256(values)


def _model_identity(plan: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    values: dict[str, Any] = {}
    for key in _MODEL_IDENTITY_KEYS:
        if key in plan and plan[key] is not None:
            values[key] = plan[key]
    command = plan.get("expected_source_command")
    if isinstance(command, list):
        values["expected_source_command_sha256"] = canonical_sha256(command)
    if not values.get("model") and not values.get("model_id"):
        raise OutcomeLedgerError("plan is missing model/model_id identity")
    return values, canonical_sha256(values)


def _load_run_binding(
    run_root: Path,
    panel: Mapping[str, Any],
    *,
    plan_path: Path | None,
    expected_budget: float | None,
    expected_seed: int | None,
) -> dict[str, Any]:
    run_root = _directory(run_root, "run root")
    plan_path = _regular_file(plan_path, "plan") if plan_path is not None else _expected_plan_path(run_root)
    plan = _read_json(plan_path, "run plan")
    if not isinstance(plan, Mapping):
        raise OutcomeLedgerError(f"run plan must be an object: {plan_path}")
    if plan.get("schema") not in {None, PLAN_SCHEMA}:
        raise OutcomeLedgerError(f"unsupported run plan schema: {plan_path}")
    run_id = plan.get("run_id")
    seed = plan.get("seed")
    if not isinstance(run_id, str) or not run_id.strip():
        raise OutcomeLedgerError(f"run plan has no run_id: {plan_path}")
    if type(seed) is not int:
        raise OutcomeLedgerError(f"run plan seed must be an integer: {plan_path}")
    if expected_seed is not None and seed != expected_seed:
        raise OutcomeLedgerError(f"run seed does not match --seed: {run_id}")
    task_ids = plan.get("task_ids")
    if task_ids is not None and (not isinstance(task_ids, list) or task_ids != panel["task_ids"]):
        raise OutcomeLedgerError(f"run plan task IDs do not match panel: {run_id}")
    if plan.get("panel_manifest_sha256") != panel["manifest_sha256"]:
        raise OutcomeLedgerError(f"run plan panel manifest binding mismatch: {run_id}")
    if plan.get("challenge_sha256") != panel["challenge_sha256"]:
        raise OutcomeLedgerError(f"run plan challenge binding mismatch: {run_id}")
    budget = plan.get("solver_budget_seconds")
    if not _finite(budget) or float(budget) <= 0:
        raise OutcomeLedgerError(f"run plan solver_budget_seconds is invalid: {run_id}")
    budget = float(budget)
    if expected_budget is not None and abs(budget - expected_budget) > 1e-9:
        raise OutcomeLedgerError(f"run budget does not match requested budget: {run_id}")
    model_values, model_sha = _model_identity(plan)
    source_values, source_sha = _source_bindings(plan)
    return {
        "run_root": str(run_root),
        "plan_path": str(plan_path),
        "plan_sha256": sha256_file(plan_path),
        "run_id": run_id,
        "seed": seed,
        "solver_budget_seconds": budget,
        "model_identity": model_values,
        "model_identity_sha256": model_sha,
        "source_bindings": source_values,
        "source_bindings_sha256": source_sha,
        "panel_manifest_sha256": panel["manifest_sha256"],
        "challenge_sha256": panel["challenge_sha256"],
        "pilot_root": str(_find_pilot_root(run_root)),
        "plan": dict(plan),
    }


def _load_observation_receipt(
    path: Path,
    *,
    binding: Mapping[str, Any],
    panel: Mapping[str, Any],
) -> dict[str, Any]:
    """Load an immutable host observation receipt for the optional zero policy.

    This is deliberately a separate input from the runtime adapter.  The
    producer does not synthesize observation from wall time, file mtimes,
    terminal status, or a later poll.
    """
    path = _regular_file(path, "host observation receipt")
    receipt = _read_json(path, "host observation receipt")
    if not isinstance(receipt, Mapping) or receipt.get("schema") != OBSERVATION_SCHEMA:
        raise OutcomeLedgerError(f"unsupported host observation receipt schema: {path}")
    if receipt.get("run_id") != binding["run_id"] or receipt.get("seed") != binding["seed"]:
        raise OutcomeLedgerError(f"host observation receipt run/seed mismatch: {path}")
    if receipt.get("plan_sha256") != binding["plan_sha256"]:
        raise OutcomeLedgerError(f"host observation receipt plan binding mismatch: {path}")
    if receipt.get("panel_manifest_sha256") != panel["manifest_sha256"]:
        raise OutcomeLedgerError(f"host observation receipt panel binding mismatch: {path}")
    if receipt.get("challenge_sha256") != panel["challenge_sha256"]:
        raise OutcomeLedgerError(f"host observation receipt challenge binding mismatch: {path}")
    if receipt.get("status") != "complete":
        raise OutcomeLedgerError(f"host observation receipt is not complete: {path}")
    for key in ("query_solutions_read", "routing_or_selection_performed"):
        if receipt.get(key) is not False:
            raise OutcomeLedgerError(f"host observation receipt violates {key}: {path}")
    tasks = receipt.get("tasks")
    if not isinstance(tasks, Mapping):
        raise OutcomeLedgerError(f"host observation receipt tasks must be an object: {path}")
    normalized: dict[str, dict[str, Any]] = {}
    for task_id, value in tasks.items():
        if task_id not in panel["task_ids"]:
            raise OutcomeLedgerError(f"host observation receipt task is outside panel: {task_id}")
        if not isinstance(value, Mapping):
            raise OutcomeLedgerError(f"host observation entry is not an object: {task_id}")
        status = value.get("status")
        if status not in {"active_through_budget", "terminal_after_budget", "infrastructure_invalid"}:
            raise OutcomeLedgerError(f"invalid host observation status for {task_id}: {status!r}")
        evidence = value.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise OutcomeLedgerError(f"host observation evidence is missing for {task_id}")
        if status in {"active_through_budget", "terminal_after_budget"}:
            admitted = value.get("admitted_unix")
            if admitted is not None and (not _finite(admitted) or float(admitted) < 0):
                raise OutcomeLedgerError(f"host observation admitted_unix is invalid for {task_id}")
            active_through = value.get("active_through_unix")
            if not _finite(active_through) or float(active_through) < 0:
                raise OutcomeLedgerError(f"host observation active_through_unix is missing for {task_id}")
            normalized[task_id] = {
                "status": status,
                "admitted_unix": float(admitted) if admitted is not None else None,
                "active_through_unix": float(active_through),
                "evidence": evidence,
            }
        else:
            normalized[task_id] = {
                "status": status,
                "admitted_unix": value.get("admitted_unix"),
                "evidence": evidence,
            }
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "run_id": str(receipt["run_id"]),
        "seed": int(receipt["seed"]),
        "tasks": normalized,
    }


def _capture_execution_file(path: Path) -> Path:
    """Resolve one registered-capture execution directory to EXECUTION.json."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "EXECUTION.json"
    return _regular_file(path, "registered capture execution")


def _capture_path_value(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise OutcomeLedgerError(f"{label} is missing")
    return _regular_file(Path(value), label)


def _capture_ack_json_bytes(value: Any) -> bytes:
    """Match acknowledge_arc_early_snapshot_remote_clock.py's hash encoding."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _capture_ack_host(value: Any, label: str = "capture ACK host") -> str:
    if not isinstance(value, str) or not value or any(
        char.isspace() or char == "\x00" for char in value
    ):
        raise OutcomeLedgerError(f"{label} must be a nonempty explicit host without whitespace")
    if value.startswith("-"):
        raise OutcomeLedgerError(f"{label} must not start with '-'")
    return value


def _capture_false_flag(value: Any, label: str) -> None:
    if value is not False:
        raise OutcomeLedgerError(f"registered capture violates {label}")


def _load_registered_capture(
    path: Path,
    *,
    binding: Mapping[str, Any],
    panel: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the immutable registered-capture execution binding.

    The capture worker is a separate host process.  Hashes are therefore
    checked again here instead of trusting path names or a mutable dashboard
    curve.  The plan path in the capture config may be a prepared copy of the
    run plan; its content hash must match the generation binding.
    """
    execution_path = _capture_execution_file(path)
    execution = _read_json(execution_path, "registered capture execution")
    if not isinstance(execution, Mapping) or execution.get("schema_version") != CAPTURE_EXECUTION_SCHEMA:
        raise OutcomeLedgerError(f"unsupported registered capture execution schema: {execution_path}")
    if execution.get("run_id") != binding["run_id"]:
        raise OutcomeLedgerError(f"registered capture run binding mismatch: {execution_path}")
    if execution.get("stage") != "text":
        raise OutcomeLedgerError(f"registered capture stage is not text: {execution_path}")
    if execution.get("execution_id") != execution_path.parent.name:
        raise OutcomeLedgerError(f"registered capture execution identity mismatch: {execution_path}")
    if execution.get("plan_sha256") != binding["plan_sha256"]:
        raise OutcomeLedgerError(f"registered capture plan hash mismatch: {execution_path}")
    if execution.get("challenge_sha256") != panel["challenge_sha256"]:
        raise OutcomeLedgerError(f"registered capture challenge hash mismatch: {execution_path}")
    for key in ("query_labels_read", "remote_writes", "scoring_performed", "model_feedback_sent"):
        _capture_false_flag(execution.get(key), key)
    if execution.get("task_count") != panel["task_count"]:
        raise OutcomeLedgerError(f"registered capture task count mismatch: {execution_path}")

    config_path = _capture_path_value(execution.get("config_path"), "registered capture config path")
    config_sha = execution.get("config_sha256")
    if not isinstance(config_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", config_sha):
        raise OutcomeLedgerError(f"registered capture config hash is malformed: {execution_path}")
    if sha256_file(config_path) != config_sha:
        raise OutcomeLedgerError(f"registered capture config hash mismatch: {config_path}")
    config = _read_json(config_path, "registered capture config")
    if not isinstance(config, Mapping):
        raise OutcomeLedgerError(f"registered capture config is not an object: {config_path}")
    if config.get("schema") not in {None, CAPTURE_CONFIG_SCHEMA}:
        raise OutcomeLedgerError(f"unsupported registered capture config schema: {config_path}")
    config_expected = {
        "run_id": binding["run_id"],
        "stage": "text",
        "execution_id": execution["execution_id"],
        "plan_sha256": binding["plan_sha256"],
        "challenge_sha256": panel["challenge_sha256"],
        "output_root": execution.get("output_root"),
    }
    for key, expected in config_expected.items():
        if config.get(key) != expected:
            raise OutcomeLedgerError(f"registered capture config binding mismatch for {key}: {config_path}")
    for key in ("query_labels_read", "remote_writes", "scoring_performed", "model_feedback_sent"):
        if key in config:
            _capture_false_flag(config.get(key), key)

    config_plan = _capture_path_value(config.get("plan_path", execution.get("plan_path")),
                                      "registered capture plan path")
    if sha256_file(config_plan) != binding["plan_sha256"]:
        raise OutcomeLedgerError(f"registered capture config plan content mismatch: {config_plan}")
    execution_plan = _capture_path_value(execution.get("plan_path"), "registered capture execution plan path")
    if sha256_file(execution_plan) != binding["plan_sha256"]:
        raise OutcomeLedgerError(f"registered capture execution plan content mismatch: {execution_plan}")
    config_challenges = _capture_path_value(
        config.get("challenges_path", execution.get("challenges_path")),
        "registered capture challenges path",
    )
    if sha256_file(config_challenges) != panel["challenge_sha256"]:
        raise OutcomeLedgerError(f"registered capture config challenge content mismatch: {config_challenges}")
    execution_challenges = _capture_path_value(
        execution.get("challenges_path"), "registered capture execution challenges path"
    )
    if sha256_file(execution_challenges) != panel["challenge_sha256"]:
        raise OutcomeLedgerError(
            f"registered capture execution challenge content mismatch: {execution_challenges}"
        )

    output_root = _directory(Path(str(execution.get("output_root"))), "registered capture output root")
    expected_execution = output_root / "executions" / str(execution["execution_id"])
    if expected_execution.resolve() != execution_path.parent.resolve():
        raise OutcomeLedgerError("registered capture execution/output-root binding mismatch")
    snapshot_root = expected_execution / "predictions" / "snapshots"
    if snapshot_root.exists() and (snapshot_root.is_symlink() or not snapshot_root.is_dir()):
        raise OutcomeLedgerError("registered capture prediction snapshot root is not a regular directory")
    return {
        "execution_path": str(execution_path),
        "execution_sha256": sha256_file(execution_path),
        "execution_id": str(execution["execution_id"]),
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "output_root": str(output_root),
        "snapshot_root": str(snapshot_root),
        "plan_path": str(execution_plan),
        "challenges_path": str(execution_challenges),
        "execution": dict(execution),
    }


def _load_capture_clock_binding(
    path: Path,
    *,
    binding: Mapping[str, Any],
    panel: Mapping[str, Any],
    capture: Mapping[str, Any],
) -> dict[str, Any]:
    """Load a bounded remote-minus-host clock receipt.

    The measurement utility's point samples are intentionally insufficient for
    an entire run.  This adapter accepts only a receipt that explicitly states
    the host validity interval and offset error bound.  A missing interval or
    an interval that does not cover a candidate publication is ambiguous and
    is never treated as an equal-clock assumption.
    """
    path = _regular_file(path, "registered capture clock receipt")
    receipt = _read_json(path, "registered capture clock receipt")
    if not isinstance(receipt, Mapping) or receipt.get("schema") != CAPTURE_CLOCK_SCHEMA:
        raise OutcomeLedgerError(f"unsupported registered capture clock schema: {path}")
    expected = {
        "run_id": binding["run_id"],
        "seed": binding["seed"],
        "execution_id": capture["execution_id"],
        "execution_sha256": capture["execution_sha256"],
        "plan_sha256": binding["plan_sha256"],
        "challenge_sha256": panel["challenge_sha256"],
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise OutcomeLedgerError(f"registered capture clock binding mismatch for {key}: {path}")
    if receipt.get("status") != "complete":
        raise OutcomeLedgerError(f"registered capture clock receipt is not complete: {path}")
    for key in ("query_labels_read", "remote_writes", "scoring_performed", "model_feedback_sent"):
        _capture_false_flag(receipt.get(key), key)
    if receipt.get("extrapolation_allowed") is not False:
        raise OutcomeLedgerError("registered capture clock receipt permits extrapolation")
    evidence = receipt.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise OutcomeLedgerError("registered capture clock receipt lacks measurement evidence")
    source_hash = receipt.get("source_observation_sha256")
    if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise OutcomeLedgerError("registered capture clock receipt lacks source observation hash")
    source_path = _capture_path_value(
        receipt.get("source_observation_path"), "registered capture clock source observation path"
    )
    if sha256_file(source_path) != source_hash:
        raise OutcomeLedgerError("registered capture clock source observation hash mismatch")
    source_observation = _read_json(source_path, "registered capture clock source observation")
    if not isinstance(source_observation, Mapping) or not isinstance(source_observation.get("schema"), str):
        raise OutcomeLedgerError("registered capture clock source observation is not a receipt object")
    lower = receipt.get("remote_minus_host_lower_seconds")
    upper = receipt.get("remote_minus_host_upper_seconds")
    valid_from = receipt.get("host_valid_from_unix")
    valid_until = receipt.get("host_valid_until_unix")
    if not all(_finite(value) for value in (lower, upper, valid_from, valid_until)):
        raise OutcomeLedgerError("registered capture clock bounds/validity are not finite")
    lower = float(lower)
    upper = float(upper)
    valid_from = float(valid_from)
    valid_until = float(valid_until)
    if lower > upper:
        raise OutcomeLedgerError("registered capture clock offset bounds are reversed")
    if valid_from < 0 or valid_until <= valid_from:
        raise OutcomeLedgerError("registered capture clock validity interval is invalid")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "source_observation_path": str(source_path),
        "source_observation_sha256": source_hash,
        "remote_minus_host_lower_seconds": lower,
        "remote_minus_host_upper_seconds": upper,
        "host_valid_from_unix": valid_from,
        "host_valid_until_unix": valid_until,
        "evidence": evidence,
    }


def _capture_snapshot_paths(snapshot_root: Path) -> list[Path]:
    if not snapshot_root.exists():
        return []
    if snapshot_root.is_symlink() or not snapshot_root.is_dir():
        raise OutcomeLedgerError("registered capture snapshot root is not a regular directory")
    paths: list[Path] = []
    for path in sorted(snapshot_root.iterdir(), key=lambda item: item.name):
        if path.is_symlink():
            raise OutcomeLedgerError(f"registered capture snapshot is a symlink: {path}")
        if not path.is_dir():
            raise OutcomeLedgerError(f"registered capture snapshot is not a directory: {path}")
        # A directory without COMPLETE.json is an interrupted publication and
        # is not a durable prediction receipt.  It is ignored rather than
        # promoted to an outcome.
        if (path / "COMPLETE.json").exists():
            paths.append(path)
    return paths


def _load_capture_snapshot(
    snapshot: Path,
    *,
    capture: Mapping[str, Any],
    binding: Mapping[str, Any],
    panel: Mapping[str, Any],
) -> dict[str, Any]:
    complete_path = _regular_file(snapshot / "COMPLETE.json", "registered capture completion marker")
    complete = _read_json(complete_path, "registered capture completion marker")
    if not isinstance(complete, Mapping) or complete.get("schema_version") != CAPTURE_COMPLETE_SCHEMA:
        raise OutcomeLedgerError(f"unsupported registered capture completion schema: {complete_path}")
    snapshot_id = snapshot.name
    if complete.get("status") != "complete" or complete.get("snapshot_id") != snapshot_id:
        raise OutcomeLedgerError(f"registered capture completion identity mismatch: {complete_path}")
    manifest_path = _regular_file(snapshot / "manifest.json", "registered capture snapshot manifest")
    submission_path = _regular_file(snapshot / "submission.json", "registered capture snapshot submission")
    receipt_path = _regular_file(snapshot / "receipt.json", "registered capture prediction receipt")
    manifest = _read_json(manifest_path, "registered capture snapshot manifest")
    submission = _read_json(submission_path, "registered capture snapshot submission")
    receipt = _read_json(receipt_path, "registered capture prediction receipt")
    if not isinstance(manifest, Mapping) or manifest.get("schema_version") != CAPTURE_MANIFEST_SCHEMA:
        raise OutcomeLedgerError(f"unsupported registered capture manifest schema: {manifest_path}")
    if manifest.get("run_id") != binding["run_id"] or manifest.get("challenge_sha256") != panel["challenge_sha256"]:
        raise OutcomeLedgerError(f"registered capture snapshot manifest binding mismatch: {manifest_path}")
    if manifest.get("expected_tasks") != panel["task_count"] or manifest.get("expected_queries") != panel["expected_queries"]:
        raise OutcomeLedgerError(f"registered capture snapshot denominator mismatch: {manifest_path}")
    if manifest.get("selection_uses_query_labels") is not False:
        raise OutcomeLedgerError(f"registered capture snapshot selection is not label-free: {manifest_path}")
    if not isinstance(submission, Mapping) or set(submission) != set(panel["task_ids"]):
        raise OutcomeLedgerError(f"registered capture submission task coverage mismatch: {submission_path}")
    if not isinstance(receipt, Mapping) or receipt.get("schema_version") != CAPTURE_RECEIPT_SCHEMA:
        raise OutcomeLedgerError(f"unsupported registered capture receipt schema: {receipt_path}")
    if receipt.get("run_id") != binding["run_id"] or receipt.get("snapshot_id") != snapshot_id:
        raise OutcomeLedgerError(f"registered capture receipt binding mismatch: {receipt_path}")
    if receipt.get("scoring_performed") is not False or receipt.get("query_labels_or_solutions_loaded") is not False:
        raise OutcomeLedgerError(f"registered capture receipt is not label-free: {receipt_path}")
    if receipt.get("model_feedback_sent") is not False:
        raise OutcomeLedgerError(f"registered capture receipt contains model feedback: {receipt_path}")
    published = receipt.get("submission_durable_unix")
    if not _finite(published) or float(published) < 0:
        raise OutcomeLedgerError(f"registered capture receipt has invalid durable timestamp: {receipt_path}")
    submission_sha = complete.get("submission_sha256")
    manifest_sha = complete.get("manifest_sha256")
    receipt_sha = complete.get("receipt_sha256")
    if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
               for value in (submission_sha, manifest_sha, receipt_sha)):
        raise OutcomeLedgerError(f"registered capture completion hashes are malformed: {complete_path}")
    if submission_sha != manifest.get("submission_sha256") or submission_sha != canonical_sha256(submission):
        raise OutcomeLedgerError(f"registered capture submission hash mismatch: {snapshot}")
    if manifest_sha != sha256_file(manifest_path) or receipt_sha != sha256_file(receipt_path):
        raise OutcomeLedgerError(f"registered capture durable receipt hash mismatch: {snapshot}")
    if receipt.get("submission_path") != str(submission_path.resolve()) or receipt.get("manifest_path") != str(manifest_path.resolve()):
        raise OutcomeLedgerError(f"registered capture receipt paths do not bind snapshot: {receipt_path}")
    complete_published = complete.get("published_unix")
    if not _finite(complete_published) or float(complete_published) < float(published):
        raise OutcomeLedgerError(f"registered capture completion timestamp is invalid: {complete_path}")
    # Validate every task's query slots before any host-side score is taken.
    for task_id in panel["task_ids"]:
        _validate_attempt_list(submission, task_id, len(panel["task_ids"]) and _capture_query_count(panel, task_id, submission))
    return {
        "snapshot_id": snapshot_id,
        "snapshot_directory": str(snapshot.resolve()),
        "manifest_path": str(manifest_path),
        "submission_path": str(submission_path),
        "receipt_path": str(receipt_path),
        "complete_path": str(complete_path),
        "manifest_sha256": manifest_sha,
        "submission_sha256": submission_sha,
        "receipt_sha256": receipt_sha,
        "complete_sha256": sha256_file(complete_path),
        "host_published_unix": float(published),
        "submission": dict(submission),
    }


def _capture_query_count(panel: Mapping[str, Any], task_id: str, submission: Mapping[str, Any]) -> int:
    """Return a query count without opening challenge/query data.

    The public panel manifest carries only the total count.  Registered
    capture's immutable submission is required to cover every task; its row
    count is therefore the only label-free per-task cardinality available to
    this producer.
    """
    rows = submission.get(task_id)
    if not isinstance(rows, list) or not rows:
        raise OutcomeLedgerError(f"registered capture submission has no queries for {task_id}")
    return len(rows)


def _load_registered_capture_snapshots(
    capture: Mapping[str, Any], *, binding: Mapping[str, Any], panel: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    snapshots: dict[str, list[dict[str, Any]]] = {task_id: [] for task_id in panel["task_ids"]}
    for snapshot_path in _capture_snapshot_paths(Path(capture["snapshot_root"])):
        snapshot = _load_capture_snapshot(snapshot_path, capture=capture, binding=binding, panel=panel)
        submission = snapshot.pop("submission")
        for task_id in panel["task_ids"]:
            snapshot_for_task = dict(snapshot)
            snapshot_for_task["rows"] = submission[task_id]
            snapshots[task_id].append(snapshot_for_task)
    return snapshots


def _capture_execution_expected_hosts(
    capture: Mapping[str, Any], binding: Mapping[str, Any]
) -> set[str]:
    """Return host identities that the capture/plan explicitly binds, if any."""
    values: set[str] = set()
    execution = capture.get("execution")
    if isinstance(execution, Mapping):
        for key in ("ssh_host", "remote_host"):
            value = execution.get(key)
            if isinstance(value, str) and value:
                values.add(value)
    plan = binding.get("plan")
    if isinstance(plan, Mapping):
        for key in ("ssh_host", "remote_host", "capture_ssh_host", "capture_remote_host"):
            value = plan.get(key)
            if isinstance(value, str) and value:
                values.add(value)
    return values


def _load_capture_ack_directory(
    path: Path,
    *,
    capture: Mapping[str, Any],
    binding: Mapping[str, Any],
    panel: Mapping[str, Any],
    snapshots: Mapping[str, Sequence[Mapping[str, Any]]],
    expected_host: str,
) -> dict[str, Any]:
    """Load verified remote-clock ACKs for an already validated capture.

    ``acknowledge_arc_early_snapshot_remote_clock.py`` proves only that a
    complete local snapshot existed before a read-only remote clock query.  It
    intentionally does not prove an exact publication timestamp.  This loader
    therefore binds every ACK to the capture's immutable artifact hashes and
    uses the explicit expected host as an additional identity check.
    """
    ack_root = _directory(path, "capture ACK directory")
    expected_host = _capture_ack_host(expected_host)
    execution_hosts = _capture_execution_expected_hosts(capture, binding)
    if execution_hosts and expected_host not in execution_hosts:
        raise OutcomeLedgerError(
            "capture ACK host does not match capture execution/plan host: "
            f"{expected_host!r} not in {sorted(execution_hosts)!r}"
        )

    # A single snapshot may occur once per task in the capture map.  Collapse
    # those task views to one immutable identity and reject any disagreement.
    by_snapshot_id: dict[str, dict[str, Any]] = {}
    for task_candidates in snapshots.values():
        for candidate in task_candidates:
            snapshot_id = str(candidate["snapshot_id"])
            prior = by_snapshot_id.get(snapshot_id)
            if prior is None:
                by_snapshot_id[snapshot_id] = dict(candidate)
                continue
            for key in (
                "snapshot_directory", "complete_path", "complete_sha256",
                "manifest_sha256", "submission_sha256", "receipt_sha256",
            ):
                if prior.get(key) != candidate.get(key):
                    raise OutcomeLedgerError(
                        f"capture snapshot identity disagrees across tasks: {snapshot_id}"
                    )

    receipts: dict[str, dict[str, Any]] = {}
    entries = sorted(ack_root.iterdir(), key=lambda item: item.name)
    for ack_path in entries:
        if ack_path.is_symlink():
            raise OutcomeLedgerError(f"capture ACK entry is a symlink: {ack_path}")
        if not ack_path.is_file():
            raise OutcomeLedgerError(f"capture ACK entry is not a regular file: {ack_path}")
        if ack_path.suffix != ".json":
            continue
        receipt = _read_json(ack_path, "capture ACK receipt")
        if not isinstance(receipt, Mapping) or receipt.get("schema_version") != CAPTURE_ACK_SCHEMA:
            raise OutcomeLedgerError(f"unsupported capture ACK receipt schema: {ack_path}")
        if receipt.get("status") != "complete":
            raise OutcomeLedgerError(f"capture ACK receipt is not complete: {ack_path}")
        claimed_ack_hash = receipt.get("ack_sha256")
        if not isinstance(claimed_ack_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed_ack_hash):
            raise OutcomeLedgerError(f"capture ACK hash is malformed: {ack_path}")
        unhashed = dict(receipt)
        unhashed.pop("ack_sha256", None)
        if _sha256_bytes(_capture_ack_json_bytes(unhashed)) != claimed_ack_hash:
            raise OutcomeLedgerError(f"capture ACK hash mismatch: {ack_path}")

        input_snapshot = receipt.get("input_snapshot")
        if not isinstance(input_snapshot, Mapping):
            raise OutcomeLedgerError(f"capture ACK input_snapshot is missing: {ack_path}")
        if input_snapshot.get("run_id") != binding["run_id"]:
            raise OutcomeLedgerError(f"capture ACK run binding mismatch: {ack_path}")
        if input_snapshot.get("query_labels_read_by_ack") is not False:
            raise OutcomeLedgerError(f"capture ACK is not label-free: {ack_path}")
        snapshot_id = input_snapshot.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise OutcomeLedgerError(f"capture ACK snapshot identity is missing: {ack_path}")
        candidate = by_snapshot_id.get(snapshot_id)
        if candidate is None:
            raise OutcomeLedgerError(
                f"capture ACK snapshot is not present in the bound capture execution: {snapshot_id}"
            )
        # The ACK utility carries all immutable artifact identities.  Require
        # exact equality with the already loaded capture rather than trusting
        # an ACK path or a snapshot name.
        for key in (
            "snapshot_id", "snapshot_directory", "complete_path", "complete_sha256",
            "manifest_path", "manifest_sha256", "submission_path", "submission_sha256",
            "receipt_path", "receipt_sha256",
        ):
            expected = candidate.get(key)
            actual = input_snapshot.get(key)
            if key.endswith("_path"):
                if not isinstance(actual, str) or not isinstance(expected, str):
                    raise OutcomeLedgerError(f"capture ACK {key} is missing: {ack_path}")
                try:
                    actual = str(Path(actual).expanduser().resolve())
                except OSError as exc:
                    raise OutcomeLedgerError(f"capture ACK {key} path is invalid: {ack_path}") from exc
                expected = str(Path(expected).resolve())
            if actual != expected:
                raise OutcomeLedgerError(f"capture ACK {key} binding mismatch: {ack_path}")

        sample = receipt.get("remote_clock_sample")
        if not isinstance(sample, Mapping):
            raise OutcomeLedgerError(f"capture ACK remote clock sample is missing: {ack_path}")
        sample_host = sample.get("ssh_host")
        if sample_host != expected_host:
            raise OutcomeLedgerError(
                f"capture ACK SSH host mismatch: expected {expected_host!r}, got {sample_host!r}"
            )
        if sample.get("remote_time_read_completed") is not True:
            raise OutcomeLedgerError(f"capture ACK remote clock read is incomplete: {ack_path}")
        if sample.get("remote_writes") is not False:
            raise OutcomeLedgerError(f"capture ACK remote clock read was not read-only: {ack_path}")
        availability = receipt.get("availability")
        if not isinstance(availability, Mapping):
            raise OutcomeLedgerError(f"capture ACK availability binding is missing: {ack_path}")
        if availability.get("bound") != "upper_bound":
            raise OutcomeLedgerError(f"capture ACK availability is not an upper bound: {ack_path}")
        if availability.get("wallclock_offset_assumed") is not False:
            raise OutcomeLedgerError(f"capture ACK assumes a wall-clock offset: {ack_path}")
        if availability.get("exact_snapshot_publication_time") is not False:
            raise OutcomeLedgerError(f"capture ACK claims an exact publication time: {ack_path}")
        remote_ack = availability.get("snapshot_available_by_remote_unix")
        sample_ack = sample.get("remote_ack_unix")
        if not _finite(remote_ack) or not _finite(sample_ack) or float(remote_ack) != float(sample_ack):
            raise OutcomeLedgerError(f"capture ACK remote timestamp binding is invalid: {ack_path}")
        remote_ack = float(remote_ack)
        if remote_ack < 0:
            raise OutcomeLedgerError(f"capture ACK remote timestamp is negative: {ack_path}")
        if receipt.get("query_labels_read") is not False or receipt.get("model_requests") != 0:
            raise OutcomeLedgerError(f"capture ACK receipt is not model/label-free: {ack_path}")
        if receipt.get("remote_writes") is not False:
            raise OutcomeLedgerError(f"capture ACK receipt contains remote writes: {ack_path}")
        if snapshot_id in receipts:
            raise OutcomeLedgerError(f"duplicate capture ACK for snapshot: {snapshot_id}")
        receipts[snapshot_id] = {
            "path": str(ack_path.resolve()),
            "sha256": sha256_file(ack_path),
            "ack_sha256": claimed_ack_hash,
            "snapshot_id": snapshot_id,
            "remote_ack_unix": remote_ack,
            "ssh_host": expected_host,
            "input_snapshot": dict(input_snapshot),
        }

    return {
        "directory": str(ack_root),
        "directory_sha256": canonical_sha256(
            {snapshot_id: value["sha256"] for snapshot_id, value in sorted(receipts.items())}
        ),
        "expected_host": expected_host,
        "receipts": receipts,
    }


def _capture_timing(
    candidate: Mapping[str, Any], *, clock: Mapping[str, Any], admitted: float, horizon: float
) -> tuple[str, float, float]:
    host_published = float(candidate["host_published_unix"])
    if not (clock["host_valid_from_unix"] <= host_published <= clock["host_valid_until_unix"]):
        return "ambiguous", math.nan, math.nan
    lower = host_published + float(clock["remote_minus_host_lower_seconds"])
    upper = host_published + float(clock["remote_minus_host_upper_seconds"])
    if upper < admitted:
        return "invalid_before_admission", lower, upper
    if lower <= admitted <= upper:
        return "ambiguous", lower, upper
    if upper < horizon:
        return "before", lower, upper
    if lower > horizon:
        return "after", lower, upper
    # Equality or an interval straddling B is intentionally not classified.
    return "ambiguous", lower, upper


def _parse_seed(value: Any, label: str) -> int:
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return int(value)
    raise OutcomeLedgerError(f"{label} must bind an integer seed")


def _safe_snapshot_directory(checkpoint_root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise OutcomeLedgerError("checkpoint snapshot_directory must be relative")
    relative = Path(value)
    if len(relative.parts) != 1 or relative.name in {".", ".."}:
        raise OutcomeLedgerError("checkpoint snapshot_directory must be one child directory")
    snapshot = checkpoint_root / relative
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise OutcomeLedgerError(f"checkpoint snapshot directory is not a regular directory: {snapshot}")
    resolved_root = checkpoint_root.resolve()
    resolved = snapshot.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise OutcomeLedgerError("checkpoint snapshot escapes checkpoint root")
    return resolved


def _validate_attempt_list(submission: Any, task_id: str, query_count: int) -> list[Mapping[str, Any]]:
    if not isinstance(submission, Mapping):
        raise OutcomeLedgerError("checkpoint submission must be an object")
    rows = submission.get(task_id)
    if not isinstance(rows, list) or len(rows) != query_count:
        raise OutcomeLedgerError(f"checkpoint submission coverage is incomplete for {task_id}")
    normalized: list[Mapping[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or "attempt_1" not in row or "attempt_2" not in row:
            raise OutcomeLedgerError(f"checkpoint attempt slots are incomplete for {task_id}/{index}")
        normalized.append(row)
    return normalized


def _validate_task_records(records: Any, task_id: str, query_count: int) -> None:
    if not isinstance(records, list):
        raise OutcomeLedgerError("checkpoint task_records must be a list")
    seen: set[int] = set()
    for row in records:
        if not isinstance(row, Mapping) or row.get("task_id") != task_id:
            raise OutcomeLedgerError(f"checkpoint task_records contain an unrelated task: {task_id}")
        index = row.get("test_index")
        if type(index) is not int or index < 0 or index >= query_count or index in seen:
            raise OutcomeLedgerError(f"checkpoint task_records have invalid test indices: {task_id}")
        seen.add(index)
        if row.get("error"):
            raise OutcomeLedgerError(f"checkpoint task_records contain a worker error: {task_id}")
        audit = row.get("audit")
        if isinstance(audit, Mapping) and audit.get("protocol_clean") is False:
            raise OutcomeLedgerError(f"checkpoint task_records violate protocol cleanliness: {task_id}")
    if seen != set(range(query_count)):
        raise OutcomeLedgerError(f"checkpoint task_records do not cover all queries: {task_id}")


def _score_task(rows: Sequence[Mapping[str, Any]], targets: Sequence[Any]) -> tuple[float, int, int]:
    top1 = top2 = available = 0
    for row, target in zip(rows, targets):
        first = row.get("attempt_1")
        second = row.get("attempt_2")
        first_correct = bool(first) and first == target
        second_correct = bool(second) and second == target
        top1 += int(first_correct)
        top2 += int(first_correct or second_correct)
        available += int(bool(first) or bool(second))
    return top2 / len(targets), top1, available


def _admission_for_task(pilot: Path, task_id: str, seed: int, run_id: str) -> tuple[dict[str, Any] | None, Path | None, str | None]:
    path = pilot / "host_admissions" / f"{task_id}.json"
    if not path.exists():
        return None, None, None
    try:
        marker = _read_json(path, "task admission marker")
        if not isinstance(marker, Mapping) or marker.get("schema") != ADMISSION_SCHEMA:
            raise OutcomeLedgerError("unsupported task admission marker schema")
        if marker.get("task_id") != task_id:
            raise OutcomeLedgerError("task admission marker task mismatch")
        marker_seed = _parse_seed(marker.get("seed"), "task admission marker seed")
        if marker_seed != seed:
            raise OutcomeLedgerError("task admission marker seed mismatch")
        if marker.get("run_id") is not None and marker.get("run_id") != run_id:
            raise OutcomeLedgerError("task admission marker run mismatch")
        admitted = _nonnegative(marker.get("admitted_unix"), "task admission admitted_unix")
        return dict(marker), path, None
    except OutcomeLedgerError as exc:
        return None, path, str(exc)


def _checkpoint_paths(checkpoint_root: Path, task_id: str) -> list[Path]:
    if not checkpoint_root.exists():
        return []
    if checkpoint_root.is_symlink() or not checkpoint_root.is_dir():
        raise OutcomeLedgerError(f"host checkpoint root is not a regular directory: {checkpoint_root}")
    paths: list[Path] = []
    for path in sorted(checkpoint_root.glob(f"{task_id}-*.json")):
        if path.is_symlink() or not path.is_file():
            raise OutcomeLedgerError(f"checkpoint marker is not a regular file: {path}")
        match = _CHECKPOINT_NAME.fullmatch(path.name)
        if match is None or match.group("task") != task_id:
            raise OutcomeLedgerError(f"unexpected checkpoint marker name: {path.name}")
        paths.append(path)
    return paths


def _inspect_checkpoint(
    marker_path: Path,
    *,
    checkpoint_root: Path,
    task_id: str,
    seed: int,
    run_id: str,
    admitted_unix: float,
    horizon_unix: float,
    targets: Sequence[Any],
    panel: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Return candidate, reason, and whether marker is after the horizon."""
    try:
        marker = _read_json(marker_path, "task publication marker")
        if not isinstance(marker, Mapping) or marker.get("schema") != PUBLICATION_SCHEMA:
            raise OutcomeLedgerError("unsupported task publication marker schema")
        if marker.get("task_id") != task_id:
            raise OutcomeLedgerError("task publication marker task mismatch")
        sequence = marker.get("checkpoint_sequence")
        if type(sequence) is not int or sequence <= 0:
            raise OutcomeLedgerError("task publication checkpoint_sequence is invalid")
        match = _CHECKPOINT_NAME.fullmatch(marker_path.name)
        if match is None or int(match.group("sequence")) != sequence:
            raise OutcomeLedgerError("task publication filename/sequence mismatch")
        marker_seed = _parse_seed(marker.get("seed", seed), "task publication marker seed")
        if marker_seed != seed:
            raise OutcomeLedgerError("task publication marker seed mismatch")
        if marker.get("run_id") is not None and marker.get("run_id") != run_id:
            raise OutcomeLedgerError("task publication marker run mismatch")
        marker_admitted = _nonnegative(marker.get("admitted_unix"), "task publication admitted_unix")
        if marker_admitted != admitted_unix:
            raise OutcomeLedgerError("task publication/admission timestamp mismatch")
        published = _nonnegative(marker.get("published_unix"), "task publication published_unix")
        if published < admitted_unix:
            raise OutcomeLedgerError("task publication precedes admission")
        if published > horizon_unix:
            return None, None, True
        snapshot = _safe_snapshot_directory(checkpoint_root, marker.get("snapshot_directory"))
        submission_path = snapshot / "submission.json"
        records_path = snapshot / "task_records.json"
        submission = _read_json(submission_path, "immutable checkpoint submission")
        task_records = _read_json(records_path, "immutable checkpoint task records")
        if marker.get("submission_sha256") != canonical_sha256(submission):
            raise OutcomeLedgerError("checkpoint submission canonical hash mismatch")
        if marker.get("records_sha256") != canonical_sha256(task_records):
            raise OutcomeLedgerError("checkpoint task-record canonical hash mismatch")
        if not isinstance(task_records, list) or marker.get("record_count") != len(task_records):
            raise OutcomeLedgerError("checkpoint record count mismatch")
        rows = _validate_attempt_list(submission, task_id, len(targets))
        _validate_task_records(task_records, task_id, len(targets))
        credit, top1_count, available = _score_task(rows, targets)
        checkpoint_binding = {
            "checkpoint_id": f"{task_id}-{sequence:08d}",
            "marker_path": str(marker_path),
            "marker_sha256": sha256_file(marker_path),
            "snapshot_directory": str(snapshot),
            "submission_sha256": marker["submission_sha256"],
            "records_sha256": marker["records_sha256"],
            "submission_file_sha256": sha256_file(submission_path),
            "records_file_sha256": sha256_file(records_path),
            "checkpoint_sequence": sequence,
            "admitted_unix": admitted_unix,
            "published_unix": published,
            "horizon_unix": horizon_unix,
        }
        return {
            "checkpoint": checkpoint_binding,
            "published_unix": published,
            "checkpoint_sequence": sequence,
            "fractional_top2_credit": credit,
            "top1_correct_count": top1_count,
            "available_query_count": available,
            "query_count": len(targets),
        }, None, False
    except (OutcomeLedgerError, OSError) as exc:
        # The caller converts an invalid pre-horizon artifact to an explicit
        # infrastructure-invalid record; it never turns it into a zero score.
        return None, str(exc), False


def _record_from_capture_ack(
    base: Mapping[str, Any],
    *,
    binding: Mapping[str, Any],
    targets: Sequence[Any],
    task_id: str,
    admitted: float,
    horizon: float,
    registered_capture: Mapping[str, Any],
) -> dict[str, Any]:
    """Record separately declared ACK-banking-policy credit from ACK receipts.

    An ACK says that a complete snapshot existed no later than its remote
    timestamp.  It does not say when the snapshot became available exactly,
    nor that an unacknowledged snapshot did not exist before the horizon.  The
    ordinary ``fractional_top2_credit`` field therefore remains unknown in
    this mode; the selected ACKed candidate is exposed separately as ACK-
    banked credit.  That credit is not a lower bound on the original
    latest-publication-by-horizon score: a later unacknowledged candidate could
    replace it before the horizon.
    """
    capture = registered_capture["capture"]
    snapshots = registered_capture["snapshots"].get(task_id, [])
    ack = registered_capture["ack"]
    ack_receipts = ack["receipts"]
    eligible: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    missing_or_late = 0
    pre_admission = 0
    for candidate in snapshots:
        receipt = ack_receipts.get(str(candidate["snapshot_id"]))
        if receipt is None:
            # Absence of an ACK is deliberately not evidence of absence by B.
            missing_or_late += 1
            continue
        remote_ack = float(receipt["remote_ack_unix"])
        if remote_ack < admitted:
            # A snapshot acknowledged before this task's admission cannot be
            # banked as this task's answer, but also does not prove anything
            # about the task's availability after admission.
            pre_admission += 1
            continue
        if remote_ack <= horizon:
            eligible.append((candidate, receipt))
        else:
            # An after-B ACK is still compatible with the snapshot having
            # become available before B; retain it as uncertainty.
            missing_or_late += 1

    base_capture = {
        **base,
        "capture_execution_id": capture["execution_id"],
        "capture_execution_sha256": capture["execution_sha256"],
        "capture_ack_directory": ack["directory"],
        "capture_ack_directory_sha256": ack["directory_sha256"],
        "capture_ack_host": ack["expected_host"],
        "capture_snapshot_count": len(snapshots),
        "capture_ack_count": len(ack_receipts),
        "capture_ack_eligible_count": len(eligible),
        "capture_ack_missing_or_late_count": missing_or_late,
        "capture_ack_pre_admission_count": pre_admission,
        "admitted_unix": admitted,
        "horizon_unix": horizon,
        "observed_through_budget": False,
        "fractional_top2_credit": None,
        "elapsed_horizon_seconds": 0.0,
    }
    if not eligible:
        return {
            **base_capture,
            "outcome_class": "censored_or_insufficient_evidence" if (snapshots or pre_admission) else "unknown",
            "outcome_reason": (
                "capture ACK banking has no eligible snapshot by budget; missing or after-B ACKs do not prove unavailable"
            ),
            "ack_banked_fractional_top2_credit": 0.0,
            "ack_banked_top1_correct_count": 0,
            "ack_banked_available_query_count": 0,
            "ack_banked_query_count": len(targets),
        }

    # The selection key is the capture's original publication receipt, never
    # the remote ACK time or the host score.  Equal publication receipts with
    # distinct snapshots are not safely orderable.
    by_time: dict[float, set[str]] = {}
    for candidate, _receipt in eligible:
        by_time.setdefault(float(candidate["host_published_unix"]), set()).add(
            str(candidate["snapshot_id"])
        )
    if any(len(snapshot_ids) > 1 for snapshot_ids in by_time.values()):
        return {
            **base_capture,
            "outcome_class": "infrastructure_invalid",
            "outcome_reason": "capture ACK candidates have ambiguous original publication timestamps",
            "ack_banked_fractional_top2_credit": None,
            "ack_banked_top1_correct_count": None,
            "ack_banked_available_query_count": None,
            "ack_banked_query_count": len(targets),
        }
    candidate, receipt = max(
        eligible,
        key=lambda pair: (float(pair[0]["host_published_unix"]), str(pair[0]["snapshot_id"])),
    )
    credit, top1_count, available = _score_task(candidate["rows"], targets)
    return {
        **base_capture,
        "outcome_class": "censored_or_insufficient_evidence",
        "outcome_reason": (
            "capture ACK banks a separate policy credit; missing or after-B ACKs prevent an ordinary final-by-budget label"
        ),
        "ack_banked_fractional_top2_credit": credit,
        "ack_banked_top1_correct_count": top1_count,
        "ack_banked_available_query_count": available,
        "ack_banked_query_count": len(targets),
        "capture_ack_snapshot": {
            "snapshot_id": candidate["snapshot_id"],
            "original_host_published_unix": candidate["host_published_unix"],
            "remote_ack_unix": receipt["remote_ack_unix"],
            "ack_receipt_sha256": receipt["sha256"],
            "ack_sha256": receipt["ack_sha256"],
            "complete_sha256": candidate["complete_sha256"],
            "manifest_sha256": candidate["manifest_sha256"],
            "submission_sha256": candidate["submission_sha256"],
            "receipt_sha256": candidate["receipt_sha256"],
        },
    }


def _record_from_registered_capture(
    base: Mapping[str, Any],
    *,
    binding: Mapping[str, Any],
    panel: Mapping[str, Any],
    targets: Sequence[Any],
    task_id: str,
    admitted: float,
    horizon: float,
    registered_capture: Mapping[str, Any],
) -> dict[str, Any]:
    """Score the latest durable registered-capture snapshot at horizon B."""
    clock = registered_capture["clock"]
    candidates = registered_capture["snapshots"].get(task_id, [])
    before: list[dict[str, Any]] = []
    late = 0
    for candidate in candidates:
        if len(candidate["rows"]) != len(targets):
            return {
                **base,
                "capture_execution_id": registered_capture["capture"]["execution_id"],
                "capture_snapshot_count": len(candidates),
                "observed_through_budget": False,
                "fractional_top2_credit": None,
                "elapsed_horizon_seconds": 0.0,
                "outcome_class": "infrastructure_invalid",
                "outcome_reason": "registered_capture_query_count_mismatch",
                "registered_capture_clock_receipt_sha256": registered_capture["clock"]["sha256"],
            }
        timing, lower, upper = _capture_timing(
            candidate, clock=clock, admitted=admitted, horizon=horizon
        )
        candidate["remote_published_lower_unix"] = lower
        candidate["remote_published_upper_unix"] = upper
        if timing in {"ambiguous", "invalid_before_admission"}:
            return {
                **base,
                "capture_execution_id": registered_capture["capture"]["execution_id"],
                "capture_snapshot_count": len(candidates),
                "observed_through_budget": False,
                "fractional_top2_credit": None,
                "elapsed_horizon_seconds": 0.0,
                "outcome_class": "infrastructure_invalid",
                "outcome_reason": (
                    "registered_capture_clock_boundary_ambiguous"
                    if timing == "ambiguous"
                    else "registered_capture_publication_precedes_remote_admission"
                ),
                "registered_capture_clock_receipt_sha256": registered_capture["clock"]["sha256"],
            }
        if timing == "after":
            late += 1
        else:
            before.append(candidate)
    capture_base = {
        **base,
        "capture_execution_id": registered_capture["capture"]["execution_id"],
        "capture_execution_sha256": registered_capture["capture"]["execution_sha256"],
        "registered_capture_clock_receipt_sha256": registered_capture["clock"]["sha256"],
        "registered_capture_clock_source_observation_sha256": registered_capture["clock"]["source_observation_sha256"],
        "capture_snapshot_count": len(candidates),
        "capture_late_snapshot_count": late,
        "admitted_unix": admitted,
        "horizon_unix": horizon,
    }
    if before:
        # Host publication time is sufficient to order snapshots because the
        # remote-minus-host offset is common to the bounded receipt.  Equal
        # timestamps are not safely orderable and are refused above by the
        # same-timestamp guard.
        by_time: dict[float, set[str]] = {}
        for candidate in before:
            by_time.setdefault(float(candidate["host_published_unix"]), set()).add(
                str(candidate["snapshot_id"])
            )
        if any(len(snapshot_ids) > 1 for snapshot_ids in by_time.values()):
            return {
                **capture_base,
                "observed_through_budget": False,
                "fractional_top2_credit": None,
                "elapsed_horizon_seconds": 0.0,
                "outcome_class": "infrastructure_invalid",
                "outcome_reason": "registered_capture_ambiguous_same_timestamp_snapshots",
            }
        candidate = max(before, key=lambda item: (float(item["host_published_unix"]), str(item["snapshot_id"])))
        rows = candidate["rows"]
        credit, top1_count, available = _score_task(rows, targets)
        return {
            **capture_base,
            "observed_through_budget": True,
            "fractional_top2_credit": credit,
            "elapsed_horizon_seconds": float(binding["solver_budget_seconds"]),
            "outcome_class": "solved_within_budget" if credit > 0 else "not_solved_after_adequate_budget",
            "outcome_reason": "registered_capture_latest_snapshot_published_by_admission_plus_budget",
            "registered_capture_snapshot": {
                "snapshot_id": candidate["snapshot_id"],
                "host_published_unix": candidate["host_published_unix"],
                "remote_published_lower_unix": candidate["remote_published_lower_unix"],
                "remote_published_upper_unix": candidate["remote_published_upper_unix"],
                "receipt_sha256": candidate["receipt_sha256"],
                "complete_sha256": candidate["complete_sha256"],
                "manifest_sha256": candidate["manifest_sha256"],
                "submission_sha256": candidate["submission_sha256"],
            },
            "query_count": len(targets),
            "available_query_count": available,
            "top1_correct_count": top1_count,
        }
    if late:
        return {
            **capture_base,
            "observed_through_budget": False,
            "fractional_top2_credit": None,
            "elapsed_horizon_seconds": 0.0,
            "outcome_class": "censored_or_insufficient_evidence",
            "outcome_reason": "registered_capture_only_late_snapshot_after_budget",
        }
    return {
        **capture_base,
        "observed_through_budget": False,
        "fractional_top2_credit": None,
        "elapsed_horizon_seconds": 0.0,
        "outcome_class": "unknown",
        "outcome_reason": "registered_capture_has_no_durable_prediction_snapshot",
    }


def _record_for_task(
    binding: Mapping[str, Any],
    panel: Mapping[str, Any],
    solutions: Mapping[str, Sequence[Any]],
    task_id: str,
    *,
    observed_until_unix: float | None,
    observation: Mapping[str, Any] | None,
    observation_policy: str,
    registered_capture: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    seed = int(binding["seed"])
    budget = float(binding["solver_budget_seconds"])
    pilot = Path(binding["pilot_root"])
    admission, admission_path, admission_error = _admission_for_task(
        pilot, task_id, seed, str(binding["run_id"])
    )
    base = {
        "task_id": task_id,
        "seed": seed,
        "run_id": binding["run_id"],
        "model_identity_sha256": binding["model_identity_sha256"],
        "source_bindings_sha256": binding["source_bindings_sha256"],
        "panel_sha256": panel["challenge_sha256"],
        "panel_manifest_sha256": panel["manifest_sha256"],
        "admission_marker_sha256": _hash_path_or_none(admission_path) if admission_path else None,
        "observation_receipt_sha256": observation.get("sha256") if observation else None,
        "observation_policy": observation_policy,
    }
    if admission_error is not None:
        return {
            **base,
            "observed_through_budget": False,
            "fractional_top2_credit": None,
            "elapsed_horizon_seconds": 0.0,
            "outcome_class": "infrastructure_invalid",
            "outcome_reason": admission_error,
        }
    if admission is None:
        return {
            **base,
            "observed_through_budget": False,
            "fractional_top2_credit": None,
            "elapsed_horizon_seconds": 0.0,
            "outcome_class": "unknown",
            "outcome_reason": "task_admission_marker_missing",
        }
    admitted = float(admission["admitted_unix"])
    horizon = admitted + budget
    observation_entry = (
        observation.get("tasks", {}).get(task_id)
        if isinstance(observation, Mapping) and isinstance(observation.get("tasks"), Mapping)
        else None
    )
    if isinstance(observation_entry, Mapping):
        marker_admitted = observation_entry.get("admitted_unix")
        if marker_admitted is not None and marker_admitted != admitted:
            return {
                **base,
                "observed_through_budget": False,
                "fractional_top2_credit": None,
                "elapsed_horizon_seconds": 0.0,
                "outcome_class": "infrastructure_invalid",
                "outcome_reason": "observation/admission timestamp mismatch",
            }
        base["observation_status"] = observation_entry.get("status")
        base["observation_evidence"] = observation_entry.get("evidence")
        if observation_entry.get("status") == "infrastructure_invalid":
            return {
                **base,
                "observed_through_budget": False,
                "fractional_top2_credit": None,
                "elapsed_horizon_seconds": 0.0,
                "outcome_class": "infrastructure_invalid",
                "outcome_reason": "authoritative_host_observation_infrastructure_invalid",
            }
    if registered_capture is not None:
        if registered_capture.get("ack") is not None:
            return _record_from_capture_ack(
                base,
                binding=binding,
                targets=solutions[task_id],
                task_id=task_id,
                admitted=admitted,
                horizon=horizon,
                registered_capture=registered_capture,
            )
        return _record_from_registered_capture(
            base,
            binding=binding,
            panel=panel,
            targets=solutions[task_id],
            task_id=task_id,
            admitted=admitted,
            horizon=horizon,
            registered_capture=registered_capture,
        )
    checkpoint_root = pilot / "host_checkpoints"
    valid: list[dict[str, Any]] = []
    invalid_reasons: list[str] = []
    late_count = 0
    for marker_path in _checkpoint_paths(checkpoint_root, task_id):
        candidate, reason, late = _inspect_checkpoint(
            marker_path,
            checkpoint_root=checkpoint_root,
            task_id=task_id,
            seed=seed,
            run_id=str(binding["run_id"]),
            admitted_unix=admitted,
            horizon_unix=horizon,
            targets=solutions[task_id],
            panel=panel,
        )
        if late:
            late_count += 1
        elif reason is not None:
            invalid_reasons.append(f"{marker_path.name}: {reason}")
        elif candidate is not None:
            valid.append(candidate)
    if invalid_reasons:
        return {
            **base,
            "observed_through_budget": False,
            "fractional_top2_credit": None,
            "elapsed_horizon_seconds": min(
                budget,
                max(0.0, (observed_until_unix - admitted) if observed_until_unix is not None else 0.0),
            ),
            "outcome_class": "infrastructure_invalid",
            "outcome_reason": "invalid_checkpoint_before_budget: " + "; ".join(invalid_reasons),
        }
    if valid:
        # Two different immutable publications with the same timestamp cannot
        # be ordered safely.  Refuse to choose one rather than infer a result.
        by_time: dict[float, set[str]] = {}
        for candidate in valid:
            by_time.setdefault(float(candidate["published_unix"]), set()).add(
                str(candidate["checkpoint"]["submission_sha256"])
            )
        if any(len(hashes) > 1 for hashes in by_time.values()):
            return {
                **base,
                "observed_through_budget": False,
                "fractional_top2_credit": None,
                "elapsed_horizon_seconds": budget,
                "outcome_class": "infrastructure_invalid",
                "outcome_reason": "ambiguous_same_timestamp_checkpoint_candidates",
            }
        candidate = max(valid, key=lambda item: (float(item["published_unix"]), int(item["checkpoint_sequence"])))
        credit = float(candidate["fractional_top2_credit"])
        return {
            **base,
            "observed_through_budget": True,
            "fractional_top2_credit": credit,
            "elapsed_horizon_seconds": budget,
            "outcome_class": "solved_within_budget" if credit > 0 else "not_solved_after_adequate_budget",
            "outcome_reason": "immutable_checkpoint_published_by_admission_plus_budget",
            "admitted_unix": admitted,
            "horizon_unix": horizon,
            "checkpoint": candidate["checkpoint"],
            "query_count": candidate["query_count"],
            "available_query_count": candidate["available_query_count"],
            "top1_correct_count": candidate["top1_correct_count"],
            "host_solution_sha256": None,
        }
    if (
        observation_policy == "canonical_terminal"
        and isinstance(observation_entry, Mapping)
        and observation_entry.get("status") in {"active_through_budget", "terminal_after_budget"}
        and _finite(observation_entry.get("active_through_unix"))
        and float(observation_entry["active_through_unix"]) >= horizon
    ):
        # This is a deliberate measurement policy: only a durable terminal
        # publication is eligible to bank a candidate.  An authoritative
        # task-level receipt proves the task was still active/terminal only
        # after B, so its missing pre-B publication is an observed zero under
        # this canonical-completed-answer definition.  A later candidate is
        # retained as late evidence but is never scored here.
        return {
            **base,
            "observed_through_budget": True,
            "fractional_top2_credit": 0.0,
            "elapsed_horizon_seconds": budget,
            "outcome_class": "not_solved_after_adequate_budget",
            "outcome_reason": "canonical_terminal_policy_no_eligible_checkpoint_by_budget",
            "admitted_unix": admitted,
            "horizon_unix": horizon,
            "late_checkpoint_count": late_count,
            "canonical_terminal_policy": True,
        }
    observed_seconds = 0.0
    if observed_until_unix is not None:
        observed_seconds = min(budget, max(0.0, observed_until_unix - admitted))
    reason = "no_checkpoint_published_by_budget"
    outcome = "censored_or_insufficient_evidence" if late_count else "unknown"
    if late_count:
        reason = "only_late_checkpoint_published_after_budget"
    return {
        **base,
        "observed_through_budget": False,
        "fractional_top2_credit": None,
        "elapsed_horizon_seconds": observed_seconds,
        "outcome_class": outcome,
        "outcome_reason": reason,
        "admitted_unix": admitted,
        "horizon_unix": horizon,
        "late_checkpoint_count": late_count,
    }


def produce_ledger(
    *,
    run_roots: Sequence[Path],
    panel_manifest: Path,
    solutions_path: Path,
    output: Path | None = None,
    plan_paths: Sequence[Path] | None = None,
    expected_budget: float | None = None,
    expected_seeds: Sequence[int] | None = None,
    observed_until_unix: float | None = None,
    observation_receipts: Sequence[Path] | None = None,
    observation_policy: str = "conservative",
    registered_capture_executions: Sequence[Path] | None = None,
    capture_clock_receipts: Sequence[Path] | None = None,
    capture_ack_directories: Sequence[Path] | None = None,
    capture_ack_host: str | None = None,
) -> dict[str, Any]:
    """Build a complete full-denominator ledger from one or more seed runs.

    ``capture_ack_directories`` selects the separate conservative ACK banking
    policy for remote snapshot acknowledgements.  It intentionally leaves the
    ordinary score field unknown when an unacknowledged snapshot could have
    existed before the horizon.
    """
    if not run_roots:
        raise OutcomeLedgerError("at least one run root is required")
    if observation_policy not in OBSERVATION_POLICIES:
        raise OutcomeLedgerError(f"unsupported observation policy: {observation_policy}")
    if plan_paths is not None and len(plan_paths) not in {0, len(run_roots)}:
        raise OutcomeLedgerError("--plan must be supplied once per --run-root")
    if observation_receipts is not None and len(observation_receipts) not in {0, len(run_roots)}:
        raise OutcomeLedgerError("--observation-receipt must be supplied once per --run-root")
    if observation_policy == "canonical_terminal" and not observation_receipts:
        raise OutcomeLedgerError("canonical_terminal policy requires one observation receipt per run")
    if registered_capture_executions is not None and len(registered_capture_executions) not in {0, len(run_roots)}:
        raise OutcomeLedgerError("--registered-capture must be supplied once per --run-root")
    if capture_clock_receipts is not None and len(capture_clock_receipts) not in {0, len(run_roots)}:
        raise OutcomeLedgerError("--capture-clock-receipt must be supplied once per --run-root")
    if capture_ack_directories is not None and len(capture_ack_directories) not in {0, len(run_roots)}:
        raise OutcomeLedgerError("--capture-ack-directory must be supplied once per --run-root")
    if capture_ack_directories and capture_clock_receipts:
        raise OutcomeLedgerError("capture ACK mode cannot be combined with a bounded offset clock receipt")
    if capture_ack_directories and not registered_capture_executions:
        raise OutcomeLedgerError("capture ACK mode requires --registered-capture for execution binding")
    if capture_ack_directories and not capture_ack_host:
        raise OutcomeLedgerError("capture ACK mode requires --capture-ack-host")
    if capture_ack_host is not None:
        _capture_ack_host(capture_ack_host)
    if not capture_ack_directories and capture_ack_host is not None:
        raise OutcomeLedgerError("--capture-ack-host requires --capture-ack-directory")
    if not capture_ack_directories and bool(registered_capture_executions) != bool(capture_clock_receipts):
        raise OutcomeLedgerError("registered capture requires one bounded clock receipt per run")
    if capture_ack_directories and registered_capture_executions and len(registered_capture_executions) not in {0, len(run_roots)}:
        raise OutcomeLedgerError("--registered-capture must be supplied once per --run-root in ACK mode")
    if registered_capture_executions and observation_receipts:
        raise OutcomeLedgerError("registered capture cannot be combined with host observation receipts")
    if registered_capture_executions and observation_policy != "conservative":
        raise OutcomeLedgerError("registered capture requires the conservative observation policy")
    panel = load_panel_manifest(panel_manifest)
    solutions_file = _regular_file(solutions_path, "host solution file")
    solutions, solution_sha = _load_solutions(solutions_file, panel)
    plans = list(plan_paths or [])
    bindings: list[dict[str, Any]] = []
    for index, run_root in enumerate(run_roots):
        expected_seed = expected_seeds[index] if expected_seeds is not None else None
        bindings.append(
            _load_run_binding(
                run_root,
                panel,
                plan_path=plans[index] if plans else None,
                expected_budget=expected_budget,
                expected_seed=expected_seed,
            )
        )
    observations: list[dict[str, Any] | None] = []
    for index, binding in enumerate(bindings):
        if observation_receipts:
            observations.append(
                _load_observation_receipt(
                    observation_receipts[index], binding=binding, panel=panel
                )
            )
        else:
            observations.append(None)
    registered_captures: list[dict[str, Any] | None] = []
    if registered_capture_executions:
        for index, binding in enumerate(bindings):
            capture = _load_registered_capture(
                registered_capture_executions[index], binding=binding, panel=panel
            )
            snapshots = _load_registered_capture_snapshots(capture, binding=binding, panel=panel)
            if capture_ack_directories:
                ack = _load_capture_ack_directory(
                    capture_ack_directories[index],
                    capture=capture,
                    binding=binding,
                    panel=panel,
                    snapshots=snapshots,
                    expected_host=str(capture_ack_host),
                )
                capture_entry = {"capture": capture, "ack": ack, "snapshots": snapshots}
            else:
                clock = _load_capture_clock_binding(
                    capture_clock_receipts[index], binding=binding, panel=panel, capture=capture
                )
                capture_entry = {"capture": capture, "clock": clock, "snapshots": snapshots}
            registered_captures.append(capture_entry)
    else:
        registered_captures = [None for _ in bindings]
    seeds = [int(binding["seed"]) for binding in bindings]
    if len(set(seeds)) != len(seeds):
        raise OutcomeLedgerError("run roots contain duplicate seeds")
    if expected_seeds is not None and sorted(seeds) != sorted(expected_seeds):
        raise OutcomeLedgerError("run roots do not match expected seeds")
    budget = float(bindings[0]["solver_budget_seconds"])
    model_sha = bindings[0]["model_identity_sha256"]
    source_sha = bindings[0]["source_bindings_sha256"]
    if any(binding["model_identity_sha256"] != model_sha for binding in bindings[1:]):
        raise OutcomeLedgerError("paired runs use different model/runtime identity")
    if any(binding["source_bindings_sha256"] != source_sha for binding in bindings[1:]):
        raise OutcomeLedgerError("paired runs use different source identity")
    for binding in bindings:
        run_root_abs = Path(binding["run_root"]).resolve()
        if solutions_file == run_root_abs or solutions_file.is_relative_to(run_root_abs):
            raise OutcomeLedgerError("host solution file must be outside every generation run root")
    records: list[dict[str, Any]] = []
    for binding, observation, registered_capture in zip(bindings, observations, registered_captures):
        for task_id in panel["task_ids"]:
            record = _record_for_task(
                binding,
                panel,
                solutions,
                task_id,
                observed_until_unix=observed_until_unix,
                observation=observation,
                observation_policy=observation_policy,
                registered_capture=registered_capture,
            )
            record["host_solution_sha256"] = solution_sha
            records.append(record)
    result = {
        "schema": OUTCOME_SCHEMA,
        "status": "produced_host_only",
        "panel_sha256": panel["challenge_sha256"],
        "panel_manifest_sha256": panel["manifest_sha256"],
        "solver_budget_seconds": budget,
        "seeds": seeds,
        "records": records,
        "producer": {
            "schema": "opencode-task-triage-outcome-ledger-producer-v1",
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "generated_unix": time.time(),
            "solutions_sha256": solution_sha,
            "host_only": True,
            "query_solutions_read_host_side_only": True,
            "query_solutions_sent_to_generator": False,
            "query_outputs_read": False,
            "routing_or_selection_performed": False,
            "candidate_policy": "latest valid immutable publication at or before admitted_plus_budget; no late backdating",
            "observation_policy": observation_policy,
        },
        "panel": {
            "manifest_path": panel["path"],
            "manifest_sha256": panel["manifest_sha256"],
            "challenge_sha256": panel["challenge_sha256"],
            "task_count": panel["task_count"],
            "expected_queries": panel["expected_queries"],
            "task_ids": panel["task_ids"],
        },
        "run_bindings": [
            {
                "run_id": binding["run_id"],
                "seed": binding["seed"],
                "run_root": binding["run_root"],
                "plan_path": binding["plan_path"],
                "plan_sha256": binding["plan_sha256"],
                "model_identity": binding["model_identity"],
                "model_identity_sha256": binding["model_identity_sha256"],
                "source_bindings": binding["source_bindings"],
                "source_bindings_sha256": binding["source_bindings_sha256"],
            }
            for binding in bindings
        ],
        "observation_receipts": [
            {
                "run_id": binding["run_id"],
                "seed": binding["seed"],
                "path": observation["path"],
                "sha256": observation["sha256"],
            }
            for binding, observation in zip(bindings, observations)
            if observation is not None
        ],
        "limitations": [
            "A missing admission marker is unknown; it is never scored as a zero.",
            "A task with no pre-horizon immutable publication remains unknown or censored, even when a later publication exists.",
            "A malformed or protocol-dirty pre-horizon checkpoint is infrastructure-invalid, not a solver failure.",
            "The conservative policy leaves no-checkpoint tasks unknown/censored. The optional canonical_terminal policy requires an immutable host observation receipt and records a zero only when that receipt proves the task remained active or terminal after B.",
            "Canonical-terminal zeros measure absence of an eligible durable publication, not eventual solver impossibility; later candidates are never backdated.",
            "The producer does not infer task terminality from final duration, file mtime, polling time, or a mutable submission.",
            "Solutions are read only by this offline host process and are represented in output only by a SHA-256 binding.",
        ],
    }
    if registered_capture_executions:
        result["producer"]["registered_capture_enabled"] = True
        if capture_ack_directories:
            result["producer"]["capture_ack_enabled"] = True
            result["producer"]["capture_ack_host"] = str(capture_ack_host)
            result["producer"]["capture_ack_selection_policy"] = (
                "latest original capture publication among snapshots with remote upper-bound ACK at or before B; never latest score"
            )
        else:
            result["producer"]["registered_capture_selection_policy"] = (
                "latest durable snapshot by host publication time after bounded clock conversion"
            )
        result["registered_capture_bindings"] = [
            {
                "run_id": binding["run_id"],
                "seed": binding["seed"],
                "execution_path": registered_capture["capture"]["execution_path"],
                "execution_sha256": registered_capture["capture"]["execution_sha256"],
                **({
                    "clock_receipt_path": registered_capture["clock"]["path"],
                    "clock_receipt_sha256": registered_capture["clock"]["sha256"],
                    "clock_source_observation_path": registered_capture["clock"]["source_observation_path"],
                    "clock_source_observation_sha256": registered_capture["clock"]["source_observation_sha256"],
                } if registered_capture.get("clock") is not None else {
                    "capture_ack_directory": registered_capture["ack"]["directory"],
                    "capture_ack_directory_sha256": registered_capture["ack"]["directory_sha256"],
                    "capture_ack_host": registered_capture["ack"]["expected_host"],
                    "capture_ack_count": len(registered_capture["ack"]["receipts"]),
                }),
                "snapshot_root": registered_capture["capture"]["snapshot_root"],
                "snapshot_count_by_task": {
                    task_id: len(registered_capture["snapshots"].get(task_id, []))
                    for task_id in panel["task_ids"]
                },
            }
            for binding, registered_capture in zip(bindings, registered_captures)
            if registered_capture is not None
        ]
        if capture_ack_directories:
            result["capture_ack_bindings"] = result.pop("registered_capture_bindings")
            result["limitations"].extend([
                "Capture ACK mode requires an immutable execution/config/plan/challenge binding, an explicit expected SSH host, and ACK receipts produced by acknowledge_arc_early_snapshot_remote_clock.py.",
                "A capture ACK is a conservative remote availability upper bound, not an exact publication time. ACKs at or before B establish only ACK-banked candidate credit.",
                "Capture ACK mode selects the latest original capture publication among ACK-eligible snapshots; it never selects by host score or ACK timestamp.",
                "Missing or after-B ACKs do not prove that a snapshot was unavailable before B. ACK-mode records therefore keep fractional_top2_credit unknown and report ack_banked_fractional_top2_credit separately; that credit is not a lower bound on the original latest-publication-by-B score.",
                "Capture ACK mode is a separate conservative banking policy and must not be mixed with bounded-offset clock receipts.",
            ])

        else:
            result["limitations"].extend([
                "Registered capture mode requires an immutable execution/config/plan/challenge binding and a separate clock receipt with a finite host validity interval; a point clock sample is insufficient.",
                "Registered capture mode orders durable snapshots by their host publication receipt and converts them with the bounded remote-minus-host interval. A boundary-overlapping candidate is infrastructure-invalid, never treated as before or after B.",
                "Registered capture mode scores the latest durable label-free snapshot at B; it never uses the capture host score curve or host labels to choose a candidate.",
            ])
    if capture_ack_directories:
        ack_credit_values: list[float] = []
        ack_unbanked_count = 0
        ack_infrastructure_invalid_count = 0
        for record in records:
            value = record.get("ack_banked_fractional_top2_credit")
            if _finite(value):
                ack_credit_values.append(float(value))
            elif record.get("outcome_class") == "infrastructure_invalid":
                ack_infrastructure_invalid_count += 1
            else:
                # Missing/late ACKs are explicitly unbanked in this policy.
                ack_unbanked_count += 1
                ack_credit_values.append(0.0)
        full_denominator = len(records)
        ack_credit_sum = sum(ack_credit_values)
        result["ack_banking_policy"] = {
            "schema": "arc2-shadow-screen-ack-banking-policy-v1",
            "score_name": "ack_banking_policy_top2_score",
            "score_field": "ack_banked_fractional_top2_credit",
            "full_denominator": full_denominator,
            "banked_credit_sum": ack_credit_sum,
            "ack_banking_policy_top2_score": (
                ack_credit_sum / full_denominator
                if full_denominator and not ack_infrastructure_invalid_count else None
            ),
            "unbanked_record_count": ack_unbanked_count,
            "unbanked_contribution": 0.0,
            "infrastructure_invalid_record_count": ack_infrastructure_invalid_count,
            "original_latest_publication_by_budget_score": None,
            "original_latest_publication_by_budget_status": "unknown_or_censored",
            "interpretation": (
                "This full-denominator score credits only ACK-registered candidate snapshots and assigns "
                "unbanked records zero. It is a separately declared ACK-banking policy score, not a lower "
                "bound or estimate of the original latest-publication-by-budget score."
            ),
        }
    if output is not None:
        output = Path(output).expanduser()
        if output.is_symlink():
            raise OutcomeLedgerError(f"refusing to overwrite symlink output: {output}")
        output_abs = output.resolve()
        if output_abs == solutions_file:
            raise OutcomeLedgerError("ledger output must not overwrite the host solution file")
        for binding in bindings:
            run_root_abs = Path(binding["run_root"]).resolve()
            if output_abs == run_root_abs or output_abs.is_relative_to(run_root_abs):
                raise OutcomeLedgerError("ledger output must be outside every run root")
        output_abs.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_abs.parent,
            prefix=f".{output_abs.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(result, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(output_abs)
        result["output_path"] = str(output_abs)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", type=Path, required=True,
                        help="local archived run root; repeat once per seed")
    parser.add_argument("--plan", action="append", type=Path,
                        help="optional explicit PLAN.json, one per --run-root")
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True,
                        help="host-only solutions file; never placed in a generation root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, help="expected budget; plan value is otherwise authoritative")
    parser.add_argument("--seed", action="append", type=int,
                        help="expected seed, one per --run-root")
    parser.add_argument("--observed-until-unix", type=float,
                        help="optional host observation time for incomplete records only")
    parser.add_argument("--observation-receipt", action="append", type=Path,
                        help="optional immutable host observation receipt, one per run root")
    parser.add_argument(
        "--observation-policy",
        choices=sorted(OBSERVATION_POLICIES),
        default="conservative",
        help="conservative leaves missing checkpoints unknown; canonical_terminal may bank an authoritative observed zero",
    )
    parser.add_argument(
        "--registered-capture",
        action="append",
        type=Path,
        help="optional registered capture execution directory or EXECUTION.json, once per --run-root",
    )
    parser.add_argument(
        "--capture-clock-receipt",
        action="append",
        type=Path,
        help="bounded remote-minus-host clock receipt, once per --registered-capture",
    )
    parser.add_argument(
        "--capture-ack-directory",
        action="append",
        type=Path,
        help=(
            "directory of verified remote snapshot ACK receipts, once per --run-root; "
            "requires --registered-capture and --capture-ack-host"
        ),
    )
    parser.add_argument(
        "--capture-ack-host",
        help="explicit SSH host expected in every capture ACK receipt",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = produce_ledger(
            run_roots=args.run_root,
            plan_paths=args.plan,
            panel_manifest=args.panel_manifest,
            solutions_path=args.solutions,
            output=args.output,
            expected_budget=args.budget,
            expected_seeds=args.seed,
            observed_until_unix=args.observed_until_unix,
            observation_receipts=args.observation_receipt,
            observation_policy=args.observation_policy,
            registered_capture_executions=args.registered_capture,
            capture_clock_receipts=args.capture_clock_receipt,
            capture_ack_directories=args.capture_ack_directory,
            capture_ack_host=args.capture_ack_host,
        )
    except OutcomeLedgerError as exc:
        print(f"ERROR: {exc}")
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
