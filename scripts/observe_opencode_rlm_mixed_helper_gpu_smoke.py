#!/usr/bin/env python3
"""Read-only projection for the mixed 27B+9B GPU admission smoke.

This smoke is a runtime/preflight check.  It has no ARC task panel, solver
outputs, score, or token accounting.  The projection stays invisible until a
dispatch receipt binds the run to the exact local plan.  Once dispatched, the
managed summary observer may copy only the explicitly named small status files
and expose their lifecycle here.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import subprocess
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm_mixed_helper_gpu_smoke_20260908"
CONTROL = ROOT / "eval_out" / RUN_ID
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
SCHEMA = "opencode-rlm-mixed-helper-gpu-smoke-v1"

# These are the controller's exact small status artifacts.  A PLAN may narrow
# the list further with ``status_files``; unknown names are rejected.  No model
# weights, logs, task grids, or workspaces can enter the archive.
CONTROLLER_STATUS_FILES = (
    "STATUS.json",
    "RESULT.json",
    "root27/STARTUP_STATUS.json",
    "helper9/STARTUP_STATUS.json",
    "root27/CLOCK.json",
    "helper9/CLOCK.json",
    "root27/admission/RECEIPT.json",
    "root27/admission/FAILED.json",
    "helper9/admission/RECEIPT.json",
    "helper9/admission/FAILED.json",
)
ACTIVE_STATES = {
    "queued", "waiting_for_predecessor", "waiting_for_empty_gpu", "starting",
    "starting_root27", "starting_helper9", "probing", "co_resident", "running",
    "active", "stopping", "unknown",
}
TERMINAL_STATES = {"completed", "complete", "failed", "error", "cancelled", "terminal"}


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return {}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _hashes(path: Path) -> set[str]:
    """Return both raw and canonical plan hashes for receipt validation."""
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return set()
    # Only digests computed from the bytes are admissible.  A self-claimed
    # hash field inside PLAN.json cannot authorize its own dispatch receipt.
    return {hashlib.sha256(raw).hexdigest(),
            hashlib.sha256(_json_bytes(value)).hexdigest()}


def _receipt_claims(receipt: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for key in ("plan_sha256", "manifest_sha256", "plan_hash", "bundle_sha256"):
        value = receipt.get(key)
        if isinstance(value, str) and value:
            result.add(value)
    return result


def _remote_root(plan: dict[str, Any], receipt: dict[str, Any]) -> str | None:
    remote = plan.get("remote") if isinstance(plan.get("remote"), dict) else {}
    receipt_remote = receipt.get("remote") if isinstance(receipt.get("remote"), dict) else {}
    for value in (
        plan.get("remote_output"), plan.get("remote_root"), plan.get("output"), remote.get("root"),
        receipt.get("remote_output"), receipt.get("remote_root"), receipt_remote.get("root"),
    ):
        if isinstance(value, str) and value:
            return value
    return None


def _dispatch(control: Path = CONTROL) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    plan_path = control / "PLAN.json"
    plan = _read(plan_path)
    receipt = _read(control / "DISPATCH_RECEIPT.json")
    if not isinstance(plan, dict):
        plan = {}
    if not isinstance(receipt, dict):
        receipt = {}
    expected_run = str(plan.get("run_id") or plan.get("run") or control.name)
    receipt_run = receipt.get("run_id") or receipt.get("run")
    plan_hashes = _hashes(plan_path)
    receipt_hashes = _receipt_claims(receipt)
    matching_hash = bool(plan_hashes & receipt_hashes)
    matching_run = isinstance(receipt_run, str) and receipt_run == expected_run
    # A receipt without an explicit plan hash is not enough to activate a
    # dashboard panel: a prepared plan must never look queued by accident.
    active = bool(plan and receipt and matching_hash and matching_run)
    reason = None
    if not plan:
        reason = "plan_missing"
    elif not receipt:
        reason = "dispatch_receipt_missing"
    elif not matching_run:
        reason = "dispatch_run_id_mismatch"
    elif not matching_hash:
        reason = "dispatch_plan_hash_mismatch"
    return plan, receipt, reason if not active else None


def _safe_status_path(root: Path, relative: str) -> Path | None:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        return None
    if path.name not in {"STATUS.json", "ROOT_STATUS.json", "LIVE_STATUS.json",
                         "CLOCK.json", "RESULT.json", "STARTUP_STATUS.json",
                         "RECEIPT.json", "FAILED.json", "VALIDATION.json",
                         "PROBE_STATUS.json"}:
        return None
    return root / path


def _status_files(plan: dict[str, Any]) -> list[str]:
    values = plan.get("status_files")
    if not isinstance(values, list):
        return list(CONTROLLER_STATUS_FILES)
    result: list[str] = []
    for value in values:
        if isinstance(value, str) and _safe_status_path(Path("."), value) is not None:
            if value not in result:
                result.append(value)
    # An explicit list may only narrow the known controller contract.
    allowed = set(CONTROLLER_STATUS_FILES)
    return [value for value in result if value in allowed]


def _status_payload(root: Path, plan: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Read the controller STATUS as authoritative and attach small details.

    Stage status strings belong to the parent STATUS document.  Per-role
    STARTUP_STATUS and the final RESULT are kept under separate keys so a
    stale child receipt cannot overwrite the parent lifecycle state.
    """
    allowed = set(_status_files(plan))
    primary_path = root / "STATUS.json"
    primary: dict[str, Any] = {}
    if "STATUS.json" in allowed:
        value = _read(primary_path)
        if isinstance(value, dict) and value:
            expected_run = str(plan.get("run_id") or RUN_ID)
            if value.get("schema") in (None, SCHEMA) and value.get("run_id") in (None, expected_run):
                primary = dict(value)
    source: str | None = str(primary_path) if primary else None
    result_path = root / "RESULT.json"
    result = _read(result_path) if "RESULT.json" in allowed else {}
    if isinstance(result, dict) and result:
        expected_run = str(plan.get("run_id") or RUN_ID)
        if result.get("schema") == SCHEMA and result.get("run_id") == expected_run:
            primary["result"] = {
                key: result.get(key) for key in (
                    "status", "terminal_unix", "error", "validation", "stages",
                    "requests", "gpu",
                ) if key in result
            }
            source = source or str(result_path)
    startup: dict[str, Any] = {}
    for role in ("root27", "helper9"):
        relative = f"{role}/STARTUP_STATUS.json"
        if relative not in allowed:
            continue
        value = _read(root / relative)
        if isinstance(value, dict) and value:
            startup[role] = value
    if startup:
        primary["stage_startup"] = startup
        source = source or str(root / "root27/STARTUP_STATUS.json")
    return primary, source


def _state(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("status", "state", "phase", "lifecycle"):
            nested = value.get(key)
            if isinstance(nested, dict):
                nested = nested.get("name") or nested.get("status") or nested.get("state")
            if isinstance(nested, str) and nested:
                return nested.lower().replace("-", "_").replace(" ", "_")
    if isinstance(value, str) and value:
        return value.lower().replace("-", "_").replace(" ", "_")
    return "unknown"


def _source_asof(*values: Any) -> str | float | None:
    for value in values:
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)) and value > 0:
            try:
                return datetime.fromtimestamp(float(value), timezone.utc).isoformat()
            except (OverflowError, OSError, ValueError):
                return value
    return None


def _first_dict(value: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    for key in keys:
        candidate = value.get(key)
        if isinstance(candidate, dict):
            return candidate
    return {}


def _model_allocations(status: dict[str, Any], plan: dict[str, Any]) -> list[dict[str, Any]]:
    values = status.get("model_allocations") or status.get("models") or plan.get("model_allocations")
    if not isinstance(values, list):
        configured = plan.get("stages")
        values = []
        if isinstance(configured, dict):
            for name, stage in configured.items():
                if not isinstance(stage, dict):
                    continue
                values.append({
                    "name": name,
                    "role": name,
                    "model": stage.get("model_id"),
                    "container": stage.get("container_name"),
                    "status": "planned",
                    "configured_kv_cache_memory_bytes": stage.get("kv_cache_memory_bytes"),
                    "gpu_memory_utilization": stage.get("gpu_memory_utilization"),
                    "port": stage.get("model_port"),
                })
    result: list[dict[str, Any]] = []
    for value in values:
        if not isinstance(value, dict):
            continue
        # Keep this projection compact and resource-focused; never surface
        # command lines, environment variables, prompts, or model paths.
        result.append({key: value[key] for key in (
            "name", "label", "model", "role", "container", "pid", "status",
            "state", "memory_mib", "memory_bytes", "gpu_memory_mib", "gpu_index",
            "port", "ready", "exit_code", "configured_kv_cache_memory_bytes",
            "gpu_memory_utilization",
        ) if key in value})
    return result


def snapshot(control: Path = CONTROL, archive: Path = ARCHIVE) -> dict[str, Any]:
    plan, receipt, inactive_reason = _dispatch(control)
    plan_path = control / "PLAN.json"
    run_id = str(plan.get("run_id") or plan.get("run") or control.name)
    base: dict[str, Any] = {
        "schema_version": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "mixed_helper_gpu_smoke",
        "run_id": run_id,
        "title": "GPU PREFLIGHT · co-resident Qwen 27B + 9B helper smoke",
        "scope": "RUNTIME PREFLIGHT",
        "classification": "runtime/admission smoke",
        "visible": False,
        "activated": False,
        "status": "prepared" if plan else "unavailable",
        "state": {"name": "prepared" if plan else "unavailable", "active": False, "final": False},
        "arc_tasks": False,
        "score_available": False,
        "tokens_available": False,
        "tasks": None,
        "scores": None,
        "tokens": None,
        "source_asof": _source_asof(plan.get("source_asof")) if isinstance(plan, dict) else None,
        "activation_reason": inactive_reason,
        "source": {
            "kind": "gpu_runtime_preflight",
            "plan_path": str(plan_path),
            "plan_sha256": _sha256(plan_path),
            "remote_root": _remote_root(plan, receipt),
            "archive_root": str(archive),
        },
        "dispatch": {},
        "stages": [],
        "model_allocations": [],
        "generation_validation": {"status": "unknown", "outcome": None},
        "provenance": (
            "Runtime/admission smoke only: co-resident 27B and 9B model-server/resource "
            "validation. No ARC tasks, solver outputs, query labels, scores, or token totals."
        ),
    }
    if not inactive_reason:
        status, status_source = _status_payload(archive, plan)
        # A controller may publish a small local status receipt before the
        # first remote sync.  Prefer the archived copy once present, but keep
        # the explicit control path useful for live admission state.
        if not status:
            status, status_source = _status_payload(control, plan)
        state = _state(status or receipt)
        result_info = status.get("result") if isinstance(status.get("result"), dict) else {}
        outcome = status.get("outcome") or result_info.get("status")
        if state == "terminal" and isinstance(outcome, str):
            normalized_outcome = outcome.lower().replace("-", "_").replace(" ", "_")
            if normalized_outcome in {"complete", "completed", "failed", "error", "cancelled"}:
                state = "complete" if normalized_outcome in {"complete", "completed"} else normalized_outcome
        # A matching dispatch receipt is concrete queue admission evidence. If
        # no controller status file has arrived yet, expose that as queued
        # rather than fabricating an active/root/helper state.
        if state == "unknown":
            state = "queued"
        if state not in ACTIVE_STATES | TERMINAL_STATES:
            state = "unknown"
        base.update({
            "visible": True,
            "activated": True,
            "status": state,
            "state": {"name": state, "active": state in ACTIVE_STATES,
                      "final": state in TERMINAL_STATES},
            "source_asof": _source_asof(
                status.get("source_asof"), status.get("observed_utc"),
                status.get("observed_unix"),
                receipt.get("observed_utc"), plan.get("source_asof"),
                receipt.get("dispatched_unix")),
            "status_source": status_source,
            "dispatch": {
                key: receipt.get(key) for key in (
                    "run_id", "plan_sha256", "controller_pid", "remote_bundle",
                    "remote_output", "dispatched_unix", "observed_unix",
                ) if receipt.get(key) is not None
            },
            "stages": status.get("stages") if isinstance(status.get("stages"), list) else [],
            "model_allocations": _model_allocations(status, plan),
            "generation_validation": (
                status.get("generation_validation") if isinstance(status.get("generation_validation"), dict)
                else _first_dict(status, ("validation", "generation", "probe"))
                or ({"status": "passed" if result_info.get("status") == "complete" else
                     "failed" if result_info.get("status") == "failed" else "unknown",
                     "outcome": result_info.get("status")}
                    if result_info else {"status": "unknown", "outcome": None})
            ),
        })
        if not base["stages"]:
            result_stages = result_info.get("stages") if isinstance(result_info.get("stages"), dict) else {}
            for name, value in result_stages.items():
                if isinstance(value, dict):
                    base["stages"].append({"name": name, **{
                        key: value[key] for key in ("status", "clock") if key in value
                    }})
        if not base["stages"]:
            stage_map = (
                ("root", ("root", "root_status", "controller")),
                ("helper", ("helper", "helper_status", "student")),
                ("probe", ("probe", "probe_status", "admission")),
            )
            for name, keys in stage_map:
                value = None
                for key in keys:
                    candidate = status.get(key)
                    if isinstance(candidate, (str, int, float)):
                        value = {"status": candidate}
                        break
                    if isinstance(candidate, dict):
                        value = candidate
                        break
                if value:
                    base["stages"].append({"name": name, **value})
    return base


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def sync_once(*, control: Path = CONTROL, archive: Path = ARCHIVE) -> dict[str, Any]:
    """Copy only declared small status JSON files after dispatch validation.

    The managed observer calls this function; it performs no lifecycle action
    and never touches model, task, prompt, or log artifacts.
    """
    plan, receipt, inactive_reason = _dispatch(control)
    if inactive_reason:
        return snapshot(control, archive)
    remote_root = _remote_root(plan, receipt)
    remote = plan.get("remote") if isinstance(plan.get("remote"), dict) else {}
    host = plan.get("remote_host") or remote.get("host") or receipt.get("remote_host")
    port = plan.get("remote_port") or remote.get("port") or receipt.get("remote_port")
    ssh_key = plan.get("ssh_key") or remote.get("ssh_key") or receipt.get("ssh_key")
    if not _status_files(plan):
        status = snapshot(control, archive)
        status["sync_status"] = "missing_explicit_status_files"
        return status
    if not isinstance(remote_root, str) or not isinstance(host, str) or not host:
        status = snapshot(control, archive)
        status["sync_status"] = "missing_explicit_remote_registration"
        return status
    archive.mkdir(parents=True, exist_ok=True)
    copied = 0
    errors: list[str] = []
    for relative in _status_files(plan):
        remote_path = _safe_status_path(Path("."), relative)
        if remote_path is None:
            continue
        local = archive / remote_path
        local.parent.mkdir(parents=True, exist_ok=True)
        target = f"{host}:{remote_root.rstrip('/')}/{relative}"
        command = ["rsync", "-a", "--timeout=10"]
        if ssh_key:
            ssh = ["ssh", "-i", str(ssh_key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
            if port:
                ssh.extend(["-p", str(port)])
            command.extend(["-e", " ".join(ssh)])
        command.extend([target, str(local)])
        try:
            result = subprocess.run(command, check=False, timeout=20,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{relative}: {type(exc).__name__}")
            continue
        if result.returncode == 0:
            copied += 1
    payload = snapshot(control, archive)
    payload["sync_status"] = "ok" if not errors else "partial"
    payload["status_files_copied"] = copied
    payload["sync_errors"] = errors
    _atomic_json(control / "LIVE_STATUS.json", payload)
    return payload


__all__ = ["ARCHIVE", "CONTROL", "RUN_ID", "SCHEMA", "snapshot", "sync_once"]
