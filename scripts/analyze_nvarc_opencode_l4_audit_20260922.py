#!/usr/bin/env python3
"""Audit downloaded artifacts from the bounded NVARC/OpenCode L4 run.

The notebook deliberately produces a diagnostic rather than a scored
submission.  This reader is correspondingly conservative: a notebook exit,
an output-shaped JSON file, or a saved task plan is never treated as proof
that GPUs or OpenCode ran.  Every required evidence family is reported as
``pass``, ``missing``, ``pending``, or ``fail`` and the overall result is
complete only when all families pass.

The input may be either the downloaded ``/kaggle/working`` tree or an
extracted ``nvarc_opencode_l4_audit_20260922`` run directory.  The analyzer is
read-only and does not inspect query labels or compute a score.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import contextlib
import hashlib
import json
from pathlib import Path
import re
from typing import Any


RUN_ID = "nvarc_opencode_l4_audit_20260922"
FORCED_TASK_IDS = ("0934a4d8", "981571dc", "36a08778")
SIBLING_TASK_ID = "36a08778"
SIBLING_INDEX = 1
CANARY_MAX_ERROR = 1e-2
CANARY_NATIVE_MAX_ERROR = 5e-2


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha256(value: Any) -> str:
    return _sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _json_bytes(path: Path) -> tuple[Any | None, bytes | None, str | None]:
    try:
        raw = path.read_bytes()
        return json.loads(raw), raw, None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _locate(root: Path, name: str, preferred: Iterable[str] = ()) -> Path | None:
    """Find an artifact deterministically, preferring the working-root copy."""
    for relative in preferred:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    direct = root / name
    if direct.is_file():
        return direct
    try:
        candidates = [path for path in root.rglob(name) if path.is_file()]
    except OSError:
        candidates = []
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda path: (len(path.relative_to(root).parts), str(path)),
    )


def _locate_first(root: Path, names: Iterable[str], preferred: Iterable[str] = ()) -> Path | None:
    for name in names:
        found = _locate(root, name, preferred=preferred)
        if found is not None:
            return found
    return None


def _check(
    name: str,
    status: str,
    reason: str,
    *,
    paths: Iterable[Path] = (),
    root: Path,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "paths": [_rel(path, root) for path in paths],
        "details": dict(details or {}),
    }


def _load_named(
    root: Path, name: str, *, preferred: Iterable[str] = ()
) -> tuple[Path | None, Any | None, bytes | None, str | None]:
    path = _locate(root, name, preferred=preferred)
    if path is None:
        return None, None, None, None
    value, raw, error = _json_bytes(path)
    return path, value, raw, error


def _artifact_map(root: Path) -> dict[str, Path | None]:
    return {
        "final_receipt": _locate(root, "FINAL_RECEIPT.json"),
        "competition_phase": _locate(root, "COMPETITION_PHASE.json"),
        "server_ready": _locate(root, "SERVER_READY.json"),
        "canary": _locate(root, "nvarc_flash_attention_fallback_canary.json"),
        "forced_receipt": _locate(
            root,
            "nvarc_validation_forced_holes.json",
        ),
        "raw_primary": _locate(
            root,
            "nvarc_primary_submission_original.json",
        ),
        "primary_process": _locate(root, "nvarc_primary_process_receipt.json"),
        "kernel_log": _locate(root, "nvarc-opencode-l4-audit-20260922.log"),
        "canonical_primary": _locate(root, "canonical_nvarc_primary_receipt.json"),
        "baseline": _locate(root, "nvarc_submission.json"),
        "slot_report": _locate(root, "nvarc_slot_report.json"),
        "plan": _locate(root, "opencode_fallback_plan.json"),
        "records": _locate_first(
            root,
            ("records.json",),
            preferred=(f"{RUN_ID}/competition/records.json", "competition/records.json"),
        ),
        "final_submission": _locate_first(
            root,
            ("submission.json",),
            preferred=("submission.json", f"{RUN_ID}/competition/submission.json", "competition/submission.json"),
        ),
        "proot_cpu": _locate(root, "PROOT_CPU_PROBE.json"),
        "proot_python": _locate(root, "PROOT_PYTHON_PROBE.json"),
        "proot_native": _locate(root, "PROOT_NATIVE_TOOLS_PROBE.json"),
        "proot_bridge": _locate(root, "PROOT_RLM_BRIDGE_CPU_PROBE.json"),
    }


def _notebook_exit(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    path = artifacts["final_receipt"]
    if path is None:
        return _check("notebook_exit", "missing", "FINAL_RECEIPT.json is missing", root=root)
    state, _raw, error = _json_bytes(path)
    if error is not None or not isinstance(state, Mapping):
        return _check(
            "notebook_exit",
            "fail",
            "FINAL_RECEIPT.json is unreadable",
            paths=(path,),
            root=root,
            details={"error": error},
        )
    status = state.get("status")
    return _check(
        "notebook_exit",
        "pass",
        "terminal notebook receipt is present",
        paths=(path,),
        root=root,
        details={"status": status, "elapsed_seconds": state.get("elapsed_seconds")},
    )


def _gpu_execution(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    final_path = artifacts["final_receipt"]
    phase_path = artifacts["competition_phase"]
    ready_path = artifacts["server_ready"]
    paths = tuple(path for path in (final_path, phase_path, ready_path) if path is not None)
    if final_path is None or phase_path is None or ready_path is None:
        return _check(
            "gpu_execution",
            "missing",
            "GPU execution evidence needs FINAL_RECEIPT, SERVER_READY, and COMPETITION_PHASE",
            paths=paths,
            root=root,
        )
    final, _raw, final_error = _json_bytes(final_path)
    phase, _raw, phase_error = _json_bytes(phase_path)
    ready, _raw, ready_error = _json_bytes(ready_path)
    errors = [error for error in (final_error, phase_error, ready_error) if error]
    if errors or not all(isinstance(value, Mapping) for value in (final, phase, ready)):
        return _check(
            "gpu_execution",
            "fail",
            "GPU receipts are unreadable",
            paths=paths,
            root=root,
            details={"errors": errors},
        )
    rows = final.get("gpu_rows")
    names = (
        [str(row.get("name")) for row in rows]
        if isinstance(rows, list) and all(isinstance(row, Mapping) for row in rows)
        else []
    )
    phase_returncode = phase.get("returncode")
    outcome = phase.get("outcome_class")
    server = final.get("server")
    ready_models = ready.get("models")
    if len(rows or []) != 4 or any("L4" not in name for name in names):
        return _check(
            "gpu_execution",
            "fail",
            "final receipt does not prove four NVIDIA L4 devices",
            paths=paths,
            root=root,
            details={"gpu_rows": rows, "gpu_names": names},
        )
    if phase_returncode != 0 or outcome != "runner_completed":
        return _check(
            "gpu_execution",
            "fail",
            "competition runner did not complete successfully",
            paths=paths,
            root=root,
            details={"returncode": phase_returncode, "outcome_class": outcome},
        )
    if not isinstance(server, Mapping) or server.get("ready_unix") is None:
        return _check(
            "gpu_execution",
            "fail",
            "final receipt lacks model-server readiness evidence",
            paths=paths,
            root=root,
        )
    return _check(
        "gpu_execution",
        "pass",
        "four L4 devices, model readiness, and a completed competition phase are recorded",
        paths=paths,
        root=root,
        details={
            "gpu_names": names,
            "tensor_parallel_size": server.get("tensor_parallel_size"),
            "ready_models": ready_models,
            "phase_returncode": phase_returncode,
        },
    )


def _numeric_canary(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    path = artifacts["canary"]
    if path is None:
        return _check("numeric_shim_canary", "missing", "CUDA attention canary is missing", root=root)
    value, _raw, error = _json_bytes(path)
    if error is not None or not isinstance(value, Mapping):
        return _check(
            "numeric_shim_canary",
            "fail",
            "CUDA attention canary is unreadable",
            paths=(path,),
            root=root,
            details={"error": error},
        )
    fields = ("fallback_max_abs_error", "shim_copy_max_abs_error", "all_false_row_max_abs_error")
    missing = [field for field in fields if not isinstance(value.get(field), (int, float))]
    native_error = value.get("native_max_abs_error")
    if native_error is not None and not isinstance(native_error, (int, float)):
        missing.append("native_max_abs_error")
    device = str(value.get("device") or "")
    if value.get("error") or missing:
        return _check(
            "numeric_shim_canary",
            "fail",
            "attention canary contains an error or missing numeric result",
            paths=(path,),
            root=root,
            details={"error": value.get("error"), "missing": missing, "device": device},
        )
    bounds_ok = all(float(value[field]) <= CANARY_MAX_ERROR for field in fields)
    native_ok = native_error is None or float(native_error) <= CANARY_NATIVE_MAX_ERROR
    if not bounds_ok or not native_ok:
        return _check(
            "numeric_shim_canary",
            "fail",
            "attention fallback and native comparison exceeded tolerance",
            paths=(path,),
            root=root,
            details={
                "device": device,
                "values": {field: value[field] for field in fields},
                "native_max_abs_error": native_error,
            },
        )
    if not device.lower().startswith("cuda"):
        return _check(
            "numeric_shim_canary",
            "fail",
            "numeric canary passed but was not recorded on CUDA",
            paths=(path,),
            root=root,
            details={"device": device},
        )
    return _check(
        "numeric_shim_canary",
        "pass",
        "fallback, copied shim, bottom-right causal, and native checks passed on CUDA",
        paths=(path,),
        root=root,
        details={
            "device": device,
            "native_available": value.get("native_available"),
            "values": {field: value[field] for field in fields},
        },
    )


def _raw_nvarc(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    forced_path = artifacts["forced_receipt"]
    raw_path = artifacts["raw_primary"]
    process_path = artifacts["primary_process"]
    final_path = artifacts["final_receipt"]
    paths = tuple(path for path in (forced_path, raw_path, process_path, final_path) if path is not None)
    if any(path is None for path in (forced_path, raw_path, process_path, final_path)):
        return _check(
            "raw_nvarc_receipt",
            "missing",
            "raw primary, forced-hole, process, and final receipts are all required",
            paths=paths,
            root=root,
        )
    forced, _forced_raw, forced_error = _json_bytes(forced_path)
    _raw_value, raw_bytes, raw_error = _json_bytes(raw_path)
    process, _process_raw, process_error = _json_bytes(process_path)
    final, _final_raw, final_error = _json_bytes(final_path)
    errors = [error for error in (forced_error, raw_error, process_error, final_error) if error]
    if (
        errors
        or not isinstance(forced, Mapping)
        or not isinstance(process, Mapping)
        or not isinstance(final, Mapping)
        or raw_bytes is None
    ):
        return _check(
            "raw_nvarc_receipt",
            "fail",
            "raw NVARC evidence is unreadable",
            paths=paths,
            root=root,
            details={"errors": errors},
        )
    raw_sha = _sha256_bytes(raw_bytes)
    original = final.get("nvarc_primary_original")
    declared_path = original.get("path") if isinstance(original, Mapping) else None
    declared_sha = original.get("sha256") if isinstance(original, Mapping) else None
    # Kaggle's absolute /kaggle/working path is not preserved when a run is
    # downloaded or extracted locally.  Bind it by basename plus the exact
    # bytes found in the downloaded raw artifact; do not assume that the raw
    # file must live beside the report root or in a particular run directory.
    path_name_match = isinstance(declared_path, str) and Path(declared_path).name == raw_path.name
    receipt_mapping_ok = (
        isinstance(original, Mapping)
        and original.get("score_claim") is False
        and path_name_match
        and declared_sha == raw_sha
    )
    expected_ids = {str(value) for value in FORCED_TASK_IDS}
    forced_ids = {
        str((forced.get(section) or {}).get("task_id")) for section in ("one_slot", "both_slots", "multi_test_sibling")
    }
    if (
        forced.get("score_claim") is not False
        or forced.get("original_primary_bytes_sha256") != raw_sha
        or process.get("status") != "success"
        or process.get("process_returncode") != 0
        or process.get("starter_returncode") != 0
        or process.get("submission_sha256") != raw_sha
        or forced_ids != expected_ids
        or not receipt_mapping_ok
    ):
        return _check(
            "raw_nvarc_receipt",
            "fail",
            "raw NVARC SHA/receipt binding or score-free contract failed",
            paths=paths,
            root=root,
            details={
                "raw_sha256": raw_sha,
                "forced_sha256": forced.get("original_primary_bytes_sha256"),
                "process_sha256": process.get("submission_sha256"),
                "forced_task_ids": sorted(forced_ids),
                "score_claim": forced.get("score_claim"),
                "declared_path": declared_path,
                "declared_sha256": declared_sha,
                "path_name_match": path_name_match,
                "receipt_mapping_ok": receipt_mapping_ok,
            },
        )
    return _check(
        "raw_nvarc_receipt",
        "pass",
        "raw NVARC bytes match the successful process receipt and score-free forced-hole receipt",
        paths=paths,
        root=root,
        details={
            "sha256": raw_sha,
            "forced_task_ids": sorted(forced_ids),
            "declared_path": declared_path,
            "path_name_match": path_name_match,
            "receipt_mapping_ok": receipt_mapping_ok,
        },
    )


def _worker_evidence_from_log(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any] | None:
    log_path = artifacts.get("kernel_log")
    primary_path = artifacts.get("primary_process")
    if log_path is None or primary_path is None:
        return None
    log_rows, _raw, log_error = _json_bytes(log_path)
    primary, _raw, primary_error = _json_bytes(primary_path)
    if (log_error is not None or primary_error is not None
            or not isinstance(log_rows, list) or not isinstance(primary, Mapping)
            or primary.get("status") != "success" or primary.get("starter_returncode") != 0):
        return None
    done: set[int] = set()
    finished: set[int] = set()
    for item in log_rows:
        if not isinstance(item, Mapping) or item.get("stream_name") != "stdout":
            continue
        for line in str(item.get("data", "")).splitlines():
            match = re.fullmatch(r"\[Rank ([0-3])\] done!", line.strip())
            if match:
                done.add(int(match.group(1)))
            match = re.match(r"\[Rank ([0-3])\] finished group \[", line.strip())
            if match:
                finished.add(int(match.group(1)))
    if done != set(range(4)) or finished != done:
        return None
    return _check(
        "four_worker_evidence", "pass",
        "all four ranks finished and exited in the saved Kaggle log",
        paths=(log_path, primary_path), root=root,
        details={"found_ranks": sorted(done), "source": "kernel-log-and-primary-receipt"},
    )


def _worker_evidence(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    found: list[Path] = []
    missing: list[int] = []
    for rank in range(4):
        path = root / f"worker{rank}"
        if not path.is_file():
            try:
                candidates = [candidate for candidate in root.rglob(f"worker{rank}") if candidate.is_file()]
            except OSError:
                candidates = []
            path = min(candidates, key=lambda item: (len(item.relative_to(root).parts), str(item)), default=None)
        if path is None:
            missing.append(rank)
            continue
        try:
            if path.read_text().strip() != "Ok":
                missing.append(rank)
                continue
        except OSError:
            missing.append(rank)
            continue
        found.append(path)
    if missing:
        from_log = _worker_evidence_from_log(root, artifacts)
        if from_log is not None:
            return from_log
        return _check(
            "four_worker_evidence",
            "missing",
            "rank marker evidence is missing for one or more NVARC workers",
            paths=found,
            root=root,
            details={
                "found_ranks": [int(path.name.removeprefix("worker")) for path in found],
                "missing_ranks": missing,
            },
        )
    return _check(
        "four_worker_evidence",
        "pass",
        "all four NVARC worker rank markers contain the completed marker",
        paths=found,
        root=root,
        details={"found_ranks": list(range(4))},
    )


def _bridge_probe(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    names = ("proot_cpu", "proot_python", "proot_native", "proot_bridge", "final_receipt")
    paths = tuple(artifacts[name] for name in names if artifacts[name] is not None)
    if any(artifacts[name] is None for name in names):
        return _check(
            "bridge_cpu_probe",
            "missing",
            "all PRoot CPU probe receipts and FINAL_RECEIPT are required",
            paths=paths,
            root=root,
        )
    cpu, _raw, cpu_error = _json_bytes(artifacts["proot_cpu"])
    python, _raw, python_error = _json_bytes(artifacts["proot_python"])
    native, _raw, native_error = _json_bytes(artifacts["proot_native"])
    bridge, _raw, bridge_error = _json_bytes(artifacts["proot_bridge"])
    final, _raw, final_error = _json_bytes(artifacts["final_receipt"])
    errors = [error for error in (cpu_error, python_error, native_error, bridge_error, final_error) if error]
    cpu_stdout = str(cpu.get("stdout") or "") if isinstance(cpu, Mapping) else ""
    python_stdout = str(python.get("stdout") or "") if isinstance(python, Mapping) else ""
    native_probe = native.get("probe") if isinstance(native, Mapping) else None
    validation = native_probe.get("validation") if isinstance(native_probe, Mapping) else None
    bridge_state = (
        ((final.get("sandbox") or {}).get("proot_rlm_bridge_cpu_probe")) if isinstance(final, Mapping) else None
    )
    bridge_stdout = str(bridge.get("stdout") or "") if isinstance(bridge, Mapping) else ""
    positive_validation = (
        isinstance(validation, Mapping)
        and validation.get("native_read_or_edit_used") is False
        and all(bool(value) for key, value in validation.items() if key != "native_read_or_edit_used")
    )
    cpu_ok = (
        isinstance(cpu, Mapping)
        and cpu.get("returncode") == 0
        and '"path_denials"' in cpu_stdout
        and "denied" in cpu_stdout.lower()
    )
    python_ok = (
        isinstance(python, Mapping)
        and python.get("returncode") == 0
        and "PROOT_PYTHON_RUNTIME_WRITE_DENIED=true" in python_stdout
    )
    native_ok = (
        isinstance(native_probe, Mapping)
        and native_probe.get("returncode") == 0
        and native_probe.get("timed_out") is False
        and positive_validation
    )
    bridge_ok = (
        isinstance(bridge, Mapping)
        and bridge.get("returncode") == 0
        and "PROOT_RLM_BRIDGE_CPU_SMOKE=true" in bridge_stdout
        and str(bridge.get("rlm_budget_value") or "").strip() == "1"
        and bridge.get("query_labels_deployed") is False
    )
    bridge_state_ok = (
        isinstance(bridge_state, Mapping)
        and bridge_state.get("passed") is True
        and bridge_state.get("returncode") == 0
        and str(bridge_state.get("rlm_budget_value") or "").strip() == "1"
        and bridge_state.get("query_labels_deployed") is False
    )
    if errors or not (cpu_ok and python_ok and native_ok and bridge_ok and bridge_state_ok):
        return _check(
            "bridge_cpu_probe",
            "fail",
            "one or more PRoot CPU or RLM bridge probes failed",
            paths=paths,
            root=root,
            details={
                "errors": errors,
                "cpu_ok": cpu_ok,
                "python_ok": python_ok,
                "native_ok": native_ok,
                "bridge_ok": bridge_ok,
                "bridge_state_ok": bridge_state_ok,
                "native_validation": validation,
                "bridge_probe": bridge,
                "bridge_state": bridge_state,
            },
        )
    return _check(
        "bridge_cpu_probe",
        "pass",
        "PRoot file/process, trusted-runtime, native-tool, and RLM bridge CPU probes passed",
        paths=paths,
        root=root,
        details={
            "native_validation": validation,
            "bridge_returncode": bridge.get("returncode"),
            "bridge_rlm_budget_value": bridge.get("rlm_budget_value"),
            "bridge_state_rlm_budget_value": bridge_state.get("rlm_budget_value"),
        },
    )


def _records_payload(
    root: Path, artifacts: Mapping[str, Path | None]
) -> tuple[Path | None, Mapping[str, Any] | None, list[Mapping[str, Any]], str | None]:
    path = artifacts["records"]
    if path is None:
        return None, None, [], None
    payload, _raw, error = _json_bytes(path)
    if error is not None or not isinstance(payload, Mapping):
        return path, None, [], error or "records payload is not an object"
    records = payload.get("records")
    if not isinstance(records, list):
        return path, payload, [], "records payload has no records list"
    return path, payload, [row for row in records if isinstance(row, Mapping)], None


def _positive_token_count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        count = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, count)


def _event_content(value: Any) -> bool:
    """Return whether a parsed event field contains non-empty generated text."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(_event_content(item) for item in value)
    if isinstance(value, Mapping):
        for key in ("text", "content", "value", "output", "delta"):
            if key in value and _event_content(value[key]):
                return True
    return False


def _assistant_event_with_content(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    role = value.get("role")
    if role is None and isinstance(value.get("message"), Mapping):
        role = value["message"].get("role")
    event_type = str(value.get("type") or "").lower()
    assistant = role == "assistant" or event_type in {"assistant", "assistant_message", "message.assistant"}
    if not assistant:
        return False
    return any(_event_content(value.get(key)) for key in ("content", "message", "output", "delta", "text"))


def _event_log_has_assistant_content(root: Path, records_path: Path, raw_path: Any) -> tuple[bool, str | None]:
    if not isinstance(raw_path, str) or not raw_path:
        return False, None
    declared = Path(raw_path)
    candidates: list[Path] = []
    if declared.is_absolute():
        candidates.append(declared)
    else:
        candidates.extend((records_path.parent / declared, root / declared))
    candidates.append(records_path.parent / declared.name)
    # Downloaded Kaggle artifacts often retain the original absolute path in
    # records while placing the copied event log below the run directory.
    # Resolve that stale path by basename as a final, deterministic fallback.
    with contextlib.suppress(OSError):
        candidates.extend(sorted(root.rglob(declared.name), key=lambda item: str(item)))
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                event = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                continue
            if _assistant_event_with_content(event):
                return True, str(candidate)
    return False, None


def _stage_generation_evidence(
    stage: Mapping[str, Any], *, root: Path, records_path: Path
) -> tuple[bool, dict[str, Any]]:
    model_result = stage.get("model_result")
    if not isinstance(model_result, Mapping):
        return False, {"launch": False, "reason": "model_result_missing"}
    backend = model_result.get("backend")
    event_log = model_result.get("event_log") or stage.get("event_log")
    launch = backend == "opencode" or bool(event_log)
    usage = model_result.get("usage")
    usage_view = dict(usage) if isinstance(usage, Mapping) else {}
    output_tokens = _positive_token_count(usage_view.get("output_tokens"))
    reasoning_tokens = _positive_token_count(usage_view.get("reasoning_tokens"))
    input_tokens = _positive_token_count(usage_view.get("input_tokens"))
    usage_generation = output_tokens > 0 or reasoning_tokens > 0
    event_generation, event_path = _event_log_has_assistant_content(root, records_path, event_log)
    return launch, {
        "launch": launch,
        "backend": backend,
        "usage": usage_view,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "usage_generation": usage_generation,
        "assistant_event_generation": event_generation,
        "event_log": str(event_log) if event_log else None,
        "event_log_resolved": event_path,
        "generation": usage_generation or event_generation,
    }


def _actual_opencode(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    path, payload, records, error = _records_payload(root, artifacts)
    if path is None:
        return _check("actual_opencode_launches", "missing", "competition records.json is missing", root=root)
    if error is not None or payload is None:
        return _check(
            "actual_opencode_launches",
            "fail",
            "competition records.json is unreadable or malformed",
            paths=(path,),
            root=root,
            details={"error": error},
        )
    by_task: dict[str, list[Mapping[str, Any]]] = {}
    stage_evidence = 0
    generation_evidence = 0
    clean_evidence = 0
    usage_by_task: dict[str, list[dict[str, Any]]] = {}
    generation_by_task: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        task_id = str(record.get("task_id"))
        by_task.setdefault(task_id, []).append(record)
        stages = record.get("stages")
        if isinstance(stages, list):
            for stage in stages:
                if not isinstance(stage, Mapping):
                    continue
                launched, evidence = _stage_generation_evidence(stage, root=root, records_path=path)
                if launched:
                    stage_evidence += 1
                    usage_by_task.setdefault(task_id, []).append(evidence)
                if launched and evidence.get("generation"):
                    generation_evidence += 1
                    generation_by_task.setdefault(task_id, []).append(evidence)
        audit = record.get("audit")
        if isinstance(audit, Mapping) and audit.get("protocol_clean") is True:
            clean_evidence += 1
    missing_tasks = [task_id for task_id in FORCED_TASK_IDS if task_id not in by_task]
    no_launch_tasks = [task_id for task_id in FORCED_TASK_IDS if task_id not in usage_by_task]
    no_generation_tasks = [task_id for task_id in FORCED_TASK_IDS if task_id not in generation_by_task]
    metadata = payload.get("metadata")
    if not records or missing_tasks or no_launch_tasks or no_generation_tasks:
        return _check(
            "actual_opencode_launches",
            "pending",
            "records need positive model-generation evidence for every forced-hole task",
            paths=(path,),
            root=root,
            details={
                "record_count": len(records),
                "missing_tasks": missing_tasks,
                "no_launch_tasks": no_launch_tasks,
                "no_generation_tasks": no_generation_tasks,
                "stage_evidence_records": stage_evidence,
                "generation_evidence_records": generation_evidence,
                "usage_by_task": usage_by_task,
                "generation_evidence_by_task": generation_by_task,
            },
        )
    return _check(
        "actual_opencode_launches",
        "pass",
        "competition records contain task-grouped OpenCode generation evidence for every forced-hole task",
        paths=(path,),
        root=root,
        details={
            "record_count": len(records),
            "task_ids": sorted(by_task),
            "stage_evidence_records": stage_evidence,
            "generation_evidence_records": generation_evidence,
            "generation_evidence_tasks": sorted(generation_by_task),
            "protocol_clean_records": clean_evidence,
            "metadata_protocol": metadata.get("protocol") if isinstance(metadata, Mapping) else None,
            "usage_by_task": usage_by_task,
        },
    )


def _row(value: Any, task_id: str, index: int) -> Mapping[str, Any] | None:
    rows = value.get(task_id) if isinstance(value, Mapping) else None
    if not isinstance(rows, list) or index < 0 or index >= len(rows) or not isinstance(rows[index], Mapping):
        return None
    return rows[index]


def _nonplaceholder_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and row for row in value)
        and len({len(row) for row in value}) == 1
        and all(type(cell) is int and 0 <= cell <= 9 for row in value for cell in row)
        and value != [[0]]
    )


def _forced_slot_merge(root: Path, artifacts: Mapping[str, Path | None]) -> dict[str, Any]:
    names = ("forced_receipt", "baseline", "slot_report", "plan", "records", "final_submission", "raw_primary")
    paths = tuple(artifacts[name] for name in names if artifacts[name] is not None)
    if any(artifacts[name] is None for name in names):
        return _check(
            "forced_slot_merge",
            "missing",
            "forced receipt, baseline, slot report, plan, records, final submission, and raw primary are required",
            paths=paths,
            root=root,
        )
    loaded: dict[str, Any] = {}
    errors: list[str] = []
    raw_bytes: bytes | None = None
    for name in names:
        value, raw, error = _json_bytes(artifacts[name])
        loaded[name] = value
        if name == "raw_primary":
            raw_bytes = raw
        if error:
            errors.append(f"{name}: {error}")
    if errors:
        return _check(
            "forced_slot_merge",
            "fail",
            "forced-slot artifacts are unreadable",
            paths=paths,
            root=root,
            details={"errors": errors},
        )
    forced = loaded["forced_receipt"]
    baseline = loaded["baseline"]
    slots_payload = loaded["slot_report"]
    plan_payload = loaded["plan"]
    records_payload = loaded["records"]
    final = loaded["final_submission"]
    if not all(
        isinstance(value, Mapping) for value in (forced, baseline, slots_payload, plan_payload, records_payload, final)
    ):
        return _check(
            "forced_slot_merge", "fail", "forced-slot artifacts have invalid top-level types", paths=paths, root=root
        )
    slots = slots_payload.get("slots")
    jobs = plan_payload.get("jobs")
    merge_stats = records_payload.get("merge_stats")
    one_plan = forced.get("one_slot")
    both_plan = forced.get("both_slots")
    one_id = one_plan.get("task_id") if isinstance(one_plan, Mapping) else None
    both_id = both_plan.get("task_id") if isinstance(both_plan, Mapping) else None
    plan_shape_ok = (
        isinstance(one_id, str)
        and isinstance(both_id, str)
        and one_id != both_id
        and {one_id, both_id} == set(FORCED_TASK_IDS) - {SIBLING_TASK_ID}
        and one_plan.get("test_index") == 0
        and both_plan.get("test_index") == 0
        and one_plan.get("empty_slots") == ["attempt_1"]
        and one_plan.get("retained_slots") == ["attempt_2"]
        and set(both_plan.get("empty_slots") or ()) == {"attempt_1", "attempt_2"}
    )
    if not isinstance(slots, Mapping) or not isinstance(jobs, list) or not isinstance(merge_stats, Mapping):
        return _check(
            "forced_slot_merge",
            "fail",
            "slot report, task plan, or merge report is malformed",
            paths=paths,
            root=root,
            details={
                "has_slots": isinstance(slots, Mapping),
                "has_jobs": isinstance(jobs, list),
                "has_merge_stats": isinstance(merge_stats, Mapping),
            },
        )
    required = {str(value) for value in FORCED_TASK_IDS}
    job_by_id = {str(job.get("task_id")): job for job in jobs if isinstance(job, Mapping)}
    missing_jobs = sorted(required - set(job_by_id))
    sibling_job = job_by_id.get(SIBLING_TASK_ID)
    sibling_indices = sibling_job.get("all_test_indices") if isinstance(sibling_job, Mapping) else None
    sibling_queries = sibling_job.get("queries") if isinstance(sibling_job, Mapping) else None
    slot_rows = {task_id: slots.get(task_id) for task_id in FORCED_TASK_IDS}
    slot_shape_ok = all(isinstance(rows, list) and rows for rows in slot_rows.values())
    forced_status_ok = False
    sibling_status_ok = False
    if slot_shape_ok:
        one = slot_rows[one_id][0] if plan_shape_ok else None
        both = slot_rows[both_id][0] if plan_shape_ok else None
        multi = slot_rows[SIBLING_TASK_ID][0]
        sibling_rows = slot_rows[SIBLING_TASK_ID]
        forced_status_ok = (
            isinstance(one, Mapping)
            and set(one.get("empty") or ()) == {"attempt_1"}
            and set(one.get("kept") or ()) == {"attempt_2"}
            and isinstance(both, Mapping)
            and set(both.get("empty") or ()) == {"attempt_1", "attempt_2"}
            and isinstance(multi, Mapping)
            and set(multi.get("empty") or ()) == {"attempt_1", "attempt_2"}
        )
        # The canary promises byte preservation for the sibling row; that row
        # may already contain a legitimate hole from the primary. Its own
        # kept/empty partition is evidence to report, not a gate that assumes
        # the primary filled it.
        sibling_kept = (
            set(sibling_rows[SIBLING_INDEX].get("kept") or ()) if len(sibling_rows) > SIBLING_INDEX else set()
        )
        sibling_empty = (
            set(sibling_rows[SIBLING_INDEX].get("empty") or ()) if len(sibling_rows) > SIBLING_INDEX else set()
        )
        sibling_status_ok = (
            len(sibling_rows) > SIBLING_INDEX
            and isinstance(sibling_rows[SIBLING_INDEX], Mapping)
            and sibling_kept | sibling_empty == {"attempt_1", "attempt_2"}
            and not sibling_kept & sibling_empty
        )
    sibling_job_ok = (
        isinstance(sibling_indices, list)
        and 0 in sibling_indices
        and SIBLING_INDEX in sibling_indices
        and isinstance(sibling_queries, list)
        and all(
            int(query.get("test_index", -1)) != SIBLING_INDEX for query in sibling_queries if isinstance(query, Mapping)
        )
    )
    retained_row = _row(final, one_id, 0) if plan_shape_ok else None
    baseline_retained_row = _row(baseline, one_id, 0) if plan_shape_ok else None
    sibling_final = _row(final, SIBLING_TASK_ID, SIBLING_INDEX)
    sibling_baseline = _row(baseline, SIBLING_TASK_ID, SIBLING_INDEX)
    sibling_ok = sibling_final is not None and sibling_baseline is not None and sibling_final == sibling_baseline
    sibling_hash_ok = False
    raw_value = None
    if raw_bytes is not None:
        try:
            raw_value = json.loads(raw_bytes)
        except json.JSONDecodeError:
            raw_value = None
    raw_retained_row = _row(raw_value, one_id, 0) if plan_shape_ok else None
    retained_slot_status = slot_rows[one_id][0] if plan_shape_ok and slot_shape_ok else None
    retained_slot_details = retained_slot_status.get("attempt_2") if isinstance(retained_slot_status, Mapping) else None
    retained_ok = (
        retained_row is not None
        and baseline_retained_row is not None
        and raw_retained_row is not None
        and _nonplaceholder_grid(raw_retained_row.get("attempt_2"))
        and retained_row.get("attempt_2") == baseline_retained_row.get("attempt_2")
        and retained_row.get("attempt_2") == raw_retained_row.get("attempt_2")
        and isinstance(retained_slot_details, Mapping)
        and retained_slot_details.get("grid") == raw_retained_row.get("attempt_2")
    )
    raw_sibling = _row(raw_value, SIBLING_TASK_ID, SIBLING_INDEX)
    expected_sibling_hash = (forced.get("multi_test_sibling") or {}).get("sibling_test_1_sha256")
    if raw_sibling is not None and isinstance(expected_sibling_hash, str):
        sibling_hash_ok = _canonical_sha256(raw_sibling) == expected_sibling_hash and sibling_final == raw_sibling
    retained_report_ok = (
        merge_stats.get("retained_nvarc_preserved") is True
        and isinstance(merge_stats.get("retained_nvarc_slots"), int)
        and merge_stats.get("retained_nvarc_slots") >= 1
        and isinstance(merge_stats.get("retained_output_sha256"), str)
        and isinstance(merge_stats.get("remaining_empty_slots"), int)
    )
    if missing_jobs or not (
        plan_shape_ok
        and slot_shape_ok
        and forced_status_ok
        and sibling_status_ok
        and sibling_job_ok
        and retained_ok
        and sibling_ok
        and sibling_hash_ok
        and retained_report_ok
    ):
        return _check(
            "forced_slot_merge",
            "fail",
            "final baseline/merge report does not prove retained and sibling-slot preservation",
            paths=paths,
            root=root,
            details={
                "missing_jobs": missing_jobs,
                "plan_shape_ok": plan_shape_ok,
                "forced_status_ok": forced_status_ok,
                "sibling_status_ok": sibling_status_ok,
                "sibling_job_ok": sibling_job_ok,
                "retained_ok": retained_ok,
                "sibling_ok": sibling_ok,
                "sibling_hash_ok": sibling_hash_ok,
                "retained_report_ok": retained_report_ok,
                "merge_stats": dict(merge_stats),
            },
        )
    return _check(
        "forced_slot_merge",
        "pass",
        "final output preserves the retained one-slot candidate and the multi-test sibling with a valid merge report",
        paths=paths,
        root=root,
        details={
            "forced_task_ids": sorted(required),
            "sibling_test_index": SIBLING_INDEX,
            "retained_nvarc_slots": merge_stats.get("retained_nvarc_slots"),
            "filled_attempt_1": merge_stats.get("filled_attempt_1"),
            "filled_attempt_2": merge_stats.get("filled_attempt_2"),
            "remaining_empty_slots": merge_stats.get("remaining_empty_slots"),
        },
    )


def analyze(root: Path) -> dict[str, Any]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"artifact root is not a directory: {root}")
    artifacts = _artifact_map(root)
    checks = {
        "notebook_exit": _notebook_exit(root, artifacts),
        "gpu_execution": _gpu_execution(root, artifacts),
        "numeric_shim_canary": _numeric_canary(root, artifacts),
        "raw_nvarc_receipt": _raw_nvarc(root, artifacts),
        "four_worker_evidence": _worker_evidence(root, artifacts),
        "bridge_cpu_probe": _bridge_probe(root, artifacts),
        "actual_opencode_launches": _actual_opencode(root, artifacts),
        "forced_slot_merge": _forced_slot_merge(root, artifacts),
    }
    required = tuple(checks)
    statuses = [checks[name]["status"] for name in required]
    if all(status == "pass" for status in statuses):
        status = "complete"
    elif any(status == "fail" for status in statuses):
        status = "failed"
    else:
        status = "pending"
    return {
        "schema": "nvarc-opencode-l4-audit-analysis-v1",
        "run_id": RUN_ID,
        "artifact_root": str(root),
        "status": status,
        "complete_gpu_execution": status == "complete",
        "score_claim": False,
        "required_checks": list(required),
        "checks": checks,
        "artifacts": {name: (_rel(path, root) if path is not None else None) for name, path in artifacts.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="downloaded Kaggle working tree or extracted run directory")
    parser.add_argument("--output", type=Path, help="write JSON report to this path")
    args = parser.parse_args(argv)
    report = analyze(args.root)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
