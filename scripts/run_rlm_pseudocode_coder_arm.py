#!/usr/bin/env python3
"""Run one frozen RLM-pseudocode OpenCode coder arm.

This is deliberately a generation-only wrapper around the existing
``run_nvarc_opencode_fallback.py`` runner.  It does not start, stop, or
inspect a model server.  Before dispatch it validates the exact label-safe
challenge bytes and pseudocode handoff bytes, then records the fixed coder
policy and the child command.  The child runner remains responsible for
checkpointing predictions as tasks finish; this wrapper never removes those
partial artifacts when the child fails.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FALLBACK = ROOT / "scripts" / "run_nvarc_opencode_fallback.py"
SCHEMA = "opencode-rlm-pseudocode-coder-arm-v1"
DEFAULT_SEED = 20260909
DEFAULT_CONCURRENCY = 15
DEFAULT_CONTEXT_SIZE = 65536
DEFAULT_OUTPUT_LIMIT = 32768


class CoderArmError(ValueError):
    """Raised before dispatch when a coder arm input or policy is unsafe."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Publish a complete receipt without leaving a truncated JSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(_json_safe(dict(value)), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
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
            pass
        else:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise CoderArmError(f"{label} must be a regular file: {path}")
    return path


def _http_endpoint(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CoderArmError("coder endpoint must be nonempty")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise CoderArmError("coder endpoint must be an HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise CoderArmError("coder endpoint may not contain credentials, query, or fragment")
    return value.rstrip("/")


def _load_label_safe_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Validate panel/handoff bytes and return provenance without reading labels."""

    panel_path = _regular_file(Path(args.challenges), "challenge panel")
    handoff_path = _regular_file(Path(args.pseudocode_handoff), "pseudocode handoff")
    panel_bytes = panel_path.read_bytes()
    handoff_bytes = handoff_path.read_bytes()
    panel_sha = _sha256_bytes(panel_bytes)
    handoff_sha = _sha256_bytes(handoff_bytes)
    if panel_sha != args.panel_sha256:
        raise CoderArmError(
            f"challenge panel SHA-256 differs: expected {args.panel_sha256}, got {panel_sha}"
        )
    if handoff_sha != args.handoff_sha256:
        raise CoderArmError(
            f"pseudocode handoff SHA-256 differs: expected {args.handoff_sha256}, got {handoff_sha}"
        )
    try:
        from opencode_rlm_pseudocode_handoff import _checked_panel, validate_handoff_payload
    except ModuleNotFoundError:
        from scripts.opencode_rlm_pseudocode_handoff import _checked_panel, validate_handoff_payload
    try:
        decoded_panel = json.loads(panel_bytes)
        checked_panel = _checked_panel(decoded_panel)
        decoded_handoff = json.loads(handoff_bytes)
        handoff = validate_handoff_payload(decoded_handoff, panel_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CoderArmError(f"label-safe panel/handoff validation failed: {exc}") from exc
    if set(checked_panel) != {entry["task_id"] for entry in handoff["entries"]}:
        raise CoderArmError("handoff coverage does not match the exact challenge panel")
    baseline_path = _regular_file(Path(args.nvarc_submission), "NVARC baseline")
    try:
        baseline = json.loads(baseline_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CoderArmError(f"NVARC baseline is not valid JSON: {exc}") from exc
    _validate_baseline_shape(baseline, checked_panel)
    return {
        "panel_sha256": panel_sha,
        "handoff_sha256": handoff_sha,
        "task_digest": handoff["task_digest"],
        "task_count": len(checked_panel),
        "handoff_coverage": handoff["coverage"],
        "baseline_sha256": _sha256_file(baseline_path),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "teacher": {
            "model_family": handoff["teacher"]["model_family"],
            "model_id": handoff["teacher"]["model_id"],
            "endpoint": handoff["teacher"]["endpoint"],
        },
    }


def _validate_baseline_shape(baseline: Any, panel: Mapping[str, Any]) -> None:
    """Allow only the ordinary two-slot NVARC submission shape.

    Candidate grids are intentionally not interpreted here.  The baseline is
    input to the host-side merge runner, while query labels/solutions are
    rejected by the panel and handoff schemas and are never accepted as an
    argument to this launcher.
    """

    if not isinstance(baseline, dict) or set(baseline) != set(panel):
        raise CoderArmError("NVARC baseline task IDs differ from the challenge panel")
    for task_id, task in panel.items():
        rows = baseline[task_id]
        if not isinstance(rows, list) or len(rows) != len(task["test"]):
            raise CoderArmError(f"NVARC baseline query rows differ for {task_id}")
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
                raise CoderArmError("NVARC baseline contains labels or unknown fields")
            if any(value not in (None, [], [[0]]) for value in row.values()):
                raise CoderArmError("coder arm requires an empty NVARC baseline")


def _empty_output(path: Path, label: str) -> None:
    if path.is_symlink():
        raise CoderArmError(f"{label} is symlinked: {path}")
    if path.exists():
        raise CoderArmError(f"{label} already exists; a fresh path is required: {path}")


def _fixed_policy(args: argparse.Namespace) -> dict[str, Any]:
    values = {
        "seed": int(args.seed),
        "concurrency": int(args.concurrency),
        "context_size": int(args.context_size),
        "output_limit": int(args.output_limit),
        "board_encoding": str(args.board_encoding),
        "opencode_variant": str(args.opencode_variant),
        "airv_mode": "single",
        "single_code_only": True,
        "prompt_only_test_inputs": True,
        "no_task_timeout": True,
        "deadline_seconds": 0.0,
        "final_buffer_seconds": 0.0,
        "max_agent_steps": 0,
        "max_unmodified_solver_steps": 0,
        "code_delivery_reserve_seconds": 0.0,
        "detailed_training_feedback": True,
        "disable_direct_candidates": True,
        "disable_runtime_recovery": True,
        "stop_on_training_pass": True,
        "repair_or_direct_grid_fallback": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
    }
    expected = {
        "seed": DEFAULT_SEED,
        "concurrency": DEFAULT_CONCURRENCY,
        "context_size": DEFAULT_CONTEXT_SIZE,
        "output_limit": DEFAULT_OUTPUT_LIMIT,
        "board_encoding": "digits",
        "opencode_variant": "xhigh",
    }
    for key, required in expected.items():
        if values[key] != required:
            raise CoderArmError(f"fixed coder policy drift for {key}: expected {required!r}, got {values[key]!r}")
    if not _http_endpoint(args.base_url):
        raise CoderArmError("coder endpoint is invalid")
    if not args.opencode_sandbox or args.sandbox_network_mode != "isolated":
        raise CoderArmError("coder arm requires the isolated OpenCode sandbox")
    return values


def validate_coder_arm(args: argparse.Namespace) -> dict[str, Any]:
    """Validate all pre-dispatch invariants and return immutable provenance."""

    policy = _fixed_policy(args)
    provenance = _load_label_safe_inputs(args)
    _empty_output(Path(args.output), "coder output")
    _empty_output(Path(args.scratch_root), "coder scratch root")
    fallback = _regular_file(Path(args.fallback_script), "fallback runner")
    return {
        "schema": SCHEMA,
        "policy": policy,
        "inputs": provenance,
        "coder": {
            "arm": str(args.arm_name),
            "model_id": str(args.model_id),
            "endpoint": _http_endpoint(args.base_url),
        },
        "source": {
            "fallback_script": str(fallback.resolve()),
            "fallback_script_sha256": _sha256_file(fallback),
            "launcher_script": str(Path(__file__).resolve()),
            "launcher_script_sha256": _sha256_file(Path(__file__).resolve()),
        },
    }


def _configuration(args: argparse.Namespace) -> dict[str, Any]:
    """Return the non-secret launcher arguments needed to reproduce dispatch."""

    return {
        "challenges": str(Path(args.challenges).resolve()),
        "pseudocode_handoff": str(Path(args.pseudocode_handoff).resolve()),
        "nvarc_submission": str(Path(args.nvarc_submission).resolve()),
        "output": str(Path(args.output).resolve()),
        "scratch_root": str(Path(args.scratch_root).resolve()),
        "base_url": _http_endpoint(args.base_url),
        "model_id": str(args.model_id),
        "arm_name": str(args.arm_name),
        "fallback_script": str(Path(args.fallback_script).resolve()),
        "python_executable": str(args.python_executable),
        "repo_root": str(
            Path(args.repo_root).resolve() if args.repo_root else Path(args.fallback_script).resolve().parents[1]
        ),
        "opencode_bin": str(args.opencode_bin),
        "bwrap_bin": str(args.bwrap_bin),
        "board_encoding": str(args.board_encoding),
    }


def build_fallback_command(args: argparse.Namespace) -> list[str]:
    """Build the fixed existing-runner argv without starting a process."""

    validate_coder_arm(args)
    python_executable = str(args.python_executable)
    return [
        python_executable,
        "-u",
        str(Path(args.fallback_script).resolve()),
        "--challenges",
        str(Path(args.challenges).resolve()),
        "--nvarc-submission",
        str(Path(args.nvarc_submission).resolve()),
        "--output",
        str((Path(args.output) / "submission.json").resolve()),
        "--records-output",
        str((Path(args.output) / "records.json").resolve()),
        "--scratch-root",
        str(Path(args.scratch_root).resolve()),
        "--base-url",
        _http_endpoint(args.base_url),
        "--model-id",
        str(args.model_id),
        "--board-encoding",
        str(args.board_encoding),
        "--opencode-variant",
        "xhigh",
        "--context-size",
        str(DEFAULT_CONTEXT_SIZE),
        "--output-limit",
        str(DEFAULT_OUTPUT_LIMIT),
        "--no-task-timeout",
        "--max-agent-steps",
        "0",
        "--max-unmodified-solver-steps",
        "0",
        "--code-delivery-reserve-seconds",
        "0",
        "--airv-mode",
        "single",
        "--single-code-only",
        "--concurrency",
        str(DEFAULT_CONCURRENCY),
        "--deadline-seconds",
        "0",
        "--final-buffer-seconds",
        "0",
        "--prompt-only-test-inputs",
        "--stop-on-training-pass",
        "--detailed-training-feedback",
        "--disable-direct-candidates",
        "--disable-runtime-recovery",
        "--pseudocode-handoff",
        str(Path(args.pseudocode_handoff).resolve()),
        "--opencode-bin",
        str(args.opencode_bin),
        "--bwrap-bin",
        str(args.bwrap_bin),
        "--opencode-sandbox",
        "--sandbox-network-mode",
        "isolated",
    ]


def _candidate_grid_is_valid(value: Any) -> bool:
    if value is None or value == [] or value == [[0]]:
        return True
    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        return False
    width = len(value[0])
    if width == 0 or any(len(row) != width for row in value):
        return False
    return all(
        isinstance(color, int) and not isinstance(color, bool) and 0 <= color <= 9
        for row in value
        for color in row
    )


def _validate_child_outputs(args: argparse.Namespace) -> list[str]:  # noqa: PLR0912
    """Require terminal structural coverage without inspecting query labels."""

    output = Path(args.output)
    submission_path = output / "submission.json"
    records_path = output / "records.json"
    errors: list[str] = []
    if not submission_path.is_file():
        errors.append("submission.json is missing")
    if not records_path.is_file():
        errors.append("records.json is missing")
    if errors:
        return errors
    try:
        panel_bytes = _regular_file(Path(args.challenges), "challenge panel").read_bytes()
        from opencode_rlm_pseudocode_handoff import _checked_panel
    except ModuleNotFoundError:
        from scripts.opencode_rlm_pseudocode_handoff import _checked_panel
    try:
        panel = _checked_panel(json.loads(panel_bytes))
        submission = json.loads(submission_path.read_bytes())
        records_payload = json.loads(records_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return [f"child output JSON is invalid: {exc}"]

    if not isinstance(submission, dict) or set(submission) != set(panel):
        errors.append("submission task coverage differs from the exact panel")
    else:
        for task_id, task in panel.items():
            rows = submission[task_id]
            if not isinstance(rows, list) or len(rows) != len(task["test"]):
                errors.append(f"submission query coverage differs for {task_id}")
                continue
            for index, row in enumerate(rows):
                if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
                    errors.append(f"submission row {task_id}:{index} is not a two-slot row")
                    continue
                for attempt in ("attempt_1", "attempt_2"):
                    if not _candidate_grid_is_valid(row[attempt]):
                        errors.append(f"submission candidate {task_id}:{index}:{attempt} is not an ARC grid")

    expected = {(task_id, index) for task_id, task in panel.items() for index, _ in enumerate(task["test"])}
    records = records_payload.get("records") if isinstance(records_payload, dict) else None
    if not isinstance(records, list):
        errors.append("records.json has no records list")
    else:
        seen: set[tuple[str, int]] = set()
        for position, record in enumerate(records):
            if not isinstance(record, dict):
                errors.append(f"record {position} is not an object")
                continue
            task_id = record.get("task_id")
            index = record.get("test_index")
            if not isinstance(task_id, str) or isinstance(index, bool) or not isinstance(index, int):
                errors.append(f"record {position} has invalid task_id/test_index")
                continue
            key = (task_id, index)
            if key in seen:
                errors.append(f"duplicate record for {task_id}:{index}")
            seen.add(key)
            if key not in expected:
                errors.append(f"record outside panel coverage for {task_id}:{index}")
        missing = sorted(expected - seen)
        if missing:
            errors.append(
                "records.json is missing query coverage: "
                + ",".join(f"{task}:{index}" for task, index in missing)
            )
        extra = sorted(seen - expected)
        if extra:
            errors.append(
                "records.json contains extra query coverage: "
                + ",".join(f"{task}:{index}" for task, index in extra)
            )
    return sorted(set(errors))


def _child_outputs(args: argparse.Namespace, validation_errors: list[str] | None = None) -> dict[str, Any]:
    output = Path(args.output)
    submission = output / "submission.json"
    records = output / "records.json"
    errors = list(validation_errors or [])
    return {
        "submission_path": str(submission),
        "records_path": str(records),
        "submission_present": submission.is_file(),
        "records_present": records.is_file(),
        "partial_output_preserved": submission.is_file() or records.is_file(),
        "terminal_query_coverage_valid": not errors,
        "validation_errors": errors,
    }


def run_coder_arm(
    args: argparse.Namespace,
    *,
    popen_factory: Callable[..., Any] = subprocess.Popen,
) -> dict[str, Any]:
    """Validate and run the existing coder runner, preserving partial output."""

    provenance = validate_coder_arm(args)
    command = build_fallback_command(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    environment = os.environ.copy()
    environment["ARC_OPENCODE_SAMPLING_SEED"] = str(DEFAULT_SEED)
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(args.fallback_script).resolve().parents[1]
    python_path = [str(repo_root), str(repo_root / "scripts")]
    existing_python_path = environment.get("PYTHONPATH")
    if existing_python_path:
        python_path.append(existing_python_path)
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    dispatch = {
        "schema": SCHEMA,
        "status": "dispatched",
        "command": command,
        "environment": {"ARC_OPENCODE_SAMPLING_SEED": str(DEFAULT_SEED), "PYTHONPATH": environment["PYTHONPATH"]},
        "started_unix": started,
        "configuration": _configuration(args),
        "provenance": provenance,
    }
    _atomic_json(output / "DISPATCH.json", dispatch)
    log_path = output / "runner.log"
    process = None
    exit_code: int | None = None
    error: str | None = None
    try:
        with log_path.open("wb") as log:
            process = popen_factory(
                command,
                cwd=str(repo_root),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            _atomic_json(output / "PROCESS.json", {"pid": getattr(process, "pid", None), "started_unix": started})
            exit_code = int(process.wait())
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        if process is not None and getattr(process, "poll", lambda: None)() is None:
            try:
                process.terminate()
                process.wait(timeout=30)
            except Exception:
                pass
    finished = time.time()
    child_validation_errors = [] if error is not None or exit_code != 0 else _validate_child_outputs(args)
    child = _child_outputs(args, child_validation_errors)
    if error is not None:
        status = "failed"
    elif exit_code != 0:
        status = "failed"
        error = f"child fallback runner exited with code {exit_code}"
    elif not child["terminal_query_coverage_valid"]:
        status = "failed"
        error = "child exited zero without complete terminal query coverage: " + "; ".join(
            child["validation_errors"]
        )
    else:
        status = "complete"
    receipt = {
        "schema": SCHEMA,
        "status": status,
        "complete": status == "complete",
        "error": error,
        "exit_code": exit_code,
        "pid": getattr(process, "pid", None),
        "started_unix": started,
        "finished_unix": finished,
        "elapsed_seconds": round(finished - started, 3),
        "command": command,
        "configuration": _configuration(args),
        "policy": provenance["policy"],
        "provenance": provenance,
        "child_outputs": child,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "partial_predictions_preserved": bool(child["partial_output_preserved"]),
    }
    _atomic_json(output / "ARM_RECEIPT.json", receipt)
    return receipt


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--pseudocode-handoff", type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--handoff-sha256", required=True)
    parser.add_argument("--nvarc-submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--fallback-script", type=Path, default=DEFAULT_FALLBACK)
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--opencode-bin", default=str(Path.home() / ".opencode/bin/opencode"))
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--board-encoding", default="digits")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--context-size", type=int, default=DEFAULT_CONTEXT_SIZE)
    parser.add_argument("--output-limit", type=int, default=DEFAULT_OUTPUT_LIMIT)
    parser.add_argument("--opencode-variant", default="xhigh")
    parser.add_argument("--sandbox-network-mode", default="isolated")
    parser.add_argument("--opencode-sandbox", action="store_true", default=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    result = run_coder_arm(args)
    print(json.dumps(_json_safe(result), sort_keys=True))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
