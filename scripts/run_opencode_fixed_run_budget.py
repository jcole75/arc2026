#!/usr/bin/env python3
"""Run a frozen single-arm OpenCode experiment with an external wall budget.

The frozen ``run_rlm_vision_pair.py`` controller remains responsible for its
model server, capture proxy, terminal markers, and cleanup.  This wrapper
waits through the controller's predecessor queue without charging that time,
starts its clock from the run output's ``STARTED`` marker, and can signal only
the identity-bound direct fallback generation child after the frozen
``external_budget_seconds`` horizon.  Missing-child cases are recorded as an
attention state and watched until the controller owns a signalable child or
finishes; the wrapper never broad-kills a controller or server.

Default mode validates the frozen bundle.  ``--run`` is required to launch it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable


SCHEMA = "opencode-fixed-run-budget-v1"
RESULT_SCHEMA = "opencode-fixed-run-budget-result-v1"
INTENT_SCHEMA = "opencode-fixed-run-budget-signal-intent-v1"
ATTENTION_SCHEMA = "opencode-fixed-run-budget-attention-v1"


class BudgetError(RuntimeError):
    """A fail-closed bundle or ownership validation error."""


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    ppid: int
    start_ticks: int
    argv: tuple[str, ...]

    @property
    def argv_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(list(self.argv), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: Any, *, name: str, positive: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"{name} is not numeric") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        suffix = " and positive" if positive else ""
        raise BudgetError(f"{name} must be finite{suffix}")
    return number


def _write_json(path: Path, value: Any, *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and path.exists():
        raise BudgetError(f"refusing to overwrite {path}")
    data = _canonical(value) + b"\n"
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=".fixed-budget-", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BudgetError(f"invalid JSON at {path}: {exc}") from exc


def _validate_manifest(bundle: Path) -> dict[str, str]:
    sums = bundle / "SHA256SUMS"
    if not sums.is_file() or sums.is_symlink():
        raise BudgetError(f"missing regular SHA256SUMS: {sums}")
    try:
        subprocess.run(
            ["sha256sum", "-c", "--quiet", "SHA256SUMS"],
            cwd=bundle,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or repr(exc)
        raise BudgetError(f"frozen SHA256SUMS validation failed: {detail.strip()}") from exc
    return {
        "sums_sha256": _sha256_file(sums),
        "plan_sha256": _sha256_file(bundle / "PLAN.json"),
        "pair_runner_sha256": _sha256_file(bundle / "scripts/run_rlm_vision_pair.py"),
        "fallback_sha256": _sha256_file(bundle / "scripts/run_nvarc_opencode_fallback.py"),
    }


def _expected_root(plan: dict[str, Any]) -> Path:
    value = plan.get("remote_output")
    if not isinstance(value, str) or not value.strip():
        raise BudgetError("PLAN.json remote_output is required")
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise BudgetError("PLAN.json remote_output must be absolute")
    return root


def _configured_budget(plan: dict[str, Any]) -> float:
    candidates: list[tuple[str, Any]] = []
    if "external_budget_seconds" in plan:
        candidates.append(("external_budget_seconds", plan.get("external_budget_seconds")))
    runtime = plan.get("runtime")
    if isinstance(runtime, dict) and "external_budget_seconds" in runtime:
        candidates.append(("runtime.external_budget_seconds", runtime.get("external_budget_seconds")))
    if not candidates:
        raise BudgetError("PLAN.json external_budget_seconds is required")
    values = [
        _finite(value, name=name, positive=True)
        for name, value in candidates
    ]
    if any(abs(value - values[0]) > 1e-9 for value in values[1:]):
        raise BudgetError("duplicate external budget settings disagree")
    return values[0]


def validate_bundle(bundle: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate hashes and the frozen one-arm contract before any launch."""
    bundle = Path(bundle).expanduser().resolve()
    if not bundle.is_dir():
        raise BudgetError(f"bundle is not a directory: {bundle}")
    required = (
        bundle / "PLAN.json",
        bundle / "SHA256SUMS",
        bundle / "scripts/run_rlm_vision_pair.py",
        bundle / "scripts/run_nvarc_opencode_fallback.py",
    )
    for path in required:
        if not path.is_file() or path.is_symlink():
            raise BudgetError(f"required frozen bundle file is missing or symlinked: {path}")
    hashes = _validate_manifest(bundle)
    plan = _read_json(bundle / "PLAN.json")
    if not isinstance(plan, dict):
        raise BudgetError("PLAN.json must contain an object")
    run_id = plan.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise BudgetError("PLAN.json run_id is required")
    arms = plan.get("arms")
    if not isinstance(arms, list) or len(arms) != 1 or not isinstance(arms[0], dict):
        raise BudgetError("fixed run budget requires exactly one arm")
    arm = arms[0]
    original = arm.get("name") == "original" and arm.get("policy", "original") == "original"
    rlm_public = (
        arm.get("name") == "text" and arm.get("policy") == "rlm"
        and plan.get("budgeted_rlm30") is True
        and plan.get("public_eval_single_arm") is True
        and plan.get("single_arm_command_reference") == "matched_public_rlm_plus_compaction"
        and isinstance(plan.get("task_count"), int)
        and not isinstance(plan.get("task_count"), bool)
        and plan.get("task_count") > 0
        and isinstance(plan.get("task_ids"), list)
        and len(plan["task_ids"]) == plan.get("task_count")
    )
    if not (original or rlm_public):
        raise BudgetError("fixed run budget requires original or explicitly frozen public RLM arm")
    if arm.get("vision", False) is not False:
        raise BudgetError("fixed run budget requires a non-vision arm")
    arm_name = str(arm["name"])
    if Path(arm_name).name != arm_name or arm_name in {"", ".", ".."}:
        raise BudgetError("frozen arm name is unsafe")
    budget_seconds = _configured_budget(plan)
    root = _expected_root(plan)
    predecessor = plan.get("predecessor")
    if predecessor is not None:
        if not isinstance(predecessor, str) or not predecessor.strip() or not Path(predecessor).is_absolute():
            raise BudgetError("PLAN.json predecessor must be absolute or null")
    task_ids = plan.get("task_ids")
    if task_ids is not None and (not isinstance(task_ids, list) or len(set(map(str, task_ids))) != len(task_ids)):
        raise BudgetError("PLAN.json task_ids must be a list of unique values")
    python = plan.get("python")
    if python is not None and (not isinstance(python, str) or not python.strip()):
        raise BudgetError("PLAN.json python must be a non-empty string when supplied")
    info = {
        "schema": SCHEMA,
        "bundle": str(bundle),
        "root": str(root),
        "run_id": run_id,
        "arm_name": arm_name,
        "arm_root": str(root / arm_name),
        "budget_seconds": budget_seconds,
        "predecessor": predecessor,
        "python": python or sys.executable,
        "task_ids": [str(value) for value in task_ids] if isinstance(task_ids, list) else None,
        **hashes,
    }
    return plan, info


def controller_command(bundle: Path, plan: dict[str, Any]) -> list[str]:
    return [
        str(plan.get("python") or sys.executable),
        "-u",
        str(Path(bundle).resolve() / "scripts/run_rlm_vision_pair.py"),
        "--bundle",
        str(Path(bundle).resolve()),
    ]


def _read_proc_info(pid: int) -> ProcessInfo | None:
    proc = Path("/proc") / str(int(pid))
    try:
        raw_stat = (proc / "stat").read_text(encoding="utf-8")
        end = raw_stat.rfind(")")
        if end < 0:
            return None
        fields = raw_stat[end + 1 :].strip().split()
        ppid = int(fields[1])
        start_ticks = int(fields[19])
        raw_argv = (proc / "cmdline").read_bytes().split(b"\0")
        argv = tuple(value.decode("utf-8", "replace") for value in raw_argv if value)
        return ProcessInfo(int(pid), ppid, start_ticks, argv)
    except (OSError, ValueError, IndexError):
        return None


def _iter_processes() -> list[ProcessInfo]:
    result = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return result
    for entry in entries:
        if entry.name.isdigit():
            info = _read_proc_info(int(entry.name))
            if info is not None:
                result.append(info)
    return result


def _arg_value(argv: tuple[str, ...], flag: str) -> str | None:
    try:
        index = argv.index(flag)
    except ValueError:
        return None
    return argv[index + 1] if index + 1 < len(argv) else None


def _read_command_file(path: Path) -> tuple[str, ...] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    if isinstance(value, dict) and isinstance(value.get("command"), list):
        return tuple(str(item) for item in value["command"])
    return None


def _path_within(path: str, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(parent.resolve())
        return True
    except (OSError, ValueError):
        return False


def find_owned_generation_child(
    controller_pid: int, bundle: Path, arm_root: Path
) -> ProcessInfo | None:
    """Find a direct fallback child whose complete argv is recorded by runner."""
    expected_command = _read_command_file(arm_root / "command.json")
    if not expected_command:
        return None
    fallback = str((Path(bundle).resolve() / "scripts/run_nvarc_opencode_fallback.py").resolve())
    matches: list[ProcessInfo] = []
    for info in _iter_processes():
        if info.ppid != controller_pid or tuple(info.argv) != expected_command:
            continue
        if fallback not in info.argv:
            continue
        if "--single-code-only" not in info.argv or "--airv-mode" not in info.argv:
            continue
        output = _arg_value(info.argv, "--output")
        records = _arg_value(info.argv, "--records-output")
        scratch = _arg_value(info.argv, "--scratch-root")
        if not output or not records or not scratch:
            continue
        if not all(_path_within(value, arm_root) for value in (output, records, scratch)):
            continue
        matches.append(info)
    if len(matches) > 1:
        raise BudgetError("multiple direct fallback children match the frozen argv")
    return matches[0] if matches else None


def _read_started(path: Path) -> float:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise BudgetError(f"cannot read STARTED marker: {exc}") from exc
    try:
        value = float(raw)
    except ValueError:
        try:
            document = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise BudgetError("STARTED marker is not a timestamp") from exc
        if isinstance(document, dict):
            value = document.get("started_unix", document.get("time"))
        else:
            value = document
        value = _finite(value, name="STARTED timestamp", positive=True)
    if not math.isfinite(value) or value <= 0:
        raise BudgetError("STARTED timestamp must be finite and positive")
    return value


def _snapshot(root: Path, arm_root: Path, label: str) -> dict[str, Any]:
    destination = root / "external_budget_snapshots" / label
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise BudgetError(f"snapshot already exists: {destination}") from exc
    files: dict[str, Any] = {}
    for name in ("submission.json", "records.json"):
        source = arm_root / "pilot" / name
        entry: dict[str, Any] = {"source": str(source), "available": False, "sha256": None}
        try:
            first_stat = source.stat()
            data = source.read_bytes()
            second_stat = source.stat()
        except OSError:
            files[name] = entry
            continue
        entry.update({
            "available": True,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "stable_read": (
                first_stat.st_size == second_stat.st_size
                and first_stat.st_mtime_ns == second_stat.st_mtime_ns
            ),
        })
        (destination / name).write_bytes(data)
        files[name] = entry
    receipt = {
        "schema": "opencode-fixed-run-budget-snapshot-v1",
        "label": label,
        "observed_unix": time.time(),
        "files": files,
    }
    _write_json(destination / "SNAPSHOT.json", receipt)
    return {"path": str(destination), "files": files}


def _pidfd_for_owned(info: ProcessInfo, controller_pid: int) -> int | None:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise BudgetError("pidfd signaling is unavailable")
    try:
        pidfd = os.pidfd_open(info.pid, 0)
    except OSError:
        return None
    current = _read_proc_info(info.pid)
    if (
        current is None
        or current.ppid != controller_pid
        or current.start_ticks != info.start_ticks
        or current.argv_sha256 != info.argv_sha256
    ):
        os.close(pidfd)
        return None
    return pidfd


def _base_result(info: dict[str, Any], status: str, **fields: Any) -> dict[str, Any]:
    return {
        "schema": RESULT_SCHEMA,
        "status": status,
        "run_id": info["run_id"],
        "bundle": info["bundle"],
        "root": info["root"],
        "arm_name": info["arm_name"],
        "plan_sha256": info["plan_sha256"],
        "sums_sha256": info["sums_sha256"],
        "budget_seconds": info["budget_seconds"],
        **fields,
    }


def _write_result(root: Path, result: dict[str, Any]) -> dict[str, Any]:
    _write_json(root / "BUDGET_RESULT.json", result, overwrite=False)
    _write_json(root / "EXTERNAL_BUDGET_STATUS.json", result)
    return result


def _controller_outcome(
    root: Path,
    info: dict[str, Any],
    controller_returncode: int | None,
    *,
    started_unix: float | None = None,
    attention: bool = False,
    reason: str | None = None,
) -> dict[str, Any]:
    completed = (root / "COMPLETED").is_file()
    terminal = (root / "TERMINAL").is_file()
    now = time.time()
    elapsed = None
    if started_unix is not None and terminal:
        elapsed = max(0.0, now - started_unix)
    if completed and controller_returncode == 0 and not attention:
        status = "natural_complete"
    elif attention:
        status = "attention_owned_generation_missing_at_cutoff"
    else:
        status = "infrastructure_failure"
    return _base_result(
        info,
        status,
        reason=reason,
        controller_returncode=controller_returncode,
        started_unix=started_unix,
        terminal_marker_observed=terminal,
        completed_marker_observed=completed,
        actual_elapsed_seconds=elapsed,
        natural_completion=(status == "natural_complete"),
        queue_time_not_charged=started_unix is not None,
    )


def run_supervised(
    bundle: Path,
    *,
    poll_seconds: float = 1.0,
    termination_grace_seconds: float = 30.0,
    popen_factory: Callable[..., subprocess.Popen] = subprocess.Popen,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Launch one validated frozen arm and supervise only its direct child."""
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise BudgetError("poll_seconds must be finite and positive")
    if not math.isfinite(termination_grace_seconds) or termination_grace_seconds <= 0:
        raise BudgetError("termination_grace_seconds must be finite and positive")
    plan, info = validate_bundle(bundle)
    root = Path(info["root"])
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "EXTERNAL_BUDGET.lock"
    lock = lock_path.open("a+")
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BudgetError(f"another external budget wrapper owns {lock_path}") from exc
        if any(
            (root / marker).exists()
            for marker in ("STARTED", "COMPLETED", "TERMINAL", "BUDGET_RESULT.json")
        ):
            raise BudgetError("refusing to restart an existing run root")
        command = controller_command(Path(info["bundle"]), plan)
        command_hash = hashlib.sha256(_canonical(command)).hexdigest()
        _write_json(root / "EXTERNAL_BUDGET_COMMAND.json", {
            "schema": SCHEMA,
            "command": command,
            "command_sha256": command_hash,
            "plan_sha256": info["plan_sha256"],
            "sums_sha256": info["sums_sha256"],
        }, overwrite=False)
        _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
            "schema": SCHEMA,
            "status": "validated_waiting_for_controller_started",
            "run_id": info["run_id"],
            "plan_sha256": info["plan_sha256"],
            "budget_seconds": info["budget_seconds"],
            "command_sha256": command_hash,
            "observed_unix": clock(),
        })
        log_path = root / "external_budget_wrapper.log"
        with log_path.open("ab") as log:
            try:
                controller = popen_factory(
                    command,
                    cwd=info["bundle"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            except Exception as exc:
                return _write_result(root, _base_result(
                    info, "infrastructure_failure", reason="controller_launch_failed",
                    error=repr(exc), command=command,
                ))
            controller_pid = int(controller.pid)
            controller_info = _read_proc_info(controller_pid)
            _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                "schema": SCHEMA,
                "status": "controller_launched",
                "run_id": info["run_id"],
                "controller_pid": controller_pid,
                "controller_start_ticks": controller_info.start_ticks if controller_info else None,
                "command_sha256": command_hash,
                "observed_unix": clock(),
            })

            # The controller waits through its predecessor and empty-GPU gate
            # before writing this marker.  Queue time is deliberately outside
            # the external budget horizon.
            while not (root / "STARTED").is_file():
                returncode = controller.poll()
                if returncode is not None:
                    result = _controller_outcome(
                        root, info, returncode, reason="controller_exited_before_started"
                    )
                    result["controller_pid"] = controller_pid
                    return _write_result(root, result)
                _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                    "schema": SCHEMA,
                    "status": "waiting_for_controller_started",
                    "run_id": info["run_id"],
                    "controller_pid": controller_pid,
                    "queue_time_not_charged": True,
                    "observed_unix": clock(),
                })
                sleep_fn(poll_seconds)
            try:
                started_unix = _read_started(root / "STARTED")
            except BudgetError as exc:
                return _write_result(root, _base_result(
                    info, "infrastructure_failure", reason="invalid_started_marker",
                    controller_pid=controller_pid, error=str(exc),
                ))
            cutoff_unix = started_unix + info["budget_seconds"]
            arm_root = Path(info["arm_root"])
            _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                "schema": SCHEMA,
                "status": "budget_running",
                "run_id": info["run_id"],
                "controller_pid": controller_pid,
                "started_unix": started_unix,
                "cutoff_unix": cutoff_unix,
                "budget_seconds": info["budget_seconds"],
                "queue_time_not_charged": True,
                "observed_unix": clock(),
            })

            attention_recorded = False
            signal_blocked = False
            child_seen = False
            signal_sent = False
            signal_details: dict[str, Any] | None = None
            kill_details: dict[str, Any] | None = None
            pre_snapshot = None
            post_snapshot = None
            while True:
                returncode = controller.poll()
                if returncode is not None:
                    if signal_sent:
                        # The signal was the censoring event.  The frozen
                        # controller's cleanup result is retained separately.
                        break
                    if (
                        (root / "COMPLETED").is_file()
                        and returncode == 0
                        and not attention_recorded
                    ):
                        result = _controller_outcome(
                            root, info, returncode, started_unix=started_unix
                        )
                        result.update({"controller_pid": controller_pid})
                        return _write_result(root, result)
                    result = _controller_outcome(
                        root, info, returncode, started_unix=started_unix,
                        attention=attention_recorded,
                        reason=("controller_terminal_without_owned_generation"
                                if attention_recorded else "controller_exited_without_natural_completion"),
                    )
                    result.update({"controller_pid": controller_pid})
                    return _write_result(root, result)

                now = clock()
                child = find_owned_generation_child(controller_pid, Path(info["bundle"]), arm_root)
                if child is not None:
                    child_seen = True
                if not signal_sent and not signal_blocked and now >= cutoff_unix:
                    if child is None:
                        if not attention_recorded:
                            attention_recorded = True
                            attention = {
                                "schema": ATTENTION_SCHEMA,
                                "status": "attention_owned_generation_missing_at_cutoff",
                                "run_id": info["run_id"],
                                "controller_pid": controller_pid,
                                "started_unix": started_unix,
                                "cutoff_unix": cutoff_unix,
                                "observed_unix": now,
                                "reason": "controller_alive_without_identity_bound_direct_generation_child",
                                "action": "continue_owned_child_observation; do not signal controller or server",
                                "child_seen_before_cutoff": child_seen,
                            }
                            _write_json(root / "EXTERNAL_BUDGET_ATTENTION.json", attention, overwrite=False)
                        _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                            "schema": SCHEMA,
                            "status": "attention_owned_generation_missing_at_cutoff",
                            "run_id": info["run_id"],
                            "controller_pid": controller_pid,
                            "started_unix": started_unix,
                            "cutoff_unix": cutoff_unix,
                            "observed_unix": now,
                            "action": "continue_owned_child_observation",
                        })
                        sleep_fn(poll_seconds)
                        continue
                    pidfd = _pidfd_for_owned(child, controller_pid)
                    if pidfd is None:
                        # The target changed between discovery and signal.  Do
                        # not retry against a reused PID without fresh exact
                        # argv/starttime evidence.
                        _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                            "schema": SCHEMA,
                            "status": "attention_owned_generation_identity_changed",
                            "run_id": info["run_id"],
                            "controller_pid": controller_pid,
                            "generation_pid": child.pid,
                            "cutoff_unix": cutoff_unix,
                            "observed_unix": clock(),
                            "action": "continue_owned_child_observation",
                        })
                        sleep_fn(poll_seconds)
                        continue
                    if pre_snapshot is None:
                        try:
                            pre_snapshot = _snapshot(root, arm_root, "before_stop")
                        except BudgetError as exc:
                            os.close(pidfd)
                            signal_blocked = True
                            attention_recorded = True
                            _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                                "schema": SCHEMA,
                                "status": "attention_pre_stop_snapshot_failed",
                                "run_id": info["run_id"],
                                "controller_pid": controller_pid,
                                "generation_pid": child.pid,
                                "cutoff_unix": cutoff_unix,
                                "observed_unix": clock(),
                                "error": str(exc),
                                "action": "continue_owned_child_observation",
                            })
                            sleep_fn(poll_seconds)
                            continue
                    intent = {
                        "schema": INTENT_SCHEMA,
                        "status": "intent_recorded_before_signal",
                        "signal": "SIGTERM",
                        "reason": "external_startup_inclusive_budget_cutoff",
                        "run_id": info["run_id"],
                        "controller_pid": controller_pid,
                        "generation_pid": child.pid,
                        "generation_ppid": child.ppid,
                        "generation_start_ticks": child.start_ticks,
                        "generation_argv": list(child.argv),
                        "generation_argv_sha256": child.argv_sha256,
                        "started_unix": started_unix,
                        "cutoff_unix": cutoff_unix,
                        "budget_seconds": info["budget_seconds"],
                        "observed_unix": clock(),
                        "plan_sha256": info["plan_sha256"],
                        "sums_sha256": info["sums_sha256"],
                        "pre_stop_snapshot": pre_snapshot,
                    }
                    _write_json(root / "EXTERNAL_BUDGET_SIGNAL_INTENT.json", intent, overwrite=False)
                    try:
                        signal.pidfd_send_signal(pidfd, signal.SIGTERM, None, 0)
                    except OSError as exc:
                        os.close(pidfd)
                        # The intent is immutable evidence.  Do not attempt to
                        # rewrite it on a later poll after a failed send; keep
                        # checking the controller and exact child ownership.
                        signal_blocked = True
                        attention_recorded = True
                        _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                            "schema": SCHEMA,
                            "status": "attention_pidfd_signal_failed",
                            "run_id": info["run_id"],
                            "controller_pid": controller_pid,
                            "generation_pid": child.pid,
                            "cutoff_unix": cutoff_unix,
                            "observed_unix": clock(),
                            "error": repr(exc),
                            "action": "continue_owned_child_observation",
                        })
                        sleep_fn(poll_seconds)
                        continue
                    os.close(pidfd)
                    signal_sent = True
                    signal_details = {
                        "signal": "SIGTERM",
                        "signal_sent_unix": clock(),
                        "generation_pid": child.pid,
                        "generation_start_ticks": child.start_ticks,
                        "generation_argv_sha256": child.argv_sha256,
                    }
                    _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                        "schema": SCHEMA,
                        "status": "signal_sent_waiting_for_controller_cleanup",
                        "run_id": info["run_id"],
                        "controller_pid": controller_pid,
                        "generation_pid": child.pid,
                        "started_unix": started_unix,
                        "cutoff_unix": cutoff_unix,
                        "signal_details": signal_details,
                    })
                elif signal_sent and kill_details is None and signal_details is not None:
                    # A generated solver can be inside a non-terminating
                    # sandbox verification when SIGTERM reaches the fallback
                    # process.  Give its handler a bounded cleanup window,
                    # then kill only the same identity-bound direct generation
                    # child.  Bubblewrap's --die-with-parent contract removes
                    # that child's sandbox descendants; the controller stays
                    # alive to stop the model server and publish terminal
                    # artifacts.
                    signal_age = now - float(signal_details["signal_sent_unix"])
                    same_child = (
                        child is not None
                        and child.pid == int(signal_details["generation_pid"])
                        and child.start_ticks == int(signal_details["generation_start_ticks"])
                        and child.argv_sha256 == signal_details["generation_argv_sha256"]
                    )
                    if signal_age >= termination_grace_seconds and same_child:
                        pidfd = _pidfd_for_owned(child, controller_pid)
                        if pidfd is not None:
                            try:
                                signal.pidfd_send_signal(pidfd, signal.SIGKILL, None, 0)
                                kill_details = {
                                    "signal": "SIGKILL",
                                    "signal_sent_unix": clock(),
                                    "grace_seconds": termination_grace_seconds,
                                    "generation_pid": child.pid,
                                    "generation_start_ticks": child.start_ticks,
                                    "generation_argv_sha256": child.argv_sha256,
                                }
                                _write_json(root / "EXTERNAL_BUDGET_STATUS.json", {
                                    "schema": SCHEMA,
                                    "status": "kill_sent_waiting_for_controller_cleanup",
                                    "run_id": info["run_id"],
                                    "controller_pid": controller_pid,
                                    "generation_pid": child.pid,
                                    "started_unix": started_unix,
                                    "cutoff_unix": cutoff_unix,
                                    "signal_details": signal_details,
                                    "kill_details": kill_details,
                                })
                            finally:
                                os.close(pidfd)
                sleep_fn(poll_seconds)

            # The controller has exited after receiving SIGTERM from its child;
            # now preserve the post-signal files and classify the run as right
            # censored even if cleanup happened to write COMPLETED in a race.
            post_snapshot = _snapshot(root, arm_root, "after_stop")
            terminal = (root / "TERMINAL").is_file()
            completed = (root / "COMPLETED").is_file()
            result = _base_result(
                info,
                "budget_censored" if terminal else "infrastructure_failure",
                reason=("external_startup_inclusive_budget_cutoff"
                        if terminal else "controller_exited_without_terminal_after_budget_signal"),
                controller_pid=controller_pid,
                controller_returncode=returncode,
                generation_pid=(signal_details or {}).get("generation_pid"),
                started_unix=started_unix,
                cutoff_unix=cutoff_unix,
                terminal_marker_observed=terminal,
                completed_marker_observed=completed,
                natural_completion=False,
                actual_elapsed_seconds=max(0.0, clock() - started_unix),
                signal_details=signal_details,
                kill_details=kill_details,
                pre_stop_snapshot=pre_snapshot,
                post_stop_snapshot=post_snapshot,
                attention_recorded=attention_recorded,
                queue_time_not_charged=True,
            )
            return _write_result(root, result)
    finally:
        lock.close()


def validation_report(bundle: Path) -> dict[str, Any]:
    plan, info = validate_bundle(bundle)
    report = {
        **info,
        "status": "ready",
        "plan": {
            "run_id": plan.get("run_id"),
            "external_budget_seconds": info["budget_seconds"],
            "predecessor": plan.get("predecessor"),
            "arms": plan.get("arms"),
        },
        "command": controller_command(Path(info["bundle"]), plan),
        "launch_required": "--run",
    }
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--run", action="store_true", help="launch the frozen controller")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if not args.run:
            print(json.dumps(validation_report(args.bundle), indent=2, sort_keys=True))
            return 0
        result = run_supervised(args.bundle, poll_seconds=args.poll_seconds)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] in {"natural_complete", "budget_censored"} else 2
    except BudgetError as exc:
        print(f"validation_error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
