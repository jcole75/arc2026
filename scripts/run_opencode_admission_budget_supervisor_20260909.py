#!/usr/bin/env python3
"""Run a frozen OpenCode pair with an admission-relative observation cutoff.

The pair runner deliberately remains the owner of the model server and its
cleanup.  This wrapper only owns the pair-runner process, observes the durable
task-admission markers written by the task-clock adapter, and (when the
observation horizon expires) sends SIGTERM through a pidfd to the exact
fallback generation child.  It never signals the pair controller or a server.

The default mode is validation only.  ``--run`` is required to launch the
frozen pair.  A budget interruption is recorded as right-censored evidence;
it is never represented by a synthetic COMPLETED marker or a score of zero.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import errno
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
from typing import Any, Callable, Iterable


DEFAULT_BUDGET_SECONDS = 1050.2663223743439
DEFAULT_DRAIN_SECONDS = 20.0
DEFAULT_GLOBAL_BUDGET_SECONDS = 2400.0
ADMISSION_SCHEMA = "opencode-task-triage-admission-adapter-v1"
TASK_CLOCK_ADAPTER_SCHEMA = "opencode-task-triage-admission-publication-adapter-v1"
SUPERVISOR_SCHEMA = "opencode-admission-budget-supervisor-v1"
RESULT_SCHEMA = "opencode-admission-budget-result-v1"
INTENT_SCHEMA = "opencode-admission-budget-signal-intent-v1"


class SupervisorError(RuntimeError):
    """A fail-closed validation or runtime error."""


class GatePending(SupervisorError):
    """The predecessor gate has not become terminal yet."""


class GateFailed(SupervisorError):
    """The predecessor gate is terminal but cannot authorize this run."""


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    ppid: int
    starttime_ticks: int
    argv: tuple[str, ...]

    @property
    def argv_sha256(self) -> str:
        return _sha256_bytes(_canonical_json(list(self.argv)))


@dataclass(frozen=True)
class AdmissionSnapshot:
    task_id: str
    admitted_unix: float
    seed: str
    marker_path: str
    marker_sha256: str
    marker: dict[str, Any]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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
        raise SupervisorError(f"{name} is not numeric") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise SupervisorError(f"{name} must be finite" + (" and positive" if positive else ""))
    return number


def _write_bytes_durable(path: Path, data: bytes, *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and path.exists():
        raise SupervisorError(f"refusing to overwrite {path}")
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".budget-tmp-", delete=False) as handle:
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


def _write_json(path: Path, value: Any, *, overwrite: bool = True) -> None:
    _write_bytes_durable(path, _canonical_json(value) + b"\n", overwrite=overwrite)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SupervisorError(f"invalid JSON at {path}: {exc}") from exc


def _path_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _read_plan(bundle: Path) -> tuple[dict[str, Any], dict[str, str]]:
    bundle = bundle.expanduser().absolute()
    if not bundle.is_dir():
        raise SupervisorError(f"bundle is not a directory: {bundle}")
    plan_path = bundle / "PLAN.json"
    sums_path = bundle / "SHA256SUMS"
    pair_path = bundle / "scripts" / "run_rlm_vision_pair.py"
    fallback_path = bundle / "scripts" / "run_nvarc_opencode_fallback.py"
    for path in (plan_path, sums_path, pair_path, fallback_path):
        if not path.is_file() or path.is_symlink():
            raise SupervisorError(f"required frozen bundle file is missing or symlinked: {path}")
    plan = _read_json(plan_path)
    if not isinstance(plan, dict):
        raise SupervisorError("PLAN.json must contain an object")
    hashes = {
        "bundle_sha256s_sha256": _sha256_file(sums_path),
        "plan_sha256": _sha256_file(plan_path),
        "pair_runner_sha256": _sha256_file(pair_path),
        "fallback_sha256": _sha256_file(fallback_path),
    }
    return plan, hashes


def _expected_root(plan: dict[str, Any]) -> Path:
    value = plan.get("remote_output")
    if not isinstance(value, str) or not value.strip():
        raise SupervisorError("PLAN.json remote_output is required")
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise SupervisorError("PLAN.json remote_output must be absolute")
    return root


def _expected_task_ids(plan: dict[str, Any]) -> tuple[str, ...]:
    raw = plan.get("task_ids")
    if not isinstance(raw, list) or len(raw) != 15:
        raise SupervisorError("budget supervisor requires exactly 15 task IDs")
    task_ids = tuple(str(item) for item in raw)
    if any(not item for item in task_ids) or len(set(task_ids)) != 15:
        raise SupervisorError("task IDs must be 15 unique non-empty strings")
    if int(plan.get("task_count", -1)) != 15:
        raise SupervisorError("PLAN.json task_count is not 15")
    return task_ids


def _validate_plan(
    bundle: Path,
    plan: dict[str, Any],
    *,
    budget_seconds: float,
    drain_seconds: float,
    global_budget_seconds: float,
) -> dict[str, Any]:
    """Validate a frozen single-arm 15-task measurement without running it."""
    task_ids = _expected_task_ids(plan)
    arms = plan.get("arms")
    if not isinstance(arms, list) or len(arms) != 1 or not isinstance(arms[0], dict):
        raise SupervisorError("budget supervisor requires one frozen arm")
    arm_name = str(arms[0].get("name") or "")
    if not arm_name or Path(arm_name).name != arm_name or arm_name in {".", ".."}:
        raise SupervisorError("frozen arm name is unsafe")
    if plan.get("task_clock_adapter", {}).get("schema") != TASK_CLOCK_ADAPTER_SCHEMA:
        raise SupervisorError("bundle lacks the durable task-admission adapter")
    if plan.get("query_outputs_on_remote") is not False or plan.get("query_solution_file_read") is not False:
        raise SupervisorError("budget run must not use query outputs or solution files")
    if plan.get("query_answers_used_for_selection") is not False:
        raise SupervisorError("budget run must not select from query answers")
    if plan.get("public_eval_comparison") not in (False, None):
        raise SupervisorError("public-eval comparison pair is not a valid budget pilot")
    configured_budget = plan.get("solver_budget_seconds")
    if configured_budget is not None:
        if abs(_finite(configured_budget, name="solver_budget_seconds", positive=True) - budget_seconds) > 1e-6:
            raise SupervisorError("CLI budget differs from frozen solver_budget_seconds")
    if drain_seconds < 0 or not math.isfinite(drain_seconds):
        raise SupervisorError("drain-seconds must be finite and non-negative")
    if global_budget_seconds <= budget_seconds + drain_seconds:
        raise SupervisorError("global-budget-seconds must exceed budget plus drain")
    root = _expected_root(plan)
    pair = (bundle / "scripts" / "run_rlm_vision_pair.py").resolve()
    fallback = (bundle / "scripts" / "run_nvarc_opencode_fallback.py").resolve()
    predecessor = plan.get("predecessor")
    if predecessor is not None and (not isinstance(predecessor, str) or not predecessor.strip()):
        raise SupervisorError("predecessor must be an absolute path or null")
    if isinstance(predecessor, str) and not Path(predecessor).is_absolute():
        raise SupervisorError("predecessor must be absolute")
    predecessor_run_id = plan.get("budget_supervisor_predecessor_run_id")
    predecessor_plan_sha256 = plan.get("budget_supervisor_predecessor_plan_sha256")
    if predecessor_run_id is not None and (not isinstance(predecessor_run_id, str) or not predecessor_run_id):
        raise SupervisorError("budget_supervisor_predecessor_run_id must be a non-empty string")
    if predecessor_plan_sha256 is not None and (
        not isinstance(predecessor_plan_sha256, str)
        or len(predecessor_plan_sha256) != 64
        or any(character not in "0123456789abcdef" for character in predecessor_plan_sha256.lower())
    ):
        raise SupervisorError("budget_supervisor_predecessor_plan_sha256 must be a SHA-256 hex digest")
    return {
        "bundle": str(bundle.resolve()),
        "root": str(root),
        "arm_name": arm_name,
        "task_ids": list(task_ids),
        "seed": str(plan.get("seed")),
        "run_id": str(plan.get("run_id") or plan.get("experiment") or ""),
        "pair_runner": str(pair),
        "fallback": str(fallback),
        "plan_sha256": _sha256_file(bundle / "PLAN.json"),
        "sums_sha256": _sha256_file(bundle / "SHA256SUMS"),
        "predecessor": predecessor,
        "requires_predecessor_result": bool(plan.get("budget_supervisor_predecessor_result_required", False)),
        "predecessor_run_id": predecessor_run_id,
        "predecessor_plan_sha256": predecessor_plan_sha256,
        "model_id": plan.get("model_id"),
        "panel": plan.get("panel"),
    }


def _predecessor_gate(plan_info: dict[str, Any]) -> str:
    """Return ready, pending, or failed for the optional successor result gate."""
    if not plan_info["requires_predecessor_result"]:
        return "ready"
    predecessor = plan_info.get("predecessor")
    if not predecessor:
        raise GateFailed("predecessor result is required but predecessor is absent")
    root = Path(predecessor)
    terminal = root / "TERMINAL"
    result_path = root / "BUDGET_RESULT.json"
    if not terminal.exists() or not result_path.exists():
        return "pending"
    result = _read_json(result_path)
    status = result.get("status") if isinstance(result, dict) else None
    if status in {"natural_complete", "budget_censored"}:
        if plan_info.get("predecessor_run_id") is not None and result.get("run_id") != plan_info["predecessor_run_id"]:
            raise GateFailed("predecessor BUDGET_RESULT run_id does not match the frozen gate")
        if plan_info.get("predecessor_plan_sha256") is not None and result.get("plan_sha256") != plan_info["predecessor_plan_sha256"]:
            raise GateFailed("predecessor BUDGET_RESULT plan_sha256 does not match the frozen gate")
        return "ready"
    if status == "infrastructure_failure":
        raise GateFailed(f"predecessor has infrastructure_failure: {result_path}")
    return "pending"


def _read_proc_info(pid: int) -> ProcessInfo | None:
    proc = Path("/proc") / str(int(pid))
    try:
        raw_stat = (proc / "stat").read_text(encoding="utf-8")
        command_end = raw_stat.rfind(")")
        if command_end < 0:
            return None
        fields = raw_stat[command_end + 1 :].strip().split()
        # After the comm field: state is field 3, ppid is field 4, and
        # starttime is field 22 (index 19 in this suffix).
        ppid = int(fields[1])
        starttime = int(fields[19])
        raw_argv = (proc / "cmdline").read_bytes().split(b"\0")
        argv = tuple(item.decode("utf-8", "replace") for item in raw_argv if item)
        return ProcessInfo(int(pid), ppid, starttime, argv)
    except (OSError, ValueError, IndexError):
        return None


def _iter_processes() -> Iterable[ProcessInfo]:
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        info = _read_proc_info(int(entry.name))
        if info is not None:
            yield info


def _arg_value(argv: tuple[str, ...], flag: str) -> str | None:
    try:
        index = argv.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def _find_generation_child(controller_pid: int, bundle: Path, arm_root: Path) -> ProcessInfo | None:
    """Find one direct child whose frozen argv identifies the fallback worker."""
    fallback = (bundle / "scripts" / "run_nvarc_opencode_fallback.py").resolve()
    matches: list[ProcessInfo] = []
    for info in _iter_processes():
        if info.ppid != controller_pid:
            continue
        scripts = [arg for arg in info.argv if Path(arg).name == fallback.name]
        if len(scripts) != 1:
            continue
        try:
            if Path(scripts[0]).resolve() != fallback:
                continue
        except OSError:
            continue
        output = _arg_value(info.argv, "--output")
        records = _arg_value(info.argv, "--records-output")
        scratch = _arg_value(info.argv, "--scratch-root")
        if not output or not records or not scratch:
            continue
        if not all(_path_within(Path(value), arm_root) for value in (output, records, scratch)):
            continue
        if "--single-code-only" not in info.argv or "--airv-mode" not in info.argv:
            continue
        matches.append(info)
    if len(matches) > 1:
        raise SupervisorError("multiple owned fallback generation children found")
    return matches[0] if matches else None


def _scan_admissions(marker_dir: Path, expected_ids: Iterable[str], seed: str) -> tuple[dict[str, AdmissionSnapshot], list[str]]:
    snapshots: dict[str, AdmissionSnapshot] = {}
    problems: list[str] = []
    expected = tuple(expected_ids)
    for task_id in expected:
        path = marker_dir / f"{task_id}.json"
        if not path.exists():
            problems.append(f"missing:{task_id}")
            continue
        try:
            if path.is_symlink() or not path.is_file():
                raise SupervisorError("marker is not a regular non-symlink file")
            before = path.stat()
            first = path.read_bytes()
            after = path.stat()
            second = path.read_bytes()
            if first != second or before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
                raise SupervisorError("marker changed while being read")
            marker = json.loads(first.decode("utf-8"))
            if not isinstance(marker, dict):
                raise SupervisorError("marker is not an object")
            if marker.get("schema") != ADMISSION_SCHEMA:
                raise SupervisorError("schema mismatch")
            if str(marker.get("task_id")) != task_id:
                raise SupervisorError("task_id mismatch")
            if str(marker.get("seed")) != str(seed):
                raise SupervisorError("seed mismatch")
            admitted = _finite(marker.get("admitted_unix"), name="admitted_unix", positive=True)
            pid = marker.get("pid")
            if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
                raise SupervisorError("pid is invalid")
            endpoint = marker.get("endpoint")
            if not isinstance(endpoint, str) or not endpoint:
                raise SupervisorError("endpoint is invalid")
            snapshots[task_id] = AdmissionSnapshot(
                task_id=task_id,
                admitted_unix=admitted,
                seed=str(seed),
                marker_path=str(path),
                marker_sha256=_sha256_bytes(first),
                marker=marker,
            )
        except (SupervisorError, UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
            problems.append(f"invalid:{task_id}:{exc}")
    for path in marker_dir.glob("*.json") if marker_dir.is_dir() else ():
        if path.stem not in expected:
            problems.append(f"unexpected:{path.name}")
    return snapshots, problems


def _verify_marker_hashes(marker_dir: Path, snapshots: dict[str, AdmissionSnapshot]) -> None:
    current, problems = _scan_admissions(marker_dir, snapshots.keys(), next(iter(snapshots.values())).seed)
    if problems:
        raise SupervisorError("admission marker changed or became invalid: " + ",".join(problems))
    for task_id, snapshot in snapshots.items():
        if current[task_id].marker_sha256 != snapshot.marker_sha256:
            raise SupervisorError(f"admission marker changed after discovery: {task_id}")


def _pidfd_signal(info: ProcessInfo, signum: int) -> None:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise SupervisorError("pidfd signaling is unavailable")
    pidfd = os.pidfd_open(info.pid, 0)
    try:
        signal.pidfd_send_signal(pidfd, signum, None, 0)
    finally:
        os.close(pidfd)


def _acquire_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "BUDGET_SUPERVISOR.lock"
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SupervisorError(f"another budget supervisor owns {lock_path}")
    return handle


def _write_status(root_path: Path, status: str, **fields: Any) -> None:
    payload = {"schema": SUPERVISOR_SCHEMA, "status": status, "updated_unix": time.time(), **fields}
    _write_json(root_path / "SUPERVISOR_STATUS.json", payload)


def _result_payload(info: dict[str, Any], status: str, **fields: Any) -> dict[str, Any]:
    return {
        "schema": RESULT_SCHEMA,
        "status": status,
        "run_id": info.get("run_id"),
        "panel": info.get("panel"),
        "model_id": info.get("model_id"),
        "bundle": info.get("bundle"),
        "root": info.get("root"),
        "plan_sha256": info.get("plan_sha256"),
        "sums_sha256": info.get("sums_sha256"),
        "task_ids": info.get("task_ids"),
        "seed": info.get("seed"),
        "budget_seconds": info.get("budget_seconds"),
        "drain_seconds": info.get("drain_seconds"),
        "global_budget_seconds": info.get("global_budget_seconds"),
        **fields,
    }


def _finish(root: Path, info: dict[str, Any], status: str, **fields: Any) -> dict[str, Any]:
    result = _result_payload(info, status, **fields)
    _write_json(root / "BUDGET_RESULT.json", result, overwrite=False)
    _write_status(root, status, result_path=str(root / "BUDGET_RESULT.json"), **fields)
    return result


def _signal_owned_generation(
    *,
    root: Path,
    info: dict[str, Any],
    controller_pid: int,
    child: ProcessInfo,
    started_unix: float,
    admissions: dict[str, AdmissionSnapshot],
    max_admitted_unix: float | None,
    cutoff_unix: float,
    reason: str,
) -> tuple[bool, dict[str, Any], str | None]:
    """Record intent, then signal exactly one still-owned fallback child."""
    current = _read_proc_info(child.pid)
    if (
        current is None
        or current.ppid != controller_pid
        or current.starttime_ticks != child.starttime_ticks
        or current.argv_sha256 != child.argv_sha256
    ):
        return False, {}, "owned_generation_identity_changed"
    try:
        pidfd = os.pidfd_open(child.pid, 0)
    except OSError as exc:
        return False, {"error": repr(exc)}, "pidfd_open_failed"
    marker_hashes = {key: value.marker_sha256 for key, value in admissions.items()}
    intent = {
        "schema": INTENT_SCHEMA,
        "status": "intent_recorded_before_signal",
        "signal": "SIGTERM",
        "reason": reason,
        "controller_pid": controller_pid,
        "generation_pid": child.pid,
        "generation_ppid": child.ppid,
        "generation_starttime_ticks": child.starttime_ticks,
        "generation_argv": list(child.argv),
        "generation_argv_sha256": child.argv_sha256,
        "started_unix": started_unix,
        "max_admitted_unix": max_admitted_unix,
        "budget_seconds": info["budget_seconds"],
        "drain_seconds": info["drain_seconds"],
        "cutoff_unix": cutoff_unix,
        "observed_unix": time.time(),
        "plan_sha256": info["plan_sha256"],
        "sums_sha256": info["sums_sha256"],
        "admission_marker_sha256": marker_hashes,
    }
    try:
        _write_json(root / "BUDGET_SIGNAL_INTENT.json", intent, overwrite=False)
        try:
            signal.pidfd_send_signal(pidfd, signal.SIGTERM, None, 0)
            details = {"signal": "SIGTERM", "signal_sent_unix": time.time(), "generation_pid": child.pid}
            sent = True
            error_reason = None
        except OSError as exc:
            details = {"signal": "SIGTERM", "signal_error": repr(exc), "generation_pid": child.pid}
            sent = False
            error_reason = "pidfd_signal_failed"
    finally:
        os.close(pidfd)
    _write_json(root / "BUDGET_CENSORED.json", {
        "schema": INTENT_SCHEMA,
        "status": "budget_censored" if sent and reason == "admission_relative_budget_cutoff" else "infrastructure_failure",
        "reason": reason,
        "controller_pid": controller_pid,
        "generation_pid": child.pid,
        "max_admitted_unix": max_admitted_unix,
        "budget_seconds": info["budget_seconds"],
        "drain_seconds": info["drain_seconds"],
        "cutoff_unix": cutoff_unix,
        "signal_details": details,
        "plan_sha256": info["plan_sha256"],
        "sums_sha256": info["sums_sha256"],
    }, overwrite=False)
    _write_status(root, "budget_signal_sent" if sent else "budget_signal_failed", controller_pid=controller_pid, generation_pid=child.pid, cutoff_unix=cutoff_unix, signal_details=details, reason=reason)
    return sent, details, error_reason


def _predecessor_wait(plan_info: dict[str, Any], root: Path, poll_seconds: float) -> None:
    while True:
        gate = _predecessor_gate(plan_info)
        _write_status(root, "predecessor_gate_" + gate, predecessor=plan_info.get("predecessor"))
        if gate == "ready":
            return
        time.sleep(poll_seconds)


def _runner_command(bundle: Path, plan: dict[str, Any]) -> list[str]:
    python = plan.get("python")
    if not isinstance(python, str) or not python:
        python = sys.executable
    pair = bundle / "scripts" / "run_rlm_vision_pair.py"
    return [python, "-u", str(pair), "--bundle", str(bundle)]


def _validate_only(bundle: Path, plan: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    root = Path(info["root"])
    marker_dir = root / info["arm_name"] / "pilot" / "host_admissions"
    markers, problems = _scan_admissions(marker_dir, info["task_ids"], info["seed"])
    gate = _predecessor_gate(info)
    return {
        "schema": SUPERVISOR_SCHEMA,
        "status": "valid" if not problems and gate != "failed" else "ready_or_pending",
        "bundle": str(bundle.resolve()),
        "root": str(root),
        "arm_name": info["arm_name"],
        "task_count": len(info["task_ids"]),
        "marker_directory": str(marker_dir),
        "admissions_seen": len(markers),
        "admission_problems": problems,
        "predecessor_gate": gate,
        "budget_seconds": info["budget_seconds"],
        "drain_seconds": info["drain_seconds"],
        "global_budget_seconds": info["global_budget_seconds"],
        "hashes": {key: info[key] for key in ("plan_sha256", "sums_sha256")},
        "command": _runner_command(bundle, plan),
    }


def run_supervised(
    bundle: Path,
    *,
    budget_seconds: float = DEFAULT_BUDGET_SECONDS,
    drain_seconds: float = DEFAULT_DRAIN_SECONDS,
    global_budget_seconds: float = DEFAULT_GLOBAL_BUDGET_SECONDS,
    poll_seconds: float = 1.0,
    popen_factory: Callable[..., subprocess.Popen] = subprocess.Popen,
) -> dict[str, Any]:
    """Run one frozen pair and return its durable result payload."""
    budget_seconds = _finite(budget_seconds, name="budget_seconds", positive=True)
    drain_seconds = _finite(drain_seconds, name="drain_seconds")
    global_budget_seconds = _finite(global_budget_seconds, name="global_budget_seconds", positive=True)
    if poll_seconds <= 0 or not math.isfinite(poll_seconds):
        raise SupervisorError("poll_seconds must be finite and positive")
    plan, hashes = _read_plan(bundle)
    info = _validate_plan(
        bundle,
        plan,
        budget_seconds=budget_seconds,
        drain_seconds=drain_seconds,
        global_budget_seconds=global_budget_seconds,
    )
    info.update(hashes, budget_seconds=budget_seconds, drain_seconds=drain_seconds, global_budget_seconds=global_budget_seconds)
    root = Path(info["root"])
    lock = _acquire_lock(root)
    try:
        if any((root / marker).exists() for marker in ("STARTED", "COMPLETED", "TERMINAL", "BUDGET_RESULT.json")):
            raise SupervisorError("refusing to restart an existing run root")
        _write_status(root, "validated", **{key: value for key, value in info.items() if key != "bundle"})
        try:
            _predecessor_wait(info, root, poll_seconds)
        except GateFailed as exc:
            return _finish(root, info, "infrastructure_failure", reason="predecessor_gate_failed", error=str(exc), predecessor=info.get("predecessor"))
        command = _runner_command(bundle, plan)
        command_hash = _sha256_bytes(_canonical_json(command))
        _write_json(root / "SUPERVISOR_COMMAND.json", {
            "schema": SUPERVISOR_SCHEMA,
            "command": command,
            "command_sha256": command_hash,
            "bundle": info["bundle"],
            "plan_sha256": info["plan_sha256"],
        }, overwrite=False)
        log_path = root / "budget_supervisor.log"
        with log_path.open("ab") as log:
            launched_monotonic = time.monotonic()
            try:
                controller = popen_factory(command, cwd=str(bundle), stdout=log, stderr=subprocess.STDOUT)
            except Exception as exc:
                return _finish(root, info, "infrastructure_failure", reason="controller_launch_failed", error=repr(exc), command=command)
            controller_pid = int(controller.pid)
            _write_status(root, "controller_launched", controller_pid=controller_pid, command_sha256=command_hash)

            # The pair runner writes STARTED after acquiring its own runner lock
            # and creating its owned model server.  Do not start the global
            # observation guard from queue time.
            while not (root / "STARTED").is_file():
                returncode = controller.poll()
                if returncode is not None:
                    return _finish(root, info, "infrastructure_failure", reason="controller_exited_before_started", controller_pid=controller_pid, controller_returncode=returncode)
                time.sleep(poll_seconds)
            try:
                started_unix = _finite((root / "STARTED").read_text(encoding="utf-8").strip(), name="STARTED timestamp", positive=True)
            except (OSError, SupervisorError) as exc:
                return _finish(root, info, "infrastructure_failure", reason="invalid_started_marker", error=str(exc), controller_pid=controller_pid)
            elapsed_since_started = max(0.0, time.time() - started_unix)
            guard_remaining = max(0.0, global_budget_seconds - elapsed_since_started)
            guard_deadline = time.monotonic() + guard_remaining
            arm_root = root / info["arm_name"]
            marker_dir = arm_root / "pilot" / "host_admissions"
            _write_status(root, "waiting_admissions", controller_pid=controller_pid, started_unix=started_unix, marker_directory=str(marker_dir), global_guard_deadline_unix=time.time() + guard_remaining, global_guard_remaining_seconds=guard_remaining)
            admissions: dict[str, AdmissionSnapshot] | None = None
            admission_problems: list[str] = []
            while admissions is None:
                found, problems = _scan_admissions(marker_dir, info["task_ids"], info["seed"])
                if len(found) == len(info["task_ids"]) and not problems:
                    admissions = found
                    break
                admission_problems = problems
                returncode = controller.poll()
                if returncode is not None:
                    return _finish(root, info, "infrastructure_failure", reason="controller_exited_before_all_admissions", controller_pid=controller_pid, controller_returncode=returncode, missing_or_invalid_admissions=problems)
                if time.monotonic() >= guard_deadline:
                    child = _find_generation_child(controller_pid, bundle, arm_root)
                    if child is None:
                        _write_status(root, "attention_global_guard_unenforced", controller_pid=controller_pid, reason="no_owned_generation_child_to_signal", missing_or_invalid_admissions=problems)
                        return {"schema": RESULT_SCHEMA, "status": "attention_global_guard_unenforced", "root": str(root), "controller_pid": controller_pid, "missing_or_invalid_admissions": problems}
                    known_max = max((item.admitted_unix for item in found.values()), default=None)
                    sent, details, signal_error = _signal_owned_generation(
                        root=root, info=info, controller_pid=controller_pid, child=child,
                        started_unix=started_unix, admissions=found,
                        max_admitted_unix=known_max, cutoff_unix=time.time(),
                        reason="global_guard_before_all_admissions",
                    )
                    if not sent:
                        return _finish(root, info, "infrastructure_failure", reason=signal_error or "global_guard_signal_failed", controller_pid=controller_pid, generation_pid=child.pid, controller_returncode=controller.wait(), missing_or_invalid_admissions=problems, signal_details=details)
                    return _finish(root, info, "infrastructure_failure", reason="global_guard_before_all_admissions", controller_pid=controller_pid, generation_pid=child.pid, controller_returncode=controller.wait(), missing_or_invalid_admissions=problems, signal_details=details)
                time.sleep(poll_seconds)
            _verify_marker_hashes(marker_dir, admissions)
            max_admitted_unix = max(item.admitted_unix for item in admissions.values())
            cutoff_unix = max_admitted_unix + budget_seconds + drain_seconds
            _write_status(root, "admissions_complete", controller_pid=controller_pid, started_unix=started_unix, max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix, admissions={key: value.marker_sha256 for key, value in admissions.items()})
            child_seen = False
            signaled = False
            signal_details: dict[str, Any] = {}
            while True:
                returncode = controller.poll()
                if returncode is not None:
                    if returncode == 0 and (root / "COMPLETED").is_file():
                        return _finish(root, info, "natural_complete", controller_pid=controller_pid, controller_returncode=returncode, started_unix=started_unix, max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix, admission_marker_sha256={key: value.marker_sha256 for key, value in admissions.items()})
                    return _finish(root, info, "infrastructure_failure", reason="controller_exited_without_natural_completion", controller_pid=controller_pid, controller_returncode=returncode, started_unix=started_unix, max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix, admission_marker_sha256={key: value.marker_sha256 for key, value in admissions.items()})
                child = _find_generation_child(controller_pid, bundle, arm_root)
                if child is not None:
                    child_seen = True
                now = time.time()
                if now >= cutoff_unix or time.monotonic() >= guard_deadline:
                    if now < cutoff_unix:
                        reason = "global_guard_before_admission_horizon"
                        if child is None:
                            _write_status(root, "attention_global_guard_unenforced", controller_pid=controller_pid, reason="no_owned_generation_child_to_signal", cutoff_unix=cutoff_unix)
                            return {"schema": RESULT_SCHEMA, "status": "attention_global_guard_unenforced", "root": str(root), "controller_pid": controller_pid, "cutoff_unix": cutoff_unix}
                        sent, details, signal_error = _signal_owned_generation(
                            root=root, info=info, controller_pid=controller_pid, child=child,
                            started_unix=started_unix, admissions=admissions,
                            max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix,
                            reason=reason,
                        )
                        if not sent:
                            return _finish(root, info, "infrastructure_failure", reason=signal_error or reason, controller_pid=controller_pid, generation_pid=child.pid, started_unix=started_unix, max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix, child_seen=child_seen, signal_details=details, admission_marker_sha256={key: value.marker_sha256 for key, value in admissions.items()})
                        return _finish(root, info, "infrastructure_failure", reason=reason, controller_pid=controller_pid, generation_pid=child.pid, controller_returncode=controller.wait(), started_unix=started_unix, max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix, child_seen=child_seen, signal_details=details, admission_marker_sha256={key: value.marker_sha256 for key, value in admissions.items()})
                    if child is None:
                        if child_seen:
                            _write_status(root, "waiting_controller_cleanup", controller_pid=controller_pid, reason="owned_generation_child_exited_before_cutoff")
                            time.sleep(poll_seconds)
                            continue
                        _write_status(root, "attention_owned_generation_missing_at_cutoff", controller_pid=controller_pid, reason="no_owned_generation_child_to_signal")
                        return {"schema": RESULT_SCHEMA, "status": "attention_owned_generation_missing_at_cutoff", "root": str(root), "controller_pid": controller_pid, "cutoff_unix": cutoff_unix}
                    sent, signal_details, signal_error = _signal_owned_generation(
                        root=root, info=info, controller_pid=controller_pid, child=child,
                        started_unix=started_unix, admissions=admissions,
                        max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix,
                        reason="admission_relative_budget_cutoff",
                    )
                    if not sent:
                        return _finish(root, info, "infrastructure_failure", reason=signal_error or "pidfd_signal_failed", controller_pid=controller_pid, generation_pid=child.pid, started_unix=started_unix, max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix, signal_details=signal_details, admission_marker_sha256={key: value.marker_sha256 for key, value in admissions.items()})
                    # Let the frozen controller observe the child's nonzero exit,
                    # drain capture, stop its owned server, and publish TERMINAL.
                    returncode = controller.wait()
                    return _finish(root, info, "budget_censored", controller_pid=controller_pid, controller_returncode=returncode, started_unix=started_unix, max_admitted_unix=max_admitted_unix, cutoff_unix=cutoff_unix, generation_pid=child.pid, signal_details=signal_details, admission_marker_sha256={key: value.marker_sha256 for key, value in admissions.items()}, completed_marker_observed=(root / "COMPLETED").is_file())
                time.sleep(min(poll_seconds, max(0.05, cutoff_unix - now)))
    finally:
        lock.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=float, default=DEFAULT_BUDGET_SECONDS)
    parser.add_argument("--drain-seconds", type=float, default=DEFAULT_DRAIN_SECONDS)
    parser.add_argument("--global-budget-seconds", type=float, default=DEFAULT_GLOBAL_BUDGET_SECONDS)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--run", action="store_true", help="launch the frozen pair; default only validates")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        budget = _finite(args.budget_seconds, name="budget-seconds", positive=True)
        drain = _finite(args.drain_seconds, name="drain-seconds")
        global_budget = _finite(args.global_budget_seconds, name="global-budget-seconds", positive=True)
        plan, hashes = _read_plan(args.bundle)
        info = _validate_plan(args.bundle, plan, budget_seconds=budget, drain_seconds=drain, global_budget_seconds=global_budget)
        info.update(hashes, budget_seconds=budget, drain_seconds=drain, global_budget_seconds=global_budget)
        if not args.run:
            print(json.dumps(_validate_only(args.bundle, plan, info), sort_keys=True, indent=2))
            return 0
        result = run_supervised(args.bundle, budget_seconds=budget, drain_seconds=drain, global_budget_seconds=global_budget, poll_seconds=args.poll_seconds)
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0 if result["status"] in {"natural_complete", "budget_censored"} else 2
    except GateFailed as exc:
        print(f"infrastructure_failure: {exc}", file=sys.stderr)
        return 2
    except SupervisorError as exc:
        print(f"validation_error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
