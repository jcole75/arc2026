#!/usr/bin/env python3
"""Wait for one active queue, then run frozen OpenCode plans sequentially."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any


CONFLICT_MARKERS = (
    "orchestrate_opencode_experiment_queue.py",
    "run_nvarc_opencode_fallback.py",
)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _proc_identity(pid: int) -> tuple[str, str] | None:
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        fields = Path(f"/proc/{pid}/stat").read_text().split()
    except OSError:
        return None
    return cmdline, fields[21]


def _conflicting_processes() -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    own_pid = os.getpid()
    own_uid = os.getuid()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == own_pid:
            continue
        try:
            if proc.stat().st_uid != own_uid:
                continue
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if any(marker in cmdline for marker in CONFLICT_MARKERS):
            conflicts.append({"pid": int(proc.name), "cmdline": cmdline})
    return sorted(conflicts, key=lambda row: row["pid"])


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_or_create_state(
    path: Path,
    planned_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resume only an identical frozen queue and retain completed-arm status."""
    if not path.is_file():
        return {
            "format_version": 1,
            "started_unix": time.time(),
            "supervisor_pid": os.getpid(),
            "restart_count": 0,
            "runs": planned_runs,
        }
    try:
        state = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot resume malformed supervisor state {path}: {exc}") from exc
    if not isinstance(state, dict) or state.get("format_version") != 1:
        raise RuntimeError(f"unsupported supervisor state: {path}")
    previous_runs = state.get("runs")
    if not isinstance(previous_runs, list) or len(previous_runs) != len(planned_runs):
        raise RuntimeError(f"supervisor run count changed: {path}")
    identity_keys = ("plan", "plan_sha256", "output_root")
    for index, (previous, planned) in enumerate(zip(previous_runs, planned_runs, strict=True)):
        if not isinstance(previous, dict) or any(
            previous.get(key) != planned.get(key) for key in identity_keys
        ):
            raise RuntimeError(f"supervisor run {index} identity changed: {path}")
        if previous.get("status") not in {"pending", "running", "complete", "failed"}:
            raise RuntimeError(f"supervisor run {index} has invalid status: {path}")
    state["supervisor_pid"] = os.getpid()
    state["restart_count"] = int(state.get("restart_count", 0)) + 1
    state["restarted_unix"] = time.time()
    state.pop("finished_unix", None)
    return state


def _wait_for_original_queue(args: argparse.Namespace, state: dict[str, Any]) -> None:
    if args.wait_pid is None:
        return
    identity = _proc_identity(args.wait_pid)
    if identity is None:
        return
    cmdline, starttime = identity
    if args.wait_cmd_substring not in cmdline:
        raise RuntimeError(
            f"wait PID {args.wait_pid} does not match {args.wait_cmd_substring!r}: {cmdline}"
        )
    if args.wait_starttime is not None and starttime != args.wait_starttime:
        raise RuntimeError(
            f"wait PID {args.wait_pid} starttime changed: {starttime} != {args.wait_starttime}"
        )
    state["waiting_for"] = {
        "pid": args.wait_pid,
        "starttime": starttime,
        "cmd_substring": args.wait_cmd_substring,
    }
    _atomic_json(args.state, state)
    while _proc_identity(args.wait_pid) == (cmdline, starttime):
        time.sleep(args.poll_seconds)


def _wait_for_idle(args: argparse.Namespace, state: dict[str, Any]) -> None:
    stable_since: float | None = None
    while True:
        conflicts = _conflicting_processes()
        now = time.time()
        state["idle_gate"] = {
            "checked_unix": now,
            "conflicts": conflicts,
            "stable_since": stable_since,
        }
        _atomic_json(args.state, state)
        if conflicts:
            stable_since = None
        elif stable_since is None:
            stable_since = now
        elif now - stable_since >= args.idle_stable_seconds:
            return
        time.sleep(args.poll_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--wait-starttime")
    parser.add_argument(
        "--wait-cmd-substring",
        default="orchestrate_opencode_experiment_queue.py",
    )
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--idle-stable-seconds", type=float, default=15.0)
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("PLAN", "OUTPUT_ROOT"),
        required=True,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.cwd = args.cwd.resolve()
    args.state = args.state.resolve()
    if not args.cwd.is_dir():
        raise SystemExit(f"cwd does not exist: {args.cwd}")
    planned_runs = []
    for raw_plan, raw_root in args.run:
        plan = Path(raw_plan).resolve()
        output_root = Path(raw_root).resolve()
        if not plan.is_file():
            raise SystemExit(f"plan does not exist: {plan}")
        planned_runs.append(
            {
                "plan": str(plan),
                "plan_sha256": _file_sha256(plan),
                "output_root": str(output_root),
                "status": "pending",
            }
        )
    state = _load_or_create_state(args.state, planned_runs)
    runs = state["runs"]
    _atomic_json(args.state, state)
    _wait_for_original_queue(args, state)

    terminated = False

    def handle_term(_signum: int, _frame: Any) -> None:
        nonlocal terminated
        terminated = True

    previous_term = signal.signal(signal.SIGTERM, handle_term)
    try:
        for index, run in enumerate(runs):
            if terminated:
                return 128 + signal.SIGTERM
            if run["status"] == "complete":
                continue
            _wait_for_idle(args, state)
            output_root = Path(run["output_root"])
            output_root.mkdir(parents=True, exist_ok=True)
            command = [
                "/usr/bin/python3",
                "-u",
                "scripts/orchestrate_opencode_experiment_queue.py",
                "--plan",
                run["plan"],
                "--output-root",
                run["output_root"],
                "--state",
                str(output_root / "orchestrator.state.json"),
                "--pid-file",
                str(output_root / "orchestrator.pid"),
                "--poll-seconds",
                "1",
            ]
            run.update(
                {
                    "status": "running",
                    "started_unix": time.time(),
                    "attempt": int(run.get("attempt", 0)) + 1,
                    "command": command,
                }
            )
            state["active_run_index"] = index
            _atomic_json(args.state, state)
            process = subprocess.Popen(command, cwd=args.cwd, start_new_session=True)
            run["pid"] = process.pid
            _atomic_json(args.state, state)
            while process.poll() is None and not terminated:
                time.sleep(args.poll_seconds)
            if terminated and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            returncode = process.wait()
            run.update(
                {
                    "status": "complete" if returncode == 0 else "failed",
                    "returncode": returncode,
                    "finished_unix": time.time(),
                }
            )
            _atomic_json(args.state, state)
            if returncode != 0:
                return returncode
        state["finished_unix"] = time.time()
        state["active_run_index"] = None
        _atomic_json(args.state, state)
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous_term)


if __name__ == "__main__":
    raise SystemExit(main())
