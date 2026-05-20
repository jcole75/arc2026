#!/usr/bin/env python3
"""Run a tmux command after the target pane's current child process exits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProcessRow:
    pid: int
    ppid: int
    stat: str
    comm: str
    args: str


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(message: str, log_path: Path | None) -> None:
    line = f"[{_timestamp()}] {message}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _check_output(args: list[str]) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def _pane_pid(target_pane: str) -> int:
    output = _check_output(["tmux", "display-message", "-p", "-t", target_pane, "#{pane_pid}"])
    return int(output.strip())


def _read_process_table() -> dict[int, ProcessRow]:
    output = _check_output(["ps", "-eo", "pid=,ppid=,stat=,comm=,args="])
    processes: dict[int, ProcessRow] = {}
    for raw_line in output.splitlines():
        parts = raw_line.strip().split(None, 4)
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        args = parts[4] if len(parts) > 4 else ""
        processes[pid] = ProcessRow(pid=pid, ppid=ppid, stat=parts[2], comm=parts[3], args=args)
    return processes


def _active_descendants(root_pid: int) -> list[ProcessRow]:
    processes = _read_process_table()
    children: dict[int, list[int]] = defaultdict(list)
    for row in processes.values():
        children[row.ppid].append(row.pid)

    descendants: list[ProcessRow] = []
    seen: set[int] = set()
    stack = list(children.get(root_pid, []))
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        row = processes.get(pid)
        if row is None:
            continue
        if "Z" not in row.stat:
            descendants.append(row)
        stack.extend(children.get(pid, []))
    return sorted(descendants, key=lambda row: row.pid)


def _describe_processes(processes: list[ProcessRow], limit: int = 5) -> str:
    if not processes:
        return "none"
    snippets = []
    for row in processes[:limit]:
        command = row.args or row.comm
        snippets.append(f"{row.pid}:{command[:120]}")
    if len(processes) > limit:
        snippets.append(f"... {len(processes) - limit} more")
    return "; ".join(snippets)


def _send_command(target_pane: str, command: str) -> None:
    subprocess.check_call(["tmux", "send-keys", "-t", target_pane, command, "C-m"])


def _build_parser() -> argparse.ArgumentParser:
    default_command = f"cd {shlex.quote(str(PROJECT_ROOT))} && make grid-nvarc-architects-compare"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-pane", required=True, help="tmux pane target, for example codet5small:1.2")
    parser.add_argument("--command", default=default_command, help="Command to send when the pane is idle")
    parser.add_argument("--poll-seconds", type=float, default=60.0, help="Seconds between process checks")
    parser.add_argument(
        "--log",
        default=str(PROJECT_ROOT / "logs" / "tmux_queue_after_current.log"),
        help="Log file path; use an empty string to disable file logging",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.poll_seconds <= 0:
        raise ValueError("--poll-seconds must be positive")

    log_path = Path(args.log) if args.log else None
    try:
        pane_pid = _pane_pid(args.target_pane)
    except Exception as exc:
        _log(f"Failed to resolve tmux pane {args.target_pane!r}: {exc}", log_path)
        return 2

    _log(f"Watching pane {args.target_pane} shell pid {pane_pid}", log_path)
    _log(f"Queued command: {args.command}", log_path)
    last_signature: tuple[int, ...] | None = None

    while True:
        try:
            descendants = _active_descendants(pane_pid)
        except Exception as exc:
            _log(f"Failed to inspect process tree for pane pid {pane_pid}: {exc}", log_path)
            time.sleep(args.poll_seconds)
            continue

        signature = tuple(row.pid for row in descendants)
        if signature != last_signature:
            _log(f"Active pane descendants ({len(descendants)}): {_describe_processes(descendants)}", log_path)
            last_signature = signature

        if not descendants:
            try:
                _send_command(args.target_pane, args.command)
            except subprocess.CalledProcessError as exc:
                _log(f"Failed to send queued command to {args.target_pane}: {exc}", log_path)
                return exc.returncode or 1
            _log(f"Sent queued command to {args.target_pane}", log_path)
            return 0

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
