#!/usr/bin/env python3
"""Bound cleanup for an already-running fixed-budget OpenCode run.

This companion is only needed when the supervisor process was launched before
the built-in SIGKILL escalation existed.  It waits for the immutable cutoff
intent, verifies the exact direct-generation PID by parent, start time and argv
hash, and sends SIGKILL after the declared grace period.  It never targets the
controller or model server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import time
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _read_process(pid: int) -> tuple[int, int, list[str]] | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        close = stat.rfind(")")
        fields = stat[close + 2 :].split()
        ppid = int(fields[1])
        start_ticks = int(fields[19])
        argv = [part.decode(errors="surrogateescape") for part in Path(
            f"/proc/{pid}/cmdline"
        ).read_bytes().split(b"\0") if part]
    except (OSError, ValueError, IndexError):
        return None
    return ppid, start_ticks, argv


def _write_receipt(path: Path, value: dict[str, Any]) -> None:
    data = _canonical(value) + b"\n"
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--grace-seconds", type=float, default=30.0)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if not math.isfinite(args.grace_seconds) or args.grace_seconds <= 0:
        raise SystemExit("grace must be finite and positive")
    root = args.run_root.resolve()
    intent_path = root / "EXTERNAL_BUDGET_SIGNAL_INTENT.json"
    receipt_path = root / "EXTERNAL_BUDGET_ESCALATION.json"

    while not intent_path.is_file():
        if (root / "TERMINAL").is_file() or (root / "BUDGET_RESULT.json").is_file():
            return 0
        time.sleep(args.poll_seconds)
    intent = json.loads(intent_path.read_text())
    pid = int(intent["generation_pid"])
    controller_pid = int(intent["controller_pid"])
    signal_time = float(intent["observed_unix"])
    while time.time() < signal_time + args.grace_seconds:
        if _read_process(pid) is None:
            return 0
        time.sleep(min(args.poll_seconds, signal_time + args.grace_seconds - time.time()))

    current = _read_process(pid)
    if current is None:
        return 0
    ppid, start_ticks, argv = current
    argv_sha256 = hashlib.sha256(_canonical(argv)).hexdigest()
    expected = {
        "ppid": controller_pid,
        "start_ticks": int(intent["generation_start_ticks"]),
        "argv_sha256": str(intent["generation_argv_sha256"]),
    }
    observed = {"ppid": ppid, "start_ticks": start_ticks, "argv_sha256": argv_sha256}
    if observed != expected:
        _write_receipt(receipt_path, {
            "schema": "opencode-fixed-budget-escalation-v1",
            "status": "identity_mismatch_no_signal",
            "expected": expected,
            "observed": observed,
            "observed_unix": time.time(),
        })
        return 2

    pidfd = os.pidfd_open(pid)
    try:
        signal.pidfd_send_signal(pidfd, signal.SIGKILL, None, 0)
    finally:
        os.close(pidfd)
    _write_receipt(receipt_path, {
        "schema": "opencode-fixed-budget-escalation-v1",
        "status": "identity_bound_sigkill_sent",
        "generation_pid": pid,
        "generation_start_ticks": start_ticks,
        "generation_argv_sha256": argv_sha256,
        "grace_seconds": args.grace_seconds,
        "signal_sent_unix": time.time(),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
