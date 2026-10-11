#!/usr/bin/env python3
"""Own the shared flock, log START/FINISH, and stop C1's process group/container on claim or timeout.

No unattended queue. If the lock or GPU is occupied, record a stop immediately. Only containers bearing
the C1 ownership label may be cleaned up. The caller must use server_worker.py for serving jobs.
"""
import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.opsd.common import now, output_path, write_json

CLAIM = re.compile(r"^\s*(?:-\s*)?(?:\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?"
                   r"(?:\s+(?:CT|CDT|CST|UTC))?|T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z))\s+)?"
                   r"ARC-3: CLAIMS GPU\b", re.M)
OWNER_LABEL = "arc2026.owner"
OWNER = "opsd-c1"


def claimed(text, baseline=None):
    if CLAIM.search(text):
        return True
    # Existing schedule rules quote the claim text. During the job, ANY newly added matching
    # line preempts us, including an owner's unfamiliar timestamp/prefix format.
    if baseline is not None:
        if text.startswith(baseline):
            return "ARC-3: CLAIMS GPU" in text[len(baseline):]
        added = set(text.splitlines()) - set(baseline.splitlines())
        return any("ARC-3: CLAIMS GPU" in line for line in added)
    return False


def allowed_duration(requested, current, host_policy="gh200", stop_at=None):
    # Preserve the standing 18:15 ARC-3 reservation even if its owner has not appended a claim yet.
    current = current.astimezone(ZoneInfo("America/Chicago"))
    minute = current.hour * 60 + current.minute
    if host_policy == "h100":
        limit = requested
    elif 8 * 60 <= minute < 18 * 60 + 15:
        end = current.replace(hour=18, minute=10, second=0, microsecond=0)
        limit = max(0, min(requested, int((end - current).total_seconds())))
    else:
        limit = min(requested, 3600)  # Any use of an idle borrowed night block is one bounded shard.
    if stop_at is not None:
        # Leave time for SIGTERM/SIGKILL and owned-container cleanup before the user's release time.
        limit = max(0, min(limit, int((stop_at - current).total_seconds()) - 75))
    return limit


def stop_child(child):
    if child is None or child.poll() is not None:
        return
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)


def cleanup_container(name):
    if not name:
        return
    if not re.fullmatch(r"opsd-c1-[a-z0-9-]+", name):
        raise ValueError("Refusing to touch an unowned container name")
    result = subprocess.run(["sudo", "-n", "docker", "inspect", "--format", "{{json .Config.Labels}}", name],
                            capture_output=True, text=True, timeout=15)
    if result.returncode:
        return
    labels = json.loads(result.stdout)
    if not labels or labels.get(OWNER_LABEL) != OWNER:
        raise ValueError("Refusing to remove container without C1 ownership label")
    subprocess.run(["sudo", "-n", "docker", "rm", "-f", name], check=True, capture_output=True, timeout=30)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True); ap.add_argument("--receipt", required=True)
    ap.add_argument("--schedule", default="/home/ubuntu/GH200_SCHEDULE.md")
    ap.add_argument("--lock", default="/home/ubuntu/gh200_gpu.lock")
    ap.add_argument("--owned-container")
    ap.add_argument("--deadline-seconds", type=int, default=3600)
    ap.add_argument("--host-policy", choices=["gh200", "h100"], default="gh200")
    ap.add_argument("--stop-at", help="Timezone-aware ISO release time; reserve 75 seconds for cleanup")
    ap.add_argument("--cost-basis", help="Required above one hour: point to measured timing or the known paired baseline")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(); receipt = output_path(a.receipt)
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command or not 1 <= a.deadline_seconds <= 30000 or not re.fullmatch(r"[a-z0-9_-]+", a.job):
        ap.error("Require command, safe C1 job name, and a finite deadline of at most 30000 seconds")
    if a.deadline_seconds > 3600 and not a.cost_basis:
        ap.error("Write the question into the report and stop if a >1 GPU-hour decision lacks a measured cost basis")
    if a.owned_container and not re.fullmatch(r"opsd-c1-[a-z0-9-]+", a.owned_container):
        ap.error("Only opsd-c1-* containers are in scope")
    if a.host_policy == "h100" and (a.schedule != "/home/ubuntu/H100_SCHEDULE.md"
                                    or a.lock != "/home/ubuntu/h100_gpu.lock"):
        ap.error("The H100 policy requires its own schedule and GPU lock")
    stop_at = datetime.fromisoformat(a.stop_at) if a.stop_at else None
    if stop_at is not None and stop_at.tzinfo is None:
        ap.error("--stop-at must include a timezone")
    schedule = Path(a.schedule); child = None; started = False; reason = "preflight_failed"; rc = 1
    start = time.monotonic(); interrupted = []
    limit = allowed_duration(a.deadline_seconds, datetime.now(ZoneInfo("America/Chicago")), a.host_policy, stop_at)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: interrupted.append(signum))
    lock = open(a.lock, "a+")
    try:
        if not limit:
            reason = "ARC-3_reservation_transition"; raise SystemExit(1)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            reason = "shared_lock_busy"; raise SystemExit(1)
        baseline_schedule = schedule.read_text()
        if claimed(baseline_schedule):
            reason = "ARC-3_claim_present"; raise SystemExit(1)
        gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             check=True, capture_output=True, text=True, timeout=15)
        if gpu.stdout.strip():
            reason = "GPU_occupied"; raise SystemExit(1)
        # An existing named container belongs to an earlier job, even if its ownership label matches.
        if a.owned_container:
            exists = subprocess.run(["sudo", "-n", "docker", "inspect", a.owned_container],
                                    capture_output=True, timeout=15)
            if exists.returncode == 0:
                reason = "owned_name_already_exists"; raise SystemExit(1)
        with schedule.open("a") as f:
            f.write(f"- {now()} ARC-2: START {a.job} (C1; limit {limit}s; preemptible)\n")
        started = True
        env = dict(os.environ, OPSD_GPU_GUARD_PID=str(os.getpid()), OPSD_GPU_GUARD_CONTAINER=a.owned_container or "")
        child = subprocess.Popen(command, start_new_session=True, env=env)
        while child.poll() is None:
            if claimed(schedule.read_text(), baseline_schedule):
                reason = "ARC-3_claim"; break
            if interrupted:
                reason = "signal"; break
            if time.monotonic() - start >= limit:
                reason = "job_deadline"; break
            time.sleep(5)
        else:
            rc = child.returncode; reason = "completed" if rc == 0 else "child_failed"
    finally:
        if started:
            try:
                stop_child(child)
                cleanup_container(a.owned_container)
            except Exception as exc:
                reason += "; cleanup_failed: " + type(exc).__name__; rc = 1
            with schedule.open("a") as f:
                f.write(f"- {now()} ARC-2: FINISH {a.job} (C1; {reason})\n")
        write_json(receipt, {"created_ct": now(), "started_gpu_job": started, "reason": reason,
                            "returncode": rc, "elapsed_seconds": round(time.monotonic() - start, 2),
                            "deadline_seconds": limit, "cost_basis": a.cost_basis,
                            "host_policy": a.host_policy, "stop_at": a.stop_at,
                            "command": command, "owned_container": a.owned_container})
        lock.close()
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
