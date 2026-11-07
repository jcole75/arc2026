#!/usr/bin/env python3
"""Live polling of Kaggle competition submissions and kernel runs.

Usage:
    python tools/kaggle/watch_submission.py
    python tools/kaggle/watch_submission.py --kernel jcole75/competition-baseline-submission
    python tools/kaggle/watch_submission.py --competition arc-prize-2026-arc-agi-2
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config

TERMINAL_STATUSES = {"COMPLETE", "SUCCESS", "ERROR", "FAILED", "CANCELLED", "CANCELED"}


def get_kernel_status(kernel_id: str) -> dict[str, str]:
    """Query `kaggle kernels status <kernel_id>`."""
    cmd = [sys.executable, "-m", "kaggle", "kernels", "status", kernel_id]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out = res.stdout.strip()
    # Typical output: 'username/slug has status "running"' or '"complete"'
    status = "UNKNOWN"
    for s in ("running", "complete", "error", "queued", "cancelAcknowledged"):
        if s in out.lower():
            status = s.upper()
            break
    return {"raw": out, "status": status}


def get_competition_submissions(competition: str) -> list[dict]:
    """Query `kaggle competitions submissions <competition>`."""
    cmd = [sys.executable, "-m", "kaggle", "competitions", "submissions", competition, "--format", "json"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        return []
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return []


def watch_kernel(kernel_id: str, poll_interval: int = 30) -> None:
    """Continuously poll a Kaggle kernel until completion."""
    print(f"[watch_submission] Watching kernel: {kernel_id} (poll interval: {poll_interval}s)")
    t0 = time.time()
    last_status = None

    while True:
        info = get_kernel_status(kernel_id)
        st = info["status"]
        elapsed_min = (time.time() - t0) / 60.0

        if st != last_status:
            print(f"[{time.strftime('%H:%M:%S')}] Status: {st} (elapsed: {elapsed_min:.1f}m)")
            last_status = st
        else:
            sys.stdout.write(".")
            sys.stdout.flush()

        if st in TERMINAL_STATUSES or "COMPLETE" in st or "ERROR" in st:
            print(f"\n[watch_submission] Kernel finished with status: {st} in {elapsed_min:.1f} minutes.")
            if "COMPLETE" in st:
                print(f"[watch_submission] View outputs: https://www.kaggle.com/code/{kernel_id}")
            break

        time.sleep(poll_interval)


def watch_competition(competition: str, poll_interval: int = 30) -> None:
    """Watch the newest submission in a competition."""
    print(f"[watch_submission] Watching newest submission for competition: {competition}")
    rows = get_competition_submissions(competition)
    if not rows:
        print("[watch_submission] No submissions found or cannot access competition.")
        return

    latest = rows[0]
    ref = latest.get("ref")
    desc = latest.get("description", "")
    print(f"  Target Submission Ref: {ref} ({desc})")
    print(f"  Submitted At: {latest.get('date')}")

    t0 = time.time()
    last_status = None

    while True:
        rows = get_competition_submissions(competition)
        matching = [r for r in rows if r.get("ref") == ref]
        if not matching:
            print(f"[watch_submission] Submission {ref} not found in listing.")
            break
        row = matching[0]
        st = str(row.get("status", "UNKNOWN")).upper()
        elapsed_min = (time.time() - t0) / 60.0

        if st != last_status:
            print(f"\n[{time.strftime('%H:%M:%S')}] Status: {st} (elapsed: {elapsed_min:.1f}m)")
            last_status = st
        else:
            sys.stdout.write(".")
            sys.stdout.flush()

        if st in TERMINAL_STATUSES:
            pub_score = row.get("publicScore")
            err = row.get("errorDescription")
            print(f"\n[watch_submission] Terminal status reached: {st} in {elapsed_min:.1f}m")
            if pub_score is not None:
                print(f"  >>> Public Score: {pub_score} <<<")
            if err:
                print(f"  Error Description: {err}")
            break

        time.sleep(poll_interval)


def main() -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Watch a Kaggle kernel or competition submission.")
    parser.add_argument("--kernel", default=None, help=f"Kernel ID to watch (e.g. {cfg.kernel_id})")
    parser.add_argument("--competition", default=None, help=f"Competition to watch (default: {cfg.competition_name})")
    parser.add_argument("--interval", type=int, default=30, help="Polling interval in seconds")

    args = parser.parse_args()

    if args.kernel:
        watch_kernel(args.kernel, poll_interval=args.interval)
    elif args.competition or cfg.competition_name != "competition-slug":
        comp = args.competition or cfg.competition_name
        watch_competition(comp, poll_interval=args.interval)
    else:
        # Default to watching configured kernel
        watch_kernel(cfg.kernel_id, poll_interval=args.interval)


if __name__ == "__main__":
    main()
