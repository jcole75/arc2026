#!/usr/bin/env python3
"""Credential-free, lease-bounded handoff after a successful remote controller."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import task_c10_remote_20261012 as c10


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--after", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--minutes", type=float, default=0)
    p.add_argument("--timeout-minutes", type=float, default=45)
    args = p.parse_args()
    lease = json.loads((c10.ROOT / "lease.json").read_text())
    cfg = json.loads(args.config.read_text())
    state = c10.ROOT / (cfg["name"] + "_handoff.json")
    previous = c10.ROOT / "runs" / args.after / "status.json"
    # Waiting spends no GPU work and must accommodate 45-minute predecessors.
    # A queued job still cannot launch without its full startup/run allowance.
    stop = lease["destroy_by_unix"] - 600
    while time.time() < stop:
        status = json.loads(previous.read_text()) if previous.exists() else {}
        if status.get("status") == "error":
            c10.save(state, {"status": "aborted_previous_error", "previous": status})
            raise RuntimeError("previous controller failed; no next job launched")
        if status.get("status") == "completed_bounded_window":
            break
        time.sleep(5)
    else:
        raise TimeoutError("handoff prerequisite did not complete within lease")
    duration = min(args.timeout_minutes * 60, lease["destroy_by_unix"] - time.time() - 180)
    if duration < args.minutes * 60 + 900:
        raise RuntimeError("not enough leased time for startup plus requested run")
    command = ["timeout", "--signal=TERM", "--kill-after=30s", str(int(duration)),
               sys.executable, str(c10.ROOT / "task_c10_remote_20261012.py"), "run",
               "--config", str(args.config), "--minutes", str(args.minutes)]
    c10.save(state, {"status": "launched", "started_unix": time.time(), "argv": command,
                    "previous_status": status})
    result = subprocess.run(command)
    c10.save(state, {"status": "finished", "finished_unix": time.time(),
                    "returncode": result.returncode, "argv": command})
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
