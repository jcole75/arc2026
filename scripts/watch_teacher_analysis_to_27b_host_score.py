#!/usr/bin/env python3
"""Keep a 27B teacher-analysis coder's host score fresh.

This watcher only mirrors remote lifecycle/checkpoint files and scores them
against the local public solution file.  It does not start, stop, or query the
remote model.  The 27B dispatcher remains the sole owner of GPU lifecycle.
The optional path/run arguments let the same observer contract follow a
receipt-bound successor arm without dispatching or controlling inference.
"""

import argparse
import json
import time
from pathlib import Path

from observe_opencode_teacher_analysis_to_27b_random15_20260909 import (
    CONTROL, DEFAULT_ARCHIVE, DEFAULT_CHALLENGES, DEFAULT_HANDOFF,
    DEFAULT_PLAN, DEFAULT_REMOTE_HOST, DEFAULT_REMOTE_ROOT, DEFAULT_SOLUTIONS,
    DEFAULT_SSH_KEY, RUN_ID, _atomic_json, sync_once,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=RUN_ID)
    parser.add_argument('--remote-run-root', default=DEFAULT_REMOTE_ROOT)
    parser.add_argument('--archive-root', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--challenges', type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument('--handoff', type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument('--solutions', type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument('--control-root', type=Path, default=CONTROL)
    parser.add_argument('--remote-host', default=DEFAULT_REMOTE_HOST)
    parser.add_argument('--remote-port', type=int, default=22)
    parser.add_argument('--ssh-key', type=Path, default=DEFAULT_SSH_KEY)
    parser.add_argument('--remote-sudo', action='store_true')
    args = parser.parse_args()
    while True:
        try:
            result = sync_once(
                remote_host=args.remote_host, remote_port=args.remote_port,
                ssh_key=args.ssh_key, remote_run_root=args.remote_run_root,
                archive_root=args.archive_root, plan_path=args.plan,
                challenges_path=args.challenges, handoff_path=args.handoff,
                solutions_path=args.solutions, run_id=args.run_id,
                control_root=args.control_root, remote_sudo=args.remote_sudo,
            )
            print(json.dumps({key: result.get(key) for key in (
                "run_id", "status", "completed_tasks", "completed_official_top2_points",
            )}), flush=True)
            if result.get("status") in {"complete", "completed", "failed", "budget_censored"}:
                return
        except Exception as exc:
            error = {"status": "error", "observed_unix": time.time(), "error": str(exc)}
            _atomic_json(args.control_root / "SYNC_HEALTH.json", error)
            print(json.dumps(error), flush=True)
        time.sleep(45)


if __name__ == "__main__":
    main()
