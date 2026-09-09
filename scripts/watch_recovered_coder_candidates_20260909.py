#!/usr/bin/env python3
"""Capture candidates during one existing coder stage; never dispatch inference."""
from __future__ import annotations

import argparse
import fcntl
import json
import time

from capture_recovered_coder_candidates_20260909 import ARCHIVE, OUTPUT, atomic_json, run_once


def watch(stage: str, execution_id: str, interval: float = 45) -> None:
    root = OUTPUT / stage
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            observed = time.time()
            try:
                status_path = ARCHIVE / stage / "STATUS.json"
                status = json.loads(status_path.read_bytes()) if status_path.exists() else {}
                if status.get("clocks", {}).get("container_start_invoked_unix") is None:
                    event = {"state": "waiting_for_stage", "observed_unix": observed}
                else:
                    result = run_once(stage, execution_id)
                    event = {"state": "captured", "observed_unix": observed,
                             "execution_valid": result["execution_valid"],
                             "snapshot_id": result["prediction_receipt"]["snapshot_id"],
                             "available_queries": result["prediction_receipt"]["available_queries"],
                             "infrastructure_failures": result["infrastructure_failures"]}
                    # The final capture follows an explicit terminal receipt.
                    # Missing/stale observations never imply model termination.
                    if status.get("state") == "terminal":
                        event["state"] = "complete"
                event["execution_id"] = execution_id
                atomic_json(root / "WATCH_STATUS.json", event)
                print(json.dumps(event), flush=True)
                if event["state"] == "complete":
                    return
            except Exception as exc:
                event = {"state": "capture_error", "observed_unix": observed,
                         "execution_id": execution_id, "error": str(exc)[:1500]}
                atomic_json(root / "WATCH_STATUS.json", event)
                print(json.dumps(event), flush=True)
                # No restart, model stop, score feedback, or GPU action.
            time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["coder27", "coder9"], required=True)
    parser.add_argument("--execution-id", required=True)
    parser.add_argument("--interval", type=float, default=45)
    args = parser.parse_args()
    if args.interval < 10:
        parser.error("interval must be at least 10 seconds")
    watch(args.stage, args.execution_id, args.interval)
