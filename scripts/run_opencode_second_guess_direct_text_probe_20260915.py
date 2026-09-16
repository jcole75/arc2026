#!/usr/bin/env python3
"""Wait for v5 terminal, then run one no-tools direct-text diff probe."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    if isinstance(value, (dict, list)):
        pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    else:
        pending.write_text(str(value))
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.bundle / "PLAN.json").read_text())
    root = Path(plan["remote_output"])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "QUEUED", time.time())
    predecessor = Path(plan["predecessor"])
    while not (predecessor / "TERMINAL").is_file():
        time.sleep(5)
    state = subprocess.check_output(
        ["sudo", "docker", "inspect", "-f", "{{.State.Status}}", plan["container"]],
        text=True,
    ).strip()
    if state != "running":
        write(root / "BLOCKED.json", {
            "status": "blocked_model_server_not_running",
            "container": plan["container"], "observed_state": state,
            "observed_unix": time.time(),
        })
        write(root / "TERMINAL", time.time())
        raise RuntimeError(f"retained server is not running: {state}")
    write(root / "STARTED", time.time())
    command = [
        plan["python"], "-u", str(args.bundle / "scripts/probe_opencode_second_guess_direct_text_20260915.py"),
        "--scratch-dir", plan["source_scratch"],
        "--output-dir", str(root / "probe"),
        "--base-url", plan["base_url"],
        "--model", plan["model"],
        "--seed", str(plan["seed"]),
        "--timeout", str(plan["timeout_seconds"]),
        "--max-tokens", str(plan["max_tokens"]),
        "--reasoning-budget", str(plan["reasoning_budget"]),
        "--max-diff-chars", str(plan["max_diff_chars"]),
    ]
    if plan.get("disable_thinking", False):
        command.append("--disable-thinking")
    if plan.get("replacement_json", False):
        command.append("--replacement-json")
    if plan.get("challenges") and plan.get("task_id"):
        command.extend(["--challenges", plan["challenges"], "--task-id", plan["task_id"]])
    write(root / "command.json", command)
    try:
        result = subprocess.run(
            command, cwd=args.bundle,
            stdout=(root / "probe.log").open("w"),
            stderr=subprocess.STDOUT,
        )
        write(root / "EXIT_CODE", result.returncode)
        if result.returncode:
            raise RuntimeError(f"probe failed: {result.returncode}")
        write(root / "COMPLETED", time.time())
    finally:
        retained = subprocess.check_output(
            ["sudo", "docker", "inspect", "-f", "{{.State.Status}}", plan["container"]],
            text=True,
        ).strip()
        write(root / "SERVER_STATE_AFTER.json", {
            "container": plan["container"], "state": retained,
            "observed_unix": time.time(), "server_intentionally_retained": True,
        })
        write(root / "TERMINAL", time.time())


if __name__ == "__main__":
    main()
