#!/usr/bin/env python3
"""Run a frozen parallel microbatch of structured second-solver replacements."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import subprocess
import time
from pathlib import Path


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n"
        if isinstance(value, (dict, list)) else str(value)
    )
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.bundle / "PLAN.json").read_text())
    root = Path(plan["remote_output"])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "STARTED", time.time())
    state = subprocess.check_output(
        ["sudo", "docker", "inspect", "-f", "{{.State.Status}}", plan["container"]],
        text=True,
    ).strip()
    if state != "running":
        raise RuntimeError(f"retained model server is not running: {state}")

    def run_one(spec: dict) -> dict:
        task_id = spec["task_id"]
        output = root / "tasks" / task_id
        command = [
            plan["python"], "-u",
            str(args.bundle / "scripts/probe_opencode_second_guess_direct_text_20260915.py"),
            "--scratch-dir", spec["source_scratch"],
            "--output-dir", str(output),
            "--base-url", plan["base_url"], "--model", plan["model"],
            "--seed", str(spec["seed"]), "--timeout", str(plan["timeout_seconds"]),
            "--max-tokens", str(plan["max_tokens"]),
            "--reasoning-budget", "0", "--max-diff-chars", str(plan["max_diff_chars"]),
            "--disable-thinking", "--replacement-json",
            "--challenges", plan["challenges"], "--task-id", task_id,
        ]
        started = time.time()
        result = subprocess.run(command, cwd=args.bundle, capture_output=True, text=True)
        return {
            "task_id": task_id, "seed": spec["seed"], "returncode": result.returncode,
            "seconds": time.time() - started,
            "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:],
        }

    results = []
    try:
        with ThreadPoolExecutor(max_workers=len(plan["tasks"])) as pool:
            futures = [pool.submit(run_one, spec) for spec in plan["tasks"]]
            for future in as_completed(futures):
                results.append(future.result())
                write(root / "PROGRESS.json", {"finished": len(results), "total": len(futures), "results": results})
        write(root / "RESULT.json", {"schema": "opencode-second-guess-replacement-microbatch-v1", "results": results})
        if any(row["returncode"] for row in results):
            raise RuntimeError("one or more replacement probes failed")
        write(root / "COMPLETED", time.time())
    finally:
        retained = subprocess.check_output(
            ["sudo", "docker", "inspect", "-f", "{{.State.Status}}", plan["container"]], text=True
        ).strip()
        write(root / "SERVER_STATE_AFTER.json", {
            "container": plan["container"], "state": retained,
            "server_intentionally_retained": True, "observed_unix": time.time(),
        })
        write(root / "TERMINAL", time.time())


if __name__ == "__main__":
    main()
