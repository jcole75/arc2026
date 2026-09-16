#!/usr/bin/env python3
"""Mirror and host-score the queued Arcgentica/Qwen pilot."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path("/home/jcole75/arc2026")
HOST = "ubuntu@192.222.56.189"
KEY = "/home/jcole75/.ssh/tpu_key"
RUN_ID = "arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v3"
REMOTE = f"/tmp/{RUN_ID}"
LOCAL = ROOT / "eval_out" / RUN_ID
BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared" / "bundle"
WATCHER = "arcgentica-qwen38-after-compaction-v3.service"
ACTUAL = "arcgentica-qwen38-pilot-v3.service"
AGENT_CONTAINER = "arcgentica-qwen38-agent-v3"


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def valid_arc_grid(value: object) -> bool:
    """Apply the submission-shape contract before calling an output valid."""
    if not isinstance(value, list) or not value or len(value) > 30:
        return False
    if not all(isinstance(row, list) and row for row in value):
        return False
    width = len(value[0])
    if width > 30 or any(len(row) != width for row in value):
        return False
    return all(type(cell) is int and 0 <= cell <= 9 for row in value for cell in row)


def unit_state(unit: str) -> str:
    return subprocess.check_output(
        ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST,
         "systemctl", "--user", "show", unit, "-p", "LoadState", "-p", "ActiveState", "--value"],
        text=True,
        timeout=15,
    ).strip().replace("\n", ":")


def agent_container_running() -> bool:
    result = subprocess.run(
        ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST,
         "sudo", "docker", "inspect", "-f", "{{.State.Running}}", AGENT_CONTAINER],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=15,
        check=False,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def mirror() -> None:
    LOCAL.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", "--exclude=server.log", "--exclude=runner.log",
         "-e", f"ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8",
         f"{HOST}:{REMOTE}/output/", str(LOCAL) + "/"],
        check=False,
        capture_output=True,
        timeout=30,
    )


def mirror_terminal_logs() -> None:
    """Copy the small startup/runner diagnostics only after the unit stops."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a",
         "-e", f"ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8",
         f"{HOST}:{REMOTE}/output/server.log", f"{HOST}:{REMOTE}/output/runner.log",
         str(LOCAL) + "/"],
        check=False,
        capture_output=True,
        timeout=30,
    )


def score() -> None:
    challenges = read(BUNDLE / "challenges.json") or {}
    solutions = read(ROOT / "data/arc-agi-2_evaluation_solutions.json") or {}
    plan = read(BUNDLE / "PLAN.json") or {}
    if hashlib.sha256((BUNDLE / "challenges.json").read_bytes()).hexdigest() != plan.get("panel_sha256"):
        raise ValueError("Arcgentica panel hash mismatch")
    rows = []
    for task_id, task in challenges.items():
        attempt = read(LOCAL / "results" / task_id / "attempt_0.json") or {}
        usages = attempt.get("agent_usage") or []
        input_tokens = sum(int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                           for usage in usages if isinstance(usage, dict))
        output_tokens = sum(int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                            for usage in usages if isinstance(usage, dict))
        total_tokens = sum(int(usage.get("total_tokens") or 0)
                           for usage in usages if isinstance(usage, dict))
        if usages and not total_tokens:
            total_tokens = input_tokens + output_tokens
        outputs = attempt.get("test_results") or []
        targets = solutions[task_id]
        hits = 0
        valid = 0
        for index, target in enumerate(targets):
            try:
                output = json.loads(outputs[index]["output"])
            except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            valid += int(valid_arc_grid(output))
            hits += int(output == target)
        rows.append({
            "task_id": task_id,
            "query_count": len(targets),
            "complete": bool(attempt),
            "top1_hits": hits,
            "top2_hits": hits,
            "valid_outputs": valid,
            "training_all_pass": bool(attempt.get("train_results"))
            and all(result.get("success") is True for result in attempt["train_results"]),
            "seconds": attempt.get("time_taken"),
            "num_agents_used": attempt.get("num_agents_used"),
            "error": attempt.get("error"),
            "input_tokens": input_tokens if usages else None,
            "output_tokens": output_tokens if usages else None,
            "total_tokens": total_tokens if usages else None,
        })
    progress = read(LOCAL / "progress.json") or {}
    started = progress.get("started_unix")
    result = {
        "run_id": RUN_ID,
        "checkpoint_unix": time.time(),
        "task_count": len(rows),
        "query_count": sum(row["query_count"] for row in rows),
        "complete_tasks": sum(row["complete"] for row in rows),
        "top1_hits": sum(row["top1_hits"] for row in rows),
        "top2_hits": sum(row["top2_hits"] for row in rows),
        "input_tokens": sum(row["input_tokens"] or 0 for row in rows),
        "output_tokens": sum(row["output_tokens"] or 0 for row in rows),
        "total_tokens": sum(row["total_tokens"] or 0 for row in rows),
        "token_counted_tasks": sum(row["total_tokens"] is not None for row in rows),
        "official_top1_points": sum(row["top1_hits"] / row["query_count"] for row in rows),
        "official_top2_points": sum(row["top2_hits"] / row["query_count"] for row in rows),
        "elapsed_seconds_approx": time.time() - started if isinstance(started, (int, float)) else None,
        "task_rows": rows,
        "labels_used_only_in_local_host_scorer": True,
    }
    prior = read(LOCAL / "HOST_SCORE.json") or {}
    signature = (result["complete_tasks"], result["top1_hits"], result["top2_hits"])
    if signature != (prior.get("complete_tasks"), prior.get("top1_hits"), prior.get("top2_hits")):
        with (LOCAL / "score_curve.jsonl").open("a") as handle:
            handle.write(json.dumps(result) + "\n")
    write(LOCAL / "HOST_SCORE.json", result)


def main() -> None:
    failures = 0
    while True:
        try:
            watcher, actual = unit_state(WATCHER), unit_state(ACTUAL)
            mirror()
            score()
            remote_status = read(LOCAL / "status.json") or {}
            terminal = read(LOCAL / "terminal.json") or {}
            if terminal:
                status, phase = "complete", "Pilot finished; host score final"
            elif "loaded:active" in actual or "loaded:activating" in actual:
                status = "running"
                phase = ("solving" if remote_status.get("status") == "building" and agent_container_running()
                         else str(remote_status.get("status") or "starting"))
            elif "inactive" in actual or "failed" in actual:
                status, phase = "infrastructure_failure", "Pilot unit stopped without terminal receipt"
                mirror_terminal_logs()
            else:
                status, phase = "queued", "Queued after both isolated compaction arms"
            write(LOCAL / "DASHBOARD_STATUS.json", {
                "status": status,
                "phase": phase,
                "watcher_unit_state": watcher,
                "actual_unit_state": actual,
                "observed_unix": time.time(),
                "remote_status": remote_status,
            })
            failures = 0
            if terminal or status == "infrastructure_failure":
                break
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            failures += 1
            write(LOCAL / "OBSERVER_WARNING.json", {
                "failures": failures,
                "error": repr(exc),
                "observed_unix": time.time(),
            })
        time.sleep(min(60, 15 * max(1, failures)))


if __name__ == "__main__":
    main()
