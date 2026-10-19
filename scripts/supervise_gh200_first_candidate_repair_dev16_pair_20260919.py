#!/usr/bin/env python3
"""Collect, host-score, feature-extract, and publish the live repair pair."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from observe_opencode_prompt_ablation_20260913 import (
    capture_token_summary,
    mirror,
    score,
)


ROOT = Path("/home/jcole75/arc2026")
HOST = "ubuntu@192.222.56.189"
REMOTE_BASE = "/lambda/nfs/east-3/arc2026-drm/runs"
RUNS = {
    "repair_on": "opencode_qwen38_nvfp4_first_candidate_repair_on_dev16_20260919_v1",
    "repair_off": "opencode_qwen38_nvfp4_first_candidate_repair_off_dev16_20260919_v1",
}
STATUS = ROOT / "eval_out/opencode_first_candidate_repair_dev16_pair_20260919/POSTPROCESS_STATUS.json"


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write(status: str, **extra) -> None:
    atomic_write(STATUS, {
        "schema": "opencode-first-candidate-repair-dev16-postprocess-v1",
        "status": status,
        "updated_unix": time.time(),
        **extra,
    })


def remote_terminal(run_id: str) -> bool:
    command = f"test -f {REMOTE_BASE}/{run_id}/TERMINAL"
    completed = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST, command],
        capture_output=True,
        timeout=15,
    )
    return completed.returncode == 0


def collect_arm(role: str, run_id: str) -> None:
    local = ROOT / "eval_out" / run_id
    bundle = Path("/media/jcole75/8T/arc2026-runs") / f"{run_id}_prepared/bundle"
    mirror(run_id, local)
    if not (local / "TERMINAL").is_file():
        raise RuntimeError(f"{run_id}: remote terminal marker did not mirror")
    score(run_id, local, bundle)
    if not (local / "HOST_SCORE.json").is_file():
        raise RuntimeError(f"{run_id}: immutable terminal checkpoint could not be scored")
    capture_token_summary(run_id, local)
    atomic_write(local / "OBSERVER_TERMINAL.json", {
        "schema": "opencode-first-candidate-repair-observer-terminal-v1",
        "observed_unix": time.time(),
        "remote_host": HOST,
        "terminal": True,
        "query_labels_used_only_in_host_scorer": True,
    })
    feature_path = ROOT / "docs/experiments" / f"{run_id}_shadow_allocation_features.json"
    subprocess.run([
        "/usr/bin/python3",
        str(ROOT / "scripts/extract_opencode_shadow_allocation_features.py"),
        "--run-id", run_id,
        "--runs-root", str(ROOT / "eval_out"),
        "--challenges", str(bundle / "challenges.json"),
        "--output", str(feature_path),
    ], cwd=ROOT, check=True)
    write(
        f"{role}_terminal_host_scored",
        role=role,
        run_id=run_id,
        host_score_sha256=hashlib.sha256((local / "HOST_SCORE.json").read_bytes()).hexdigest(),
        shadow_features=str(feature_path.relative_to(ROOT)),
    )


def main() -> None:
    collected = {
        role: (ROOT / "eval_out" / run_id / "OBSERVER_TERMINAL.json").is_file()
        for role, run_id in RUNS.items()
    }
    failures = 0
    write("watching_terminal_arms", collected=collected, run_ids=RUNS)
    while not all(collected.values()):
        progressed = False
        for role, run_id in RUNS.items():
            if collected[role] or not remote_terminal(run_id):
                continue
            write(f"collecting_{role}", role=role, run_id=run_id, collected=collected)
            collect_arm(role, run_id)
            collected[role] = True
            progressed = True
        if progressed:
            failures = 0
            write("watching_terminal_arms", collected=collected, run_ids=RUNS)
        if not all(collected.values()):
            time.sleep(20)

    write("building_terminal_pair_report", collected=collected, run_ids=RUNS)
    subprocess.run([
        "/usr/bin/python3",
        str(ROOT / "scripts/report_opencode_first_candidate_repair_dev16_pair_20260919.py"),
    ], cwd=ROOT, check=True)
    subprocess.run([
        "systemctl", "--user", "stop", "arc-repair-dev16-live-poll.timer",
    ], check=False)
    subprocess.run([
        "systemctl", "--user", "restart", "arc-opencode-encoding-dashboard-20260905.service",
    ], check=True)
    result_path = ROOT / "docs/experiments/opencode_first_candidate_repair_dev16_pair_result_20260919.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    write(
        "terminal_result_published",
        collected=collected,
        run_ids=RUNS,
        result=str(result_path.relative_to(ROOT)),
        result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
        gate_passes=result["promotion_gate"]["passes"],
        decision=result["decision"],
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write("failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        raise
