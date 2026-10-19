#!/usr/bin/env python3
"""Mirror label-free progress for the active GH200 repair dev16 pair."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
BASE = "/lambda/nfs/east-3/arc2026-drm/runs"
RUNS = {
    "repair_on": f"{BASE}/opencode_qwen38_nvfp4_first_candidate_repair_on_dev16_20260919_v1",
    "repair_off": f"{BASE}/opencode_qwen38_nvfp4_first_candidate_repair_off_dev16_20260919_v1",
}
OUTPUT = ROOT / "eval_out/opencode_first_candidate_repair_dev16_pair_20260919/LIVE_STATUS.json"


REMOTE_PROGRAM = r'''
import json, pathlib, subprocess, time
runs = json.loads(RUNS_JSON)
out = {
    "schema": "opencode-first-candidate-repair-dev16-live-v1",
    "observed_unix": time.time(),
    "arms": {},
}
for arm, raw_root in runs.items():
    root = pathlib.Path(raw_root)
    try:
        budget = json.loads((root / "EXTERNAL_BUDGET_STATUS.json").read_text())
    except Exception:
        budget = {}
    try:
        payload = json.loads((root / "text/pilot/records.json").read_text())
    except Exception:
        payload = {}
    records = payload.get("records", []) if isinstance(payload, dict) else []
    task_rows = {}
    for row in records:
        task_rows.setdefault(row.get("task_id"), row)
    out["arms"][arm] = {
        "started": (root / "STARTED").exists(),
        "ready": (root / "text/READY").exists(),
        "terminal": (root / "TERMINAL").exists(),
        "completed": (root / "COMPLETED").exists(),
        "budget_status": budget.get("status"),
        "started_unix": budget.get("started_unix"),
        "cutoff_unix": budget.get("cutoff_unix"),
        "record_count": len(records),
        "task_count": len(task_rows),
        "training_verified": sum(bool(row.get("training_verified")) for row in task_rows.values()),
        "source_written": sum(bool(row.get("source_written")) for row in task_rows.values()),
        "task_ids": sorted(str(x) for x in task_rows if x),
    }
tmux = subprocess.run(
    ["tmux", "has-session", "-t", "opencode_repair_dev16_pair"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
     "--format=csv,noheader,nounits"], capture_output=True, text=True,
)
out["tmux_live"] = tmux.returncode == 0
out["gpu"] = gpu.stdout.strip() if gpu.returncode == 0 else None
print(json.dumps(out))
'''.replace("RUNS_JSON", repr(json.dumps(RUNS)))


def atomic_write(value: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)


def main() -> int:
    try:
        completed = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST, "python3", "-"],
            input=REMOTE_PROGRAM, capture_output=True, text=True,
            timeout=20, check=True,
        )
        payload = json.loads(completed.stdout)
    except Exception as error:
        try:
            payload = json.loads(OUTPUT.read_text())
        except (OSError, ValueError):
            payload = {}
        payload.update({
            "schema": "opencode-first-candidate-repair-dev16-live-v1",
            "poll_failed_unix": time.time(),
            "poll_error": f"{type(error).__name__}: {error}",
        })
        atomic_write(payload)
        return 1
    payload.pop("poll_error", None)
    payload.pop("poll_failed_unix", None)
    atomic_write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
