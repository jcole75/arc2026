#!/usr/bin/env python3
"""Mirror label-free progress for the active GH200 RLVR matched pair.

This deliberately reads only process state and generation records.  It never
opens ARC solutions and cannot score the run before both arms terminate.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
REMOTE_ROOT = (
    "/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/"
    "native_r9_update2_dev8_pair"
)
OUTPUT = ROOT / "eval_out/arc2_rlvr_update2_dev8_pair_20260919/LIVE_STATUS.json"


REMOTE_PROGRAM = r'''
import json, pathlib, subprocess, time
root = pathlib.Path(REMOTE_ROOT)
out = {
    "schema": "arc2-rlvr-update2-dev8-live-v1",
    "observed_unix": time.time(),
    "result_exists": (root / "RESULT.json").exists(),
}
for arm in ("base", "update2"):
    path = root / arm / "records.json"
    try:
        payload = json.loads(path.read_text())
    except Exception:
        payload = {}
    records = payload.get("records", []) if isinstance(payload, dict) else []
    merge = payload.get("merge_stats", {}) if isinstance(payload, dict) else {}
    out[arm] = {
        "record_count": len(records),
        "records_used": merge.get("records_used"),
        "training_verified": sum(bool(row.get("training_verified")) for row in records),
        "task_ids": [row.get("task_id") for row in records],
    }
tmux = subprocess.run(
    ["tmux", "has-session", "-t", "arc2_rlvr_update2_eval"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
     "--format=csv,noheader,nounits"], capture_output=True, text=True,
)
out["tmux_live"] = tmux.returncode == 0
out["gpu"] = gpu.stdout.strip() if gpu.returncode == 0 else None
print(json.dumps(out))
'''.replace("REMOTE_ROOT", repr(REMOTE_ROOT))


def atomic_write(value: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)


def main() -> int:
    try:
        completed = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
             HOST, "python3", "-"],
            input=REMOTE_PROGRAM, capture_output=True, text=True,
            timeout=20, check=True,
        )
        payload = json.loads(completed.stdout)
    except Exception as error:
        previous = {}
        try:
            previous = json.loads(OUTPUT.read_text())
        except (OSError, ValueError):
            pass
        payload = {
            **previous,
            "schema": "arc2-rlvr-update2-dev8-live-v1",
            "poll_failed_unix": time.time(),
            "poll_error": f"{type(error).__name__}: {error}",
        }
        atomic_write(payload)
        return 1
    payload.pop("poll_error", None)
    payload.pop("poll_failed_unix", None)
    atomic_write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
