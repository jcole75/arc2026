#!/usr/bin/env python3
"""Queue the frozen final-panel output-utility screen behind its control."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "qwen27_selfassess_yesno8_outpututility_final30_seed34_20260919_v1"
UNIT = "arc-qwen27-yesno8-outpututility-final30-s34"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared" / "bundle"
REMOTE = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
RECEIPT = ROOT / "docs/experiments/qwen27_yesno8_outpututility_final30_dispatch_20260919.json"


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> int:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError(f"remote unit already exists: {UNIT}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE)
    remote("mkdir", "-p", REMOTE + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(BUNDLE) + "/", f"{HOST}:{REMOTE}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    command = remote(
        "systemd-run", "--user", "--unit=" + UNIT, "--property=KillMode=control-group",
        "/usr/bin/bash", REMOTE + "/bundle/serve_gh200_qwen27_yesno8_outpututility_final30_20260919.sh",
    )
    payload = {
        "schema": "qwen27-yesno8-outpututility-final30-dispatch-v1",
        "status": "queued_behind_finalcontrol",
        "run_id": RUN_ID,
        "unit": UNIT,
        "remote_run": REMOTE,
        "dispatch": command,
        "dispatched_unix": time.time(),
    }
    temporary = RECEIPT.with_suffix(RECEIPT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(RECEIPT)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
