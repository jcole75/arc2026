#!/usr/bin/env python3
"""Upload and start corrected v5 against the stopped warmed v4 container."""
from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
KEY = "/home/jcole75/.ssh/tpu_key"
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v5"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v4"
PREDECESSOR_UNIT = "arc-second-guess-diff-30min-s20-v4.service"
UNIT = "arc-second-guess-diff-30min-s20-v5"
LOCAL = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
REMOTE = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
PREDECESSOR = f"/lambda/nfs/east-3/arc2026-drm/runs/{PREDECESSOR_ID}"
RECEIPT = ROOT / "docs/experiments/opencode_second_guess_diff_30min_v5_dispatch_20260915.json"
SSH = ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST]


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    plan = json.loads((LOCAL / "PLAN.json").read_text())
    assert plan["run_id"] == RUN_ID and plan["predecessor"].endswith("/" + PREDECESSOR_ID)
    assert plan["task_count"] == 30 and plan["query_count"] == 63 and plan["concurrency"] == 15
    assert plan["external_budget_seconds"] == 1800.0 and plan["second_guess_solver_diff"] is True
    assert plan["protocol_revision"] == "gpt6-pro-source-audit-v5-compatible-warm-server"
    assert plan["keep_server_running_after_run"] is True
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=LOCAL, check=True)
    state = remote("systemctl", "--user", "show", PREDECESSOR_UNIT, "-p", "ActiveState", "--value")
    if state not in ("failed", "inactive"):
        raise RuntimeError(f"predecessor is not terminal: {state}")
    remote("test", "-f", PREDECESSOR + "/TERMINAL")
    container_state = remote("sudo", "docker", "inspect", "-f", "{{.State.Status}}", plan["container"])
    if container_state != "exited":
        raise RuntimeError(f"warmed container is not safely stopped: {container_state}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE)
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError("remote unit exists")
    remote("mkdir", "-p", REMOTE + "/bundle")
    subprocess.run(["rsync", "-a", "-e", f"ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8",
        str(LOCAL) + "/", f"{HOST}:{REMOTE}/bundle/"], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote("systemd-run", "--user", "--unit=" + UNIT, "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        REMOTE + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", REMOTE + "/bundle", "--run")
    runtime = remote("systemctl", "--user", "show", UNIT + ".service", "-p", "RuntimeMaxUSec", "--value")
    if runtime != "infinity":
        raise RuntimeError(f"unsafe queue lifetime: {runtime}")
    receipt = {
        "schema": "opencode-second-guess-diff-30min-dispatch-v5",
        "status": "dispatched_after_invalid_v4_terminal",
        "dispatched_unix": time.time(), "run_id": RUN_ID,
        "predecessor_run_id": PREDECESSOR_ID,
        "predecessor_state_at_dispatch": state,
        "warmed_container_state_at_dispatch": container_state,
        "remote_unit": UNIT + ".service", "runtime_max": runtime,
        "dispatch": dispatch,
        "bundle_manifest_sha256": hashlib.sha256((LOCAL / "SHA256SUMS").read_bytes()).hexdigest(),
        "query_labels_deployed": False, "query_outputs_on_remote": False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
