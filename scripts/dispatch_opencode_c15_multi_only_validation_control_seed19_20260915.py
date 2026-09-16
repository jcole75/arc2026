#!/usr/bin/env python3
"""Upload and queue the mixed-panel control behind the all-multi seed-19 treatment."""
from __future__ import annotations
import hashlib, json, shlex, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
KEY = "/home/jcole75/.ssh/tpu_key"
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1"
PREDECESSOR_UNIT = "arc-c15-alloc-multi-only-preserve12-s19.service"
UNIT = "arc-c15-alloc-challenge-s19"
LOCAL = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
REMOTE = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_only_validation_control_seed19_dispatch_20260915.json"
SSH = ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST]

def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()

def main() -> None:
    if RECEIPT.exists(): raise FileExistsError(RECEIPT)
    plan = json.loads((LOCAL / "PLAN.json").read_text())
    assert plan["run_id"] == RUN_ID and plan["seed"] == 20260919
    assert plan["predecessor"].endswith("/" + PREDECESSOR_ID)
    assert plan["task_count"] == 30 and plan["query_count"] == 43
    assert plan["query_labels_deployed"] is False and plan["query_outputs_on_remote"] is False
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=LOCAL, check=True)
    state = remote("systemctl", "--user", "show", PREDECESSOR_UNIT, "-p", "ActiveState", "--value")
    if state not in ("active", "inactive"): raise RuntimeError(f"unexpected predecessor state: {state}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE)
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError("remote unit already exists")
    remote("mkdir", "-p", REMOTE + "/bundle")
    subprocess.run(["rsync", "-a", "-e", f"ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8",
                    str(LOCAL) + "/", f"{HOST}:{REMOTE}/bundle/"], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote("systemd-run", "--user", "--unit=" + UNIT,
                      "--property=KillMode=control-group",
                      "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
                      REMOTE + "/bundle/scripts/run_opencode_fixed_run_budget.py",
                      "--bundle", REMOTE + "/bundle", "--run")
    runtime_max = remote("systemctl", "--user", "show", UNIT + ".service",
                         "-p", "RuntimeMaxUSec", "--value")
    if runtime_max != "infinity": raise RuntimeError(f"unsafe queue lifetime: {runtime_max}")
    receipt = {"schema": "opencode-c15-multi-only-validation-control-dispatch-v1",
               "status": "queued_behind_all_multi_seed19_not_started_not_scored",
               "dispatched_unix": time.time(), "run_id": RUN_ID,
               "predecessor_run_id": PREDECESSOR_ID, "predecessor_state_at_dispatch": state,
               "remote_unit": UNIT + ".service", "runtime_max": runtime_max,
               "dispatch": dispatch,
               "bundle_manifest_sha256": hashlib.sha256((LOCAL / "SHA256SUMS").read_bytes()).hexdigest(),
               "query_labels_deployed": False, "query_outputs_on_remote": False}
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
