#!/usr/bin/env python3
"""Upload and queue the compact-guidance successor behind the live multi-query run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
KEY = "/home/jcole75/.ssh/tpu_key"
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
PREDECESSOR_UNIT = "arc-c15-alloc-multi-only-preserve12-s18.service"
UNIT = "arc-c15-multi-only-compact-skill-s18"
LOCAL = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
REMOTE = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_dispatch_20260915.json"
SSH = ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST]


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=45).strip()


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    plan = json.loads((LOCAL / "PLAN.json").read_text())
    assert plan["run_id"] == RUN_ID
    assert plan["predecessor"].endswith("/" + PREDECESSOR_ID)
    assert plan["source_run_id"] == PREDECESSOR_ID
    assert plan["compact_arc_skill"] is True
    assert plan["task_count"] == 30 and plan["query_count"] == 63
    assert plan["external_budget_seconds"] == 3600.0 and plan["concurrency"] == 15
    assert plan["query_labels_deployed"] is False and plan["query_outputs_on_remote"] is False
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=LOCAL, check=True)

    predecessor_state = remote(
        "systemctl", "--user", "show", PREDECESSOR_UNIT, "-p", "ActiveState", "--value"
    )
    if predecessor_state not in ("active", "inactive"):
        raise RuntimeError(f"unexpected predecessor state: {predecessor_state}")
    if predecessor_state == "inactive":
        subprocess.run(
            [*SSH, shlex.join(["test", "-f", plan["predecessor"] + "/TERMINAL"])],
            check=True,
            timeout=15,
        )
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(f"remote output already exists: {REMOTE}")
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError(f"remote unit already exists: {UNIT}")

    remote("mkdir", "-p", REMOTE + "/bundle")
    subprocess.run(
        [
            "rsync", "-a", "-e",
            f"ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8",
            str(LOCAL) + "/", f"{HOST}:{REMOTE}/bundle/",
        ],
        check=True,
        timeout=300,
    )
    remote("sh", "-c", f"cd {shlex.quote(REMOTE + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + UNIT,
        "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        REMOTE + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", REMOTE + "/bundle", "--run",
    )
    runtime_max = remote(
        "systemctl", "--user", "show", UNIT + ".service", "-p", "RuntimeMaxUSec", "--value"
    )
    if runtime_max != "infinity":
        raise RuntimeError(f"unsafe queue-inclusive lifetime: {runtime_max}")

    receipt = {
        "schema": "opencode-c15-multi-only-compact-skill-dispatch-v1",
        "status": "queued_behind_live_multi_only_source_not_started_not_scored",
        "dispatched_unix": time.time(),
        "run_id": RUN_ID,
        "predecessor_run_id": PREDECESSOR_ID,
        "predecessor_state_at_dispatch": predecessor_state,
        "remote_unit": UNIT + ".service",
        "runtime_max": runtime_max,
        "dispatch": dispatch,
        "bundle_manifest_sha256": hashlib.sha256((LOCAL / "SHA256SUMS").read_bytes()).hexdigest(),
        "compact_arc_skill_sha256": "c540c9b23ccb0ce7238cf875015ebfbb1a0879d536441e0fd1734dcf527b1571",
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
