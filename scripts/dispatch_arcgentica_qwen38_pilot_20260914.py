#!/usr/bin/env python3
"""Stage and queue the Arcgentica/Qwen3.8 pilot after the compaction pair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
KEY = "/home/jcole75/.ssh/tpu_key"
SSH = ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", HOST]
RUN_ID = "arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v3"
BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared" / "bundle"
REMOTE = f"/tmp/{RUN_ID}"
PREDECESSOR_UNIT = "arc-c15-matched-compaction-seed20260910-20260914.service"
PREDECESSOR_TERMINAL = "/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1/TERMINAL"
WATCHER = "arcgentica-qwen38-after-compaction-v3"
ACTUAL = "arcgentica-qwen38-pilot-v3"


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    if (
        plan.get("run_id") != RUN_ID
        or plan.get("status") != "prepared_not_dispatched_or_scored"
        or plan.get("query_labels_deployed") is not False
        or plan.get("external_budget_seconds") != 3600
        or plan.get("task_count") != 6
    ):
        raise ValueError("frozen Arcgentica plan changed")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=BUNDLE, check=True)
    for unit in (WATCHER + ".service", ACTUAL + ".service"):
        if remote("systemctl", "--user", "show", unit, "-p", "LoadState", "--value") != "not-found":
            raise RuntimeError(f"remote unit already exists: {unit}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE])], timeout=15).returncode == 0:
        raise FileExistsError(f"remote path already exists: {REMOTE}")
    remote("mkdir", "-p", REMOTE)
    subprocess.run(
        ["rsync", "-a", "-e", f"ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8", str(BUNDLE) + "/", f"{HOST}:{REMOTE}/"],
        check=True,
        timeout=300,
    )
    remote("sh", "-c", f"cd {shlex.quote(REMOTE)} && sha256sum -c --quiet SHA256SUMS")
    watcher_script = (
        "set -e; "
        f"while [ \"$(systemctl --user show {shlex.quote(PREDECESSOR_UNIT)} -p ActiveState --value)\" = active ]; do sleep 15; done; "
        f"test -f {shlex.quote(PREDECESSOR_TERMINAL)}; "
        "test -z \"$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')\"; "
        f"systemd-run --user --unit={shlex.quote(ACTUAL)} --property=KillMode=control-group "
        f"timeout --foreground --signal=TERM --kill-after=30s 3600s {shlex.quote(REMOTE + '/run_remote.sh')}"
    )
    dispatch = remote(
        "systemd-run",
        "--user",
        "--unit=" + WATCHER,
        "--property=KillMode=control-group",
        "bash",
        "-lc",
        watcher_script,
    )
    receipt = {
        "schema": "arcgentica-qwen38-pilot-dispatch-v3",
        "status": "queued_after_compaction_pair",
        "run_id": RUN_ID,
        "watcher_unit": WATCHER + ".service",
        "actual_unit": ACTUAL + ".service",
        "remote_bundle": REMOTE,
        "manifest_sha256": hashlib.sha256((BUNDLE / "SHA256SUMS").read_bytes()).hexdigest(),
        "dispatch": dispatch,
    }
    target = ROOT / "docs" / "experiments" / "arcgentica_qwen38_pilot_dispatch_20260914.json"
    target.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
