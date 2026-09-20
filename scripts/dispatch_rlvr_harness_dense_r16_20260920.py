#!/usr/bin/env python3
"""Upload and queue the smoke-gated harness-adaptation RL campaign."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "arc2_rlvr_harness_dense_r16_20260920"
UNIT = "arc-rlvr-harness-dense-r16-20260920"
OBSERVER = "arc-observe-rlvr-harness-dense-r16-20260920"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
REMOTE_ROOT = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
PREDECESSOR = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1"
)
MANIFEST_SHA256 = "163ae7f51e49f2086ae97b5631c4ee0f6c66150e7619baaa21fc93950e1aebc4"
SMOKE_GROUP = (
    "/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r15_20260919/"
    "work/campaign/group_001/GROUP.json"
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> int:
    receipt_path = ROOT / "docs/experiments/arc2_rlvr_harness_dense_r16_dispatch_20260920.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=BUNDLE, check=True)
    if sha(BUNDLE / "SHA256SUMS") != MANIFEST_SHA256:
        raise RuntimeError("frozen RL bundle manifest changed")
    if subprocess.run([*SSH, shlex.join(["test", "-d", PREDECESSOR])], timeout=15).returncode:
        raise FileNotFoundError("active predecessor directory is absent")
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError("remote campaign unit already exists")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE_ROOT])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE_ROOT)
    remote("mkdir", "-p", REMOTE_ROOT + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(BUNDLE) + "/", f"{HOST}:{REMOTE_ROOT}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE_ROOT + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + UNIT, "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/venv-lego/bin/python",
        "-u", REMOTE_ROOT + "/bundle/rlvr/orchestrate_rlvr_harness_adaptation_20260919.py",
        "--bundle", REMOTE_ROOT + "/bundle", "--root", REMOTE_ROOT + "/work",
        "--predecessor", PREDECESSOR,
        "--smoke-group", SMOKE_GROUP,
    )
    observer_dispatch = subprocess.check_output([
        "systemd-run", "--user", "--unit=" + OBSERVER, "--property=KillMode=control-group",
        "/usr/bin/python3", "-u", str(ROOT / "scripts/poll_rlvr_harness_adaptation_20260919.py"),
        "--run-id", RUN_ID,
    ], text=True).strip()
    receipt = {
        "schema": "arc2-rlvr-harness-dense-r16-dispatch-v1",
        "status": "dispatched_after_r15_update_1_oom",
        "run_id": RUN_ID,
        "unit": UNIT,
        "observer_unit": OBSERVER,
        "remote_root": REMOTE_ROOT,
        "predecessor": PREDECESSOR,
        "bundle": str(BUNDLE),
        "bundle_manifest_sha256": sha(BUNDLE / "SHA256SUMS"),
        "dispatch": dispatch,
        "observer_dispatch": observer_dispatch,
        "dispatched_unix": time.time(),
        "smoke_gate": "one verified dense-reward LoRA update before the fresh 12-update campaign",
        "query_labels_model_visible": False,
        "reused_smoke_group": SMOKE_GROUP,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
