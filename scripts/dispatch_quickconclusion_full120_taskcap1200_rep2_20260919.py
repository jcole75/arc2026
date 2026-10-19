#!/usr/bin/env python3
"""Dispatch the prepared task-cap replication after its terminal gate passes."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from pathlib import Path

import prepare_dispatch_quickconclusion_full120_taskcap_20260919 as capped


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1"
SOURCE_RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v4"
UNIT = "arc-quickconclusion-full120-taskcap1200-rep2-s18-v1"
OBSERVER_UNIT = "arc-observe-quickconclusion-full120-taskcap1200-rep2-s18-v1"
BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
GATE = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_terminal_gate_v4_20260919.json"
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_rep2_dispatch_v1_20260919.json"
REMOTE_RUN = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
SOURCE_REMOTE_RUN = f"/lambda/nfs/east-3/arc2026-drm/runs/{SOURCE_RUN_ID}"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
CONTROL_OUTPUTS_PER_HOUR = 2.997078444982512
CONTROL_OFFICIAL_TOP2_POINTS = 1.3333333333333333


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def validate_gate() -> dict[str, object]:
    gate = json.loads(GATE.read_text())
    required = {
        "source_run_id": SOURCE_RUN_ID,
        "status": "terminal_gate_passed",
        "score_sealed": True,
        "legitimacy_audit_passed": True,
        "query_labels_deployed": False,
    }
    for key, expected in required.items():
        if gate.get(key) != expected:
            raise RuntimeError(f"terminal gate mismatch for {key}: {gate.get(key)!r} != {expected!r}")
    charged = float(gate["startup_through_cleanup_seconds"])
    hits = int(gate["top2_exact_outputs"])
    rate = hits * 3600.0 / charged
    if abs(rate - float(gate["top2_exact_outputs_per_hour"])) > 1e-9:
        raise RuntimeError("terminal gate rate is internally inconsistent")
    if rate <= CONTROL_OUTPUTS_PER_HOUR:
        raise RuntimeError("source cap arm did not beat the uncapped charged output rate")
    if float(gate["official_top2_points"]) < CONTROL_OFFICIAL_TOP2_POINTS:
        raise RuntimeError("source cap arm regressed official task-averaged points")
    return gate


def main() -> int:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    gate = validate_gate()
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=BUNDLE, check=True)
    source_state = remote(
        "systemctl", "--user", "show",
        "arc-quickconclusion-full120-taskcap1200-s18-v4.service",
        "-p", "ActiveState", "--value",
    )
    if source_state == "active":
        raise RuntimeError("source run is still active despite the terminal gate receipt")
    if subprocess.run(
        [*SSH, shlex.join(["test", "-f", SOURCE_REMOTE_RUN + "/TERMINAL"])], timeout=15
    ).returncode != 0:
        raise RuntimeError("source remote TERMINAL marker is missing")
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError(f"remote unit already exists: {UNIT}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE_RUN])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE_RUN)

    remote("mkdir", "-p", REMOTE_RUN + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(BUNDLE) + "/", f"{HOST}:{REMOTE_RUN}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE_RUN + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + UNIT, "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        REMOTE_RUN + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", REMOTE_RUN + "/bundle", "--run",
    )
    receipt = {
        "schema": "opencode-quickconclusion-full120-taskcap-replication-dispatch-v1",
        "status": "dispatched_after_terminal_gate",
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "unit": UNIT,
        "remote_run": REMOTE_RUN,
        "bundle": str(BUNDLE),
        "bundle_manifest_sha256": capped.sha(BUNDLE / "SHA256SUMS"),
        "terminal_gate_sha256": capped.sha(GATE),
        "source_terminal_metrics": gate,
        "dispatch": dispatch,
        "dispatched_unix": time.time(),
        "query_labels_deployed": False,
    }
    capped.write_json(RECEIPT, receipt)
    subprocess.run([
        "systemd-run", "--user", "--unit=" + OBSERVER_UNIT,
        "--property=KillMode=control-group", "/usr/bin/python3", "-u",
        str(ROOT / "scripts/observe_opencode_prompt_ablation_20260913.py"),
        "--run-id", RUN_ID, "--unit", UNIT + ".service",
    ], check=True)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
