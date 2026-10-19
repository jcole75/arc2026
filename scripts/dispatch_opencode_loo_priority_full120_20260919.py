#!/usr/bin/env python3
"""Dispatch the frozen capped or uncapped LOO-priority successor."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1"
SOURCE_REMOTE = f"/lambda/nfs/east-3/arc2026-drm/runs/{SOURCE_RUN_ID}"
DECISION = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_rep2_terminal_decision_v1_20260919.json"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
VARIANTS = {
    "capped": {
        "run_id": "opencode_rlm27_loo_priority_full120_taskcap1200_c15_3600_seed18_20260919_v1",
        "unit": "arc-loo-priority-full120-cap1200-s18-v1",
        "manifest_sha256": "7bfcb5f39051f29f299ffacb973be765d593d0152d2a04f8d5411093fbb677f6",
    },
    "uncapped": {
        "run_id": "opencode_rlm27_loo_priority_full120_uncapped_c15_3600_seed18_20260919_v1",
        "unit": "arc-loo-priority-full120-uncapped-s18-v1",
        "manifest_sha256": "ce9750c5debdaa431c27a893ecc7f8a2c1bb9b5ab50abbcb52c3765e379f8481",
    },
}


def local_watcher_commands(run_id: str, variant: str, unit: str, observer: str) -> list[list[str]]:
    """Return the observer and terminal-sealer commands for a dispatched run."""
    finalizer = "arc-finalize-" + unit.removeprefix("arc-")
    return [
        [
            "systemd-run", "--user", "--unit=" + observer,
            "--property=KillMode=control-group", "/usr/bin/python3", "-u",
            str(ROOT / "scripts/observe_opencode_prompt_ablation_20260913.py"),
            "--run-id", run_id, "--unit", unit + ".service",
        ],
        [
            "systemd-run", "--user", "--unit=" + finalizer,
            "--property=KillMode=control-group", "/usr/bin/python3", "-u",
            str(ROOT / "scripts/finalize_opencode_loo_priority_run_20260919.py"),
            "--run-id", run_id, "--variant", variant, "--wait",
        ],
    ]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    args = parser.parse_args()
    config = VARIANTS[args.variant]
    decision = json.loads(DECISION.read_text())
    if (decision.get("status") != "terminal_decision_sealed"
            or decision.get("source_run_id") != SOURCE_RUN_ID
            or decision.get("selected_variant") != args.variant
            or decision.get("query_labels_deployed") is not False
            or decision.get("legitimacy_audit_passed") is not True):
        raise RuntimeError("terminal decision does not authorize this successor variant")

    run_id = config["run_id"]
    unit = config["unit"]
    observer = "arc-observe-" + unit.removeprefix("arc-")
    finalizer = "arc-finalize-" + unit.removeprefix("arc-")
    bundle = Path("/media/jcole75/8T/arc2026-runs") / f"{run_id}_prepared/bundle"
    remote_run = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
    receipt_path = ROOT / f"docs/experiments/{run_id}_dispatch.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    if sha(bundle / "SHA256SUMS") != config["manifest_sha256"]:
        raise RuntimeError("prepared bundle manifest differs from frozen dispatch configuration")
    if subprocess.run([*SSH, shlex.join(["test", "-f", SOURCE_REMOTE + "/TERMINAL"])], timeout=15).returncode:
        raise RuntimeError("source replication remote TERMINAL marker is missing")
    if remote("systemctl", "--user", "show", unit + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError(f"remote unit already exists: {unit}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", remote_run])], timeout=15).returncode == 0:
        raise FileExistsError(remote_run)
    remote("mkdir", "-p", remote_run + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(bundle) + "/", f"{HOST}:{remote_run}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(remote_run + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + unit, "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        remote_run + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", remote_run + "/bundle", "--run",
    )
    receipt = {
        "schema": "opencode-loo-priority-full120-dispatch-v1",
        "status": "dispatched_after_replication_terminal_decision",
        "variant": args.variant,
        "run_id": run_id,
        "source_run_id": SOURCE_RUN_ID,
        "unit": unit,
        "observer_unit": observer,
        "finalizer_unit": finalizer,
        "remote_run": remote_run,
        "bundle": str(bundle),
        "bundle_manifest_sha256": sha(bundle / "SHA256SUMS"),
        "terminal_decision_sha256": sha(DECISION),
        "dispatch": dispatch,
        "dispatched_unix": time.time(),
        "query_labels_deployed": False,
        "heldout_training_labels_deployed_for_screen": True,
    }
    temporary = receipt_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    temporary.replace(receipt_path)
    watcher_dispatch = []
    for command in local_watcher_commands(run_id, args.variant, unit, observer):
        result = subprocess.run(command, check=True, text=True, capture_output=True)
        watcher_dispatch.append(result.stdout.strip())
    receipt["watcher_dispatch"] = watcher_dispatch
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    temporary.replace(receipt_path)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
