#!/usr/bin/env python3
"""Upload and queue the frozen quick-conclusion control/treatment pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
PREPARATION = ROOT / "docs/experiments/opencode_quick_conclusion_pair_preparation_20260919.json"
RECEIPT = ROOT / "docs/experiments/opencode_quick_conclusion_pair_dispatch_20260919.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def queue(row: dict) -> dict:
    run_id = row["run_id"]
    bundle = Path(row["bundle"])
    plan = json.loads((bundle / "PLAN.json").read_text())
    remote_run = f"{REMOTE_ROOT}/{run_id}"
    unit = plan["container"]
    if subprocess.run([*SSH, shlex.join(["test", "-e", remote_run])], timeout=15).returncode == 0:
        raise FileExistsError(remote_run)
    if remote("systemctl", "--user", "show", unit + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError(f"unit exists: {unit}")
    remote("mkdir", "-p", remote_run + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(bundle) + "/", f"{HOST}:{remote_run}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(remote_run + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + unit,
        "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        remote_run + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", remote_run + "/bundle", "--run",
    )
    observer = "arc-observe-" + unit.removeprefix("arc-")
    subprocess.run([
        "systemd-run", "--user", "--unit=" + observer,
        "--property=KillMode=control-group",
        str(ROOT / ".venv/bin/python"), "-u",
        str(ROOT / "scripts/observe_opencode_prompt_ablation_20260913.py"),
        "--run-id", run_id, "--unit", unit + ".service",
    ], check=True)
    return {
        "run_id": run_id,
        "role": row["role"],
        "unit": unit + ".service",
        "observer_unit": observer + ".service",
        "predecessor": row["predecessor"],
        "dispatch": dispatch,
    }


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    prep = json.loads(PREPARATION.read_text())
    if (prep.get("status") != "prepared_not_dispatched"
            or prep.get("query_labels_deployed") is not False
            or prep.get("execution_order") != [row["run_id"] for row in prep.get("runs", [])]
            or len(prep.get("runs", [])) != 2):
        raise RuntimeError("preparation contract changed")
    remote("test", "-f", f"{REMOTE_ROOT}/{prep['source_run_id']}/TERMINAL")
    dispatched = []
    for row in prep["runs"]:
        bundle = Path(row["bundle"])
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
        if sha(bundle / "SHA256SUMS") != row["manifest_sha256"]:
            raise RuntimeError("prepared manifest identity changed")
        dispatched.append(queue(row))
    payload = {
        "schema": "opencode-quick-conclusion-pair-dispatch-v1",
        "status": "queued_control_then_treatment_not_scored",
        "dispatched_unix": time.time(),
        "preparation_sha256": sha(PREPARATION),
        "runs": dispatched,
        "query_labels_deployed": False,
    }
    temporary = RECEIPT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(RECEIPT)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
