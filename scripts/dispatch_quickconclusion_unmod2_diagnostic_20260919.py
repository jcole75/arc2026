#!/usr/bin/env python3
"""Freeze and dispatch the quick-conclusion max-unmodified-steps=2 diagnostic."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_ID = "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
RUN_ID = "opencode_rlm27_quickconclusion_unmod2_diagnostic_n30_c15_1200_seed31_20260919_v2"
DESTINATION = RUNS / f"{RUN_ID}_prepared"
BUNDLE = DESTINATION / "bundle"
REMOTE_RUN = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
UNIT = "arc-quickconclusion-unmod2-diagnostic-1200-s31-v2"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_unmod2_diagnostic_v2_dispatch_20260919.json"
PREDECESSOR = "/lambda/nfs/east-3/arc2026-drm/runs/qwen27_public30_router_k4_20260919_v2_server"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rebuild_manifest(bundle: Path) -> None:
    (bundle / "SHA256SUMS").unlink(missing_ok=True)
    files = sorted(
        path for path in bundle.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo")
    )
    (bundle / "SHA256SUMS").write_text("".join(
        f"{sha(path)}  {path.relative_to(bundle)}\n" for path in files
    ))


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> int:
    if DESTINATION.exists() or RECEIPT.exists():
        raise FileExistsError("diagnostic bundle or receipt already exists")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    shutil.copytree(SOURCE, BUNDLE, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    shutil.copy2(ROOT / "scripts/run_opencode_fixed_run_budget.py", BUNDLE / "scripts/run_opencode_fixed_run_budget.py")
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Quick-conclusion prompt + early rescue after 2 unmodified steps · diagnostic",
        "remote_output": REMOTE_RUN,
        "remote_bundle": REMOTE_RUN + "/bundle",
        "container": UNIT,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "max_unmodified_solver_steps": 2,
        "quick_conclusion_role": "scored_panel_early_rescue_diagnostic",
        "purpose": "Measure whether earlier rescue admission improves score per hour with the compact prompt.",
        "comparison_scope": "Same scored disjoint panel and clock as source; only max_unmodified_solver_steps changes from 6 to 2.",
        "promotion_authorized": False,
        "fresh_leaderboard_eligible": False,
        "diagnostic_reuses_scored_panel": True,
        "dispatch_status": "prepared_not_dispatched",
    })
    atomic_json(BUNDLE / "PLAN.json", plan)
    rebuild_manifest(BUNDLE)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=BUNDLE, check=True)
    sys.path.insert(0, str(BUNDLE / "scripts"))
    try:
        sys.modules.pop("run_opencode_fixed_run_budget", None)
        module = importlib.import_module("run_opencode_fixed_run_budget")
        module.validate_bundle(BUNDLE)
    finally:
        sys.path.pop(0)
        sys.modules.pop("run_opencode_fixed_run_budget", None)
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError("remote unit already exists")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE_RUN])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE_RUN)
    remote("mkdir", "-p", REMOTE_RUN + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(BUNDLE) + "/", f"{HOST}:{REMOTE_RUN}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE_RUN + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + UNIT,
        "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        REMOTE_RUN + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", REMOTE_RUN + "/bundle", "--run",
    )
    payload = {
        "schema": "opencode-quickconclusion-unmod2-diagnostic-dispatch-v1",
        "status": "dispatched",
        "run_id": RUN_ID,
        "unit": UNIT + ".service",
        "source_run_id": SOURCE_ID,
        "changed_field": {"max_unmodified_solver_steps": {"from": 6, "to": 2}},
        "task_count": plan["task_count"],
        "query_count": plan["query_count"],
        "challenge_sha256": plan["challenge_sha256"],
        "manifest_sha256": sha(BUNDLE / "SHA256SUMS"),
        "query_labels_deployed": False,
        "fresh_leaderboard_eligible": False,
        "dispatch": dispatch,
        "dispatched_unix": time.time(),
    }
    atomic_json(RECEIPT, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
