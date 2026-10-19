#!/usr/bin/env python3
"""Queue the exact control on the frozen quick-conclusion disjoint panel."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
TREATMENT_ID = "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1"
RUN_ID = "opencode_rlm27_quickconclusion_disjointcontrol_n30_c15_1200_seed31_20260919_v1"
SOURCE = RUNS / f"{TREATMENT_ID}_prepared/bundle"
CONTROL_SCRIPT = (
    RUNS / "opencode_rlm27_quickconclusion_control_n30_c15_1200_seed18_20260919_v1_prepared"
    / "bundle/scripts/eval_opencode_precommit_reconcile_arc2.py"
)
DESTINATION = RUNS / f"{RUN_ID}_prepared"
BUNDLE = DESTINATION / "bundle"
REMOTE_RUN = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
UNIT = "arc-quickconclusion-disjointcontrol-1200-s31"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_disjoint_control_dispatch_20260919.json"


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


def generated_command(bundle: Path, plan: dict) -> list[str]:
    module_path = bundle / "scripts/run_rlm_vision_pair.py"
    bundle_scripts = str(bundle / "scripts")
    sys.path.insert(0, bundle_scripts)
    for name in ("opencode_matched_eval_policy", "run_rlm_vision_pair"):
        sys.modules.pop(name, None)
    try:
        spec = importlib.util.spec_from_file_location("quickcontrol_runner", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("unable to load frozen runner")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(
            plan, plan["arms"][0], Path(plan["remote_output"]) / "text", Path(plan["remote_bundle"])
        )
    finally:
        sys.path.pop(0)
        for name in ("opencode_matched_eval_policy", "run_rlm_vision_pair"):
            sys.modules.pop(name, None)


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> int:
    if DESTINATION.exists() or RECEIPT.exists():
        raise FileExistsError("control bundle or receipt already exists")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    shutil.copytree(SOURCE, BUNDLE, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    shutil.copy2(CONTROL_SCRIPT, BUNDLE / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Default prompt control · task-disjoint stratified public30 confirmation",
        "remote_output": REMOTE_RUN,
        "remote_bundle": REMOTE_RUN + "/bundle",
        "container": UNIT,
        "predecessor": f"/lambda/nfs/east-3/arc2026-drm/runs/{TREATMENT_ID}",
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "source_run_id": TREATMENT_ID,
        "source_bundle": str(SOURCE),
        "quick_conclusion_role": "task_disjoint_control",
        "quick_conclusion_addendum": None,
        "quick_conclusion_addendum_sha256": None,
        "purpose": "Measure the prompt effect on the exact task-disjoint confirmation panel.",
        "comparison_scope": (
            "Exact panel, inference seed, model, concurrency, tools, context, rescue policy and clock "
            "as the preceding disjoint treatment; only the quick-conclusion addendum is removed."
        ),
        "dispatch_status": "prepared_not_dispatched",
    })
    atomic_json(BUNDLE / "PLAN.json", plan)
    rebuild_manifest(BUNDLE)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=BUNDLE, check=True)
    sys.path.insert(0, str(BUNDLE / "scripts"))
    try:
        from run_opencode_fixed_run_budget import validate_bundle
        validate_bundle(BUNDLE)
    finally:
        sys.path.pop(0)
        sys.modules.pop("run_opencode_fixed_run_budget", None)
    command = generated_command(BUNDLE, plan)
    if command[command.index("--concurrency") + 1] != "15" or "--stop-on-training-pass" not in command:
        raise RuntimeError("control execution policy changed")
    if sha(BUNDLE / "challenges.json") != plan["challenge_sha256"]:
        raise RuntimeError("control panel changed")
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
        "schema": "opencode-quickconclusion-disjoint-control-dispatch-v1",
        "status": "queued_after_disjoint_treatment",
        "run_id": RUN_ID,
        "unit": UNIT + ".service",
        "predecessor": TREATMENT_ID,
        "task_ids": plan["task_ids"],
        "task_count": plan["task_count"],
        "query_count": plan["query_count"],
        "challenge_sha256": plan["challenge_sha256"],
        "manifest_sha256": sha(BUNDLE / "SHA256SUMS"),
        "generation_argv": command,
        "query_labels_deployed": False,
        "dispatch": dispatch,
        "dispatched_unix": time.time(),
    }
    atomic_json(RECEIPT, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
