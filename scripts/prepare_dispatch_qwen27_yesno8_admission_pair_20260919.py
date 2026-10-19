#!/usr/bin/env python3
"""Freeze and dispatch the fresh YES/NO admission treatment and matched control."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE = RUNS / "opencode_rlm27_quickconclusion_unmod6_freshcontrol_n30_c15_1200_seed32_20260919_v1_prepared/bundle"
SCREEN_ID = "qwen27_selfassess_yesno8_fresh30_seed33_20260919_v1"
SCREEN = ROOT / "eval_out" / SCREEN_ID / "screen/SUMMARY.json"
TREATMENT = "opencode_rlm27_quickconclusion_yesno8_admission_n30_c15_1200_seed32_20260919_v1"
CONTROL = "opencode_rlm27_quickconclusion_yesno8_matchedcontrol_n30_c15_1200_seed32_20260919_v1"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
RECEIPT = ROOT / "docs/experiments/qwen27_yesno8_admission_pair_dispatch_20260919.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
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


def freeze(role: str, run_id: str, order: list[str], predecessor: str) -> dict:
    destination = RUNS / f"{run_id}_prepared"
    if destination.exists():
        raise FileExistsError(destination)
    bundle = destination / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    shutil.copy2(ROOT / "scripts/run_opencode_fixed_run_budget.py", bundle / "scripts/run_opencode_fixed_run_budget.py")
    plan = json.loads((bundle / "PLAN.json").read_text())
    manifest = json.loads((bundle / "task_order_manifest.json").read_text())
    manifest.update({
        "task_ids": order,
        "order_role": ("yesno8_top12_plus_three_exploration" if role == "treatment"
                       else "matched_multi_test_first_control"),
        "order_seed": 20260933 if role == "treatment" else 20260932,
        "selection_rule": (
            "Eight-vote YES fraction descending with task-ID ties; top 12 plus three seeded random "
            "exploration tasks from ranks 16-30, then remaining YES order."
            if role == "treatment" else
            "Original third-panel multi-test-first stratified order; no self-assessment routing."
        ),
        "routing_screen_run_id": SCREEN_ID if role == "treatment" else None,
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    })
    write_json(bundle / "task_order_manifest.json", manifest)
    remote_run = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
    unit = f"arc-yesno8-admission-{role}-s32"
    plan.update({
        "run_id": run_id,
        "experiment": run_id,
        "title": f"Quick-conclusion step 6 · fresh yesno8 admission {role}",
        "remote_output": remote_run,
        "remote_bundle": remote_run + "/bundle",
        "container": unit,
        "predecessor": f"/lambda/nfs/east-3/arc2026-drm/runs/{predecessor}",
        "predecessor_success_marker": "TERMINAL",
        "task_ids": order,
        "task_order_manifest_sha256": sha(bundle / "task_order_manifest.json"),
        "max_unmodified_solver_steps": 6,
        "quick_conclusion_role": f"fresh_yesno8_admission_{role}",
        "purpose": "Prospectively test a cheap label-safe admission screen against matched multi-test-first ordering.",
        "comparison_scope": "Exact panel, model, prompt, seed, step-6 rescue and 1200-second OpenCode clock; task order differs.",
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "promotion_authorized": False,
        "fresh_leaderboard_eligible": False,
        "composite_pipeline_eligible": role == "treatment",
        "routing_screen_run_id": SCREEN_ID if role == "treatment" else None,
        "dispatch_status": "prepared_not_dispatched",
    })
    write_json(bundle / "PLAN.json", plan)
    rebuild_manifest(bundle)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    sys.path.insert(0, str(bundle / "scripts"))
    try:
        import run_opencode_fixed_run_budget
        run_opencode_fixed_run_budget.validate_bundle(bundle)
    finally:
        sys.path.pop(0)
        sys.modules.pop("run_opencode_fixed_run_budget", None)
    return {"role": role, "run_id": run_id, "unit": unit, "bundle": bundle,
            "remote_run": remote_run, "manifest_sha256": sha(bundle / "SHA256SUMS")}


def dispatch(arm: dict) -> str:
    unit = arm["unit"]
    remote_run = arm["remote_run"]
    if remote("systemctl", "--user", "show", unit + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError(f"remote unit already exists: {unit}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", remote_run])], timeout=15).returncode == 0:
        raise FileExistsError(remote_run)
    remote("mkdir", "-p", remote_run + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(arm["bundle"]) + "/", f"{HOST}:{remote_run}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(remote_run + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    return remote(
        "systemd-run", "--user", "--unit=" + unit, "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        remote_run + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", remote_run + "/bundle", "--run",
    )


def main() -> int:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    summary = json.loads(SCREEN.read_text())
    if summary.get("status") != "COMPLETE" or summary.get("valid_votes") != 240:
        raise RuntimeError("fresh eight-vote screen is not complete")
    fractions = {row["task_id"]: float(row["yes_fraction"]) for row in summary["tasks"]}
    ranked = sorted(fractions, key=lambda task_id: (-fractions[task_id], task_id))
    exploration_pool = ranked[15:]
    exploration = random.Random(20260933).sample(exploration_pool, 3)
    first = ranked[:12] + exploration
    treatment_order = first + [task_id for task_id in ranked if task_id not in first]
    source_manifest = json.loads((SOURCE / "task_order_manifest.json").read_text())
    control_order = source_manifest["task_ids"]
    if set(treatment_order) != set(control_order) or len(treatment_order) != 30:
        raise RuntimeError("treatment/control panel mismatch")
    treatment = freeze("treatment", TREATMENT, treatment_order, SCREEN_ID)
    control = freeze("control", CONTROL, control_order, TREATMENT)
    for arm in (treatment, control):
        arm["dispatch"] = dispatch(arm)
        arm["bundle"] = str(arm["bundle"])
    payload = {
        "schema": "qwen27-yesno8-admission-pair-dispatch-v1",
        "status": "treatment_running_control_queued",
        "routing_screen_run_id": SCREEN_ID,
        "routing_screen_startup_through_cleanup_seconds": (
            float((ROOT / f"eval_out/{SCREEN_ID}/CLEANUP_UNIX").read_text())
            - float((ROOT / f"eval_out/{SCREEN_ID}/STARTED_UNIX").read_text())
        ),
        "routing_screen_generation_seconds": summary["wall_seconds"],
        "first_wave": first,
        "exploitation_tasks": ranked[:12],
        "exploration_tasks": exploration,
        "query_labels_deployed": False,
        "arms": [treatment, control],
        "dispatched_unix": time.time(),
    }
    write_json(RECEIPT, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
