#!/usr/bin/env python3
"""Freeze and queue a matched inline-training-prompt quick-conclusion pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE = RUNS / "opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2_prepared/bundle"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
CONTROL_ID = "opencode_rlm27_quickconclusion_inline_train_control_n30_c15_1200_seed18_20260919_v1"
TREATMENT_ID = "opencode_rlm27_quickconclusion_inline_train_treatment_n30_c15_1200_seed18_20260919_v1"
PREDECESSOR = "opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v3"
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_inline_training_pair_dispatch_20260919.json"
PREREG = ROOT / "docs/experiments/opencode_quickconclusion_inline_training_pair_preregistration_20260919.json"
ARMS = (
    ("control", CONTROL_ID, False, PREDECESSOR),
    ("treatment", TREATMENT_ID, True, CONTROL_ID),
)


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


def patch_frozen_runner(bundle: Path) -> None:
    """Teach the promoted historical command branch the new opt-in flag."""
    path = bundle / "scripts/run_rlm_vision_pair.py"
    source = path.read_text()
    old = '''        if plan.get("prune_unused_opencode_tools") is True:
            run.insert(run.index("--detailed-training-feedback"), "--prune-unused-opencode-tools")
        order_manifest = plan.get("job_order_manifest")
'''
    new = '''        if plan.get("prune_unused_opencode_tools") is True:
            run.insert(run.index("--detailed-training-feedback"), "--prune-unused-opencode-tools")
        inline_training = plan.get("rlm_inline_training_prompt", False)
        if type(inline_training) is not bool:
            raise ValueError("rlm_inline_training_prompt must be a boolean")
        if inline_training:
            run.insert(run.index("--detailed-training-feedback"), "--rlm-inline-training-prompt")
        order_manifest = plan.get("job_order_manifest")
'''
    if source.count(old) != 1:
        raise RuntimeError("frozen promoted command branch no longer matches inline patch")
    path.write_text(source.replace(old, new))


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def prepare(role: str, run_id: str, inline: bool, predecessor: str) -> tuple[Path, dict, list[str]]:
    destination = RUNS / f"{run_id}_prepared"
    if destination.exists():
        raise FileExistsError(destination)
    bundle = destination / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    for relative in (
        "scripts/eval_opencode_precommit_reconcile_arc2.py",
        "scripts/run_nvarc_opencode_fallback.py",
        "scripts/run_opencode_fixed_run_budget.py",
    ):
        shutil.copy2(ROOT / relative, bundle / relative)
    patch_frozen_runner(bundle)
    plan = json.loads((bundle / "PLAN.json").read_text())
    remote_run = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
    plan.update({
        "run_id": run_id,
        "experiment": run_id,
        "title": f"Quick-conclusion step 6 · inline compact training prompt {role}",
        "remote_output": remote_run,
        "remote_bundle": remote_run + "/bundle",
        "container": f"arc-qc-inline-train-{role}-s18",
        "predecessor": f"/lambda/nfs/east-3/arc2026-drm/runs/{predecessor}",
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "purpose": "Measure whether placing complete compact training pairs in the initial RLM root prompt removes unproductive discovery turns and increases exact outputs per charged hour.",
        "comparison_scope": "Matched public30 development pair; only rlm_inline_training_prompt differs.",
        "quick_conclusion_role": f"inline_training_prompt_{role}",
        "rlm_inline_training_prompt": inline,
        "dispatch_status": "queued",
        "promotion_authorized": False,
        "fresh_leaderboard_eligible": True,
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "public_eval_comparison": False,
        "public_eval_single_arm": True,
        "single_arm_command_reference": "matched_public_rlm_plus_compaction",
    })
    write_json(bundle / "PLAN.json", plan)
    rebuild_manifest(bundle)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    sys.path.insert(0, str(bundle / "scripts"))
    try:
        import run_opencode_fixed_run_budget
        import run_rlm_vision_pair
        run_opencode_fixed_run_budget.validate_bundle(bundle)
        command = run_rlm_vision_pair.generation_command(
            plan, plan["arms"][0], Path(plan["remote_output"]) / "text", bundle
        )
    finally:
        sys.path.pop(0)
        for name in ("run_opencode_fixed_run_budget", "run_rlm_vision_pair", "opencode_matched_eval_policy"):
            sys.modules.pop(name, None)
    return bundle, plan, command


def dispatch(bundle: Path, plan: dict) -> dict:
    run_id = plan["run_id"]
    unit = plan["container"]
    observer = "arc-observe-" + unit.removeprefix("arc-")
    remote_run = plan["remote_output"]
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
    remote(
        "systemd-run", "--user", "--unit=" + unit, "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        remote_run + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", remote_run + "/bundle", "--run",
    )
    subprocess.run([
        "systemd-run", "--user", "--unit=" + observer,
        "--property=KillMode=control-group", "/usr/bin/python3", "-u",
        str(ROOT / "scripts/observe_opencode_prompt_ablation_20260913.py"),
        "--run-id", run_id, "--unit", unit + ".service",
    ], check=True)
    return {"run_id": run_id, "unit": unit, "observer_unit": observer,
            "remote_run": remote_run, "bundle_manifest_sha256": sha(bundle / "SHA256SUMS")}


def main() -> int:
    if RECEIPT.exists() or PREREG.exists():
        raise FileExistsError("pair receipt or preregistration already exists")
    prepared = [prepare(*arm) for arm in ARMS]
    control_command = prepared[0][2]
    treatment_command = prepared[1][2]
    # Rebuild the treatment command against the control paths so the sole argv
    # delta can be checked exactly rather than normalized heuristically.
    treatment_plan = dict(prepared[1][1], remote_output=prepared[0][1]["remote_output"])
    sys.path.insert(0, str(prepared[0][0] / "scripts"))
    try:
        import run_rlm_vision_pair
        comparable_treatment = run_rlm_vision_pair.generation_command(
            treatment_plan, treatment_plan["arms"][0],
            Path(treatment_plan["remote_output"]) / "text", prepared[0][0],
        )
    finally:
        sys.path.pop(0)
        for name in ("run_rlm_vision_pair", "opencode_matched_eval_policy"):
            sys.modules.pop(name, None)
    if comparable_treatment.count("--rlm-inline-training-prompt") != 1:
        raise RuntimeError("inline treatment flag is missing or duplicated")
    reduced = comparable_treatment.copy()
    reduced.remove("--rlm-inline-training-prompt")
    if reduced != control_command:
        raise RuntimeError("inline prompt is not the sole matched command difference")
    from prepare_dispatch_quickconclusion_full120_20260919 import assert_promoted_command
    assert_promoted_command(control_command, prepared[0][0], task_cap=None)
    prereg = {
        "schema": "opencode-quickconclusion-inline-training-pair-preregistration-v1",
        "status": "frozen_before_both_arms",
        "control_run_id": CONTROL_ID,
        "treatment_run_id": TREATMENT_ID,
        "single_changed_factor": "rlm_inline_training_prompt: false -> true",
        "primary_metric": "exact top-2 outputs per startup-through-cleanup charged hour",
        "secondary_metrics": ["official task-averaged points", "completed tasks", "time to first solver write", "root turns before first solver write", "tokens per completed task"],
        "promotion_gate": "Treatment must improve outputs/hour without lowering official points, then replicate on a task-disjoint panel.",
        "query_labels_deployed": False,
        "frozen_unix": time.time(),
    }
    write_json(PREREG, prereg)
    dispatched = [dispatch(bundle, plan) for bundle, plan, _command in prepared]
    payload = {**prereg, "status": "queued_behind_full120_taskcap_pair", "runs": dispatched,
               "control_generation_command": control_command,
               "treatment_generation_command": treatment_command,
               "dispatched_unix": time.time()}
    write_json(RECEIPT, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
