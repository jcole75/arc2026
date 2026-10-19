#!/usr/bin/env python3
"""Freeze and queue the matched 1,200-second task-cap full-public successor."""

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
SOURCE_ID = "opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v3"
RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v3"
UNIT = "arc-quickconclusion-full120-taskcap1200-s18-v3"
OBSERVER_UNIT = "arc-observe-quickconclusion-full120-taskcap1200-s18-v3"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
DESTINATION = RUNS / f"{RUN_ID}_prepared"
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_dispatch_v3_20260919.json"
PREREG = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_preregistration_v3_20260919.json"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]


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


def enable_task_cap_policy(bundle: Path) -> None:
    """Add only the frozen task-cap argv plumbing to the copied control policy."""
    path = bundle / "scripts/opencode_matched_eval_policy.py"
    source = path.read_text()
    old = '''def _rlm_argv() -> list[str]:
    """The current uncapped RLM reference policy used by the paired runner."""
    return [
        "--disable-runtime-recovery",
        "--disable-direct-candidates",
        "--rlm-training-context",
        "--no-task-timeout",
        "--stop-on-training-pass",
    ]
'''
    new = '''def _rlm_argv(plan: Mapping[str, object]) -> list[str]:
    """The frozen RLM reference policy with an optional total task cap."""
    result = [
        "--disable-runtime-recovery",
        "--disable-direct-candidates",
        "--rlm-training-context",
        "--no-task-timeout",
        "--stop-on-training-pass",
    ]
    task_budget = plan.get("per_task_budget_seconds")
    if task_budget is not None:
        result.extend(["--task-budget-seconds", str(float(task_budget))])
    return result
'''
    if source.count(old) != 1 or source.count('_rlm_argv())') != 1:
        raise RuntimeError("copied control policy no longer matches the frozen task-cap patch")
    path.write_text(source.replace(old, new).replace('_rlm_argv())', '_rlm_argv(plan))'))


def main() -> int:
    if DESTINATION.exists() or RECEIPT.exists() or PREREG.exists():
        raise FileExistsError("prepared bundle, dispatch receipt, or preregistration already exists")
    bundle = DESTINATION / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    enable_task_cap_policy(bundle)
    plan = json.loads((bundle / "PLAN.json").read_text())
    remote_run = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
    predecessor = f"/lambda/nfs/east-3/arc2026-drm/runs/{SOURCE_ID}"
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Quick-conclusion step 6 · full public120 · 1,200-second total task cap",
        "remote_output": remote_run,
        "remote_bundle": remote_run + "/bundle",
        "container": UNIT,
        "predecessor": predecessor,
        "per_task_budget_seconds": 1200.0,
        "frozen_public_seed": 20260918,
        "purpose": "Matched test of whether a 1,200-second total per-task cap improves full-public continuous-admission solves per hour.",
        "comparison_scope": "Same full public120 panel, order, model, prompt, seed, c15 and 3,600-second outer clock as the uncapped predecessor; only the total per-task cap changes.",
        "quick_conclusion_role": "full_public_multi_test_first_taskcap1200_treatment",
        "dispatch_status": "queued_behind_uncapped_control",
        "fresh_leaderboard_eligible": True,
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
        run_opencode_fixed_run_budget.validate_bundle(bundle)
        import run_rlm_vision_pair
        command = run_rlm_vision_pair.generation_command(
            plan, plan["arms"][0], Path(plan["remote_output"]) / "text", bundle
        )
    finally:
        sys.path.pop(0)
        for name in ("run_opencode_fixed_run_budget", "run_rlm_vision_pair", "opencode_matched_eval_policy"):
            sys.modules.pop(name, None)
    from prepare_dispatch_quickconclusion_full120_20260919 import assert_promoted_command
    assert_promoted_command(command, bundle, task_cap="1200.0")
    preregistration = {
        "schema": "opencode-quickconclusion-full120-taskcap-preregistration-v1",
        "status": "frozen_before_treatment_start",
        "control_run_id": SOURCE_ID,
        "treatment_run_id": RUN_ID,
        "single_changed_factor": "per_task_budget_seconds: null -> 1200",
        "rationale": "All 10 observed exact solves under the promoted quick-conclusion policy completed within 902 seconds; 1,200 seconds preserves those observations while recycling stalled slots.",
        "primary_metric": "exact top-2 outputs per startup-through-cleanup charged hour",
        "secondary_metric": "official task-averaged top-2 points and completed tasks",
        "promotion_gate": "Treatment must exceed control correct outputs per charged hour without lowering official points; otherwise reject the cap.",
        "query_labels_deployed": False,
        "bundle_manifest_sha256": sha(bundle / "SHA256SUMS"),
        "frozen_unix": time.time(),
    }
    write_json(PREREG, preregistration)

    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError(f"remote unit already exists: {UNIT}")
    if subprocess.run([*SSH, shlex.join(["test", "-e", remote_run])], timeout=15).returncode == 0:
        raise FileExistsError(remote_run)
    remote("mkdir", "-p", remote_run + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(bundle) + "/", f"{HOST}:{remote_run}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(remote_run + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + UNIT, "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        remote_run + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", remote_run + "/bundle", "--run",
    )
    payload = {
        "schema": "opencode-quickconclusion-full120-taskcap-dispatch-v2",
        "status": "queued_behind_uncapped_control",
        "run_id": RUN_ID,
        "unit": UNIT,
        "remote_run": remote_run,
        "predecessor": predecessor,
        "bundle": str(bundle),
        "bundle_manifest_sha256": sha(bundle / "SHA256SUMS"),
        "task_count": plan["task_count"],
        "query_count": plan["query_count"],
        "concurrency": plan["concurrency"],
        "outer_budget_seconds": plan["external_budget_seconds"],
        "per_task_budget_seconds": plan["per_task_budget_seconds"],
        "query_labels_deployed": False,
        "generation_command": command,
        "dispatch": dispatch,
        "dispatched_unix": time.time(),
    }
    write_json(RECEIPT, payload)
    subprocess.run([
        "systemd-run", "--user", "--unit=" + OBSERVER_UNIT,
        "--property=KillMode=control-group", "/usr/bin/python3", "-u",
        str(ROOT / "scripts/observe_opencode_prompt_ablation_20260913.py"),
        "--run-id", RUN_ID, "--unit", UNIT + ".service",
    ], check=True)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
