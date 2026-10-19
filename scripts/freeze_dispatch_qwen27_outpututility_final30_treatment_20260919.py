#!/usr/bin/env python3
"""Wait for the final screen, freeze its utility order, and dispatch treatment."""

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
SCREEN_ID = "qwen27_selfassess_yesno8_outpututility_final30_seed34_20260919_v1"
SCREEN_ROOT = ROOT / "eval_out" / SCREEN_ID
SOURCE = RUNS / "opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2_prepared/bundle"
RUN_ID = "opencode_rlm27_quickconclusion_outpututility_final30_n30_c15_1200_seed18_20260919_v1"
UNIT = "arc-quickconclusion-outpututility-final30-s18"
OBSERVER_UNIT = "arc-observe-quickconclusion-outpututility-final30-s18"
DESTINATION = RUNS / f"{RUN_ID}_prepared"
RECEIPT = ROOT / "docs/experiments/qwen27_outpututility_final30_treatment_dispatch_20260919.json"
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


def main() -> int:
    while not (SCREEN_ROOT / "OBSERVER_TERMINAL.json").exists():
        if (SCREEN_ROOT / "FAILED").exists():
            raise RuntimeError("final output-utility screen failed")
        time.sleep(15)
    summary = json.loads((SCREEN_ROOT / "screen/SUMMARY.json").read_text())
    if summary.get("status") != "COMPLETE" or summary.get("valid_votes") != 240:
        raise RuntimeError("final output-utility screen is incomplete")
    if DESTINATION.exists() or RECEIPT.exists():
        raise FileExistsError("prepared treatment or receipt already exists")
    bundle = DESTINATION / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    challenges = json.loads((bundle / "challenges.json").read_text())
    votes = {row["task_id"]: row for row in summary["tasks"]}
    if set(votes) != set(challenges):
        raise RuntimeError("screen and final control task IDs differ")
    ranked = sorted(
        challenges,
        key=lambda task_id: (
            -(float(votes[task_id]["yes_fraction"]) * len(challenges[task_id]["test"])),
            -float(votes[task_id]["yes_fraction"]),
            task_id,
        ),
    )
    exploration = random.Random(20260934).sample(ranked[15:], 3)
    first_wave = ranked[:12] + exploration
    order = first_wave + [task_id for task_id in ranked if task_id not in first_wave]
    manifest = json.loads((bundle / "task_order_manifest.json").read_text())
    manifest.update({
        "task_ids": order,
        "order_role": "yesno8_output_utility_top12_plus_three_exploration",
        "order_seed": 20260934,
        "selection_rule": (
            "YES fraction times visible query count descending, then YES fraction and task ID; "
            "top 12 plus three seed-20260934 exploration tasks from ranks 16-30."
        ),
        "routing_screen_run_id": SCREEN_ID,
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    })
    write_json(bundle / "task_order_manifest.json", manifest)
    plan = json.loads((bundle / "PLAN.json").read_text())
    remote_run = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Quick-conclusion step 6 · final public30 output-utility treatment",
        "remote_output": remote_run,
        "remote_bundle": remote_run + "/bundle",
        "container": UNIT,
        "predecessor": f"/lambda/nfs/east-3/arc2026-drm/runs/{SCREEN_ID}",
        "task_ids": order,
        "task_order_manifest_sha256": sha(bundle / "task_order_manifest.json"),
        "order_role": manifest["order_role"],
        "order_seed": 20260934,
        "purpose": "Prospectively test output-utility-weighted label-safe admission on the exact final public30 panel.",
        "comparison_scope": "Exact panel, model, prompt, seed, step-6 policy, concurrency and 1200-second clock as final multi-test-first control; task order differs.",
        "quick_conclusion_role": "final_panel_output_utility_treatment",
        "routing_screen_run_id": SCREEN_ID,
        "routing_utility": "yes_fraction_times_visible_query_count",
        "dispatch_status": "prepared_not_dispatched",
        "promotion_authorized": False,
        "fresh_leaderboard_eligible": False,
        "composite_pipeline_eligible": True,
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "source_bundle": str(SOURCE),
        "source_run_id": "opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2",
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
        "schema": "qwen27-outpututility-final30-treatment-dispatch-v1",
        "status": "dispatched_behind_screen",
        "run_id": RUN_ID,
        "unit": UNIT,
        "remote_run": remote_run,
        "bundle": str(bundle),
        "bundle_manifest_sha256": sha(bundle / "SHA256SUMS"),
        "routing_screen_run_id": SCREEN_ID,
        "first_wave": first_wave,
        "exploitation_tasks": ranked[:12],
        "exploration_tasks": exploration,
        "first_wave_query_opportunities": sum(len(challenges[task_id]["test"]) for task_id in first_wave),
        "query_labels_deployed": False,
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
