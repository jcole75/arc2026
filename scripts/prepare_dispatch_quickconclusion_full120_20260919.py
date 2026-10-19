#!/usr/bin/env python3
"""Freeze and dispatch a one-hour full-public quick-conclusion throughput run."""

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
RUN_ID = "opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v3"
UNIT = "arc-quickconclusion-full120-3600-s18-v3"
OBSERVER_UNIT = "arc-observe-quickconclusion-full120-3600-s18-v3"
SOURCE = RUNS / "opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2_prepared/bundle"
CHALLENGES = ROOT / "data/arc-agi-2_evaluation_challenges.json"
DESTINATION = RUNS / f"{RUN_ID}_prepared"
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_full120_dispatch_v3_20260919.json"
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


def assert_promoted_command(command: list[str], bundle: Path, *, task_cap: str | None) -> None:
    required = {
        "--solver-tool-first": None,
        "--max-unmodified-solver-steps": "6",
        "--no-write-rescue-timeout": "inf",
        "--no-write-rescue-variant": "xhigh",
        "--no-write-rescue-max-steps": "0",
        "--no-write-rescue-disable-thinking": None,
        "--autonomous-artifact-contract": None,
        "--job-order": "explicit",
        "--job-order-manifest": str(bundle / "task_order_manifest.json"),
    }
    for flag, expected in required.items():
        if command.count(flag) != 1:
            raise RuntimeError(f"expected exactly one {flag} in frozen command: {command}")
        if expected is not None and command[command.index(flag) + 1] != expected:
            raise RuntimeError(f"unexpected {flag} value in frozen command: {command}")
    if task_cap is None:
        if "--task-budget-seconds" in command:
            raise RuntimeError(f"uncapped control unexpectedly has a task cap: {command}")
    elif command.count("--task-budget-seconds") != 1 or command[command.index("--task-budget-seconds") + 1] != task_cap:
        raise RuntimeError(f"treatment does not carry task cap {task_cap}: {command}")


def main() -> int:
    if DESTINATION.exists() or RECEIPT.exists():
        raise FileExistsError("prepared bundle or receipt already exists")
    bundle = DESTINATION / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    shutil.copy2(CHALLENGES, bundle / "challenges.json")
    shutil.copy2(ROOT / "scripts/run_opencode_fixed_run_budget.py", bundle / "scripts/run_opencode_fixed_run_budget.py")
    challenges = json.loads((bundle / "challenges.json").read_text())
    order = sorted(challenges, key=lambda task_id: (-len(challenges[task_id]["test"]), task_id))
    query_count = sum(len(task["test"]) for task in challenges.values())
    if len(challenges) != 120 or query_count != 172:
        raise RuntimeError(f"expected full public 120-task/172-output panel, got {len(challenges)}/{query_count}")
    baseline = {
        task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
        for task_id, task in challenges.items()
    }
    write_json(bundle / "empty_baseline.json", baseline)
    manifest = {
        "schema": "opencode-label-free-explicit-job-order-v1",
        "challenges_sha256": sha(bundle / "challenges.json"),
        "task_ids": order,
        "order_role": "full_public_multi_test_first_stable_task_id",
        "order_seed": 20260918,
        "selection_rule": "All tasks, ordered by visible test count descending then task ID.",
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    }
    write_json(bundle / "task_order_manifest.json", manifest)
    plan = json.loads((bundle / "PLAN.json").read_text())
    remote_run = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Quick-conclusion step 6 · full public120 continuous admission · one hour",
        "remote_output": remote_run,
        "remote_bundle": remote_run + "/bundle",
        "container": UNIT,
        "predecessor": (
            "/lambda/nfs/east-3/arc2026-drm/runs/"
            "opencode_rlm27_quickconclusion_outpututility_final30_n30_c15_1200_seed18_20260919_v1"
        ),
        "task_ids": order,
        "task_count": 120,
        "query_count": query_count,
        "challenge_sha256": sha(bundle / "challenges.json"),
        "empty_baseline_sha256": sha(bundle / "empty_baseline.json"),
        "task_order_manifest_sha256": sha(bundle / "task_order_manifest.json"),
        "panel": "full_arc2_public_evaluation_120",
        "panel_selection_seed": None,
        "order_role": manifest["order_role"],
        "order_seed": 20260918,
        "seed": 20260918,
        "external_budget_seconds": 3600.0,
        "budget_note": "3600s own STARTED to cutoff including startup; continuous admission on full public120",
        "purpose": "Measure scaled solves per charged hour and completion behavior for the promoted quick-conclusion step-6 policy.",
        "comparison_scope": "Full visible ARC2 public evaluation; development throughput evidence, not task-disjoint confirmation.",
        "quick_conclusion_role": "full_public_multi_test_first_scaled_throughput",
        "dispatch_status": "prepared_not_dispatched",
        "promotion_authorized": True,
        "fresh_leaderboard_eligible": True,
        "public_eval_comparison": False,
        "public_eval_single_arm": True,
        "single_arm_command_reference": "matched_public_rlm_plus_compaction",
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
        import run_rlm_vision_pair
        command = run_rlm_vision_pair.generation_command(
            plan, plan["arms"][0], Path(plan["remote_output"]) / "text", bundle
        )
        assert_promoted_command(command, bundle, task_cap=None)
    finally:
        sys.path.pop(0)
        for name in ("run_opencode_fixed_run_budget", "run_rlm_vision_pair", "opencode_matched_eval_policy"):
            sys.modules.pop(name, None)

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
        "schema": "opencode-quickconclusion-full120-dispatch-v2",
        "status": "dispatched",
        "run_id": RUN_ID,
        "unit": UNIT,
        "remote_run": remote_run,
        "bundle": str(bundle),
        "bundle_manifest_sha256": sha(bundle / "SHA256SUMS"),
        "task_count": 120,
        "query_count": query_count,
        "concurrency": 15,
        "budget_seconds": 3600.0,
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
