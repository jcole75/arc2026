#!/usr/bin/env python3
"""Freeze and queue a task-disjoint confirmation of the quick-conclusion treatment."""

from __future__ import annotations

import hashlib
import importlib.util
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
SOURCE_ID = "opencode_rlm27_quickconclusion_treatment_n30_c15_1200_seed18_20260919_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
RUN_ID = "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1"
DESTINATION = RUNS / f"{RUN_ID}_prepared"
BUNDLE = DESTINATION / "bundle"
PREDECESSOR = "qwen27_selfassess_yesno_public30_d4x4_20260919_v1"
REMOTE_RUN = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
UNIT = "arc-quickconclusion-disjointconfirm-1200-s31"
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
FULL_CHALLENGES = ROOT / "data/arc-agi-2_evaluation_challenges.json"
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_disjoint_confirm_dispatch_20260919.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rebuild_manifest(bundle: Path) -> None:
    (bundle / "SHA256SUMS").unlink(missing_ok=True)
    files = sorted(path for path in bundle.rglob("*") if path.is_file()
                   and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo"))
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
        spec = importlib.util.spec_from_file_location("quickconfirm_runner", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("unable to load frozen runner")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(plan, plan["arms"][0], Path(plan["remote_output"]) / "text",
                                         Path(plan["remote_bundle"]))
    finally:
        sys.path.pop(0)
        for name in ("opencode_matched_eval_policy", "run_rlm_vision_pair"):
            sys.modules.pop(name, None)


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def main() -> int:
    if DESTINATION.exists() or RECEIPT.exists():
        raise FileExistsError("confirmation bundle or receipt already exists")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    source_tasks = json.loads((SOURCE / "challenges.json").read_text())
    all_tasks = json.loads(FULL_CHALLENGES.read_text())
    remaining = {task_id: task for task_id, task in all_tasks.items() if task_id not in source_tasks}
    buckets: dict[int, list[str]] = {}
    for task_id, task in remaining.items():
        buckets.setdefault(len(task["test"]), []).append(task_id)
    rng = random.Random(20260931)
    for task_ids in buckets.values():
        task_ids.sort()
        rng.shuffle(task_ids)
    counts = {3: 1, 2: 11, 1: 18}
    if any(len(buckets.get(width, [])) < count for width, count in counts.items()):
        raise RuntimeError("insufficient tasks for matched test-count strata")
    selected = [task_id for width in (3, 2, 1) for task_id in buckets[width][:counts[width]]]
    panel = {task_id: remaining[task_id] for task_id in selected}
    if set(panel).intersection(source_tasks) or sum(len(task["test"]) for task in panel.values()) != 43:
        raise RuntimeError("task-disjoint matched-denominator panel construction failed")
    shutil.copytree(SOURCE, BUNDLE, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    atomic_json(BUNDLE / "challenges.json", panel)
    atomic_json(BUNDLE / "empty_baseline.json", {
        task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
        for task_id, task in panel.items()
    })
    challenge_hash = sha(BUNDLE / "challenges.json")
    order_manifest = {
        "schema": "opencode-label-free-explicit-job-order-v1",
        "task_ids": selected,
        "order_role": "task_disjoint_stratified_random_then_multi_test_first",
        "order_seed": 20260931,
        "selection_rule": (
            "Deterministic random sample from the 90 public-evaluation tasks outside the exposed "
            "public30, matched to its 18x1, 11x2, 1x3 visible-test distribution; multi-test strata first."
        ),
        "single_test_task_count": 18,
        "multi_test_task_count": 12,
        "challenges_sha256": challenge_hash,
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    }
    atomic_json(BUNDLE / "task_order_manifest.json", order_manifest)
    plan = json.loads(json.dumps(source_plan))
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Quick-conclusion prompt · task-disjoint stratified public30 confirmation",
        "remote_output": REMOTE_RUN,
        "remote_bundle": REMOTE_RUN + "/bundle",
        "container": UNIT,
        "predecessor": f"/lambda/nfs/east-3/arc2026-drm/runs/{PREDECESSOR}",
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "panel": "task_disjoint_stratified_public30_seed20260931",
        "task_ids": selected,
        # Keep the inference seed frozen to the winning matched treatment.
        # The independent panel-selection seed is recorded separately.
        "seed": source_plan["seed"],
        "panel_selection_seed": 20260931,
        "task_count": 30,
        "query_count": 43,
        "challenge_sha256": challenge_hash,
        "empty_baseline_sha256": sha(BUNDLE / "empty_baseline.json"),
        "task_order_manifest_sha256": sha(BUNDLE / "task_order_manifest.json"),
        "external_budget_seconds": 1200.0,
        "budget_note": "1200s own STARTED to cutoff including startup; task-disjoint confirmation",
        "quick_conclusion_role": "task_disjoint_confirmation",
        "purpose": "Confirm the exposed-panel quick-conclusion score-per-hour gain on disjoint tasks.",
        "comparison_scope": (
            "Task-disjoint 30-task/43-output panel with the same test-count strata, model, "
            "concurrency, tools, context, rescue policy, treatment prompt and 1200-second clock."
        ),
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "promotion_authorized": False,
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
        raise RuntimeError("confirmation execution policy changed")
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError("remote unit already exists")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE_RUN])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE_RUN)
    remote("mkdir", "-p", REMOTE_RUN + "/bundle")
    subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
                    str(BUNDLE) + "/", f"{HOST}:{REMOTE_RUN}/bundle/"], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE_RUN + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + UNIT,
        "--property=KillMode=control-group",
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        REMOTE_RUN + "/bundle/scripts/run_opencode_fixed_run_budget.py",
        "--bundle", REMOTE_RUN + "/bundle", "--run",
    )
    payload = {
        "schema": "opencode-quickconclusion-disjoint-confirm-dispatch-v1",
        "status": "queued_after_yesno_screen",
        "run_id": RUN_ID,
        "unit": UNIT + ".service",
        "predecessor": PREDECESSOR,
        "task_ids": selected,
        "task_count": 30,
        "query_count": 43,
        "source_task_overlap": 0,
        "challenge_sha256": challenge_hash,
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
