#!/usr/bin/env python3
"""Prepare, but do not dispatch, a fresh early-rescue matched pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_ID = "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
EXPOSED = RUNS / "opencode_rlm27_quickconclusion_treatment_n30_c15_1200_seed18_20260919_v1_prepared/bundle/challenges.json"
DISJOINT = SOURCE / "challenges.json"
FULL = ROOT / "data/arc-agi-2_evaluation_challenges.json"
OUT = ROOT / "docs/experiments/opencode_quickconclusion_unmod2_fresh_pair_preparation_20260919.json"
ARMS = (
    ("treatment", 2, "opencode_rlm27_quickconclusion_unmod2_freshconfirm_n30_c15_1200_seed32_20260919_v1"),
    ("control", 6, "opencode_rlm27_quickconclusion_unmod6_freshcontrol_n30_c15_1200_seed32_20260919_v1"),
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


def main() -> int:
    if OUT.exists():
        raise FileExistsError(OUT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    full = json.loads(FULL.read_text())
    used = set(json.loads(EXPOSED.read_text())) | set(json.loads(DISJOINT.read_text()))
    remaining = {task_id: task for task_id, task in full.items() if task_id not in used}
    buckets: dict[int, list[str]] = {}
    for task_id, task in remaining.items():
        buckets.setdefault(len(task["test"]), []).append(task_id)
    rng = random.Random(20260932)
    for task_ids in buckets.values():
        task_ids.sort()
        rng.shuffle(task_ids)
    counts = {3: 1, 2: 11, 1: 18}
    selected = [task_id for width in (3, 2, 1) for task_id in buckets[width][:counts[width]]]
    panel = {task_id: remaining[task_id] for task_id in selected}
    if len(panel) != 30 or sum(len(task["test"]) for task in panel.values()) != 43:
        raise RuntimeError("fresh matched-denominator panel construction failed")
    prepared = []
    challenge_bytes = (json.dumps(panel, indent=2, sort_keys=True) + "\n").encode()
    challenge_hash = hashlib.sha256(challenge_bytes).hexdigest()
    for role, steps, run_id in ARMS:
        destination = RUNS / f"{run_id}_prepared"
        if destination.exists():
            raise FileExistsError(destination)
        bundle = destination / "bundle"
        shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        shutil.copy2(ROOT / "scripts/run_opencode_fixed_run_budget.py", bundle / "scripts/run_opencode_fixed_run_budget.py")
        (bundle / "challenges.json").write_bytes(challenge_bytes)
        write_json(bundle / "empty_baseline.json", {
            task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
            for task_id, task in panel.items()
        })
        write_json(bundle / "task_order_manifest.json", {
            "schema": "opencode-label-free-explicit-job-order-v1",
            "task_ids": selected,
            "order_role": "third_panel_stratified_random_then_multi_test_first",
            "order_seed": 20260932,
            "selection_rule": "Deterministic sample from the 60 evaluation tasks unused by both prior quick-conclusion panels, matched to 18x1, 11x2 and 1x3 test counts.",
            "challenges_sha256": challenge_hash,
            "query_outputs_read": False,
            "scores_read": False,
            "outcomes_read": False,
        })
        plan = json.loads((bundle / "PLAN.json").read_text())
        remote = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
        plan.update({
            "run_id": run_id,
            "experiment": run_id,
            "title": f"Quick-conclusion fresh pair · early-rescue {role} · unmodified steps {steps}",
            "remote_output": remote,
            "remote_bundle": remote + "/bundle",
            "container": f"arc-quickconclusion-unmod{steps}-fresh-s32",
            "predecessor": "/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_quickconclusion_unmod2_diagnostic_n30_c15_1200_seed31_20260919_v2",
            "predecessor_success_marker": "TERMINAL",
            "source_run_id": SOURCE_ID,
            "source_bundle": str(SOURCE),
            "panel": "third_task_disjoint_stratified_public30_seed20260932",
            "task_ids": selected,
            "panel_selection_seed": 20260932,
            "task_count": 30,
            "query_count": 43,
            "challenge_sha256": challenge_hash,
            "empty_baseline_sha256": sha(bundle / "empty_baseline.json"),
            "task_order_manifest_sha256": sha(bundle / "task_order_manifest.json"),
            "max_unmodified_solver_steps": steps,
            "quick_conclusion_role": f"fresh_early_rescue_{role}",
            "purpose": "Prospectively compare early rescue step 2 against current step 6 on a third disjoint panel.",
            "comparison_scope": "Exact-panel matched pair; only max_unmodified_solver_steps differs.",
            "query_labels_deployed": False,
            "query_outputs_on_remote": False,
            "promotion_authorized": False,
            "fresh_leaderboard_eligible": True,
            "dispatch_status": "conditionally_prepared_not_dispatched",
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
        prepared.append({
            "role": role,
            "run_id": run_id,
            "max_unmodified_solver_steps": steps,
            "bundle": str(bundle),
            "manifest_sha256": sha(bundle / "SHA256SUMS"),
        })
    receipt = {
        "schema": "opencode-quickconclusion-unmod2-fresh-pair-preparation-v1",
        "status": "conditionally_prepared_not_dispatched",
        "launch_gate": "diagnostic >4/43, or 4/43 with >2.1667 official points, without cleanup-rate regression",
        "task_ids": selected,
        "task_count": 30,
        "query_count": 43,
        "challenge_sha256": challenge_hash,
        "prior_panel_overlap": 0,
        "query_labels_deployed": False,
        "arms": prepared,
    }
    write_json(OUT, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
