#!/usr/bin/env python3
"""Freeze the promoted step-6 control on the exact final public30 panel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
RUN_ID = "opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2"
SOURCE = RUNS / "opencode_rlm27_quickconclusion_unmod6_freshcontrol_n30_c15_1200_seed32_20260919_v1_prepared/bundle"
CHALLENGES = RUNS / "qwen27_selfassess_yesno8_final30_seed34_20260919_v1_prepared/bundle/challenges.json"
DESTINATION = RUNS / f"{RUN_ID}_prepared"
RECEIPT = ROOT / "docs/experiments/opencode_quickconclusion_final30_control_preparation_v2_20260919.json"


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
    if DESTINATION.exists() or RECEIPT.exists():
        raise FileExistsError("prepared bundle or receipt already exists")
    bundle = DESTINATION / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    shutil.copy2(CHALLENGES, bundle / "challenges.json")
    shutil.copy2(ROOT / "scripts/run_opencode_fixed_run_budget.py", bundle / "scripts/run_opencode_fixed_run_budget.py")
    challenges = json.loads((bundle / "challenges.json").read_text())
    order = sorted(challenges, key=lambda task_id: (-len(challenges[task_id]["test"]), task_id))
    if len(challenges) != 30 or sum(len(task["test"]) for task in challenges.values()) != 43:
        raise RuntimeError("expected final 30-task/43-output panel")
    baseline = {
        task_id: [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in task["test"]
        ]
        for task_id, task in challenges.items()
    }
    write_json(bundle / "empty_baseline.json", baseline)
    manifest = {
        "schema": "opencode-label-free-explicit-job-order-v1",
        "challenges_sha256": sha(bundle / "challenges.json"),
        "task_ids": order,
        "order_role": "final_panel_multi_test_first_stable_task_id",
        "order_seed": 20260934,
        "selection_rule": "All two-output tasks by task ID, then all one-output tasks by task ID.",
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    }
    write_json(bundle / "task_order_manifest.json", manifest)
    plan = json.loads((bundle / "PLAN.json").read_text())
    remote = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Quick-conclusion step 6 · exact final public30 multi-test-first control",
        "remote_output": remote,
        "remote_bundle": remote + "/bundle",
        "container": "arc-quickconclusion-finalcontrol-1200-s18-v2",
        "predecessor": (
            "/lambda/nfs/east-3/arc2026-drm/runs/"
            "opencode_rlm27_quickconclusion_yesno8_matchedcontrol_n30_c15_1200_seed32_20260919_v1"
        ),
        "task_ids": order,
        "task_count": 30,
        "query_count": 43,
        "challenge_sha256": sha(bundle / "challenges.json"),
        "empty_baseline_sha256": sha(bundle / "empty_baseline.json"),
        "task_order_manifest_sha256": sha(bundle / "task_order_manifest.json"),
        "panel": "exact_final_public_evaluation_remainder30",
        "panel_selection_seed": None,
        "order_role": manifest["order_role"],
        "order_seed": 20260934,
        "seed": 20260918,
        "purpose": "Final task-disjoint replication of the promoted step-6 policy and matched control for conditional routing confirmation.",
        "comparison_scope": "Exact remaining 30 ARC2 public-evaluation tasks and 43 outputs; multi-test-first baseline order.",
        "quick_conclusion_role": "final_panel_multi_test_first_control",
        "dispatch_status": "conditional_prepared_not_dispatched",
        "promotion_authorized": False,
        "fresh_leaderboard_eligible": True,
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "source_bundle": str(SOURCE),
        "source_run_id": "opencode_rlm27_quickconclusion_unmod6_freshcontrol_n30_c15_1200_seed32_20260919_v1",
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
    receipt = {
        "schema": "opencode-quickconclusion-final30-control-preparation-v1",
        "status": "conditional_prepared_not_dispatched",
        "run_id": RUN_ID,
        "bundle": str(bundle),
        "bundle_manifest_sha256": sha(bundle / "SHA256SUMS"),
        "challenge_sha256": sha(bundle / "challenges.json"),
        "task_order_manifest_sha256": sha(bundle / "task_order_manifest.json"),
        "task_count": 30,
        "query_count": 43,
        "dispatch_gate": "Run after the current treatment/control pair seals; use as the fallback successor if routing fails, or as the matched control if routing promotes.",
        "prepared_unix": time.time(),
    }
    write_json(RECEIPT, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
