#!/usr/bin/env python3
"""Freeze the same-seed mixed-panel control for the all-multi validation pair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from prepare_opencode_c15_task_allocation_pair_20260915 import generated_command
from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest
from run_opencode_fixed_run_budget import validate_bundle

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
REMOTE = Path("/lambda/nfs/east-3/arc2026-drm/runs")
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260918_20260915_v1"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1"
TARGET_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_only_validation_control_seed19_preparation_20260915.json"

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    for key, value in {"run_id": SOURCE_ID, "seed": 20260918, "task_count": 30,
                       "query_count": 43, "concurrency": 15,
                       "external_budget_seconds": 3600.0}.items():
        if source_plan.get(key) != value:
            raise RuntimeError(f"source {key}: expected {value!r}, got {source_plan.get(key)!r}")
    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    policy = TARGET / "scripts/opencode_matched_eval_policy.py"
    policy_text = policy.read_text()
    if policy_text.count("_PUBLIC_SEED = 20260918\n") != 1:
        raise RuntimeError("frozen seed guard anchor missing")
    policy.write_text(policy_text.replace("_PUBLIC_SEED = 20260918\n", "_PUBLIC_SEED = 20260919\n", 1))
    plan_path = TARGET / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update({
        "run_id": TARGET_ID,
        "experiment": TARGET_ID,
        "remote_output": str(REMOTE / TARGET_ID),
        "remote_bundle": str(REMOTE / TARGET_ID / "bundle"),
        "container": "arc-c15-alloc-challenge-s19",
        "predecessor": str(REMOTE / PREDECESSOR_ID),
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "seed": 20260919,
        "dispatch_status": "prepared_not_uploaded_not_queued",
        "purpose": (
            "Same-seed ordinary mixed-panel control for the seed-20260919 all-multi-test "
            "correct-output-throughput validation."
        ),
        "comparison_scope": (
            "Same model, server, c15 concurrency, prompts/tools, rescue, verifier, context, "
            "sampling seed and 3600-second clock as the all-multi treatment. The intended "
            "policy difference is the frozen 30-task admission panel/order: ordinary mixed "
            "challenge order with 43 outputs versus all-multi order with 63 outputs."
        ),
        "comparison_limit": (
            "One same-seed exposed development pair; order is treatment then control. "
            "A favorable result still needs another paired seed before promotion."
        ),
        "promotion_authorized": False,
        "policy_frozen": True,
    })
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    manifest(TARGET)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=TARGET, check=True)
    validate_bundle(TARGET)
    argv = generated_command(TARGET, plan)
    if argv.count("--job-order") != 1 or argv.count("--job-order-manifest") != 1:
        raise RuntimeError("generated command does not bind the frozen explicit order")
    receipt = {
        "schema": "opencode-c15-multi-only-validation-control-preparation-v1",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(),
        "source_run_id": SOURCE_ID,
        "queue_predecessor_run_id": PREDECESSOR_ID,
        "control_run_id": TARGET_ID,
        "source_bundle": str(SOURCE),
        "control_bundle": str(TARGET),
        "source_manifest_sha256": sha(SOURCE / "SHA256SUMS"),
        "control_manifest_sha256": sha(TARGET / "SHA256SUMS"),
        "challenges_sha256": sha(TARGET / "challenges.json"),
        "task_order_manifest_sha256": sha(TARGET / "task_order_manifest.json"),
        "changed_bundle_members": ["PLAN.json", "scripts/opencode_matched_eval_policy.py"],
        "seed": 20260919,
        "task_count": 30,
        "query_count": 43,
        "concurrency": 15,
        "budget_seconds": 3600,
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "generated_argv": argv,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(RECEIPT)

if __name__ == "__main__":
    main()
