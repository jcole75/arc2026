#!/usr/bin/env python3
"""Freeze a clean new-seed replication of the all-multi-test allocation run."""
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
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1"
TARGET_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_only_replication_seed19_preparation_20260915.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch_seed_guard(path: Path) -> None:
    text = path.read_text()
    old = "_PUBLIC_SEED = 20260918\n"
    new = "_PUBLIC_SEED = 20260919\n"
    if text.count(old) != 1:
        raise RuntimeError(f"expected one frozen seed guard, found {text.count(old)}")
    path.write_text(text.replace(old, new, 1))


def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    expected = {
        "run_id": SOURCE_ID,
        "seed": 20260918,
        "task_count": 30,
        "query_count": 63,
        "concurrency": 15,
        "external_budget_seconds": 3600.0,
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
    }
    for key, value in expected.items():
        if source_plan.get(key) != value:
            raise RuntimeError(f"source {key}: expected {value!r}, got {source_plan.get(key)!r}")

    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    patch_seed_guard(TARGET / "scripts/opencode_matched_eval_policy.py")
    plan_path = TARGET / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update({
        "run_id": TARGET_ID,
        "experiment": TARGET_ID,
        "remote_output": str(REMOTE / TARGET_ID),
        "remote_bundle": str(REMOTE / TARGET_ID / "bundle"),
        "container": "arc-c15-alloc-multi-only-preserve12-s19",
        "predecessor": str(REMOTE / PREDECESSOR_ID),
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "seed": 20260919,
        "dispatch_status": "prepared_not_uploaded_not_queued",
        "purpose": (
            "Clean new-sampling-seed replication of the frozen 30-task, 63-output "
            "all-multi-test allocation policy."
        ),
        "comparison_scope": (
            "Same panel, task order, model, server, c15 concurrency, prompts/tools, rescue, "
            "verifier, context and 3600-second clock as the seed-20260918 source; only the "
            "model/helper sampling seed changes to 20260919."
        ),
        "comparison_limit": (
            "This is the second exposed development seed. It estimates stochastic stability; "
            "it is not an independent unexposed confirmation."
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

    source_tasks = json.loads((SOURCE / "challenges.json").read_text())
    target_tasks = json.loads((TARGET / "challenges.json").read_text())
    source_order = json.loads((SOURCE / "task_order_manifest.json").read_text())
    target_order = json.loads((TARGET / "task_order_manifest.json").read_text())
    if source_tasks != target_tasks or source_order != target_order:
        raise RuntimeError("replication changed the frozen panel or task order")

    receipt = {
        "schema": "opencode-c15-multi-only-replication-preparation-v1",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(),
        "source_run_id": SOURCE_ID,
        "queue_predecessor_run_id": PREDECESSOR_ID,
        "replication_run_id": TARGET_ID,
        "source_bundle": str(SOURCE),
        "replication_bundle": str(TARGET),
        "source_manifest_sha256": sha(SOURCE / "SHA256SUMS"),
        "replication_manifest_sha256": sha(TARGET / "SHA256SUMS"),
        "changed_bundle_members": ["PLAN.json", "scripts/opencode_matched_eval_policy.py"],
        "challenges_sha256": sha(TARGET / "challenges.json"),
        "task_order_manifest_sha256": sha(TARGET / "task_order_manifest.json"),
        "source_seed": 20260918,
        "replication_seed": 20260919,
        "task_count": 30,
        "query_count": 63,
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
