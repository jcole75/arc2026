#!/usr/bin/env python3
"""Freeze, without dispatching, a >1-test-input-first allocation treatment."""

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
CONTROL_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260918_20260915_v1"
TARGET_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260918_20260915_v1"
SOURCE = RUNS / f"{CONTROL_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_test_first_preparation_20260915.json"
NOTE = ROOT / "docs/experiments/opencode_c15_multi_test_first_preparation_20260915.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists() or NOTE.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    expected = {
        "run_id": CONTROL_ID,
        "order_role": "challenge",
        "seed": 20260918,
        "concurrency": 15,
        "task_count": 30,
        "query_count": 43,
        "external_budget_seconds": 3600.0,
        "job_order": "explicit",
        "job_order_manifest": "task_order_manifest.json",
        "query_labels_deployed": False,
    }
    for key, value in expected.items():
        if source_plan.get(key) != value:
            raise RuntimeError(f"control {key}: expected {value!r}, got {source_plan.get(key)!r}")

    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    challenges = json.loads((TARGET / "challenges.json").read_text())
    control_order = json.loads((SOURCE / "task_order_manifest.json").read_text())
    ids = list(control_order["task_ids"])
    multi = [task_id for task_id in ids if len(challenges[task_id]["test"]) > 1]
    single = [task_id for task_id in ids if len(challenges[task_id]["test"]) == 1]
    treatment_order = multi + single
    if sorted(treatment_order) != sorted(ids) or len(treatment_order) != len(set(treatment_order)):
        raise RuntimeError("stable multi-test partition changed task coverage")
    counts = {task_id: len(challenges[task_id]["test"]) for task_id in ids}
    order_manifest = {
        **control_order,
        "order_role": "multi_test_first_stable_challenge",
        "task_ids": treatment_order,
        "selection_rule": (
            "Stable partition of the frozen challenge order: tasks with more than one visible "
            "test input first, followed by one-test tasks; no outputs, scores, or outcomes read."
        ),
        "multi_test_task_count": len(multi),
        "single_test_task_count": len(single),
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    }
    (TARGET / "task_order_manifest.json").write_text(
        json.dumps(order_manifest, indent=2, sort_keys=True) + "\n"
    )

    plan_path = TARGET / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update({
        "run_id": TARGET_ID,
        "experiment": TARGET_ID,
        "remote_output": str(REMOTE / TARGET_ID),
        "remote_bundle": str(REMOTE / TARGET_ID / "bundle"),
        "container": "arc-c15-alloc-multi-test-first-s18",
        "predecessor": str(REMOTE / CONTROL_ID),
        "source_run_id": CONTROL_ID,
        "source_bundle": str(SOURCE),
        "dispatch_status": "conditional_prepared_not_uploaded_not_queued",
        "order_role": "multi_test_first_stable_challenge",
        "order_seed": 20260918,
        "task_count_priority": "visible_test_count_gt_1_first",
        "purpose": (
            "Prospective continuous-admission test of the zero-model-cost visible test-count "
            "allocation feature against the exact same-seed challenge-order control."
        ),
        "comparison_scope": (
            "Same public30/43 panel, frozen rescue-ON solver, Qwen3.8-27B NVFP4/vLLM, c15, "
            "continuous admission, prompts/tools, 65K context, sampling seed 20260918 and "
            "3600-second startup-through-cleanup clock. Only the label-free task order differs."
        ),
        "comparison_limit": (
            "One exposed-panel paired-seed mechanism screen. Historical output-count associations "
            "are confounded; promotion requires prospective gain, replication, and confirmation."
        ),
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "policy_frozen": True,
    })
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    manifest(TARGET)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=TARGET, check=True)
    validate_bundle(TARGET)
    argv = generated_command(TARGET, plan)
    manifest_remote = str(REMOTE / TARGET_ID / "bundle/task_order_manifest.json")
    if argv[-4:] != ["--job-order", "explicit", "--job-order-manifest", manifest_remote]:
        raise RuntimeError("generated command does not bind the frozen order manifest")

    payload = {
        "schema": "opencode-c15-multi-test-first-preparation-v1",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(),
        "control_run_id": CONTROL_ID,
        "treatment_run_id": TARGET_ID,
        "control_bundle": str(SOURCE),
        "treatment_bundle": str(TARGET),
        "control_manifest_sha256": sha(SOURCE / "SHA256SUMS"),
        "treatment_manifest_sha256": sha(TARGET / "SHA256SUMS"),
        "task_order_manifest_sha256": sha(TARGET / "task_order_manifest.json"),
        "seed": 20260918,
        "task_count": 30,
        "query_count": 43,
        "concurrency": 15,
        "budget_seconds": 3600,
        "multi_test_task_count": len(multi),
        "single_test_task_count": len(single),
        "visible_test_count_distribution": {
            str(n): sum(value == n for value in counts.values()) for n in sorted(set(counts.values()))
        },
        "task_order_head": treatment_order[:15],
        "first_single_test_position_one_based": len(multi) + 1,
        "within_group_order_preserved": True,
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "generated_argv": argv,
        "dispatch_gate": (
            "Review the four-arm allocation result first; dispatch only if an additional GH200 "
            "hour remains the highest-value task-selection test."
        ),
    }
    RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    NOTE.write_text(
        "# Multi-test-first allocation treatment\n\n"
        "Prepared locally on 2026-09-15; **not uploaded, queued, run, or scored**.\n\n"
        "The treatment is a stable partition of the exact seed-18 challenge-order control: all "
        "tasks with more than one visible test input enter first, followed by one-test tasks. "
        "It reads no query outputs, scores, or historical outcomes. All other frozen run settings "
        "remain unchanged. The four-arm allocation block must be reviewed before dispatch.\n"
    )
    print(RECEIPT)


if __name__ == "__main__":
    main()
