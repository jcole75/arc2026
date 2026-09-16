#!/usr/bin/env python3
"""Freeze a 30-task multi-test panel retaining the current panel's multi-test tasks."""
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
TARGET_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
ALL_EVAL = ROOT / "data/arc-agi-2_evaluation_challenges.json"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_preparation_20260915.json"
NOTE = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_preparation_20260915.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_panel(
    all_tasks: dict[str, dict], source_tasks: dict[str, dict], count: int = 30
) -> tuple[list[str], dict[str, dict]]:
    retained = [task_id for task_id, task in source_tasks.items() if len(task.get("test", [])) >= 2]
    all_three = [
        task_id for task_id, task in all_tasks.items()
        if len(task.get("test", [])) >= 3 and task_id not in retained
    ]
    remaining_two = [
        task_id for task_id, task in all_tasks.items()
        if len(task.get("test", [])) == 2 and task_id not in retained
    ]
    ids = (retained + all_three + remaining_two)[:count]
    if len(ids) < count:
        raise ValueError(f"only {len(ids)} eligible multi-test tasks; need {count}")
    return ids, {task_id: all_tasks[task_id] for task_id in ids}


def empty_baseline(tasks: dict[str, dict]) -> dict[str, list[dict]]:
    placeholder = {"attempt_1": [[0]], "attempt_2": [[0]]}
    return {
        task_id: [dict(placeholder) for _ in task.get("test", [])]
        for task_id, task in tasks.items()
    }


def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists() or NOTE.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    for key, expected in {
        "run_id": SOURCE_ID,
        "concurrency": 15,
        "task_count": 30,
        "query_count": 43,
        "external_budget_seconds": 3600.0,
        "job_order": "explicit",
        "query_labels_deployed": False,
    }.items():
        if source_plan.get(key) != expected:
            raise RuntimeError(f"source {key}: expected {expected!r}, got {source_plan.get(key)!r}")

    all_tasks = json.loads(ALL_EVAL.read_text())
    source_tasks = json.loads((SOURCE / "challenges.json").read_text())
    selected_ids, selected_tasks = select_panel(all_tasks, source_tasks, 30)
    query_count = sum(len(task["test"]) for task in selected_tasks.values())
    distribution = {
        str(n): sum(len(task["test"]) == n for task in selected_tasks.values())
        for n in sorted({len(task["test"]) for task in selected_tasks.values()})
    }

    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    (TARGET / "challenges.json").write_text(json.dumps(selected_tasks, separators=(",", ":")))
    baseline = empty_baseline(selected_tasks)
    (TARGET / "empty_baseline.json").write_text(json.dumps(baseline, separators=(",", ":")))
    challenge_sha = sha(TARGET / "challenges.json")
    baseline_sha = sha(TARGET / "empty_baseline.json")

    order_manifest = {
        "schema": "opencode-label-free-explicit-job-order-v1",
        "order_role": "source_panel_multi_test_then_all_three_test_then_two_test_challenge_order",
        "order_seed": 20260918,
        "task_ids": selected_ids,
        "challenges_sha256": challenge_sha,
        "selection_rule": (
            "Retain every 2+ test task from the frozen source public30 panel in its existing "
            "order; append every remaining public-eval 3-test task in challenge order; fill "
            "to 30 with public-eval 2-test tasks in challenge order."
        ),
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
        "container": "arc-c15-alloc-multi-only-preserve12-s18",
        "predecessor": str(REMOTE / SOURCE_ID),
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "dispatch_status": "conditional_prepared_not_uploaded_not_queued",
        "panel": "public_eval_multi_test_only_preserve_source_multi_include_all_three_v1",
        "task_ids": selected_ids,
        "task_count": 30,
        "query_count": query_count,
        "challenge_sha256": challenge_sha,
        "empty_baseline_sha256": baseline_sha,
        "order_role": "source_panel_multi_test_then_all_three_test_then_two_test_challenge_order",
        "order_seed": 20260918,
        "budget_note": "3600s own STARTED to cutoff; 30 public-eval tasks, every task has 2+ tests",
        "purpose": (
            "Prospective continuous-admission throughput screen on a queue composed entirely "
            "of tasks with at least two visible test inputs."
        ),
        "comparison_scope": (
            "Same frozen rescue-ON solver, Qwen3.8-27B NVFP4/vLLM, c15, prompts/tools, "
            "65K context, sampling seed and 3600-second clock as the source challenge arm; "
            "the panel retains all source-panel multi-test tasks and replaces its single-test "
            "tasks with all remaining three-test tasks plus challenge-order two-test tasks."
        ),
        "comparison_limit": (
            "Prospective exposed-panel throughput screen, not a paired causal order comparison. "
            "Task difficulty differs from the mixed source panel; promotion requires replication."
        ),
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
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
        "schema": "opencode-c15-multi-only-preserve-current-preparation-v1",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(),
        "source_run_id": SOURCE_ID,
        "treatment_run_id": TARGET_ID,
        "source_bundle": str(SOURCE),
        "treatment_bundle": str(TARGET),
        "source_manifest_sha256": sha(SOURCE / "SHA256SUMS"),
        "treatment_manifest_sha256": sha(TARGET / "SHA256SUMS"),
        "task_order_manifest_sha256": sha(TARGET / "task_order_manifest.json"),
        "all_public_eval_multi_test_tasks": sum(
            len(task.get("test", [])) >= 2 for task in all_tasks.values()
        ),
        "retained_source_multi_test_task_ids": [
            task_id for task_id, task in source_tasks.items() if len(task.get("test", [])) >= 2
        ],
        "all_public_eval_three_test_task_ids": [
            task_id for task_id, task in all_tasks.items() if len(task.get("test", [])) == 3
        ],
        "task_count": 30,
        "query_count": query_count,
        "visible_test_count_distribution": distribution,
        "task_ids": selected_ids,
        "source_panel_overlap": [task_id for task_id in selected_ids if task_id in source_tasks],
        "concurrency": 15,
        "budget_seconds": 3600,
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "generated_argv": argv,
        "dispatch_gate": (
            "Keep behind the three remaining frozen allocation arms. Review their terminal "
            "result before upload or dispatch."
        ),
    }
    RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    NOTE.write_text(
        "# Multi-test-only panel preserving current multi-test tasks\n\n"
        "Prepared locally on 2026-09-15; **not uploaded, queued, run, or scored**.\n\n"
        f"The frozen 30-task panel contains {distribution.get('2', 0)} two-test and "
        f"{distribution.get('3', 0)} three-test tasks ({query_count} outputs total). Every task "
        "It retains every multi-test task from the source public30 panel, includes every public-eval "
        "three-test task, and fills with challenge-order two-test tasks. Selection uses only task "
        "membership, public challenge order and visible test-input count. Query outputs, scores "
        "and prior outcomes were not read. This is a throughput screen across a partly changed "
        "task cohort, not a causal paired comparison.\n"
    )
    print(RECEIPT)


if __name__ == "__main__":
    main()
