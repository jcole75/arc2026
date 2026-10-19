#!/usr/bin/env python3
"""Prepare a matched 30-minute control/router pair on the all-multi panel."""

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
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
ROUTER = ROOT / "docs/experiments/qwen27_loo_direct_grid_full120_two_sample_router_20260919.json"
SEED = 20260924
BUDGET = 1800.0
CONTROL_ID = "opencode_rlm27_ctx65k_n30_c15_direct_grid_router_control_seed20260924_20260919_v1"
TREATMENT_ID = "opencode_rlm27_ctx65k_n30_c15_direct_grid_router_treatment_seed20260924_20260919_v1"
RECEIPT = ROOT / "docs/experiments/opencode_c15_direct_grid_router_pair_preparation_20260919.json"
PREREG = ROOT / "docs/experiments/opencode_c15_direct_grid_router_pair_preregistration_20260919.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_frozen_sampling_seed(bundle: Path, seed: int) -> None:
    policy = bundle / "scripts/opencode_matched_eval_policy.py"
    text = policy.read_text()
    marker = "_PUBLIC_SEED = 20260918"
    if text.count(marker) != 1:
        raise RuntimeError("source frozen sampling seed changed")
    policy.write_text(text.replace(marker, f"_PUBLIC_SEED = {seed}", 1))
    compile(policy.read_text(), str(policy), "exec")


def task_order(panel_ids: list[str], router_rows: list[dict]) -> tuple[list[str], list[str], list[str]]:
    score = {row["task_id"]: float(row["mean_pixel_accuracy"]) for row in router_rows}
    if set(panel_ids) - set(score):
        raise RuntimeError("router is missing panel tasks")
    ranked = sorted(panel_ids, key=lambda task: (-score[task], task))
    promoted, exploration = ranked[:24], ranked[24:]
    order: list[str] = []
    for index in range(0, len(promoted), 4):
        order.extend(promoted[index:index + 4])
        if exploration:
            order.append(exploration.pop(0))
    order.extend(exploration)
    if len(order) != len(panel_ids) or set(order) != set(panel_ids):
        raise RuntimeError("invalid router order")
    return order, promoted, ranked[24:]


def prepare_one(run_id: str, role: str, order: list[str], predecessor: str) -> dict:
    target = RUNS / f"{run_id}_prepared/bundle"
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    set_frozen_sampling_seed(target, SEED)
    challenge_sha = sha(target / "challenges.json")
    selection_rule = (
        "Frozen source order; no proxy scores used."
        if role == "control" else
        "Descending two-sample mean LOO direct-grid pixel accuracy with one bottom-quintile "
        "exploration task inserted after each four top-four-quintile tasks."
    )
    order_manifest = {
        "schema": "opencode-label-free-explicit-job-order-v1",
        "order_role": f"direct_grid_router_{role}",
        "order_seed": SEED,
        "task_ids": order,
        "challenges_sha256": challenge_sha,
        "selection_rule": selection_rule,
        "router_source": str(ROUTER.relative_to(ROOT)) if role == "treatment" else None,
        "router_source_sha256": sha(ROUTER) if role == "treatment" else None,
        "screening_query_outputs_read": False,
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    }
    (target / "task_order_manifest.json").write_text(json.dumps(order_manifest, indent=2, sort_keys=True) + "\n")
    plan_path = target / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update(
        {
            "run_id": run_id,
            "experiment": run_id,
            "seed": SEED,
            "remote_output": str(REMOTE / run_id),
            "remote_bundle": str(REMOTE / run_id / "bundle"),
            "container": f"arc-c15-dg-router-{role}-s24",
            "predecessor": str(REMOTE / predecessor),
            "source_run_id": SOURCE_ID,
            "source_bundle": str(SOURCE),
            "dispatch_status": "prepared_not_uploaded_not_queued",
            "external_budget_seconds": BUDGET,
            "budget_note": "1800s own STARTED to cutoff; screening overhead charged in treatment analysis",
            "job_order": "explicit",
            "job_order_manifest": "task_order_manifest.json",
            "order_role": f"direct_grid_router_{role}",
            "order_seed": SEED,
            "purpose": "Prospective test of cheap LOO direct-grid scores as OpenCode admission priority.",
            "comparison_scope": (
                "Matched public-eval 30-task/63-output all-multi panel, Qwen3.8-27B NVFP4/vLLM, "
                "c15 continuous admission, prompts/tools, context, sampling seed and 1800-second "
                "OpenCode clock. Only task order and its audit metadata differ."
            ),
            "comparison_limit": (
                "Exposed development pair. Treatment rate must include two-sample screening "
                "generation overhead; no task is removed and all 63 outputs remain in denominator."
            ),
            "screening_generation_overhead_seconds": 263.251,
            "query_labels_deployed": False,
            "query_outputs_on_remote": False,
            "promotion_authorized": False,
            "policy_frozen": True,
        }
    )
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    manifest(target)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=target, check=True)
    validate_bundle(target)
    argv = generated_command(target, plan)
    expected_manifest = str(REMOTE / run_id / "bundle/task_order_manifest.json")
    if argv[-4:] != ["--job-order", "explicit", "--job-order-manifest", expected_manifest]:
        raise RuntimeError("generated command is not bound to explicit order")
    return {
        "role": role,
        "seed": SEED,
        "run_id": run_id,
        "predecessor": predecessor,
        "bundle": str(target),
        "manifest_sha256": sha(target / "SHA256SUMS"),
        "task_order_manifest_sha256": sha(target / "task_order_manifest.json"),
        "task_order": order,
        "argv": argv,
    }


def main() -> None:
    if RECEIPT.exists() or PREREG.exists():
        raise FileExistsError(RECEIPT if RECEIPT.exists() else PREREG)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    if source_plan.get("task_count") != 30 or source_plan.get("query_count") != 63:
        raise RuntimeError("source panel identity changed")
    panel_ids = json.loads((SOURCE / "task_order_manifest.json").read_text())["task_ids"]
    router = json.loads(ROUTER.read_text())
    treatment_order, promoted, exploration = task_order(panel_ids, router["rows"])
    control = prepare_one(CONTROL_ID, "control", panel_ids, SOURCE_ID)
    treatment = prepare_one(TREATMENT_ID, "treatment", treatment_order, CONTROL_ID)

    left = Path(control["bundle"])
    right = Path(treatment["bundle"])
    left_files = {p.relative_to(left).as_posix(): sha(p) for p in left.rglob("*") if p.is_file()}
    right_files = {p.relative_to(right).as_posix(): sha(p) for p in right.rglob("*") if p.is_file()}
    changed = {name for name in set(left_files) | set(right_files) if left_files.get(name) != right_files.get(name)}
    if changed != {"PLAN.json", "SHA256SUMS", "task_order_manifest.json"}:
        raise RuntimeError(f"unexpected paired differences: {sorted(changed)}")

    payload = {
        "schema": "opencode-c15-direct-grid-router-pair-preparation-v1",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(),
        "source_run_id": SOURCE_ID,
        "router_source": str(ROUTER.relative_to(ROOT)),
        "router_source_sha256": sha(ROUTER),
        "runs": [control, treatment],
        "task_count": 30,
        "query_count": 63,
        "concurrency": 15,
        "open_code_budget_seconds_each": BUDGET,
        "screening_generation_overhead_seconds": 263.251,
        "treatment_total_analysis_seconds": BUDGET + 263.251,
        "all_outputs_remain_in_denominator": True,
        "promoted_pool_task_ids": promoted,
        "exploration_pool_task_ids": exploration,
        "initial_control_tasks": panel_ids[:15],
        "initial_treatment_tasks": treatment_order[:15],
        "changed_bundle_files": sorted(changed),
        "query_outputs_read": False,
        "historical_opencode_outcomes_used_for_order": False,
        "query_labels_deployed": False,
    }
    RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    PREREG.write_text(
        "# Direct-grid priority router · prospective OpenCode pair\n\n"
        "Run a matched control then treatment on the frozen 30-task all-multi public-evaluation "
        "panel (63 official outputs). Both use Qwen3.8-27B NVFP4/vLLM, c15 continuous admission, "
        "the same seed, prompt, tools, rescue policy, context, and a 1,800-second OpenCode clock. "
        "Only explicit task order differs.\n\n"
        "The treatment ranks tasks by the mean pixel accuracy of two no-thinking LOO direct-grid "
        "predictions. It interleaves one bottom-quintile exploration task after every four tasks "
        "from the top four quintiles. It never removes a task. The two screening samples cost "
        "263.251 generation seconds, which is added to the treatment denominator. All 63 outputs "
        "remain in the official-equivalent score denominator.\n\n"
        "Primary endpoint: correct top-2 outputs per charged hour. Secondary endpoints: official "
        "task-macro top-2 points, tasks completed, and score-time curve. Promote only if the "
        "treatment's primary rate exceeds control after screening overhead and the gain is not "
        "explained solely by one anomalous task. This exposed pair is development evidence.\n"
    )
    print(RECEIPT)


if __name__ == "__main__":
    main()
