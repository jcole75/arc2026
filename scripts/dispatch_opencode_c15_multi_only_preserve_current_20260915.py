#!/usr/bin/env python3
"""Queue the user-requested all-multi-test arm behind the frozen allocation block."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

from dispatch_opencode_c15_task_allocation_after_transfer_20260915 import queue_one
from run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_preparation_20260915.json"
RECEIPT = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_dispatch_20260915.json"
STATUS = ROOT / "eval_out/opencode_c15_multi_only_preserve_current_dispatch_status.json"
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260918_20260915_v1"
PREDECESSOR_UNIT = "arc-c15-alloc-challenge-s18.service"


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def validate_preparation(prep: dict) -> tuple[Path, dict]:
    if (prep.get("schema") != "opencode-c15-multi-only-preserve-current-preparation-v1"
            or prep.get("status") != "prepared_locally_not_uploaded_not_queued_not_scored"
            or prep.get("treatment_run_id") != RUN_ID
            or prep.get("source_run_id") != PREDECESSOR_ID
            or prep.get("task_count") != 30
            or prep.get("query_count") != 63
            or prep.get("visible_test_count_distribution") != {"2": 27, "3": 3}
            or len(prep.get("retained_source_multi_test_task_ids") or []) != 12
            or len(prep.get("all_public_eval_three_test_task_ids") or []) != 3
            or prep.get("query_outputs_read") is not False
            or prep.get("scores_read") is not False
            or prep.get("outcomes_read") is not False
            or prep.get("query_labels_deployed") is not False):
        raise RuntimeError("multi-test preparation contract changed")
    bundle = Path(str(prep["treatment_bundle"]))
    if sha(bundle / "SHA256SUMS") != prep.get("treatment_manifest_sha256"):
        raise RuntimeError("prepared bundle manifest changed")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    plan, _ = validate_bundle(bundle)
    challenges = read(bundle / "challenges.json")
    baseline = read(bundle / "empty_baseline.json")
    selected_three = [task_id for task_id, task in challenges.items() if len(task.get("test", [])) == 3]
    if (plan.get("run_id") != RUN_ID
            or plan.get("container") != "arc-c15-alloc-multi-only-preserve12-s18"
            or plan.get("predecessor") !=
            f"/lambda/nfs/east-3/arc2026-drm/runs/{PREDECESSOR_ID}"
            or plan.get("concurrency") != 15
            or plan.get("external_budget_seconds") != 3600.0
            or plan.get("job_order") != "explicit"
            or plan.get("job_order_manifest") != "task_order_manifest.json"
            or set(selected_three) != set(prep.get("all_public_eval_three_test_task_ids") or [])
            or list(challenges) != prep.get("task_ids")):
        raise RuntimeError("prepared all-multi-test bundle contract changed")
    for task_id, task in challenges.items():
        if len(task.get("test", [])) < 2 or len(baseline.get(task_id, [])) != len(task["test"]):
            raise RuntimeError(f"invalid multi-test task/baseline: {task_id}")
        if any(row != {"attempt_1": [[0]], "attempt_2": [[0]]}
               for row in baseline[task_id]):
            raise RuntimeError(f"non-placeholder starting prediction: {task_id}")
    return bundle, plan


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    prep = read(PREP)
    bundle, _ = validate_preparation(prep)
    write(STATUS, {
        "schema": "opencode-c15-multi-only-dispatch-status-v1",
        "status": "dispatching_behind_frozen_allocation_block",
        "run_id": RUN_ID,
        "updated_unix": time.time(),
    })
    item = queue_one({
        "run_id": RUN_ID,
        "bundle": str(bundle),
        "predecessor": PREDECESSOR_ID,
        "role": "all_multi_test_preserve12",
        "seed": 20260918,
    }, PREDECESSOR_UNIT)
    receipt = {
        "schema": "opencode-c15-multi-only-preserve-current-dispatch-v1",
        "status": "queued_behind_frozen_allocation_block_not_scored",
        "queued_unix": time.time(),
        "preparation_path": str(PREP.relative_to(ROOT)),
        "preparation_sha256": sha(PREP),
        "run": item,
        "task_count": 30,
        "query_count": 63,
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "limit": (
            "One exposed development throughput screen on a partly changed cohort. "
            "Queue residence is outside its one-hour startup-through-cleanup clock."
        ),
    }
    write(RECEIPT, receipt)
    write(STATUS, {
        "schema": "opencode-c15-multi-only-dispatch-status-v1",
        "status": receipt["status"],
        "run_id": RUN_ID,
        "unit": item["unit"],
        "observer_unit": item["observer_unit"],
        "updated_unix": time.time(),
    })
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
