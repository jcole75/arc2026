#!/usr/bin/env python3
"""Upload and queue the preregistered direct-grid router pair on GH200."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

from dispatch_opencode_c15_task_allocation_after_transfer_20260915 import queue_one
from run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "docs/experiments/opencode_c15_direct_grid_router_pair_preparation_20260919.json"
RECEIPT = ROOT / "docs/experiments/opencode_c15_direct_grid_router_pair_dispatch_20260919.json"
STATUS = ROOT / "eval_out/opencode_c15_direct_grid_router_pair_dispatch_status.json"
INITIAL_UNIT = "arc-c15-alloc-multi-only-preserve12-s18.service"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    prep = json.loads(PREP.read_text())
    if (
        prep.get("schema") != "opencode-c15-direct-grid-router-pair-preparation-v1"
        or prep.get("status") != "prepared_locally_not_uploaded_not_queued_not_scored"
        or prep.get("task_count") != 30
        or prep.get("query_count") != 63
        or prep.get("concurrency") != 15
        or prep.get("open_code_budget_seconds_each") != 1800.0
        or prep.get("query_outputs_read") is not False
        or prep.get("historical_opencode_outcomes_used_for_order") is not False
        or prep.get("query_labels_deployed") is not False
        or len(prep.get("runs") or []) != 2
    ):
        raise RuntimeError("preparation contract changed")
    rows = prep["runs"]
    if [row.get("role") for row in rows] != ["control", "treatment"]:
        raise RuntimeError("arm order changed")
    for row in rows:
        bundle = Path(row["bundle"])
        if sha(bundle / "SHA256SUMS") != row["manifest_sha256"]:
            raise RuntimeError(f"bundle manifest changed: {row['run_id']}")
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
        plan, _ = validate_bundle(bundle)
        if (
            plan.get("run_id") != row["run_id"]
            or plan.get("seed") != 20260924
            or plan.get("external_budget_seconds") != 1800.0
            or plan.get("task_count") != 30
            or plan.get("query_count") != 63
            or plan.get("query_labels_deployed") is not False
        ):
            raise RuntimeError(f"run plan changed: {row['run_id']}")
    write(
        STATUS,
        {
            "schema": "opencode-c15-direct-grid-router-dispatch-status-v1",
            "status": "dispatching",
            "updated_unix": time.time(),
        },
    )
    dispatched = []
    predecessor_unit = INITIAL_UNIT
    for row in rows:
        item = queue_one(row, predecessor_unit)
        dispatched.append(item)
        predecessor_unit = item["unit"]
        write(
            STATUS,
            {
                "schema": "opencode-c15-direct-grid-router-dispatch-status-v1",
                "status": "dispatching",
                "dispatched": len(dispatched),
                "total": 2,
                "run_ids": [item["run_id"] for item in dispatched],
                "updated_unix": time.time(),
            },
        )
    receipt = {
        "schema": "opencode-c15-direct-grid-router-pair-dispatch-v1",
        "status": "matched_pair_queued_not_scored",
        "queued_unix": time.time(),
        "preparation_path": str(PREP.relative_to(ROOT)),
        "preparation_sha256": sha(PREP),
        "runs": dispatched,
        "task_count": 30,
        "query_count": 63,
        "query_labels_deployed": False,
        "limit": "Exposed development pair; promotion requires terminal host-side scoring.",
    }
    write(RECEIPT, receipt)
    write(
        STATUS,
        {
            "schema": "opencode-c15-direct-grid-router-dispatch-status-v1",
            "status": receipt["status"],
            "run_ids": [item["run_id"] for item in dispatched],
            "units": [item["unit"] for item in dispatched],
            "updated_unix": time.time(),
        },
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
