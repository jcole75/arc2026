#!/usr/bin/env python3
"""Prepare the frozen, charged-clock LOO-priority full120 successor bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1_prepared/bundle"
)
PANEL = ROOT / "docs/experiments/qwen27_loo_direct_grid_full120_panel_20260919"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("capped", "uncapped"), default="capped")
    args = parser.parse_args()
    capped = args.variant == "capped"
    run_id = (
        "opencode_rlm27_loo_priority_full120_taskcap1200_c15_3600_seed18_20260919_v1"
        if capped else
        "opencode_rlm27_loo_priority_full120_uncapped_c15_3600_seed18_20260919_v1"
    )
    prepared = Path("/media/jcole75/8T/arc2026-runs") / f"{run_id}_prepared"
    bundle = prepared / "bundle"
    if prepared.exists():
        raise SystemExit(f"refusing to overwrite {prepared}")
    shutil.copytree(SOURCE, bundle, copy_function=shutil.copy2)
    for name in ("masked_challenges.json", "heldout_training_solutions.json"):
        shutil.copy2(PANEL / name, bundle / ("loo_" + name))
    for name in (
        "run_rlm_vision_pair.py",
        "run_arc2_loo_direct_grid_v1.py",
        "build_loo_priority_job_order.py",
    ):
        shutil.copy2(ROOT / "scripts" / name, bundle / "scripts" / name)

    plan_path = bundle / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    remote = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
    plan.update(
        {
            "run_id": run_id,
            "experiment": run_id,
            "title": (
                "Fresh two-sample LOO-priority OpenCode full public120 · 1,200-second task cap"
                if capped else
                "Fresh two-sample LOO-priority OpenCode full public120 · uncapped tasks"
            ),
            "purpose": (
                "Prospectively test whether a fresh two-sample held-out-training direct-grid "
                "screen improves exact outputs per charged hour through task admission priority."
            ),
            "container": (
                "arc-loo-priority-full120-taskcap1200-s18-v1"
                if capped else "arc-loo-priority-full120-uncapped-s18-v1"
            ),
            "remote_bundle": remote + "/bundle",
            "remote_output": remote,
            "predecessor": (
                "/lambda/nfs/east-3/arc2026-drm/runs/"
                "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1"
            ),
            "dispatch_status": "prepared_not_dispatched_waiting_for_replication_decision",
            "fresh_leaderboard_eligible": True,
            "comparison_scope": (
                "Full public120, same model/prompt/c15/outer clock and "
                + ("1200-second task cap" if capped else "uncapped task runtime")
                + "; treatment adds fresh charged two-sample LOO "
                "screen and admission order only."
            ),
            "job_order": "explicit",
            "job_order_manifest": "runtime_loo_priority",
            "order_role": "fresh_two_sample_loo_priority_with_20pct_exploration",
            "task_order_manifest_sha256": None,
            "dynamic_loo_priority_screen": {
                "enabled": True,
                "masked_challenges": "loo_masked_challenges.json",
                "masked_challenges_sha256": sha256(bundle / "loo_masked_challenges.json"),
                "heldout_training_solutions": "loo_heldout_training_solutions.json",
                "heldout_training_solutions_sha256": sha256(
                    bundle / "loo_heldout_training_solutions.json"
                ),
                "seeds": [20260923, 20261023],
                "concurrency": 15,
                "max_tokens": 4096,
                "order_seed": 20260924,
                "priority_feature": "mean whole-grid pixel accuracy on held-out official training output",
                "exploration_policy": "four priority plus one lower-half exploration per five admissions within query-count bucket",
                "query_labels_read": False,
            },
            "source_run_id": (
                "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1"
            ),
            "quick_conclusion_role": (
                "full_public_fresh_loo_priority_taskcap1200_treatment"
                if capped else "full_public_fresh_loo_priority_uncapped_treatment"
            ),
            "per_task_budget_seconds": 1200.0 if capped else None,
        }
    )
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    sums = []
    for path in sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        sums.append(f"{sha256(path)}  {path.relative_to(bundle)}")
    (bundle / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    receipt = {
        "schema": "opencode-loo-priority-full120-preparation-v1",
        "status": "prepared_not_dispatched",
        "prepared_unix": time.time(),
        "run_id": run_id,
        "bundle": str(bundle),
        "bundle_manifest_sha256": sha256(bundle / "SHA256SUMS"),
        "predecessor": plan["predecessor"],
        "query_labels_deployed": False,
        "heldout_training_labels_deployed_for_host_side_screen_scoring": True,
        "charged_screen": True,
        "screen_samples": 2,
        "exploration_share": 0.2,
        "runtime_policy": "taskcap1200" if capped else "uncapped",
        "dispatch_gate": (
            "Dispatch after the active task-cap replication supports retaining the cap."
            if capped else
            "Dispatch if the active task-cap replication fails its frozen gate."
        ),
    }
    suffix = "" if capped else "_uncapped"
    output = ROOT / f"docs/experiments/opencode_loo_priority_full120{suffix}_preparation_v1_20260919.json"
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
