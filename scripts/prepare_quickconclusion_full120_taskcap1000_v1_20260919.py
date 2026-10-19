#!/usr/bin/env python3
"""Prepare, but do not dispatch, the conditional 1,000-second task-cap arm."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import prepare_dispatch_quickconclusion_full120_20260919 as control
import prepare_dispatch_quickconclusion_full120_taskcap_20260919 as capped


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v4"
RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1000_c15_3600_seed18_20260919_v1"
SOURCE = RUNS / f"{SOURCE_RUN_ID}_prepared/bundle"
DESTINATION = RUNS / f"{RUN_ID}_prepared"
PREREGISTRATION = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1000_preregistration_v1_20260919.json"
PREPARATION = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1000_preparation_v1_20260919.json"


def parse_frozen_command(command: list[str], bundle: Path) -> None:
    sys.path.insert(0, str(bundle / "scripts"))
    previous_argv = sys.argv
    try:
        import run_nvarc_opencode_fallback as fallback

        sys.argv = [str(bundle / "scripts/run_nvarc_opencode_fallback.py"), *command[3:]]
        parsed = fallback.parse_args()
        if parsed.task_budget_seconds != 1000.0:
            raise RuntimeError("frozen parser did not preserve the 1,000-second task budget")
    finally:
        sys.argv = previous_argv
        sys.path.pop(0)
        sys.modules.pop("run_nvarc_opencode_fallback", None)


def main() -> int:
    if DESTINATION.exists() or PREREGISTRATION.exists() or PREPARATION.exists():
        raise FileExistsError("conditional successor already prepared")
    bundle = DESTINATION / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    plan = json.loads((bundle / "PLAN.json").read_text())
    remote_run = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "title": "Quick-conclusion step 6 · full public120 · 1,000-second total task cap",
        "remote_output": remote_run,
        "remote_bundle": remote_run + "/bundle",
        "container": "arc-quickconclusion-full120-taskcap1000-s18-v1",
        "predecessor": f"/lambda/nfs/east-3/arc2026-drm/runs/{SOURCE_RUN_ID}",
        "per_task_budget_seconds": 1000.0,
        "purpose": "Conditional threshold follow-up testing whether earlier recycling improves exact outputs per charged hour.",
        "comparison_scope": "Same full public120 panel, order, model, prompt, seed, c15 and 3,600-second outer clock as the 1,200-second cap arm; only the total per-task cap changes.",
        "quick_conclusion_role": "full_public_multi_test_first_taskcap1000_conditional",
        "dispatch_status": "prepared_not_dispatched_conditional_on_taskcap1200_result",
    })
    capped.write_json(bundle / "PLAN.json", plan)
    capped.rebuild_manifest(bundle)

    sys.path.insert(0, str(bundle / "scripts"))
    try:
        import run_opencode_fixed_run_budget
        import run_rlm_vision_pair

        run_opencode_fixed_run_budget.validate_bundle(bundle)
        command = run_rlm_vision_pair.generation_command(
            plan, plan["arms"][0], Path(plan["remote_output"]) / "text", bundle
        )
    finally:
        sys.path.pop(0)
        for name in ("run_opencode_fixed_run_budget", "run_rlm_vision_pair", "opencode_matched_eval_policy"):
            sys.modules.pop(name, None)
    control.assert_promoted_command(command, bundle, task_cap="1000.0")
    parse_frozen_command(command, bundle)

    preregistration = {
        "schema": "opencode-quickconclusion-full120-taskcap-preregistration-v1",
        "status": "frozen_prepared_not_dispatched",
        "control_run_id": SOURCE_RUN_ID,
        "treatment_run_id": RUN_ID,
        "single_changed_factor": "per_task_budget_seconds: 1200 -> 1000",
        "rationale": "All exact outputs observed in the promoted quick-conclusion evidence through the uncapped full-public control arrived by 929.56 task-seconds. A 1,000-second cap retains a measured buffer while recycling stalled tasks 200 seconds earlier.",
        "dispatch_condition": "Dispatch only if the terminal 1,200-second arm beats the uncapped control's exact outputs per startup-through-cleanup hour without lowering official task-averaged points.",
        "primary_metric": "exact top-2 outputs per startup-through-cleanup charged hour",
        "secondary_metric": "official task-averaged top-2 points and returned task groups",
        "promotion_gate": "Treat as exploratory threshold evidence; promotion still requires replication because batched same-seed inference is stochastic.",
        "query_labels_deployed": False,
        "frozen_unix": time.time(),
    }
    capped.write_json(PREREGISTRATION, preregistration)
    preparation = {
        "schema": "opencode-quickconclusion-full120-taskcap-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "bundle": str(bundle),
        "bundle_manifest_sha256": capped.sha(bundle / "SHA256SUMS"),
        "generation_command": command,
        "task_count": plan["task_count"],
        "query_count": plan["query_count"],
        "concurrency": plan["concurrency"],
        "outer_budget_seconds": plan["external_budget_seconds"],
        "per_task_budget_seconds": plan["per_task_budget_seconds"],
        "frozen_parser_preflight": "passed",
        "query_labels_deployed": False,
        "prepared_unix": time.time(),
    }
    capped.write_json(PREPARATION, preparation)
    print(json.dumps(preparation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
