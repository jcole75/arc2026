#!/usr/bin/env python3
"""Freeze a matched control/treatment pair for a solver-stage urgency addendum."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
REMOTE = Path("/lambda/nfs/east-3/arc2026-drm/runs")
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260918_20260915_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
CONTROL_ID = "opencode_rlm27_quickconclusion_control_n30_c15_1200_seed18_20260919_v1"
TREATMENT_ID = "opencode_rlm27_quickconclusion_treatment_n30_c15_1200_seed18_20260919_v1"
RECEIPT = ROOT / "docs/experiments/opencode_quick_conclusion_pair_preparation_20260919.json"
ADDENDUM = (
    "Work under a small time budget. Form one concrete rule quickly, write a rough runnable "
    "solver early, and test it against every training pair. Reject a rule as soon as a "
    "training pair contradicts it. Avoid enumerating alternatives unless the current solver fails."
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rebuild_manifest(bundle: Path) -> None:
    (bundle / "SHA256SUMS").unlink(missing_ok=True)
    files = sorted(
        path for path in bundle.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
        and path.suffix not in (".pyc", ".pyo")
    )
    (bundle / "SHA256SUMS").write_text("".join(
        f"{sha(path)}  {path.relative_to(bundle)}\n" for path in files
    ))


def generated_command(bundle: Path, plan: dict) -> list[str]:
    module_path = bundle / "scripts/run_rlm_vision_pair.py"
    bundle_scripts = str(bundle / "scripts")
    sys.path.insert(0, bundle_scripts)
    for name in ("opencode_matched_eval_policy", "run_rlm_vision_pair"):
        sys.modules.pop(name, None)
    try:
        spec = importlib.util.spec_from_file_location(f"pair_{plan['run_id']}", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("unable to load frozen runner")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(
            plan, plan["arms"][0], Path(plan["remote_output"]) / "text",
            Path(plan["remote_bundle"]),
        )
    finally:
        sys.path.pop(0)
        for name in ("opencode_matched_eval_policy", "run_rlm_vision_pair"):
            sys.modules.pop(name, None)


def patch_treatment(evaluator: Path) -> None:
    source = evaluator.read_text()
    anchor = (
        "    solver_prompt_used = solver_prompt(\n"
        "        SOLVER_PROMPT if code_only_phase2_prompt else CODE_ONLY_PROMPT,\n"
        "        args,\n"
        "    )\n"
    )
    if source.count(anchor) != 1:
        raise RuntimeError("solver prompt construction anchor changed")
    replacement = anchor + (
        "    solver_prompt_used = solver_prompt_used.rstrip() + \"\\n\\n\" + "
        + repr(ADDENDUM) + "\n"
    )
    evaluator.write_text(source.replace(anchor, replacement, 1))
    compile(evaluator.read_text(), str(evaluator), "exec")


def prepare(run_id: str, role: str, predecessor: str, source_plan: dict) -> dict:
    destination = RUNS / f"{run_id}_prepared"
    if destination.exists():
        raise FileExistsError(destination)
    bundle = destination / "bundle"
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    if role == "treatment":
        patch_treatment(bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    plan = json.loads(json.dumps(source_plan))
    remote_root = REMOTE / run_id
    plan.update({
        "run_id": run_id,
        "experiment": run_id,
        "remote_output": str(remote_root),
        "remote_bundle": str(remote_root / "bundle"),
        "container": f"arc-quickconclusion-{role}-1200-s18",
        "predecessor": str(REMOTE / predecessor),
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "external_budget_seconds": 1200.0,
        "budget_note": "1200s own STARTED to cutoff including startup; matched quick-conclusion prompt pair",
        "dispatch_status": "prepared_not_dispatched",
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "quick_conclusion_role": role,
        "quick_conclusion_addendum": ADDENDUM if role == "treatment" else None,
        "quick_conclusion_addendum_sha256": (
            hashlib.sha256(ADDENDUM.encode()).hexdigest() if role == "treatment" else None
        ),
        "purpose": "Measure whether a concise urgency instruction improves early verified solvers per charged hour.",
        "comparison_scope": (
            "Matched 20-minute control/treatment on the established exposed public30/43 "
            "multi-test-first panel. Model, seed, order, tools, context, rescue, concurrency, "
            "and clock match; only the treatment executable-stage addendum differs."
        ),
        "query_labels_deployed": False,
        "promotion_authorized": False,
    })
    atomic_json(bundle / "PLAN.json", plan)
    rebuild_manifest(bundle)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    sys.path.insert(0, str(bundle / "scripts"))
    try:
        from run_opencode_fixed_run_budget import validate_bundle
        validate_bundle(bundle)
    finally:
        sys.path.pop(0)
        sys.modules.pop("run_opencode_fixed_run_budget", None)
    command = generated_command(bundle, plan)
    if command[command.index("--concurrency") + 1] != "15":
        raise RuntimeError("concurrency changed")
    receipt = {
        "run_id": run_id,
        "role": role,
        "bundle": str(bundle),
        "predecessor": predecessor,
        "manifest_sha256": sha(bundle / "SHA256SUMS"),
        "plan_sha256": sha(bundle / "PLAN.json"),
        "challenge_sha256": sha(bundle / "challenges.json"),
        "evaluator_sha256": sha(bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py"),
        "generation_argv": command,
    }
    atomic_json(destination / "PREPARATION_RECEIPT.json", receipt)
    return receipt


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / "PLAN.json").read_text())
    expected = {
        "run_id": SOURCE_ID,
        "concurrency": 15,
        "task_count": 30,
        "query_count": 43,
        "seed": 20260918,
        "job_order": "explicit",
        "job_order_manifest": "task_order_manifest.json",
        "query_labels_deployed": False,
    }
    for key, value in expected.items():
        if source_plan.get(key) != value:
            raise RuntimeError(f"source {key} changed")
    control = prepare(CONTROL_ID, "control", SOURCE_ID, source_plan)
    treatment = prepare(TREATMENT_ID, "treatment", CONTROL_ID, source_plan)
    if control["challenge_sha256"] != treatment["challenge_sha256"]:
        raise RuntimeError("paired challenges differ")
    payload = {
        "schema": "opencode-quick-conclusion-pair-preparation-v1",
        "status": "prepared_not_dispatched",
        "prepared_unix": time.time(),
        "source_run_id": SOURCE_ID,
        "budget_seconds_each": 1200,
        "execution_order": [CONTROL_ID, TREATMENT_ID],
        "addendum": ADDENDUM,
        "addendum_sha256": hashlib.sha256(ADDENDUM.encode()).hexdigest(),
        "runs": [control, treatment],
        "query_labels_deployed": False,
        "promotion_authorized": False,
    }
    atomic_json(RECEIPT, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
