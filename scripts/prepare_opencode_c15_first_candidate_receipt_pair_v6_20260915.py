#!/usr/bin/env python3
"""Freeze the corrected v6 verifier-receipt pair without dispatching it."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest
from prepare_opencode_first_candidate_receipt_base_20260915 import (
    mechanism_smoke,
    patch_command_builder,
    patch_evaluator,
    patch_fallback,
)


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
REMOTE_RUNS = Path("/lambda/nfs/east-3/arc2026-drm/runs")
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1"
SOURCE = RUNS / f"{SOURCE_ID}_prepared/bundle"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1"
PAIR_SEED = 20260919
ARMS = (
    {
        "name": "control",
        "run_id": "opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_control_seed20260919_20260915_v6",
        "container": "arc-second-guess-diff-30min-s20-v4",
        "enabled": False,
    },
    {
        "name": "treatment",
        "run_id": "opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_treatment_seed20260919_20260915_v6",
        "container": "arc-second-guess-diff-30min-s20-v4",
        "enabled": True,
    },
)
RECEIPT = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preparation_20260915.json"
NOTE = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preparation_20260915.md"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remove_generated_bytecode(bundle: Path) -> None:
    for cache in sorted(bundle.rglob("__pycache__"), reverse=True):
        shutil.rmtree(cache)
    for pyc in bundle.rglob("*.pyc"):
        pyc.unlink()


def ensure_source() -> dict:
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    plan = json.loads((SOURCE / "PLAN.json").read_text())
    expected = {
        "run_id": SOURCE_ID,
        "task_count": 30,
        "query_count": 49,
        "concurrency": 15,
        "external_budget_seconds": 3600.0,
        "root_context_size": 65536,
        "query_labels_deployed": False,
        "transfer_arm": "on",
    }
    for key, value in expected.items():
        if plan.get(key) != value:
            raise RuntimeError(f"source {key}: expected {value!r}, got {plan.get(key)!r}")
    if plan.get("no_write_rescue_disable_thinking") is not True:
        raise RuntimeError("source is not the selected full-rescue configuration")
    predecessor = RUNS / f"{PREDECESSOR_ID}_prepared/bundle"
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=predecessor, check=True)
    predecessor_plan = json.loads((predecessor / "PLAN.json").read_text())
    if predecessor_plan.get("run_id") != PREDECESSOR_ID:
        raise RuntimeError("last allocation predecessor identity changed")
    return plan


DEPLOYMENT_BUDGET_SECONDS = 3600.0
COLD_START_DEBIT_SECONDS = 292.29785203933716
CLEANUP_DEBIT_SECONDS = 0.8181501626968384
WARM_RUN_BUDGET_SECONDS = DEPLOYMENT_BUDGET_SECONDS - COLD_START_DEBIT_SECONDS - CLEANUP_DEBIT_SECONDS
RETAINED_CONTAINER = "arc-second-guess-diff-30min-s20-v4"
RETAINED_SERVER_SOURCE_RUN_ID = "opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v6"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"{label}: expected one anchor, got {text.count(old)}")
    return text.replace(old, new, 1)


def patch_running_server_controller(path: Path) -> None:
    text = path.read_text()
    text = replace_once(
        text,
        "    wait_for_empty_gpu(root)\n",
        "    if not plan.get('reuse_running_server', False):\n"
        "        wait_for_empty_gpu(root)\n",
        "warm server bypass",
    )
    text = replace_once(
        text,
        "    subprocess.run(create, check=True, stdout=(root / 'container_id.txt').open('w'))\n",
        "    reuse_running_server = bool(plan.get('reuse_running_server', False))\n"
        "    if reuse_running_server:\n"
        "        existing = json.loads(subprocess.check_output(\n"
        "            ['sudo', 'docker', 'inspect', plan['container']], text=True))[0]\n"
        "        expected_mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])\n"
        "        actual_mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in existing['Mounts'])\n"
        "        if (not existing['State'].get('Running') or existing['Image'] != source['Image']\n"
        "                or existing['Config']['Entrypoint'] != ['vllm', 'serve']\n"
        "                or list(existing['Config']['Cmd']) != command or actual_mounts != expected_mounts\n"
        "                or existing['HostConfig'].get('NetworkMode') != 'host'\n"
        "                or existing['HostConfig'].get('IpcMode') != 'host'):\n"
        "            raise RuntimeError('Running model container identity differs from frozen server')\n"
        "        write_json(root / 'container_reuse.json', {\n"
        "            'status': 'identity_verified_running_container_reused',\n"
        "            'container': plan['container'], 'observed_unix': time.time()})\n"
        "    else:\n"
        "        subprocess.run(create, check=True, stdout=(root / 'container_id.txt').open('w'))\n",
        "running container reuse",
    )
    text = replace_once(
        text,
        "                subprocess.run(['sudo', 'docker', 'start', plan['container']], check=True,\n"
        "                    stdout=(folder / 'server_start.txt').open('w'))\n",
        "                if reuse_running_server:\n"
        "                    write_json(folder / 'server_start.json', {\n"
        "                        'status': 'already_running_identity_verified',\n"
        "                        'container': plan['container'], 'observed_unix': time.time()})\n"
        "                else:\n"
        "                    subprocess.run(['sudo', 'docker', 'start', plan['container']], check=True,\n"
        "                        stdout=(folder / 'server_start.txt').open('w'))\n",
        "skip redundant server start",
    )
    text = replace_once(
        text,
        "                subprocess.run(['sudo', 'docker', 'stop', '--time', '30', plan['container']],\n"
        "                    stdout=(folder / 'server_stop.txt').open('w'), check=True)\n",
        "                if reuse_running_server or plan.get('keep_server_running_after_run', False):\n"
        "                    write_json(folder / 'server_retained.json', {\n"
        "                        'status': 'running_for_compatible_successor',\n"
        "                        'container': plan['container'], 'retained_unix': time.time()})\n"
        "                else:\n"
        "                    subprocess.run(['sudo', 'docker', 'stop', '--time', '30', plan['container']],\n"
        "                        stdout=(folder / 'server_stop.txt').open('w'), check=True)\n",
        "retain running server",
    )
    path.write_text(text)


def patch_public_seed_policy(path: Path) -> None:
    text = path.read_text()
    text = replace_once(
        text,
        "_PUBLIC_SEED = 20260918",
        "_PUBLIC_SEED = 20260919",
        "public comparison seed",
    )
    path.write_text(text)


def freeze_arm(source_plan: dict, arm: dict, predecessor_remote: Path) -> dict:
    target_parent = RUNS / f"{arm['run_id']}_prepared"
    target = target_parent / "bundle"
    if target_parent.exists():
        raise FileExistsError(target_parent)
    pending = target_parent.with_name(target_parent.name + f".pending-{os.getpid()}")
    shutil.copytree(SOURCE, pending / "bundle", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    bundle = pending / "bundle"
    shutil.copy2(ROOT / "scripts/opencode_first_candidate_verifier_receipt.py", bundle / "scripts")
    patch_evaluator(bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    patch_fallback(bundle / "scripts/run_nvarc_opencode_fallback.py")
    patch_command_builder(bundle / "scripts/run_rlm_vision_pair.py")
    patch_running_server_controller(bundle / "scripts/run_rlm_vision_pair.py")
    patch_public_seed_policy(bundle / "scripts/opencode_matched_eval_policy.py")

    plan_path = bundle / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    run_id = arm["run_id"]
    remote_output = REMOTE_RUNS / run_id
    plan.update({
        "run_id": run_id,
        "experiment": run_id,
        "container": arm["container"],
        "seed": PAIR_SEED,
        "receipt_pair_seed": PAIR_SEED,
        "receipt_pair_arm": arm["name"],
        "receipt_pair_position": 1 if arm["name"] == "control" else 2,
        "first_candidate_verifier_receipt": bool(arm["enabled"]),
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "remote_bundle": str(remote_output / "bundle"),
        "remote_output": str(remote_output),
        "predecessor": str(predecessor_remote),
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "dispatch_status": "conditional_prepared_not_dispatched",
        "purpose": (
            "Matched feasibility screen of candidate-bound feedback from the already-run "
            "first training verifier into the existing thinking-repair response."
        ),
        "comparison_scope": (
            "Same exposed transfer30/49 panel and order, Qwen3.8-27B NVFP4/vLLM, c15 "
            "continuous admission, 65K root context, prompts/tools, full rescue and thinking "
            "repair, seed 20260919, and 3600-second startup-through-cleanup clock. Only delivery "
            "of the candidate-bound existing-verifier receipt to thinking repair differs."
        ),
        "comparison_limit": (
            "One paired-seed exposed-panel mechanism screen. It cannot promote the treatment "
            "without paired replication and independent confirmation."
        ),
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "policy_frozen": True,
        "container": RETAINED_CONTAINER,
        "external_budget_seconds": WARM_RUN_BUDGET_SECONDS,
        "budget_note": (
            "Warm-server mechanism screen debited by the median of 10 recent comparable "
            "cold starts and post-generation cleanup observations to retain a 3600-second "
            "deployment-equivalent budget."
        ),
        "reuse_running_server": True,
        "keep_server_running_after_run": True,
        "retained_server_source_run_id": RETAINED_SERVER_SOURCE_RUN_ID,
        "deployment_equivalent_budget_seconds": DEPLOYMENT_BUDGET_SECONDS,
        "cold_start_debit_seconds": COLD_START_DEBIT_SECONDS,
        "cleanup_debit_seconds": CLEANUP_DEBIT_SECONDS,
        "runtime_calibration_path": "docs/experiments/qwen38_nvfp4_c15_cold_start_calibration_20260915.json",
    })
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    smoke = mechanism_smoke(bundle)
    for path in (
        bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py",
        bundle / "scripts/run_nvarc_opencode_fallback.py",
        bundle / "scripts/run_rlm_vision_pair.py",
        bundle / "scripts/opencode_first_candidate_verifier_receipt.py",
    ):
        subprocess.run([sys.executable, "-m", "py_compile", str(path)], check=True)
    remove_generated_bytecode(bundle)
    manifest(bundle)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
    pending.rename(target_parent)
    return {
        "name": arm["name"],
        "run_id": run_id,
        "bundle": str(target),
        "container": arm["container"],
        "predecessor": str(predecessor_remote),
        "first_candidate_verifier_receipt": bool(arm["enabled"]),
        "manifest_sha256": sha(target / "SHA256SUMS"),
        "plan_sha256": sha(target / "PLAN.json"),
        "mechanism_smoke": smoke,
    }


def validate_existing_arm(arm: dict, predecessor_remote: Path) -> dict:
    target = RUNS / f"{arm['run_id']}_prepared/bundle"
    if not target.is_dir():
        raise FileNotFoundError(target)
    plan = json.loads((target / "PLAN.json").read_text())
    expected = {
        "run_id": arm["run_id"],
        "container": arm["container"],
        "predecessor": str(predecessor_remote),
        "first_candidate_verifier_receipt": bool(arm["enabled"]),
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "dispatch_status": "conditional_prepared_not_dispatched",
    }
    for key, value in expected.items():
        if plan.get(key) != value:
            raise RuntimeError(f"existing {arm['name']} {key}: expected {value!r}, got {plan.get(key)!r}")
    remove_generated_bytecode(target)
    smoke = mechanism_smoke(target)
    remove_generated_bytecode(target)
    manifest(target)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=target, check=True)
    return {
        "name": arm["name"],
        "run_id": arm["run_id"],
        "bundle": str(target),
        "container": arm["container"],
        "predecessor": str(predecessor_remote),
        "first_candidate_verifier_receipt": bool(arm["enabled"]),
        "manifest_sha256": sha(target / "SHA256SUMS"),
        "plan_sha256": sha(target / "PLAN.json"),
        "mechanism_smoke": smoke,
    }


def compare_arms(rows: list[dict]) -> dict:
    left = Path(rows[0]["bundle"])
    right = Path(rows[1]["bundle"])
    names = sorted(
        str(p.relative_to(left)) for p in left.rglob("*") if p.is_file()
    )
    if names != sorted(str(p.relative_to(right)) for p in right.rglob("*") if p.is_file()):
        raise RuntimeError("pair file inventories differ")
    differences = []
    equal_hashes = {}
    for name in names:
        lh, rh = sha(left / name), sha(right / name)
        if lh != rh:
            differences.append(name)
        elif name in {
            "scripts/eval_opencode_precommit_reconcile_arc2.py",
            "scripts/run_nvarc_opencode_fallback.py",
            "scripts/run_rlm_vision_pair.py",
            "scripts/opencode_first_candidate_verifier_receipt.py",
        }:
            equal_hashes[name] = lh
    if differences != ["PLAN.json", "SHA256SUMS"]:
        raise RuntimeError(f"unexpected pair differences: {differences}")
    left_plan = json.loads((left / "PLAN.json").read_text())
    right_plan = json.loads((right / "PLAN.json").read_text())
    allowed = {
        "run_id", "experiment", "remote_bundle", "remote_output", "predecessor",
        "receipt_pair_arm", "receipt_pair_position", "first_candidate_verifier_receipt",
    }
    changed = sorted(k for k in set(left_plan) | set(right_plan) if left_plan.get(k) != right_plan.get(k))
    if set(changed) != allowed:
        raise RuntimeError(f"unexpected PLAN differences: {changed}")
    return {
        "file_differences": differences,
        "plan_differences": changed,
        "identical_instrumentation_sha256": equal_hashes,
        "only_behavioral_setting": "first_candidate_verifier_receipt",
    }


def main() -> None:
    if RECEIPT.exists() or NOTE.exists():
        raise FileExistsError(RECEIPT if RECEIPT.exists() else NOTE)
    source_plan = ensure_source()
    rows = []
    predecessor = REMOTE_RUNS / PREDECESSOR_ID
    for arm in ARMS:
        target = RUNS / f"{arm['run_id']}_prepared/bundle"
        row = validate_existing_arm(arm, predecessor) if target.is_dir() else freeze_arm(source_plan, arm, predecessor)
        rows.append(row)
        predecessor = REMOTE_RUNS / arm["run_id"]
    comparison = compare_arms(rows)
    result = {
        "schema": "opencode-c15-first-candidate-receipt-pair-preparation-v6",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "generated_unix": __import__("time").time(),
        "source_run_id": SOURCE_ID,
        "source_bundle": str(SOURCE),
        "source_manifest_sha256": sha(SOURCE / "SHA256SUMS"),
        "predecessor_run_id": PREDECESSOR_ID,
        "pair_seed": PAIR_SEED,
        "task_count": 30,
        "query_count": 49,
        "concurrency": 15,
        "warm_run_budget_seconds_each": WARM_RUN_BUDGET_SECONDS,
        "deployment_equivalent_budget_seconds_each": DEPLOYMENT_BUDGET_SECONDS,
        "cold_start_debit_seconds_each": COLD_START_DEBIT_SECONDS,
        "cleanup_debit_seconds_each": CLEANUP_DEBIT_SECONDS,
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "arms": rows,
        "pair_validation": comparison,
        "dispatch_gate": (
            "Upload and dispatch only after the v6 integration gate passes, the retained "
            "server identity is verified live, and the operational preregistration is frozen."
        ),
    }
    RECEIPT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    NOTE.write_text(
        "# First-candidate verifier-receipt pair\n\n"
        "Corrected after GPT-6 Pro source review and prepared locally on 2026-09-15; **not uploaded, queued, run, or scored**.\n\n"
        "This one-seed feasibility pair uses the retained rescue-ON transfer30/49 policy. "
        "The control and treatment contain identical receipt instrumentation; only the PLAN "
        "flag controlling delivery of the candidate-bound existing-verifier diagnostic differs. "
        "The treatment adds no verifier invocation and fails closed to the control prompt when "
        "the candidate or protected training context does not match.\n\n"
        "It is frozen pending the v6 integration gate, retained-server identity check, and "
        "operational preregistration. The public comparison seed contract is consistently set "
        "to 20260919 in both arms. One favorable "
        "pair would require paired replication and independent confirmation before promotion.\n"
    )
    print(RECEIPT)


if __name__ == "__main__":
    main()
