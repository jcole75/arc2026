#!/usr/bin/env python3
"""Prepare a matched 27B early-runnable-hypothesis pair without dispatch.

The source is the already reviewed metadata-v3 native-compaction control bundle.
This utility copies that bundle to two new 8T run roots, applies only the
content-bound ``--early-runnable-hypothesis`` propagation needed by the
current opt-in implementation, and regenerates the command/manifest receipts.
It never starts a model, queue, proxy, solver, Docker container, or remote
process.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any


SOURCE_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm_27b_native_continue_random15_20260909_metadata_v3/control_bundle"
)
CONTROL_RUN_ID = "opencode_rlm_27b_early_hypothesis_control_random15_20260909"
TREATMENT_RUN_ID = "opencode_rlm_27b_early_hypothesis_random15_20260909"
CONTROL_ROOT = Path("/media/jcole75/8T/arc2026-runs") / CONTROL_RUN_ID
TREATMENT_ROOT = Path("/media/jcole75/8T/arc2026-runs") / TREATMENT_RUN_ID
PAIR_ROOT = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_pair_20260909")
RECOVERY_PREDECESSOR = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_27b_native_continue_random15_20260909"
)

INPUT_FILES = (
    "challenges.json",
    "empty_baseline.json",
    "INPUT_RECEIPT.json",
    "SOURCE_PANEL_MANIFEST.json",
)
PATCHED_FILES = (
    "scripts/arc_opencode_autonomous_contract.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/run_nvarc_opencode_fallback.py",
    "scripts/run_rlm_vision_pair.py",
)
EARLY_ADDENDUM = (
    "As soon as you have a concrete transformation hypothesis, implement it in "
    "solver.py and check it with python3 tests.py. Use the training-pair feedback "
    "to refine the hypothesis and keep solver.py updated as you work."
)
EARLY_ADDENDUM_SHA256 = hashlib.sha256(EARLY_ADDENDUM.encode()).hexdigest()
EARLY_EFFECTIVE_SHA256 = hashlib.sha256(
    (
        "You are executing an autonomous ARC job. There is no interactive user. "
        "Implement a general transform in solver.py, test it on training examples only, "
        "resolve ambiguity by choosing the best supported hypothesis rather than asking "
        "the user, and save the artifact.\n\n" + EARLY_ADDENDUM
    ).encode()
).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha(value: Any) -> str:
    return sha256_bytes(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(bundle: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in entries:
            raise ValueError(f"unsafe or duplicate manifest path: {name}")
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle.resolve()) or not path.is_file():
            raise ValueError(f"manifest path is missing or escapes bundle: {name}")
        observed = sha256_file(path)
        if observed != digest:
            raise ValueError(f"manifest mismatch for {name}: {observed} != {digest}")
        entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS" or "__pycache__" in path.parts:
            continue
        rows.append(f"{sha256_file(path)}  {path.relative_to(bundle).as_posix()}")
    content = "\n".join(rows) + "\n"
    (bundle / "SHA256SUMS").write_text(content, encoding="utf-8")
    return sha256_bytes(content.encode())


def source_snapshot(bundle: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for root in (bundle / "scripts", bundle / "src"):
        for path in sorted(root.rglob("*.py")):
            files[path.relative_to(bundle).as_posix()] = sha256_file(path)
    return {"files": files, "sha256": canonical_sha(files), "count": len(files)}


def patch_contract_module(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    if "EARLY_RUNNABLE_HYPOTHESIS_SCHEMA" in original:
        raise ValueError(f"early hypothesis patch already present: {path}")
    marker = 'CONTRACT_SEPARATOR = "\\n\\n"\n'
    constants = (
        marker
        + '\n'
        + '# Opt-in treatment text is content-bound in task/resume provenance.\n'
        + 'EARLY_RUNNABLE_HYPOTHESIS_SCHEMA = "opencode-early-runnable-hypothesis-v1"\n'
        + 'EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM = (\n'
        + '    "As soon as you have a concrete transformation hypothesis, implement it in "\n'
        + '    "solver.py and check it with python3 tests.py. Use the training-pair feedback "\n'
        + '    "to refine the hypothesis and keep solver.py updated as you work."\n'
        + ')\n'
        + 'EARLY_RUNNABLE_HYPOTHESIS_SHA256 = hashlib.sha256(\n'
        + '    EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM.encode("utf-8")\n'
        + ').hexdigest()\n'
    )
    if original.count(marker) != 1:
        raise ValueError("contract separator marker not found exactly once")
    patched = original.replace(marker, constants, 1)
    fn_marker = "\n\ndef _mapping_copy"
    function = (
        "\n\ndef effective_autonomous_artifact_contract(*, early_runnable_hypothesis=False) -> str:\n"
        '    """Return the exact autonomous instruction for this opt-in arm."""\n'
        "    if type(early_runnable_hypothesis) is not bool:\n"
        '        raise AutonomousContractError("early_runnable_hypothesis must be a boolean")\n'
        "    if not early_runnable_hypothesis:\n"
        "        return AUTONOMOUS_ARTIFACT_CONTRACT\n"
        "    return AUTONOMOUS_ARTIFACT_CONTRACT + CONTRACT_SEPARATOR + EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM\n"
    )
    if patched.count(fn_marker) != 1:
        raise ValueError("contract function insertion marker not found exactly once")
    patched = patched.replace(fn_marker, function + fn_marker, 1)
    old_exports = '    "CONTRACT_SCHEMA",\n'
    new_exports = (
        old_exports
        + '    "EARLY_RUNNABLE_HYPOTHESIS_ADDENDUM",\n'
        + '    "EARLY_RUNNABLE_HYPOTHESIS_SCHEMA",\n'
        + '    "EARLY_RUNNABLE_HYPOTHESIS_SHA256",\n'
    )
    if patched.count(old_exports) != 1:
        raise ValueError("contract export marker not found exactly once")
    patched = patched.replace(old_exports, new_exports, 1)
    export_marker = '    "append_autonomous_artifact_contract",\n'
    if patched.count(export_marker) != 1:
        raise ValueError("contract function export marker not found exactly once")
    patched = patched.replace(
        export_marker, export_marker + '    "effective_autonomous_artifact_contract",\n', 1
    )
    path.write_text(patched, encoding="utf-8")
    return {
        "path": str(path.name),
        "baseline_sha256": sha256_bytes(original.encode()),
        "patched_sha256": sha256_file(path),
        "addendum_sha256": EARLY_ADDENDUM_SHA256,
        "effective_prompt_sha256": EARLY_EFFECTIVE_SHA256,
    }


def patch_evaluator(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    if "def early_runnable_hypothesis_identity" in original:
        raise ValueError(f"early hypothesis evaluator patch already present: {path}")
    start = original.index("def autonomous_artifact_identity")
    end = original.index("def native_repl_tool_identity", start)
    identity = '''def early_runnable_hypothesis_identity(args: argparse.Namespace) -> dict[str, Any]:
    """Return content-bound identity for the opt-in early runnable checkpoint."""
    values = vars(args) if hasattr(args, "__dict__") else {}
    enabled = values.get("early_runnable_hypothesis", False)
    if type(enabled) is not bool:
        raise ValueError("early_runnable_hypothesis must be a boolean")
    if not enabled:
        return {}
    if not bool(getattr(args, "autonomous_artifact_contract", False)):
        raise ValueError("--early-runnable-hypothesis requires --autonomous-artifact-contract")
    from arc_opencode_autonomous_contract import (
        EARLY_RUNNABLE_HYPOTHESIS_SCHEMA,
        EARLY_RUNNABLE_HYPOTHESIS_SHA256,
        effective_autonomous_artifact_contract,
    )
    effective_sha256 = hashlib.sha256(
        effective_autonomous_artifact_contract(early_runnable_hypothesis=True).encode("utf-8")
    ).hexdigest()
    return {
        "early_runnable_hypothesis": True,
        "early_runnable_hypothesis_schema": EARLY_RUNNABLE_HYPOTHESIS_SCHEMA,
        "early_runnable_hypothesis_sha256": EARLY_RUNNABLE_HYPOTHESIS_SHA256,
        "early_runnable_hypothesis_effective_prompt_sha256": effective_sha256,
    }


def autonomous_artifact_identity(args: argparse.Namespace) -> dict[str, Any]:
    early_identity = early_runnable_hypothesis_identity(args)
    if not getattr(args, "autonomous_artifact_contract", False):
        return {}
    from arc_opencode_autonomous_contract import AUTONOMOUS_ARTIFACT_CONTRACT, CONTRACT_SCHEMA
    identity: dict[str, Any] = {
        "autonomous_artifact_contract": CONTRACT_SCHEMA,
        "autonomous_artifact_contract_sha256": hashlib.sha256(
            AUTONOMOUS_ARTIFACT_CONTRACT.encode("utf-8")
        ).hexdigest(),
    }
    identity.update(early_identity)
    return identity


'''
    patched = original[:start] + identity + original[end:]
    start = patched.index("def configure_autonomous_artifact")
    end = patched.index("def parse_rlm_helper_max_tokens", start)
    config = '''def configure_autonomous_artifact(scratch_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Opt in without replacing the native provider prompt or changing budgets."""
    identity = autonomous_artifact_identity(args)
    if not identity:
        return {}
    from arc_opencode_autonomous_contract import (
        effective_autonomous_artifact_contract, write_autonomous_artifact_config,
    )
    instruction_name = "autonomous-artifact-contract.txt"
    contract = effective_autonomous_artifact_contract(
        early_runnable_hypothesis=bool(getattr(args, "early_runnable_hypothesis", False))
    )
    (scratch_dir / instruction_name).write_text(contract + "\\n", encoding="utf-8")
    receipt = write_autonomous_artifact_config(
        scratch_dir / "opencode.json", instruction_path="./" + instruction_name,
        contract=contract,
    )
    return {**identity, "config_receipt": receipt}


'''
    patched = patched[:start] + config + patched[end:]
    parser_marker = '    parser.add_argument(\n        "--rlm-helper-max-tokens",\n'
    parser_add = '''    parser.add_argument(
        "--early-runnable-hypothesis", action="store_true",
        help=("Opt in to the early runnable solver.py checkpoint addendum; "
              "requires --autonomous-artifact-contract."),
    )
'''
    if patched.count(parser_marker) != 1:
        raise ValueError("evaluator parser marker not found exactly once")
    patched = patched.replace(parser_marker, parser_add + parser_marker, 1)
    return_marker = "    return parser.parse_args()\n\n\ndef main"
    return_replacement = (
        "    args = parser.parse_args()\n"
        "    if args.early_runnable_hypothesis and not args.autonomous_artifact_contract:\n"
        "        parser.error('--early-runnable-hypothesis requires --autonomous-artifact-contract')\n"
        "    return args\n\n\ndef main"
    )
    if patched.count(return_marker) != 1:
        raise ValueError("evaluator parse return marker not found exactly once")
    patched = patched.replace(return_marker, return_replacement, 1)
    path.write_text(patched, encoding="utf-8")
    return {
        "path": str(path.name),
        "baseline_sha256": sha256_bytes(original.encode()),
        "patched_sha256": sha256_file(path),
        "changes": ["content-bound identity", "effective instruction config", "CLI flag/validation"],
    }


def patch_fallback(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    if "--early-runnable-hypothesis" in original:
        raise ValueError(f"early hypothesis fallback patch already present: {path}")
    parser_marker = "    parser.add_argument('--rlm-helper-max-tokens',"
    parser_add = (
        "    parser.add_argument('--early-runnable-hypothesis', action='store_true',\n"
        "                        help=('Opt in to the early runnable solver.py checkpoint addendum; '\n"
        "                              'requires --autonomous-artifact-contract.'))\n"
    )
    if original.count(parser_marker) != 1:
        raise ValueError("fallback parser marker not found exactly once")
    patched = original.replace(parser_marker, parser_add + parser_marker, 1)
    parse_marker = "    return parser.parse_args()\n\n\ndef main"
    parse_replacement = (
        "    args = parser.parse_args()\n"
        "    if args.early_runnable_hypothesis and not args.autonomous_artifact_contract:\n"
        "        parser.error('--early-runnable-hypothesis requires --autonomous-artifact-contract')\n"
        "    return args\n\n\ndef main"
    )
    if patched.count(parse_marker) != 1:
        raise ValueError("fallback parse return marker not found exactly once")
    patched = patched.replace(parse_marker, parse_replacement, 1)
    main_marker = "    if args.proot_native_tools_verified and ("
    identity = (
        "    try:\n"
        "        protocol.autonomous_artifact_identity(args)\n"
        "    except ValueError as exc:\n"
        "        raise SystemExit(str(exc)) from exc\n"
    )
    if patched.count(main_marker) != 1:
        raise ValueError("fallback main insertion marker not found exactly once")
    patched = patched.replace(main_marker, identity + main_marker, 1)
    path.write_text(patched, encoding="utf-8")
    return {
        "path": str(path.name),
        "baseline_sha256": sha256_bytes(original.encode()),
        "patched_sha256": sha256_file(path),
        "changes": ["CLI flag/validation", "runtime identity validation"],
    }


def patch_driver(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    if "def validate_early_runnable_hypothesis_plan" in original:
        raise ValueError(f"early hypothesis driver patch already present: {path}")
    marker = "\n\nEARLY_SOURCE_BUNDLE_FILES = frozenset({"
    validator = '''

def validate_early_runnable_hypothesis_plan(plan):
    """Validate the opt-in before generation command construction."""
    contract = plan.get('autonomous_artifact_contract', False)
    if type(contract) is not bool:
        raise ValueError('autonomous_artifact_contract must be a boolean')
    early = plan.get('early_runnable_hypothesis', False)
    if type(early) is not bool:
        raise ValueError('early_runnable_hypothesis must be a boolean')
    if early and contract is not True:
        raise ValueError('early_runnable_hypothesis requires autonomous_artifact_contract=true')
    return early
'''
    if original.count(marker) != 1:
        raise ValueError("driver insertion marker not found exactly once")
    patched = original.replace(marker, validator + marker, 1)
    generation_marker = "def generation_command(plan, arm, folder, bundle):\n    \"\"\"Select a frozen policy without changing the legacy vision pair.\"\"\"\n"
    if patched.count(generation_marker) != 1:
        raise ValueError("driver generation marker not found exactly once")
    patched = patched.replace(
        generation_marker,
        generation_marker + "    validate_early_runnable_hypothesis_plan(plan)\n",
        1,
    )
    auto_block = (
        "        if bool(plan.get('autonomous_artifact_contract', False)):\n"
        "            run.insert(run.index('--detailed-training-feedback'), '--autonomous-artifact-contract')\n"
    )
    auto_block_generic = (
        "    if bool(plan.get('autonomous_artifact_contract', False)):\n"
        "        run.insert(run.index('--detailed-training-feedback'), '--autonomous-artifact-contract')\n"
    )
    early_block = (
        "        if bool(plan.get('early_runnable_hypothesis', False)):\n"
        "            run.insert(run.index('--detailed-training-feedback'), '--early-runnable-hypothesis')\n"
    )
    early_block_generic = (
        "    if bool(plan.get('early_runnable_hypothesis', False)):\n"
        "        run.insert(run.index('--detailed-training-feedback'), '--early-runnable-hypothesis')\n"
    )
    if patched.count(auto_block) != 1 or patched.count(auto_block_generic) != 1:
        raise ValueError("driver autonomous flag blocks not found once at each indentation")
    patched = patched.replace(auto_block, auto_block + early_block, 1)
    patched = patched.replace(auto_block_generic, auto_block_generic + early_block_generic, 1)
    path.write_text(patched, encoding="utf-8")
    return {
        "path": str(path.name),
        "baseline_sha256": sha256_bytes(original.encode()),
        "patched_sha256": sha256_file(path),
        "changes": ["plan validation", "matched/generic generation flag propagation"],
    }


def patch_bundle(bundle: Path) -> dict[str, Any]:
    changes = {}
    changes["scripts/arc_opencode_autonomous_contract.py"] = patch_contract_module(
        bundle / "scripts/arc_opencode_autonomous_contract.py"
    )
    changes["scripts/eval_opencode_precommit_reconcile_arc2.py"] = patch_evaluator(
        bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    )
    changes["scripts/run_nvarc_opencode_fallback.py"] = patch_fallback(
        bundle / "scripts/run_nvarc_opencode_fallback.py"
    )
    changes["scripts/run_rlm_vision_pair.py"] = patch_driver(
        bundle / "scripts/run_rlm_vision_pair.py"
    )
    return changes


def build_plan(base: dict[str, Any], *, role: str, run_id: str, root: Path,
               model_port: int, capture_port: int, patch_info: dict[str, Any],
               source_bundle: Path, prepared_utc: str) -> dict[str, Any]:
    plan = copy.deepcopy(base)
    treatment = role == "treatment"
    pair_id = TREATMENT_RUN_ID
    remote_bundle = f"/lambda/nfs/east-3/arc2026-drm/bundles/{run_id}"
    remote_output = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
    predecessor = RECOVERY_PREDECESSOR if role == "control" else (
        f"/lambda/nfs/east-3/arc2026-drm/runs/{CONTROL_RUN_ID}"
    )
    predecessor_schema = (
        "opencode-native-compaction-pair-predecessor-gate-v2"
        if role == "control" else "opencode-rlm-27b-early-hypothesis-pair-v1"
    )
    arm = copy.deepcopy(plan["arms"][0])
    arm.update({"name": "text", "native_compaction_continue": False})
    plan["arms"] = [arm]
    plan.update({
        "run_id": run_id,
        "experiment": run_id,
        "matched_pair_id": pair_id,
        "matched_pair_role": role,
        "matched_control_run_id": CONTROL_RUN_ID,
        "matched_treatment_run_id": TREATMENT_RUN_ID,
        "prepared_artifact_root": str(root),
        "prepared_on_8t": True,
        "prepared_utc": prepared_utc,
        "status_at_freeze": "prepared_not_dispatched",
        "dispatch_status": "prepared_not_dispatched",
        "remote_bundle": remote_bundle,
        "remote_output": remote_output,
        "model_port": model_port,
        "capture_port": capture_port,
        "container": f"arc-rlm-27b-early-hypothesis-{role}-random15-20260909",
        "native_compaction_continue": False,
        "native_compaction_continue_plugin_sha256": None,
        "native_compaction_continue_plugin_module_sha256": None,
        "early_runnable_hypothesis": treatment,
        "early_runnable_hypothesis_schema": (
            "opencode-early-runnable-hypothesis-v1" if treatment else None
        ),
        "early_runnable_hypothesis_sha256": EARLY_ADDENDUM_SHA256 if treatment else None,
        "early_runnable_hypothesis_effective_prompt_sha256": (
            EARLY_EFFECTIVE_SHA256 if treatment else None
        ),
        "autonomous_artifact_contract": True,
        "compaction_policy": "qwen27_nonthinking_matched",
        "native_compaction_continue": False,
        "sampling_seed_transport": {
            "plan_seed": int(base["seed"]),
            "driver_environment": "ARC_OPENCODE_SAMPLING_SEED",
            "driver_sets_before_generation": True,
            "driver_source": "scripts/run_rlm_vision_pair.py",
            "request_rewriter_source": "src/modules/opencode_arc_runner.py",
            "fallback_cli_argument": None,
            "model_server_startup_argument": None,
            "scope": "generation-request sampling seed; not a vLLM startup flag",
        },
        "single_arm_command_reference": "matched_public_rlm_plus_compaction",
        "single_arm_command_reference_role": (
            "operational command-template selector only; not a historical match or result reference"
        ),
        "predecessor": predecessor,
        "predecessor_summary_path": predecessor + "/COMPLETED",
        "predecessor_success_marker": "COMPLETED",
        "predecessor_terminal_marker": "TERMINAL",
        "predecessor_failure_policy": "require_success",
        "predecessor_gate": None,
        "predecessor_contract": {
            "schema": predecessor_schema,
            "path": predecessor,
            "summary_path": predecessor + "/COMPLETED",
            "terminal_marker": "TERMINAL",
            "success_marker": "COMPLETED",
            "failure_policy": "fail_closed",
            "require_empty_gpu_after_gate": True,
            "require_no_failed_marker": True,
            "operational_gate": "ordinary_frozen_runner_terminal_then_completed",
        },
        "gate_scope": (
            "Control waits for the existing native-compaction pair terminal+completed; "
            "treatment waits for this matched control terminal+completed. Both then use "
            "the frozen empty-GPU gate. This preparation is not queued."
        ),
        "pair_execution_mode": "separate_single_arm_bundles_matched_by_frozen_inputs_and_argv",
        "public_eval_comparison": False,
        "public_eval_single_arm": True,
        "single_factor_treatment": {
            "factor": "early runnable hypothesis prompt addendum",
            "flag": "--early-runnable-hypothesis",
            "control_enabled": False,
            "treatment_enabled": True,
            "arm_enabled": treatment,
            "prompt_addendum_sha256": EARLY_ADDENDUM_SHA256,
            "effective_prompt_sha256": EARLY_EFFECTIVE_SHA256,
            "native_compaction_continue": False,
            "native_compaction_continue_treatment": False,
            "model_or_server_settings_changed": False,
            "input_or_prompt_settings_changed": treatment,
            "terminal_artifact_recovery": False,
            "historical_comparison_allowed": False,
        },
        "source_overrides": {
            "base_bundle": str(source_bundle),
            "base_manifest_sha256": sha256_file(source_bundle / "SHA256SUMS"),
            "patch_scope": "only four opt-in flag/identity propagation files",
            "patched_files": patch_info,
            "source_files_identical_between_arms": True,
        },
        "metadata_revision": "early-runnable-hypothesis-v1",
        "driver_patch": patch_info["scripts/run_rlm_vision_pair.py"],
        "source_snapshot_role": "metadata-v3 control bundle plus minimal early-hypothesis propagation patch",
        "purpose": (
            "Prepare-only matched random15 27B ablation for the exact early runnable "
            "hypothesis addendum; no inference, queue, remote staging, or score claim."
        ),
        "compaction_treatment_difference": (
            "Both arms disable native compaction continuation and preserve the same "
            "qwen27_nonthinking_matched routing policy; treatment alone adds the "
            "early runnable hypothesis addendum and --early-runnable-hypothesis."
        ),
        "comparison_limits": (
            "This is a future prepared pair, not a result. The control is explicitly "
            "derived from the metadata-v3 native control and the treatment differs by "
            "one opt-in prompt flag; both remain unqueued until separately reviewed."
        ),
        "source_ancestry": {
            "prepared_from_bundle": str(source_bundle),
            "prepared_from_run_id": base.get("run_id"),
            "prepared_from_plan_sha256": sha256_file(source_bundle / "PLAN.json"),
            "prepared_from_manifest_sha256": sha256_file(source_bundle / "SHA256SUMS"),
            "metadata_v3_control_bundle": True,
            "native_compaction_source_role": "ancestry only; native_compaction_continue is false in both arms",
            "historical_source_bundle_run_id": base.get("source_bundle_run_id"),
            "historical_source_bundle_plan_sha256": base.get("source_bundle_plan_sha256"),
            "historical_source_bundle_sums_sha256": base.get("source_bundle_sums_sha256"),
            "historical_reference_context": {
                "checkpoint_seconds": base.get("historical_reference_checkpoint_seconds"),
                "official_top2_target_points": base.get("official_top2_target_points"),
                "runtime_target_ratio_to_matched_original": base.get("runtime_target_ratio_to_matched_original"),
                "used_for_current_selection": False,
            },
        },
        "generation_command_owner": {
            "module": "scripts/run_rlm_vision_pair.py",
            "argv_must_match_prepared_bundle_driver": True,
            "patched_driver_sha256": sha256_file(
                root / "bundle/scripts/run_rlm_vision_pair.py"
            ),
        },
        "query_answers_used_for_selection": False,
        "query_solution_file_read": False,
        "query_outputs_on_remote": False,
        "terminal_artifact_recovery": False,
        "terminal_artifact_recovery_status": "disabled",
        "root_task_deadline": None,
        "run_deadline": None,
        "root_thinking_preserved": True,
    })
    # Do not carry operational identities from the native-compaction source
    # plan into this new pair.  Historical values remain under source_ancestry.
    for stale in (
        "control_generator_argv_sha256",
        "treatment_generator_argv_sha256",
        "treatment_runner_sha256",
        "metadata_revision_of",
        "source_bundle_plan_sha256",
        "source_bundle_run_id",
        "source_bundle_sums_sha256",
        "historical_reference_checkpoint_seconds",
        "official_top2_target_points",
        "runtime_target_ratio_to_matched_original",
        "supersession",
    ):
        plan.pop(stale, None)
    plan["predecessor_assignment"] = (
        "required successful metadata-v3 native treatment before the matched control arm"
        if role == "control" else
        "required successful early-hypothesis control arm before the treatment arm"
    )
    plan["predecessor_assignment_note"] = (
        "This prepared arm waits on the ordinary frozen runner TERMINAL+COMPLETED predecessor contract; "
        "no synthetic transport-canary gate is used."
    )
    plan["ports_note"] = (
        f"{model_port} model and {capture_port} capture are planned root-assigned ports; "
        "they must be checked free again at any future dispatch."
    )
    return plan


def actual_command(bundle: Path) -> list[str]:
    plan = load_json(bundle / "PLAN.json")
    source = bundle / "scripts/run_rlm_vision_pair.py"
    spec = importlib.util.spec_from_file_location(
        "_early_hypothesis_driver_" + sha256_file(source)[:12], source
    )
    if spec is None or spec.loader is None:
        raise ImportError(source)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(bundle / "scripts"), str(bundle)]
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    arm = plan["arms"][0]
    return [str(v) for v in module.generation_command(
        plan,
        arm,
        Path(plan["remote_output"]) / arm["name"],
        Path(plan["remote_bundle"]),
    )]


def parse_fallback(bundle: Path, command: list[str]) -> dict[str, Any]:
    code = r'''
import json, sys
from pathlib import Path
bundle = Path(sys.argv[1]).resolve()
argv = json.loads(sys.argv[2])
sys.dont_write_bytecode = True
sys.path[:0] = [str(bundle / "scripts"), str(bundle)]
sys.argv = [argv[2]] + argv[3:]
import run_nvarc_opencode_fallback as fallback
args = fallback.parse_args()
print(json.dumps({
    "early_runnable_hypothesis": bool(args.early_runnable_hypothesis),
    "autonomous_artifact_contract": bool(args.autonomous_artifact_contract),
    "native_compaction_continue": bool(args.native_compaction_continue),
    "seed": getattr(args, "seed", None),
    "concurrency": args.concurrency,
    "context_size": args.context_size,
    "output_limit": args.output_limit,
    "deadline_seconds": args.deadline_seconds,
    "no_task_timeout": args.no_task_timeout,
}, sort_keys=True))
'''
    result = subprocess.run(
        [sys.executable, "-c", code, str(bundle), json.dumps(command)],
        cwd=bundle,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"frozen fallback parser rejected command: {result.stderr or result.stdout}")
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"unexpected parser output: {result.stdout!r}")
    return json.loads(lines[0])


def normalize_command(command: list[str], plan: dict[str, Any], *, drop_early: bool = False) -> list[str]:
    replacements = {
        str(plan["remote_bundle"]): "<BUNDLE>",
        str(plan["remote_output"]): "<OUTPUT>",
        f"http://127.0.0.1:{plan['capture_port']}": "<CAPTURE>",
    }
    out = []
    for value in command:
        value = str(value)
        for old, new in replacements.items():
            value = value.replace(old, new)
        if drop_early and value == "--early-runnable-hypothesis":
            continue
        out.append(value)
    return out


def command_receipt(command: list[str], plan: dict[str, Any], bundle: Path, role: str) -> dict[str, Any]:
    parsed = parse_fallback(bundle, command)
    if parsed["concurrency"] != 15 or parsed["context_size"] != 65536 or parsed["output_limit"] != 32768:
        raise AssertionError("resource settings changed")
    if parsed["deadline_seconds"] != 0 or not parsed["no_task_timeout"]:
        raise AssertionError("uncapped task settings changed")
    if not parsed["autonomous_artifact_contract"]:
        raise AssertionError("autonomous contract missing")
    if parsed["native_compaction_continue"]:
        raise AssertionError("native compaction continuation must be disabled")
    expected_early = role == "treatment"
    if parsed["early_runnable_hypothesis"] != expected_early:
        raise AssertionError("early hypothesis parser state does not match arm")
    return {"argv": command, "argv_sha256": canonical_sha(command), "parser": parsed}


def update_commands(bundle: Path, plan: dict[str, Any], role: str, command: list[str], parsed: dict[str, Any]) -> None:
    path = bundle / "COMMANDS.json"
    data = load_json(path)
    predecessor_contract = plan.get("predecessor_contract") or {}
    require_empty_gpu = bool(predecessor_contract.get("require_empty_gpu_after_gate", False))
    data.update({
        "argv": command,
        "argv_sha256": canonical_sha(command),
        "dispatch_status": "prepared_not_dispatched",
        "generated_by": "scripts/prepare_opencode_early_runnable_hypothesis_pair_20260909.py:frozen_driver",
        "source_runner_sha256": sha256_file(bundle / "scripts/run_rlm_vision_pair.py"),
        "run_id": plan["run_id"],
        "matched_pair_id": plan["matched_pair_id"],
        "matched_pair_role": role,
        "native_compaction_continue": False,
        "native_compaction_continue_plugin_sha256": None,
        "early_runnable_hypothesis": role == "treatment",
        "early_runnable_hypothesis_sha256": plan["early_runnable_hypothesis_sha256"],
        "terminal_artifact_recovery": False,
        "parser_receipt": parsed,
        "predecessor": plan["predecessor"],
        "predecessor_failure_policy": plan["predecessor_failure_policy"],
        "predecessor_gate_schema": None,
        "predecessor_contract_schema": predecessor_contract.get("schema"),
        "predecessor_success_marker": plan["predecessor_success_marker"],
        "predecessor_terminal_marker": plan["predecessor_terminal_marker"],
        "gpu_gate": (
            "wait_for_empty_gpu_after_predecessor_terminal_and_completed"
            if require_empty_gpu else "none"
        ),
        "sampling_seed": plan["sampling_seed_transport"],
    })
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare() -> dict[str, Any]:
    source = SOURCE_BUNDLE.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    source_manifest = verify_manifest(source)
    source_manifest_sha = sha256_file(source / "SHA256SUMS")
    base_plan = load_json(source / "PLAN.json")
    if base_plan.get("seed") != 20260910 or base_plan.get("concurrency") != 15:
        raise ValueError("frozen base has unexpected seed/concurrency")
    if base_plan.get("panel") != "random15" or base_plan.get("task_count") != 15 or base_plan.get("query_count") != 23:
        raise ValueError("frozen base is not the expected random15 15/23 panel")
    if base_plan.get("root_context_size") != 65536 or base_plan.get("root_output_limit") != 32768:
        raise ValueError("frozen root settings changed")
    if base_plan.get("root_task_deadline") is not None or base_plan.get("run_deadline") is not None:
        raise ValueError("frozen base is not uncapped")
    if base_plan.get("autonomous_artifact_contract") is not True:
        raise ValueError("frozen base lacks autonomous artifact contract")
    if base_plan.get("single_arm_command_reference") != "matched_public_rlm_plus_compaction":
        raise ValueError("operational matched command selector changed")
    input_hashes = {name: sha256_file(source / name) for name in INPUT_FILES}
    for root in (CONTROL_ROOT, TREATMENT_ROOT, PAIR_ROOT):
        if root.exists():
            raise FileExistsError(f"refusing to overwrite prepared root: {root}")
    prepared_utc = datetime.now(timezone.utc).isoformat()
    specs = (
        ("control", CONTROL_RUN_ID, CONTROL_ROOT, 8042, 8043, False, RECOVERY_PREDECESSOR),
        ("treatment", TREATMENT_RUN_ID, TREATMENT_ROOT, 8044, 8045, True,
         f"/lambda/nfs/east-3/arc2026-drm/runs/{CONTROL_RUN_ID}"),
    )
    results: dict[str, Any] = {}
    for role, run_id, root, model_port, capture_port, treatment, predecessor in specs:
        root.mkdir(parents=True)
        bundle = root / "bundle"
        shutil.copytree(source, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        patch_info = patch_bundle(bundle)
        plan = build_plan(
            base_plan,
            role=role,
            run_id=run_id,
            root=root,
            model_port=model_port,
            capture_port=capture_port,
            patch_info=patch_info,
            source_bundle=source,
            prepared_utc=prepared_utc,
        )
        plan["predecessor"] = predecessor
        plan["predecessor_summary_path"] = predecessor + "/COMPLETED"
        (bundle / "PLAN.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        command = actual_command(bundle)
        parsed = command_receipt(command, plan, bundle, role)
        update_commands(bundle, plan, role, command, parsed)
        plan["generator_argv_sha256"] = parsed["argv_sha256"]
        plan["preflight_runner_sha256"] = sha256_file(bundle / "scripts/run_rlm_vision_pair.py")
        plan["dispatch_copy_runtime_runner_sha256"] = plan["preflight_runner_sha256"]
        plan["source_snapshot"] = source_snapshot(bundle)
        plan["source_overrides"]["source_snapshot_sha256"] = plan["source_snapshot"]["sha256"]
        (bundle / "PLAN.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_sha = rewrite_manifest(bundle)
        verified = verify_manifest(bundle)
        if len(verified) != len(source_manifest) + 0:
            # The copied source manifest and rewritten manifest should retain the
            # same set of files; the JSON contents change but file membership does not.
            if set(verified) != set(source_manifest):
                raise AssertionError("bundle file membership changed during preparation")
        if any(sha256_file(bundle / name) != input_hashes[name] for name in INPUT_FILES):
            raise AssertionError("an input file changed while preparing the arm")
        results[role] = {
            "run_id": run_id,
            "root": str(root),
            "bundle": str(bundle),
            "status": "prepared_not_dispatched",
            "remote_bundle": plan["remote_bundle"],
            "remote_output": plan["remote_output"],
            "model_port": model_port,
            "capture_port": capture_port,
            "early_runnable_hypothesis": treatment,
            "manifest_sha256": manifest_sha,
            "manifest_file_count": len(verified),
            "plan_sha256": sha256_file(bundle / "PLAN.json"),
            "commands_sha256": sha256_file(bundle / "COMMANDS.json"),
            "driver_sha256": sha256_file(bundle / "scripts/run_rlm_vision_pair.py"),
            "source_snapshot_sha256": plan["source_snapshot"]["sha256"],
            "input_hashes": {name: sha256_file(bundle / name) for name in INPUT_FILES},
            "command": parsed,
            "patches": patch_info,
        }
    control = load_json(CONTROL_ROOT / "bundle/PLAN.json")
    treatment = load_json(TREATMENT_ROOT / "bundle/PLAN.json")
    control_cmd = load_json(CONTROL_ROOT / "bundle/COMMANDS.json")["argv"]
    treatment_cmd = load_json(TREATMENT_ROOT / "bundle/COMMANDS.json")["argv"]
    if normalize_command(control_cmd, control) != normalize_command(treatment_cmd, treatment, drop_early=True):
        raise AssertionError("normalized generated argv differs beyond paths/capture/early flag")
    control_command_sha = canonical_sha(control_cmd)
    treatment_command_sha = canonical_sha(treatment_cmd)
    for role, root, plan in (
        ("control", CONTROL_ROOT, control),
        ("treatment", TREATMENT_ROOT, treatment),
    ):
        plan["control_generator_argv_sha256"] = control_command_sha
        plan["treatment_generator_argv_sha256"] = treatment_command_sha
        (root / "bundle/PLAN.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest_sha = rewrite_manifest(root / "bundle")
        verify_manifest(root / "bundle")
        results[role]["manifest_sha256"] = manifest_sha
        results[role]["plan_sha256"] = sha256_file(root / "bundle/PLAN.json")
    for rel in PATCHED_FILES:
        if sha256_file(CONTROL_ROOT / "bundle" / rel) != sha256_file(TREATMENT_ROOT / "bundle" / rel):
            raise AssertionError(f"patched source differs between arms: {rel}")
    for name in INPUT_FILES:
        if sha256_file(CONTROL_ROOT / "bundle" / name) != sha256_file(TREATMENT_ROOT / "bundle" / name):
            raise AssertionError(f"input differs between arms: {name}")
    pair_receipt = {
        "schema": "opencode-rlm-27b-early-runnable-hypothesis-pair-preparation-v1",
        "status": "prepared_not_dispatched",
        "inference_executed": False,
        "queue_action": False,
        "remote_action": False,
        "gpu_action": False,
        "query_solutions_read": False,
        "query_outputs_on_remote": False,
        "prepared_utc": prepared_utc,
        "source_bundle": str(source),
        "source_manifest_sha256": source_manifest_sha,
        "source_manifest_file_count": len(source_manifest),
        "source_manifest_unchanged": sha256_file(source / "SHA256SUMS") == source_manifest_sha,
        "input_hashes": input_hashes,
        "sampling_seed_transport": {
            "plan_seed": 20260910,
            "driver_environment": "ARC_OPENCODE_SAMPLING_SEED",
            "driver_sets_before_generation": True,
            "driver_source": "scripts/run_rlm_vision_pair.py",
            "request_rewriter_source": "src/modules/opencode_arc_runner.py",
            "fallback_cli_argument": None,
            "model_server_startup_argument": None,
            "scope": "generation-request sampling seed; parser seed=null is expected",
        },
        "early_addendum_sha256": EARLY_ADDENDUM_SHA256,
        "early_effective_prompt_sha256": EARLY_EFFECTIVE_SHA256,
        "normalized_argv_equal_after_treatment_flag_removal": True,
        "source_files_identical_between_arms": True,
        "native_compaction_continue": False,
        "predecessor_chain": {
            "control": RECOVERY_PREDECESSOR,
            "treatment": f"/lambda/nfs/east-3/arc2026-drm/runs/{CONTROL_RUN_ID}",
            "operational_gate": "ordinary frozen runner TERMINAL then COMPLETED; predecessor_gate remains null",
        },
        "arms": results,
        "limitations": [
            "Preparation only; no inference, queue marker, remote staging, or score claim.",
            "Control inherits metadata-v3 source ancestry but native compaction continuation is disabled in both arms.",
            "The pair must be revalidated at dispatch against its frozen manifests and predecessor receipts.",
        ],
    }
    PAIR_ROOT.mkdir(parents=True)
    (PAIR_ROOT / "PAIR_PREPARATION_RECEIPT.json").write_text(
        json.dumps(pair_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for role, root in (("control", CONTROL_ROOT), ("treatment", TREATMENT_ROOT)):
        receipt = {**pair_receipt, "role": role, "arm": results[role], "pair_receipt": str(PAIR_ROOT / "PAIR_PREPARATION_RECEIPT.json")}
        (root / "PREPARATION_RECEIPT.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (root / "PREPARATION_NOTES.md").write_text(
            f"# {results[role]['run_id']}\n\n"
            "Status: prepared_not_dispatched. No inference, queue, remote staging, or GPU action occurred.\n\n"
            f"This arm was copied from the metadata-v3 control bundle and uses the frozen operational command selector `matched_public_rlm_plus_compaction`. Native compaction continuation is disabled. Treatment flag: `{results[role]['early_runnable_hypothesis']}`.\n\n"
            f"The arm is chained after `{load_json(root / 'bundle/PLAN.json')['predecessor']}` and requires its ordinary TERMINAL+COMPLETED predecessor gate at any future dispatch.\n",
            encoding="utf-8",
        )
    return pair_receipt


def main() -> int:
    global SOURCE_BUNDLE, CONTROL_ROOT, TREATMENT_ROOT, PAIR_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, default=SOURCE_BUNDLE)
    parser.add_argument("--control-root", type=Path, default=CONTROL_ROOT)
    parser.add_argument("--treatment-root", type=Path, default=TREATMENT_ROOT)
    parser.add_argument("--pair-root", type=Path, default=PAIR_ROOT)
    args = parser.parse_args()
    SOURCE_BUNDLE, CONTROL_ROOT, TREATMENT_ROOT, PAIR_ROOT = (
        args.source_bundle, args.control_root, args.treatment_root, args.pair_root
    )
    print(json.dumps(prepare(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
