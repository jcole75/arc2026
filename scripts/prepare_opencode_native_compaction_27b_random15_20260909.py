#!/usr/bin/env python3
"""Prepare a matched 27B native-compaction continuation pair.

This is a prepare-only tool. It clones the frozen 2026-09-08 random15 input
bundle twice, applies the current evaluator/backend sources to both copies,
and adds one arm-level ``--native-compaction-continue`` flag to the treatment
driver. It never starts inference, contacts a remote host, or writes a queue
marker. Because the evaluator/backend have moved since the historical
dispatch bundle, the output is explicitly a fresh matched control/treatment
pair and does not claim a historical single-factor comparison.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


DEFAULT_SOURCE_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm_27b_autonomous_random15_20260908/bundle_dispatch"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm_27b_native_continue_random15_20260909"
)
DEFAULT_METADATA_V2_OUTPUT_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm_27b_native_continue_random15_20260909_metadata_v2"
)
DEFAULT_TREATMENT_RUN_ID = "opencode_rlm_27b_native_continue_random15_20260909"
DEFAULT_CONTROL_RUN_ID = "opencode_rlm_27b_native_continue_control_random15_20260909"
DEFAULT_RECOVERY_CODERS_PREDECESSOR = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_pseudocode_recovery_coders_random15_20260909"
)
DEFAULT_TRANSPORT_CANARY_EVIDENCE = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_owned_tail_transport_canary_after_autonomous_20260908"
)

CURRENT_SOURCE_FILES = (
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/run_nvarc_opencode_fallback.py",
    "src/modules/opencode_arc_runner.py",
    "scripts/arc_opencode_compaction_continue.py",
)
INPUT_FILES = (
    "challenges.json",
    "empty_baseline.json",
    "INPUT_RECEIPT.json",
    "SOURCE_PANEL_MANIFEST.json",
)
DRIVER_RELATIVE = "scripts/run_rlm_vision_pair.py"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha(value: Any) -> str:
    return sha256_bytes(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(bundle: Path) -> dict[str, str]:
    """Verify a bundle without following unsafe manifest paths."""
    manifest = bundle / "SHA256SUMS"
    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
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
    files = {}
    for root in (bundle / "scripts", bundle / "src"):
        for path in sorted(root.rglob("*.py")):
            files[path.relative_to(bundle).as_posix()] = sha256_file(path)
    return {"files": files, "sha256": canonical_sha(files), "count": len(files)}


def diff_stats(left: bytes | None, right: bytes | None, left_name: str, right_name: str) -> dict[str, Any]:
    if left is None or right is None:
        return {
            "left": left_name,
            "right": right_name,
            "left_present": left is not None,
            "right_present": right is not None,
            "added_lines": right.decode("utf-8", "replace").count("\n") if left is None else 0,
            "removed_lines": left.decode("utf-8", "replace").count("\n") if right is None else 0,
            "changed": True,
        }
    old = left.decode("utf-8", "replace").splitlines()
    new = right.decode("utf-8", "replace").splitlines()
    diff = list(difflib.ndiff(old, new))
    return {
        "left": left_name,
        "right": right_name,
        "left_present": True,
        "right_present": True,
        "added_lines": sum(line.startswith("+ ") for line in diff),
        "removed_lines": sum(line.startswith("- ") for line in diff),
        "changed": left != right,
    }


def patch_driver(driver: Path) -> dict[str, Any]:
    """Add the native flag to both frozen driver's policy branches."""
    original = driver.read_bytes()
    text = original.decode("utf-8")
    replacements = (
        "        run.extend(arm_policy_arguments(arm))\n",
        "    run.extend(arm_policy_arguments(arm))\n",
    )
    lines = text.splitlines(keepends=True)
    counts = [sum(line == needle for line in lines) for needle in replacements]
    occurrences = sum(counts)
    if counts != [1, 1]:
        raise ValueError(
            "frozen driver policy branches were not found exactly once at each indentation "
            f"level: {counts}"
        )
    patched_lines = []
    for needle in replacements:
        replacement = (
            needle
            + "        if bool(arm.get('native_compaction_continue', False)):\n"
            + "            run.append('--native-compaction-continue')\n"
        )
        # The direct branch's inserted lines should retain four-space
        # indentation.  The policy append itself is the only four-space line;
        # rewrite the two generated lines after insertion below.
        if needle.startswith("    ") and not needle.startswith("        "):
            replacement = (
                needle
                + "    if bool(arm.get('native_compaction_continue', False)):\n"
                + "        run.append('--native-compaction-continue')\n"
            )
        # Replacement is applied line-wise to avoid treating the four spaces
        # inside an eight-space indentation as a second match.
        replaced = False
        new_lines = []
        for line in (patched_lines or lines):
            if not replaced and line == needle:
                new_lines.extend(replacement.splitlines(keepends=True))
                replaced = True
            else:
                new_lines.append(line)
        if not replaced:
            raise AssertionError(f"driver patch line disappeared: {needle!r}")
        patched_lines = new_lines
    patched = "".join(patched_lines)
    driver.write_text(patched, encoding="utf-8")
    return {
        "path": DRIVER_RELATIVE,
        "baseline_sha256": sha256_bytes(original),
        "patched_sha256": sha256_file(driver),
        "occurrences": occurrences,
        "added_lines": [
            "if bool(arm.get('native_compaction_continue', False)):",
            "    run.append('--native-compaction-continue')",
        ],
        "diff": diff_stats(original, patched.encode("utf-8"), "frozen dispatch driver", "patched matched driver"),
    }


def _run_frozen_validation(bundle: Path, role: str, *, check_static: bool = True) -> dict[str, Any]:
    """Run an isolated validator against the copied driver and its imports."""
    code = r'''
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

bundle = Path(sys.argv[1]).resolve()
role = sys.argv[2]
check_static = sys.argv[3] == "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(bundle / "scripts"), str(bundle)]

driver_path = bundle / "scripts/run_rlm_vision_pair.py"
spec = importlib.util.spec_from_file_location("_frozen_pair_driver", driver_path)
if spec is None or spec.loader is None:
    raise RuntimeError("unable to load frozen driver")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
plan = json.loads((bundle / "PLAN.json").read_text(encoding="utf-8"))
arm = plan["arms"][0]
folder = Path(plan["remote_output"]) / arm["name"]
actual = [str(value) for value in driver.generation_command(plan, arm, folder, Path(plan["remote_bundle"]))]
static = json.loads((bundle / "COMMANDS.json").read_text(encoding="utf-8"))
if check_static and actual != [str(value) for value in static["argv"]]:
    raise AssertionError("COMMANDS.json does not match the frozen driver's actual generation_command")
if "--terminal-artifact-recovery" in actual:
    raise AssertionError("terminal artifact recovery was unexpectedly enabled")
if actual.count("--native-compaction-continue") != (1 if role == "treatment" else 0):
    raise AssertionError("native continuation flag count does not match arm")
sys.argv = [actual[2]] + actual[3:]
import run_nvarc_opencode_fallback as fallback
args = fallback.parse_args()
if args.native_compaction_continue != (role == "treatment"):
    raise AssertionError("fallback parser did not receive the expected native flag")
if args.terminal_artifact_recovery:
    raise AssertionError("terminal artifact recovery parser state is enabled")
if args.concurrency != 15 or args.context_size != 65536 or args.output_limit != 32768:
    raise AssertionError("frozen resource settings changed")
if args.rlm_compaction_policy != "qwen27_nonthinking_matched":
    raise AssertionError("nonthinking compaction policy changed")
if not args.autonomous_artifact_contract:
    raise AssertionError("autonomous artifact contract was dropped")
identity = fallback.protocol.native_compaction_continue_identity(args)
if role == "treatment":
    if len(identity.get("native_compaction_continue_plugin_sha256", "")) != 64:
        raise AssertionError("treatment plugin identity missing")
    plugin_sha = identity["native_compaction_continue_plugin_sha256"]
else:
    if identity:
        raise AssertionError("control unexpectedly has native plugin identity")
    plugin_sha = None
if fallback.protocol._terminal_artifact_recovery_settings(args):
    raise AssertionError("terminal recovery settings are not empty")
modules = {
    "driver": driver,
    "fallback": fallback,
    "protocol": fallback.protocol,
    "harness": fallback.protocol.harness,
}
for name, module in modules.items():
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(bundle):
        raise AssertionError(f"{name} imported outside frozen bundle: {path}")
builder = sys.modules.get("opencode_matched_eval_policy")
if plan.get("public_eval_comparison"):
    if builder is None or not Path(builder.__file__).resolve().is_relative_to(bundle):
        raise AssertionError("matched command builder imported outside frozen bundle")
print(json.dumps({
    "status": "passed",
    "role": role,
    "actual_argv": actual,
    "actual_argv_sha256": hashlib.sha256(json.dumps(actual, separators=(",", ":")).encode()).hexdigest(),
    "native_compaction_continue": args.native_compaction_continue,
    "native_compaction_continue_plugin_sha256": plugin_sha,
    "terminal_artifact_recovery": args.terminal_artifact_recovery,
    "imports_inside_bundle": True,
}, sort_keys=True))
'''
    result = subprocess.run(
        [sys.executable, "-c", code, str(bundle), role, "1" if check_static else "0"],
        cwd=bundle,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if result.returncode != 0:
        raise RuntimeError(
            "frozen validation failed for " + role + ": "
            + (result.stderr or result.stdout or f"exit {result.returncode}")
        )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"frozen validation produced unexpected stdout: {result.stdout!r}")
    return json.loads(lines[0])


def normalize_command(command: list[str], plan: dict[str, Any]) -> list[str]:
    replacements = {
        str(plan["remote_bundle"]): "<BUNDLE>",
        str(plan["remote_output"]): "<OUTPUT>",
        f"http://127.0.0.1:{plan['capture_port']}": "<CAPTURE>",
    }
    result = []
    for item in command:
        value = str(item)
        for source, target in replacements.items():
            value = value.replace(source, target)
        if value == "--native-compaction-continue":
            continue
        result.append(value)
    return result


def build_plan(
    base_plan: dict[str, Any],
    *,
    role: str,
    run_id: str,
    pair_id: str,
    control_run_id: str,
    archive_root: Path,
    remote_bundle: str,
    remote_output: str,
    model_port: int,
    capture_port: int,
    source_snapshot_info: dict[str, Any],
    source_overrides: dict[str, Any],
    driver_info: dict[str, Any],
    plugin_module_sha256: str,
    plugin_source_sha256: str,
    prepared_utc: str,
    recovery_coders_predecessor: str,
    transport_canary_evidence: str,
    source_snapshot_role: str = (
        "shared current evaluator/backend snapshot; control and treatment are paired"
    ),
    metadata_revision: str = "v2",
) -> dict[str, Any]:
    plan = copy.deepcopy(base_plan)
    enabled = role == "treatment"
    arm = copy.deepcopy(base_plan["arms"][0])
    arm["native_compaction_continue"] = enabled
    plan["arms"] = [arm]

    # The source plan is an autonomous single-arm preparation.  It is useful
    # ancestry, but its inherited experiment identity must not survive as if it
    # described this matched native-compaction pair.  Keep the ancestry in one
    # explicitly labelled object and remove fields whose names otherwise invite
    # consumers to treat old summaries, targets, or gates as this run's state.
    source_ancestry = {
        "prepared_from_bundle": plan.get("prepared_artifact_root"),
        "prepared_from_run_id": base_plan.get("run_id"),
        "prepared_from_experiment": base_plan.get("experiment"),
        "prepared_from_plan_sha256": base_plan.get("base_plan_sha256"),
        "prepared_from_base_bundle": base_plan.get("base_bundle"),
        "prepared_from_base_bundle_manifest_sha256": base_plan.get("base_bundle_manifest_sha256"),
        "prepared_from_source_bundle_run_id": base_plan.get("source_bundle_run_id"),
        "prepared_from_source_bundle_plan_sha256": base_plan.get("source_bundle_plan_sha256"),
        "prepared_from_source_bundle_sums_sha256": base_plan.get("source_bundle_sums_sha256"),
        "historical_reference_context": {
            "reference_training_context": base_plan.get("reference_training_context"),
            "reference_checkpoint_seconds": base_plan.get("historical_reference_checkpoint_seconds"),
            "runtime_target_ratio": base_plan.get("runtime_target_ratio_to_matched_original"),
            "official_top2_target_points": base_plan.get("official_top2_target_points"),
            "used_for_current_selection": False,
            "status": "ancestry_only_no_current_result",
        },
    }
    for stale_key in (
        "base_bundle",
        "base_bundle_manifest_sha256",
        "base_plan_sha256",
        "reference_base_bundle",
        "reference_base_plan_sha256",
        "reference_compaction_policy",
        "reference_matched_public_bundle_sums_sha256",
        "reference_matched_public_plan_sha256",
        "reference_matched_rlm_argv_sha256",
        "reference_prepared_bundle",
        "reference_source_bundle_plan_sha256",
        "reference_source_bundle_run_id",
        "reference_source_bundle_sums_sha256",
        "reference_training_context",
        "training_reference",
        "control_artifact",
        "single_arm_runner_change",
        "supersession",
        "command_builder_sha256",
    ):
        plan.pop(stale_key, None)

    if role == "control":
        predecessor = recovery_coders_predecessor
        predecessor_assignment = (
            "required successful pseudocode recovery-coder handoff before the "
            "matched control arm"
        )
        predecessor_summary = f"{predecessor}/COMPLETED"
        predecessor_required_schema = "opencode-rlm-pseudocode-crossmodel-queue-v1"
    else:
        predecessor = f"/lambda/nfs/east-3/arc2026-drm/runs/{control_run_id}"
        predecessor_assignment = (
            "required successful matched control arm before the native-compaction "
            "treatment arm"
        )
        predecessor_summary = f"{predecessor}/COMPLETED"
        predecessor_required_schema = "opencode-rlm-27b-native-compaction-pair-v2"

    predecessor_gate = {
        "schema": "opencode-native-compaction-pair-predecessor-gate-v2",
        "path": predecessor,
        "terminal_marker": "TERMINAL",
        "success_marker": "COMPLETED",
        "summary_path": predecessor_summary,
        "required_result_schema": predecessor_required_schema,
        "failure_policy": "fail_closed",
        "require_empty_gpu_after_gate": True,
        "require_no_failed_marker": True,
        "success_marker_semantics": (
            "The actual frozen runner waits for TERMINAL, then predecessor_succeeded "
            "requires COMPLETED and rejects FAILED."
        ),
        "transport_canary_is_not_a_gate": True,
    }
    plan.update(
        {
            "run_id": run_id,
            "experiment": run_id,
            "status_at_freeze": "prepared_not_dispatched",
            "dispatch_status": "prepared_not_dispatched",
            "prepared_on_8t": True,
            "prepared_artifact_root": str(archive_root),
            "prepared_utc": prepared_utc,
            "remote_bundle": remote_bundle,
            "remote_output": remote_output,
            "model_port": model_port,
            "capture_port": capture_port,
            "container": f"arc-rlm-27b-native-continue-{role}-random15-20260909",
            "native_compaction_continue": enabled,
            "native_compaction_continue_plugin_sha256": plugin_source_sha256 if enabled else None,
            "native_compaction_continue_plugin_module_sha256": plugin_module_sha256,
            "terminal_artifact_recovery": False,
            "terminal_artifact_recovery_status": "disabled",
            "matched_pair_id": pair_id,
            "matched_pair_role": role,
            "matched_control_run_id": DEFAULT_CONTROL_RUN_ID,
            "matched_treatment_run_id": DEFAULT_TREATMENT_RUN_ID,
            "historical_match_status": "invalid_due_to_broad_source_drift",
            "historical_match_claim": False,
            "source_snapshot": source_snapshot_info,
            "source_overrides": source_overrides,
            "driver_patch": driver_info,
            "metadata_revision": metadata_revision,
            "metadata_revision_of": "opencode_rlm_native_continue_random15_20260909",
            "pair_execution_mode": (
                "separate_single_arm_bundles_matched_by_frozen_inputs_and_argv"
            ),
            "public_eval_comparison": False,
            "public_eval_single_arm": True,
            "source_ancestry": source_ancestry,
            "generation_command_owner": {
                "module": "scripts/run_rlm_vision_pair.py",
                "sha256": driver_info["patched_sha256"],
                "argv_must_match_prior_revision": True,
            },
            "transport_canary_evidence": {
                "path": transport_canary_evidence,
                "role": "non_gating_runtime_evidence",
                "used_as_predecessor": False,
                "preserved_for": "transport/read1 capture behavior provenance",
            },
            "predecessor": predecessor,
            "predecessor_assignment": predecessor_assignment,
            "predecessor_assignment_note": (
                "This pair is deliberately chained after the recovery-coder handoff "
                "and then control. The earlier transport canary remains evidence only."
            ),
            "predecessor_success_marker": "COMPLETED",
            "predecessor_terminal_marker": "TERMINAL",
            "predecessor_summary_path": predecessor_summary,
            "predecessor_failure_policy": "require_success",
            # ``run_rlm_vision_pair.py`` treats a non-null predecessor_gate as
            # the synthetic transport-canary protocol.  This pair uses the
            # runner's ordinary TERMINAL+COMPLETED path, so keep the contract
            # descriptive and leave the operational gate unset.
            "predecessor_gate": None,
            "predecessor_contract": predecessor_gate,
            "gate_scope": (
                "Control waits for recovery-coder TERMINAL+COMPLETED; treatment waits "
                "for control TERMINAL+COMPLETED. Both then require an empty-GPU gate. "
                "The transport canary is retained as non-gating evidence only."
            ),
            "compaction_treatment_difference": (
                "This is a fresh matched native-compaction pair. Both separately "
                "prepared single-arm bundles use qwen27_nonthinking_matched and the "
                "autonomous artifact contract; only the treatment generated argv adds "
                "--native-compaction-continue. The old nonthinking summary and autonomous "
                "run are source ancestry, not this pair's control or result."
            ),
            "single_arm_runner_change": (
                "Each bundle remains a single-arm lifecycle for argv compatibility; "
                "the pair relation is explicit in matched_pair_id/role and the chained "
                "predecessor gates."
            ),
            "supersession": (
                "Metadata-only revision of the prepared pair. The original archive and "
                "planned run IDs are preserved; executable source, inputs, settings, "
                "and generated argv must remain byte-identical per role."
            ),
            "purpose": (
                "Fresh matched random15 27B control/treatment preparation for the "
                "project-local native compaction continuation plugin; no inference or score claim."
            ),
            "comparison_limits": (
                "Both arms share one current-source snapshot and the same prompt-only "
                "random15 panel. The treatment adds only --native-compaction-continue "
                "to the generated solver argv. Current evaluator/backend sources are "
                "broadly newer than the 2026-09-08 historical dispatch bundle, so "
                "historical single-arm or score comparisons are invalid until this "
                "matched pair runs."
            ),
            "single_factor_treatment": {
                "factor": "project-local native OpenCode compaction continuation",
                "flag": "--native-compaction-continue",
                "control_enabled": False,
                "treatment_enabled": True,
                "arm_enabled": enabled,
                "plugin_module": "scripts/arc_opencode_compaction_continue.py",
                "plugin_module_sha256": plugin_module_sha256,
                "generated_plugin_source_sha256": plugin_source_sha256,
                "model_or_server_settings_changed": False,
                "input_or_prompt_settings_changed": False,
                "terminal_artifact_recovery": False,
                "historical_comparison_allowed": False,
                "historical_comparison_reason": "Broad current evaluator/backend/driver source drift",
            },
            "source_snapshot_role": source_snapshot_role,
            # This field selects the operational legacy matched-RLM command
            # template in the frozen driver.  It is not a historical result
            # or a second experiment identity.
            "single_arm_command_reference": "matched_public_rlm_plus_compaction",
            "single_arm_command_reference_role": (
                "operational command-template selector only; not a historical "
                "match or result reference"
            ),
        }
    )
    return plan


def prepare(
    source_bundle: Path,
    output_root: Path,
    treatment_run_id: str,
    control_run_id: str,
    recovery_coders_predecessor: str = DEFAULT_RECOVERY_CODERS_PREDECESSOR,
    transport_canary_evidence: str = DEFAULT_TRANSPORT_CANARY_EVIDENCE,
    prior_prepared_root: Path | None = None,
    metadata_revision: str = "v2",
) -> dict[str, Any]:
    source_bundle = source_bundle.resolve()
    output_root = output_root.resolve()
    if prior_prepared_root is not None:
        prior_prepared_root = prior_prepared_root.resolve()
    repo = Path(__file__).resolve().parents[1]
    if not source_bundle.is_dir():
        raise FileNotFoundError(source_bundle)
    if output_root.exists():
        raise FileExistsError(f"refusing to replace prepared output: {output_root}")
    if prior_prepared_root is not None:
        if not prior_prepared_root.is_dir() or prior_prepared_root == output_root:
            raise FileNotFoundError(f"invalid prior prepared root: {prior_prepared_root}")
        for prior_bundle_name in ("bundle", "control_bundle"):
            prior_bundle = prior_prepared_root / prior_bundle_name
            if not prior_bundle.is_dir():
                raise FileNotFoundError(f"prior prepared bundle missing: {prior_bundle}")
            verify_manifest(prior_bundle)
    baseline_manifest = verify_manifest(source_bundle)
    baseline_manifest_sha = sha256_file(source_bundle / "SHA256SUMS")
    baseline_plan = load_json(source_bundle / "PLAN.json")
    if baseline_plan.get("seed") != 20260910 or baseline_plan.get("concurrency") != 15:
        raise ValueError("unexpected historical baseline seed/concurrency")
    if baseline_plan.get("panel") != "random15" or baseline_plan.get("task_count") != 15:
        raise ValueError("unexpected historical random15 baseline")
    if baseline_plan.get("compaction_policy") != "qwen27_nonthinking_matched":
        raise ValueError("unexpected historical compaction policy")
    if baseline_plan.get("autonomous_artifact_contract") is not True:
        raise ValueError("historical baseline does not carry the autonomous contract")
    baseline_inputs = {name: sha256_file(source_bundle / name) for name in INPUT_FILES}
    current_hashes = {rel: sha256_file(repo / rel) for rel in CURRENT_SOURCE_FILES}
    missing = [rel for rel in CURRENT_SOURCE_FILES if not (repo / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"current source missing: {missing}")
    plugin_module_sha = current_hashes["scripts/arc_opencode_compaction_continue.py"]
    sys.path.insert(0, str(repo / "scripts"))
    import arc_opencode_compaction_continue as continuation
    plugin_source_sha = sha256_bytes(continuation.plugin_source().encode("utf-8"))
    prior_plans: dict[str, dict[str, Any]] = {}
    if prior_prepared_root is not None:
        for role, bundle_name in (("control", "control_bundle"), ("treatment", "bundle")):
            prior_plans[role] = load_json(prior_prepared_root / bundle_name / "PLAN.json")
        # A metadata-only revision must retain the source/plugin identities from
        # the already prepared pair, rather than silently importing a newer
        # working-tree snapshot.
        plugin_module_sha = prior_plans["treatment"].get(
            "native_compaction_continue_plugin_module_sha256", plugin_module_sha
        )
        plugin_source_sha = prior_plans["treatment"].get(
            "native_compaction_continue_plugin_sha256", plugin_source_sha
        )
    prepared_utc = datetime.now(timezone.utc).isoformat()
    # Preserve the planned pair identity across the metadata-only revision;
    # the archive directory suffix is a storage revision, not a new run ID.
    pair_id = treatment_run_id
    role_specs = (
        ("control", control_run_id, 8040, 8041),
        ("treatment", treatment_run_id, 8038, 8039),
    )
    results: dict[str, Any] = {}
    output_root.mkdir(parents=True)
    for role, run_id, model_port, capture_port in role_specs:
        bundle = output_root / ("control_bundle" if role == "control" else "bundle")
        if prior_prepared_root is None:
            # The dispatch source may contain an unmanifested interpreter cache;
            # do not carry generated bytecode into an immutable prepared bundle.
            shutil.copytree(source_bundle, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for rel in CURRENT_SOURCE_FILES:
                shutil.copy2(repo / rel, bundle / rel)
            driver_info = patch_driver(bundle / DRIVER_RELATIVE)
            source_overrides = {
                "files": {
                    rel: {
                        "historical_bundle_sha256": (
                            sha256_file(source_bundle / rel) if (source_bundle / rel).is_file() else None
                        ),
                        "current_source_sha256": current_hashes[rel],
                    }
                    for rel in CURRENT_SOURCE_FILES
                },
                "driver": driver_info,
                "metadata_only_revision": False,
            }
        else:
            prior_bundle = prior_prepared_root / ("control_bundle" if role == "control" else "bundle")
            # Metadata-only revision: preserve every executable/input byte from
            # the prior prepared pair and change only PLAN/COMMANDS/receipts.
            shutil.copytree(prior_bundle, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            driver_info = copy.deepcopy(prior_plans[role]["driver_patch"])
            source_overrides = {
                "metadata_only_revision": True,
                "prior_prepared_root": str(prior_prepared_root),
                "prior_bundle": str(prior_bundle),
                "prior_plan_sha256": sha256_file(prior_bundle / "PLAN.json"),
                "prior_manifest_sha256": sha256_file(prior_bundle / "SHA256SUMS"),
                "driver": driver_info,
                "source_files_preserved": True,
            }
        remote_bundle = f"/lambda/nfs/east-3/arc2026-drm/bundles/{run_id}"
        remote_output = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
        source_snapshot_info = source_snapshot(bundle)
        source_snapshot_role = (
            "preserved prior prepared pair source snapshot; metadata-only revision"
            if prior_prepared_root is not None
            else "shared current evaluator/backend snapshot; control and treatment are paired"
        )
        plan = build_plan(
            baseline_plan,
            role=role,
            run_id=run_id,
            pair_id=pair_id,
            control_run_id=control_run_id,
            archive_root=output_root,
            remote_bundle=remote_bundle,
            remote_output=remote_output,
            model_port=model_port,
            capture_port=capture_port,
            source_snapshot_info=source_snapshot_info,
            source_overrides=source_overrides,
            driver_info=driver_info,
            plugin_module_sha256=plugin_module_sha,
            plugin_source_sha256=plugin_source_sha,
            prepared_utc=prepared_utc,
            recovery_coders_predecessor=recovery_coders_predecessor,
            transport_canary_evidence=transport_canary_evidence,
            source_snapshot_role=source_snapshot_role,
            metadata_revision=metadata_revision,
        )
        plan["source_ancestry"].update(
            {
                "prepared_from_bundle": str(source_bundle),
                "prepared_from_plan_sha256": sha256_file(source_bundle / "PLAN.json"),
                "prepared_from_manifest_sha256": baseline_manifest_sha,
                "metadata_only_prior_prepared_root": (
                    str(prior_prepared_root) if prior_prepared_root is not None else None
                ),
            }
        )
        (bundle / "PLAN.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # The cloned COMMANDS still contains the historical paths; obtain the
        # actual argv first, then publish and revalidate the static receipt.
        frozen = _run_frozen_validation(bundle, role, check_static=False)
        commands = load_json(bundle / "COMMANDS.json")
        commands.update(
            {
                "argv": frozen["actual_argv"],
                "argv_sha256": frozen["actual_argv_sha256"],
                "dispatch_status": "prepared_not_dispatched",
                "generated_by": "scripts/prepare_opencode_native_compaction_27b_random15_20260909.py:frozen_driver",
                "source_runner_sha256": driver_info["patched_sha256"],
                "run_id": run_id,
                "matched_pair_id": pair_id,
                "matched_pair_role": role,
                "native_compaction_continue": role == "treatment",
                "native_compaction_continue_plugin_sha256": plugin_source_sha if role == "treatment" else None,
                "terminal_artifact_recovery": False,
            }
        )
        (bundle / "COMMANDS.json").write_text(json.dumps(commands, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        plan["generator_argv_sha256"] = frozen["actual_argv_sha256"]
        plan["preflight_runner_sha256"] = driver_info["patched_sha256"]
        plan["dispatch_copy_runtime_runner_sha256"] = driver_info["patched_sha256"]
        plan["treatment_generator_argv_sha256"] = frozen["actual_argv_sha256"] if role == "treatment" else None
        plan["control_generator_argv_sha256"] = frozen["actual_argv_sha256"] if role == "control" else None
        (bundle / "PLAN.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_sha = rewrite_manifest(bundle)
        verified = verify_manifest(bundle)
        frozen_after = _run_frozen_validation(bundle, role)
        if frozen_after["actual_argv"] != frozen["actual_argv"]:
            raise AssertionError("frozen driver argv changed after manifest publication")
        if any(sha256_file(bundle / name) != baseline_inputs[name] for name in INPUT_FILES):
            raise AssertionError("an input file changed while preparing the arm")
        results[role] = {
            "run_id": run_id,
            "bundle": str(bundle),
            "remote_bundle": remote_bundle,
            "remote_output": remote_output,
            "status": "prepared_not_dispatched",
            "manifest_sha256": manifest_sha,
            "manifest_file_count": len(verified),
            "plan_sha256": sha256_file(bundle / "PLAN.json"),
            "commands_sha256": sha256_file(bundle / "COMMANDS.json"),
            "actual_argv_sha256": frozen_after["actual_argv_sha256"],
            "native_compaction_continue": role == "treatment",
            "native_compaction_continue_plugin_sha256": frozen_after["native_compaction_continue_plugin_sha256"],
            "terminal_artifact_recovery": frozen_after["terminal_artifact_recovery"],
            "driver_sha256": driver_info["patched_sha256"],
            "driver_patch": driver_info,
            "input_hashes": {name: sha256_file(bundle / name) for name in INPUT_FILES},
            "frozen_driver_validation": frozen_after,
        }
    control_plan = load_json(output_root / "control_bundle/PLAN.json")
    treatment_plan = load_json(output_root / "bundle/PLAN.json")
    control_cmd = load_json(output_root / "control_bundle/COMMANDS.json")["argv"]
    treatment_cmd = load_json(output_root / "bundle/COMMANDS.json")["argv"]
    if normalize_command(control_cmd, control_plan) != normalize_command(treatment_cmd, treatment_plan):
        raise AssertionError("matched control/treatment commands differ beyond native flag and paths")
    invariant_keys = (
        "seed", "concurrency", "task_count", "query_count", "panel", "task_ids",
        "challenge_sha256", "empty_baseline_sha256", "panel_manifest_sha256",
        "root_context_size", "root_output_limit", "server_context_limit", "model",
        "model_id", "compaction_policy", "autonomous_artifact_contract",
        "root_task_deadline", "run_deadline", "query_answers_used_for_selection",
        "query_solution_file_read", "query_outputs_on_remote", "terminal_artifact_recovery",
    )
    for key in invariant_keys:
        if control_plan.get(key) != treatment_plan.get(key):
            raise AssertionError(f"matched invariant changed: {key}")
    if control_plan["source_snapshot"]["sha256"] != treatment_plan["source_snapshot"]["sha256"]:
        raise AssertionError("matched arms do not share one source snapshot")
    if control_plan["driver_patch"]["patched_sha256"] != treatment_plan["driver_patch"]["patched_sha256"]:
        raise AssertionError("matched arms do not share one patched driver")
    # A syntactically valid evaluator can still import an optional symbol that
    # the older frozen support module does not provide. Reject that bundle
    # before spending a server startup on fifteen identical worker failures.
    try:
        from scripts.validate_rlm_bundle_imports import validate_bundle
    except ModuleNotFoundError:
        from validate_rlm_bundle_imports import validate_bundle
    import_gate = {
        role: validate_bundle(output_root / folder)
        for role, folder in (("control", "control_bundle"), ("treatment", "bundle"))
    }
    (output_root / "IMPORT_COMPATIBILITY.json").write_text(
        json.dumps(import_gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not all(result["valid"] for result in import_gate.values()):
        raise ValueError("Frozen RLM imports are incompatible; see IMPORT_COMPATIBILITY.json")
    baseline_after = verify_manifest(source_bundle)
    baseline_after_sha = sha256_file(source_bundle / "SHA256SUMS")
    if baseline_after != baseline_manifest or baseline_after_sha != baseline_manifest_sha:
        raise AssertionError("historical baseline changed during preparation")
    source_drift = {
        "historical_bundle": str(source_bundle),
        "historical_manifest_sha256": baseline_manifest_sha,
        "current_repo": str(repo),
        "current_source_hashes": current_hashes,
        "files": {},
    }
    for rel in CURRENT_SOURCE_FILES:
        old = (source_bundle / rel).read_bytes() if (source_bundle / rel).is_file() else None
        new = (repo / rel).read_bytes()
        source_drift["files"][rel] = {
            "historical_bundle_sha256": sha256_bytes(old) if old is not None else None,
            "current_repo_sha256": sha256_bytes(new),
            "diff": diff_stats(old, new, f"historical/{rel}", f"current/{rel}"),
        }
    source_drift["driver_patch"] = results["control"]["driver_patch"]
    (output_root / "SOURCE_DRIFT.json").write_text(
        json.dumps(source_drift, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    command = (
        "env PYTHONPATH=. /usr/bin/python3 scripts/prepare_opencode_native_compaction_27b_"
        "random15_20260909.py --source-bundle " + str(source_bundle) + " --output-root " + str(output_root)
        + " --recovery-coders-predecessor " + recovery_coders_predecessor
        + " --transport-canary-evidence " + transport_canary_evidence
    )
    if prior_prepared_root is not None:
        command += " --prior-prepared-root " + str(prior_prepared_root)
    receipt = {
        "schema": "opencode-rlm-27b-native-compaction-continue-preparation-v1",
        "status": "prepared_not_dispatched",
        "inference_executed": False,
        "gpu_action": False,
        "remote_action": False,
        "queue_action": False,
        "solutions_or_query_labels_read": False,
        "archive_root": str(output_root),
        "metadata_only_revision": prior_prepared_root is not None,
        "prior_prepared_root": str(prior_prepared_root) if prior_prepared_root is not None else None,
        "source_bundle": str(source_bundle),
        "baseline_bundle_manifest_sha256_before": baseline_manifest_sha,
        "baseline_bundle_manifest_sha256_after": baseline_after_sha,
        "baseline_untouched": True,
        "matched_pair_id": pair_id,
        "control": results["control"],
        "treatment": results["treatment"],
        "shared_input_hashes": baseline_inputs,
        "shared_source_snapshot": treatment_plan["source_snapshot"],
        "metadata_revision": metadata_revision,
        "metadata_revision_of": "opencode_rlm_native_continue_random15_20260909",
        "predecessor_chain": {
            "control": {
                "path": recovery_coders_predecessor,
                "terminal_marker": "TERMINAL",
                "success_marker": "COMPLETED",
            },
            "treatment": {
                "path": f"/lambda/nfs/east-3/arc2026-drm/runs/{control_run_id}",
                "terminal_marker": "TERMINAL",
                "success_marker": "COMPLETED",
            },
        },
        "transport_canary_evidence": {
            "path": transport_canary_evidence,
            "used_as_predecessor": False,
        },
        "source_drift_path": str(output_root / "SOURCE_DRIFT.json"),
        "historical_match": {
            "allowed": False,
            "status": "invalid_due_to_broad_source_drift",
            "reason": "Current evaluator/backend sources differ materially from historical dispatch bundle; use fresh matched control/treatment.",
        },
        "exact_prepare_command": command,
        "notes": [
            "Both bundles preserve seed=20260910, concurrency=15, random15 panel, 65536 context, 32768 output, qwen27_nonthinking_matched compaction, autonomous artifact contract, and terminal recovery OFF.",
            "The treatment's generated command contains one --native-compaction-continue flag; the control's generated command contains zero.",
            "Actual argv was regenerated and validated through each copied run_rlm_vision_pair.py, then parsed by each copied run_nvarc_opencode_fallback.py.",
            "No remote bundle, queue marker, model server, GPU process, or dashboard file was touched.",
        ],
    }
    (output_root / "PREPARATION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "PREPARATION_NOTES.md").write_text(
        "# Native compaction continuation random15 preparation\n\n"
        "Status: `prepared_not_dispatched`. This archive contains a fresh matched "
        "27B control and treatment pair. The historical 2026-09-08 bundle was not "
        "modified.\n\n"
        "The treatment enables the project-local `--native-compaction-continue` "
        "plugin. Both arms use the same current evaluator/backend source snapshot "
        "and the exact same prompt-only random15 inputs. Because those sources have "
        "broadly drifted since the historical dispatch, this pair is the valid "
        "comparison boundary; no historical score claim is attached.\n\n"
        f"Exact preparation command:\n\n`{command}`\n\n"
        "See `PREPARATION_RECEIPT.json` and `SOURCE_DRIFT.json` for hashes and the "
        "actual frozen-driver argv validation.\n",
        encoding="utf-8",
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, default=DEFAULT_SOURCE_BUNDLE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--treatment-run-id", default=DEFAULT_TREATMENT_RUN_ID)
    parser.add_argument("--control-run-id", default=DEFAULT_CONTROL_RUN_ID)
    parser.add_argument(
        "--recovery-coders-predecessor",
        default=DEFAULT_RECOVERY_CODERS_PREDECESSOR,
        help="Remote output path that must publish TERMINAL plus COMPLETED before control starts",
    )
    parser.add_argument(
        "--transport-canary-evidence",
        default=DEFAULT_TRANSPORT_CANARY_EVIDENCE,
        help="Earlier transport canary retained as non-gating provenance",
    )
    parser.add_argument(
        "--prior-prepared-root",
        type=Path,
        default=None,
        help="Existing prepared pair to clone byte-for-byte for a metadata-only revision",
    )
    parser.add_argument(
        "--metadata-revision",
        default="v2",
        help="Metadata revision label; use a new label for a superseding archive",
    )
    args = parser.parse_args()
    receipt = prepare(
        args.source_bundle,
        args.output_root,
        args.treatment_run_id,
        args.control_run_id,
        args.recovery_coders_predecessor,
        args.transport_canary_evidence,
        args.prior_prepared_root,
        args.metadata_revision,
    )
    print(json.dumps({
        "schema": receipt["schema"],
        "status": receipt["status"],
        "archive_root": receipt["archive_root"],
        "control_bundle": receipt["control"]["bundle"],
        "treatment_bundle": receipt["treatment"]["bundle"],
        "control_manifest_sha256": receipt["control"]["manifest_sha256"],
        "treatment_manifest_sha256": receipt["treatment"]["manifest_sha256"],
        "control_actual_argv_sha256": receipt["control"]["actual_argv_sha256"],
        "treatment_actual_argv_sha256": receipt["treatment"]["actual_argv_sha256"],
        "historical_match_allowed": receipt["historical_match"]["allowed"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
