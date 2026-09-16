#!/usr/bin/env python3
"""Prepare the seed-09 repeat of the frozen rescue-only non-thinking nowrite6 half-budget pilot.

This is a prepare-only, same-panel seed repeat.  It clones the frozen rescue-only non-thinking bundle, changes the sampling seed and
the matching public-seed validator constant, and rewrites only run identity,
ownership paths, and the predecessor gate. It retains the inherited native
same-session proof by hash, validates the generated repeat argv, and never
contacts a remote host or launches a GPU.
"""
from __future__ import annotations

import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
RUNS_ROOT = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_RUN_ID = "opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910"
SOURCE_ROOT = RUNS_ROOT / f"{SOURCE_RUN_ID}_prepared"
SOURCE_BUNDLE = SOURCE_ROOT / "bundle"
RUN_ID = "opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_seed09_random15_20260910"
OUTPUT_ROOT = RUNS_ROOT / f"{RUN_ID}_prepared"

REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_OUTPUT = f"{REMOTE_ROOT}/{RUN_ID}"
REMOTE_BUNDLE = f"{REMOTE_OUTPUT}/bundle"
PREDECESSOR = f"{REMOTE_ROOT}/{SOURCE_RUN_ID}"
CONTAINER = "arc-rlm27-nowrite6-nonthinking-resume-halfbudget-seed09-20260910"
NATIVE_PROOF_NAME = "NATIVE_SAME_SESSION_VERIFICATION.json"
LEGACY_SOURCE_RUN_IDS = (
    "opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910",
    "opencode_rlm27_nowrite6_resume_halfbudget_seed09_random15_20260910",
    "opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910_importfix1",
)

SOURCE_SEED = 20260910
SEED = 20260909
PANEL_SHA256 = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
TASK_COUNT = 15
QUERY_COUNT = 23
CONCURRENCY = 15
ROOT_CONTEXT = 262144
ROOT_OUTPUT = 32768
SERVER_CONTEXT = 262144
SOLVER_CUTOFF = 990.0
ACCEPTANCE_BUDGET = 1049.0468481779099
SHUTDOWN_RESERVE = 59.04684817790985
MODEL_ID = "qwen38-nvfp4"

RUNNER = "scripts/run_rlm_vision_pair.py"
POLICY = "scripts/opencode_matched_eval_policy.py"


class PreparationError(ValueError):
    pass


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical(value: Any) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())


def read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f"invalid {label}: {exc}") from exc


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def replace_strings(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [replace_strings(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: replace_strings(item, old, new) for key, item in value.items()}
    return value


def verify_manifest(bundle: Path) -> dict[str, str]:
    if not bundle.is_dir() or bundle.is_symlink():
        raise PreparationError(f"invalid bundle: {bundle}")
    try:
        subprocess.run(
            ["sha256sum", "-c", "--quiet", "SHA256SUMS"],
            cwd=bundle,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or repr(exc)
        raise PreparationError(f"bundle manifest validation failed: {detail.strip()}") from exc
    entries: dict[str, str] = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name in entries or Path(name).is_absolute() or ".." in Path(name).parts:
            raise PreparationError(f"unsafe manifest entry: {name}")
        entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path.is_symlink() or "__pycache__" in path.parts or path.suffix == ".pyc":
            raise PreparationError(f"unsafe/cache file in bundle: {path}")
        rows.append(f"{sha_file(path)}  {path.relative_to(bundle).as_posix()}")
    content = ("\n".join(rows) + "\n").encode()
    (bundle / "SHA256SUMS").write_bytes(content)
    return sha_bytes(content)


def source_snapshot(bundle: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for root in (bundle / "scripts", bundle / "src"):
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            files[path.relative_to(bundle).as_posix()] = sha_file(path)
    return {"count": len(files), "files": files, "sha256": canonical(files)}


def patch_seed_validator(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    old = f"_PUBLIC_SEED = {SOURCE_SEED}"
    new = f"_PUBLIC_SEED = {SEED}"
    if original.count(old) != 1 or original.count(new) != 0:
        raise PreparationError("unexpected public-seed validator source")
    patched = original.replace(old, new, 1)
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding="utf-8")
    return {"path": POLICY, "before_sha256": sha_bytes(original.encode()), "after_sha256": sha_file(path), "delta": f"_PUBLIC_SEED {SOURCE_SEED} -> {SEED}"}


def update_predecessor(plan: dict[str, Any], commands: dict[str, Any], server: dict[str, Any]) -> None:
    for payload in (plan, commands, server):
        payload["predecessor"] = PREDECESSOR
        payload["predecessor_success_marker"] = "TERMINAL"
        payload["predecessor_failure_policy"] = "continue_independent_after_terminal"
    plan["predecessor_summary_path"] = f"{PREDECESSOR}/TERMINAL"
    plan["predecessor_terminal_marker"] = "TERMINAL"
    plan["predecessor_assignment"] = "wait for the nowrite6 seed-10 predecessor TERMINAL marker; admit the seed-09 repeat independently after terminal"
    plan["predecessor_assignment_note"] = "This is a precommitted seed-variance repeat of the running nowrite6 arm. It does not require predecessor score success."
    plan["gate_scope"] = "Wait for the nowrite6 seed-10 predecessor TERMINAL marker, then use the frozen empty-GPU gate; no score gate is applied."
    contract = plan.get("predecessor_contract")
    if isinstance(contract, dict):
        contract.update({
            "schema": "opencode-rlm-halfbudget-predecessor-gate-v1",
            "path": PREDECESSOR,
            "summary_path": f"{PREDECESSOR}/TERMINAL",
            "success_marker": "TERMINAL",
            "terminal_marker": "TERMINAL",
            "failure_policy": "continue_independent_after_terminal",
            "operational_gate": "terminal_only_independent",
            "require_no_failed_marker": False,
            "require_empty_gpu_after_gate": True,
        })
    commands["predecessor_contract_schema"] = "opencode-rlm-halfbudget-predecessor-gate-v1"
    commands["predecessor_terminal_marker"] = "TERMINAL"


def update_plan(plan: dict[str, Any], source_plan_sha: str, source_manifest_sha: str, patch: dict[str, Any]) -> dict[str, Any]:
    plan = replace_strings(plan, SOURCE_RUN_ID, RUN_ID)
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "seed": SEED,
        "container": CONTAINER,
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "prepared_artifact_root": str(OUTPUT_ROOT),
        "dispatch_status": "prepared_not_dispatched",
        "status_at_freeze": "prepared_not_dispatched",
        "purpose": "Precommitted seed-09 repeat of the Qwen3.8-27B rescue-only non-thinking nowrite6 RLM half-budget pilot on the same random15 panel.",
        "matched_pair_id": "opencode_rlm27_nowrite6_nonthinking_seed_variance_random15_20260910",
        "matched_control_run_id": SOURCE_RUN_ID,
        "matched_treatment_run_id": RUN_ID,
        "matched_pair_role": "treatment",
        "seed_variance_repeat_of": SOURCE_RUN_ID,
        "seed_variance_question": "Does the same rescue-only non-thinking nowrite6 policy on the same 15 tasks reproduce across generation seeds 20260910 and 20260909?",
        "historical_match_status": "seed_variance_repeat",
        "source_control_bundle": str(SOURCE_BUNDLE),
        "source_control_plan_sha256": source_plan_sha,
        "source_control_manifest_sha256": source_manifest_sha,
        "dispatch_source_manifest_sha256": source_manifest_sha,
        "frozen_source_manifest_sha256": source_manifest_sha,
        "official_score_claimed": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_outputs_on_remote": False,
        "query_solution_file_read": False,
        "sampling_seed_transport": {
            **(plan.get("sampling_seed_transport") if isinstance(plan.get("sampling_seed_transport"), dict) else {}),
            "plan_seed": SEED,
        },
        "seed_repeat_runtime_change": "sampling seed only; copied runner exports ARC_OPENCODE_SAMPLING_SEED from PLAN.json before generation",
        "no_write_rescue_disable_thinking": True,
        "no_write_rescue_disable_thinking_scope": "Inherited unchanged from the seed-10 treatment: same-session rescue process only.",
        "comparison_limits": [
            "Precommitted same-panel seed repeat; no score-based cherry-picking or task selection is performed.",
            "Only generation seed, the matching _PUBLIC_SEED validator constant, run identity/ownership paths, and predecessor gate metadata differ from the seed-10 non-thinking source bundle.",
            "All rescue flags, prompts, model/server profile, context/output allowances, concurrency, outer budget, and label-safe input files remain fixed.",
            "A seed repeat measures sampling variance; it is not an independent task-panel replication.",
        ],
    })
    update_predecessor(plan, {}, {})
    plan["source_ancestry"] = {
        **(plan.get("source_ancestry") if isinstance(plan.get("source_ancestry"), dict) else {}),
        "prepared_from_bundle": str(SOURCE_BUNDLE),
        "prepared_from_run_id": SOURCE_RUN_ID,
        "prepared_from_plan_sha256": source_plan_sha,
        "prepared_from_manifest_sha256": source_manifest_sha,
        "seed_repeat": {"source_seed": SOURCE_SEED, "repeat_seed": SEED, "same_panel": True},
    }
    snapshot = source_snapshot(OUTPUT_ROOT / "bundle")
    plan["source_snapshot"] = snapshot
    plan["source_snapshot_sha256"] = snapshot["sha256"]
    owner = plan.get("generation_command_owner")
    if isinstance(owner, dict):
        owner["patched_driver_sha256"] = sha_file(OUTPUT_ROOT / "bundle" / RUNNER)
    overrides = plan.get("source_overrides")
    if isinstance(overrides, dict):
        overrides["base_bundle"] = str(SOURCE_BUNDLE)
        overrides["base_manifest_sha256"] = source_manifest_sha
        overrides["source_snapshot_sha256"] = snapshot["sha256"]
        overrides["patch_scope"] = "inherited nowrite6/importfix1 runtime plus seed validator constant only"
        files = overrides.get("patched_files")
        if isinstance(files, dict):
            entry = files.setdefault(POLICY, {"path": POLICY})
            entry["patched_sha256"] = patch["after_sha256"]
            entry.setdefault("changes", []).append("seed validator constant for precommitted seed repeat")
    return plan


def update_commands(commands: dict[str, Any], plan: dict[str, Any], actual_argv: list[str]) -> dict[str, Any]:
    commands = replace_strings(commands, SOURCE_RUN_ID, RUN_ID)
    for legacy_id in LEGACY_SOURCE_RUN_IDS:
        commands = replace_strings(commands, legacy_id, RUN_ID)
    commands.update({
        "run_id": RUN_ID,
        "matched_pair_id": plan["matched_pair_id"],
        "matched_pair_role": "treatment",
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "predecessor_terminal_marker": "TERMINAL",
        "predecessor_contract_schema": "opencode-rlm-halfbudget-predecessor-gate-v1",
        "dispatch_status": "prepared_not_dispatched",
        "generated_by": Path(__file__).name,
        "sampling_seed": {
            **(commands.get("sampling_seed") if isinstance(commands.get("sampling_seed"), dict) else {}),
            "plan_seed": SEED,
        },
        "seed": SEED,
        "seed_repeat_runtime_change": "sampling seed only",
        "argv": actual_argv,
        "argv_sha256": canonical(actual_argv),
    })
    parser = commands.get("parser_receipt")
    if not isinstance(parser, dict):
        parser = {}
        commands["parser_receipt"] = parser
    parser["argv"] = actual_argv
    parser["argv_sha256"] = canonical(actual_argv)
    if isinstance(parser.get("parser"), dict):
        parser["parser"]["context_size"] = ROOT_CONTEXT
        parser["parser"]["output_limit"] = ROOT_OUTPUT
    return commands


def update_input_receipt(path: Path) -> None:
    receipt = read_json(path, "copied INPUT_RECEIPT.json")
    receipt["run_id"] = RUN_ID
    receipt["paired_generation_seed"] = SEED
    receipt["seed_repeat_of"] = SOURCE_RUN_ID
    receipt["same_panel_as_source"] = True
    write_json(path, receipt)


def update_budget(path: Path) -> None:
    policy = read_json(path, "copied BUDGET_POLICY.json")
    policy = replace_strings(policy, SOURCE_RUN_ID, RUN_ID)
    policy["run_id"] = RUN_ID
    policy["source_run_id"] = SOURCE_RUN_ID
    policy["seed"] = SEED
    policy["seed_repeat_of"] = SOURCE_RUN_ID
    write_json(path, policy)


def server_command(plan: dict[str, Any]) -> dict[str, Any]:
    remote = [str(plan["python"]), "-u", f"{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py", "--bundle", REMOTE_BUNDLE]
    return {
        "schema": "opencode-rlm27-nowrite6-nonthinking-seed-repeat-halfbudget-server-command-v1",
        "run_id": RUN_ID,
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "container": CONTAINER,
        "controller_argv": remote + ["--run"],
        "validate_argv": remote,
        "launch_argv": remote + ["--run"],
        "prepared_not_dispatched": True,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "seed": SEED,
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "no_task_timeout": True,
        "terminal_artifact_recovery": False,
        "solver_tool_first": True,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "no_write_rescue_disable_thinking": True,
        "teacher_stage": False,
        "query_labels_deployed": False,
        "gpu_action": False,
        "queue_action": False,
    }


def changed_paths(source: Path, destination: Path) -> list[str]:
    def files(root: Path) -> dict[str, Path]:
        return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    before, after = files(source), files(destination)
    return [rel for rel in sorted(set(before) | set(after)) if rel not in before or rel not in after or before[rel].read_bytes() != after[rel].read_bytes()]


def build() -> dict[str, Any]:
    if not SOURCE_BUNDLE.is_dir():
        raise PreparationError(f"source bundle missing: {SOURCE_BUNDLE}")
    if OUTPUT_ROOT.exists():
        raise PreparationError(f"refusing to overwrite: {OUTPUT_ROOT}")
    source_entries = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha = sha_file(SOURCE_BUNDLE / "SHA256SUMS")
    source_plan = read_json(SOURCE_BUNDLE / "PLAN.json", "source PLAN.json")
    if source_plan.get("run_id") != SOURCE_RUN_ID:
        raise PreparationError("source run identity mismatch")
    expected = {
        "seed": SOURCE_SEED,
        "challenge_sha256": PANEL_SHA256,
        "task_count": TASK_COUNT,
        "query_count": QUERY_COUNT,
        "concurrency": CONCURRENCY,
        "root_context_size": ROOT_CONTEXT,
        "root_output_limit": ROOT_OUTPUT,
        "server_context_limit": SERVER_CONTEXT,
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "terminal_artifact_recovery": False,
        "solver_tool_first": True,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "teacher_stage": False,
        "query_solution_file_read": False,
    }
    for key, value in expected.items():
        if source_plan.get(key) != value:
            raise PreparationError(f"source {key}={source_plan.get(key)!r}, expected {value!r}")
    policy_source = (SOURCE_BUNDLE / POLICY).read_text(encoding="utf-8")
    if policy_source.count(f"_PUBLIC_SEED = {SOURCE_SEED}") != 1:
        raise PreparationError("source public-seed validator is not the expected seed-10 version")
    native_proof = SOURCE_ROOT / NATIVE_PROOF_NAME
    if not native_proof.is_file() or native_proof.is_symlink():
        raise PreparationError(f"inherited native proof missing: {native_proof}")
    native_proof_value = read_json(native_proof, "inherited native proof")
    if native_proof_value.get("status") != "PASS" or not all(native_proof_value.get("checks", {}).values()):
        raise PreparationError("inherited native proof is not a complete PASS")
    native_proof_sha256 = sha_file(native_proof)

    prepared_utc = datetime.now(timezone.utc).isoformat()
    OUTPUT_ROOT.mkdir(parents=True)
    bundle = OUTPUT_ROOT / "bundle"
    shutil.copytree(SOURCE_BUNDLE, bundle, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if set(verify_manifest(bundle)) != set(source_entries):
        raise PreparationError("copied bundle membership differs")
    policy_patch = patch_seed_validator(bundle / POLICY)
    # Retain the exact already-passed native proof without rerunning the
    # synthetic OpenCode test for this seed-only repeat.
    (OUTPUT_ROOT / "INHERITED_NATIVE_SAME_SESSION_VERIFICATION.json").write_bytes(native_proof.read_bytes())
    plan = update_plan(read_json(bundle / "PLAN.json", "copied PLAN.json"), sha_file(SOURCE_BUNDLE / "PLAN.json"), source_manifest_sha, policy_patch)
    write_json(bundle / "PLAN.json", plan)
    update_input_receipt(bundle / "INPUT_RECEIPT.json")
    plan["input_receipt_sha256"] = sha_file(bundle / "INPUT_RECEIPT.json")
    write_json(bundle / "PLAN.json", plan)

    # The copied runner is the command authority.  This generated command is
    # metadata only and points at the future remote bundle; it is never run.
    sys.path.insert(0, str(bundle / "scripts"))
    sys.path.insert(0, str(bundle))
    spec = importlib.util.spec_from_file_location("seed09_pair_runner", bundle / RUNNER)
    if spec is None or spec.loader is None:
        raise PreparationError("cannot import copied pair runner")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    actual = [str(x) for x in runner.generation_command(plan, plan["arms"][0], Path(REMOTE_OUTPUT) / "text", Path(REMOTE_BUNDLE))]
    if actual.count("--no-write-rescue-disable-thinking") != 1:
        raise PreparationError("generated seed-repeat argv omitted inherited rescue-only non-thinking flag")
    source_commands = read_json(SOURCE_BUNDLE / "COMMANDS.json", "source COMMANDS.json")
    source_actual_raw = source_commands.get("argv")
    if not isinstance(source_actual_raw, list) or not source_actual_raw:
        raise PreparationError("source COMMANDS.json lacks its frozen argv")
    source_actual = [str(value) for value in source_actual_raw]
    path_aliases = [
        (str(source_plan["remote_bundle"]), "<REMOTE_BUNDLE>"),
        (str(source_plan["remote_output"]), "<REMOTE_OUTPUT>"),
        *[(f"{REMOTE_ROOT}/{legacy_id}/bundle", "<REMOTE_BUNDLE>") for legacy_id in LEGACY_SOURCE_RUN_IDS],
        *[(f"{REMOTE_ROOT}/{legacy_id}", "<REMOTE_OUTPUT>") for legacy_id in LEGACY_SOURCE_RUN_IDS],
        (REMOTE_BUNDLE, "<REMOTE_BUNDLE>"),
        (REMOTE_OUTPUT, "<REMOTE_OUTPUT>"),
    ]
    def normalize_argv(values: list[str]) -> list[str]:
        normalized = list(values)
        for old, new in path_aliases:
            normalized = [value.replace(old, new) for value in normalized]
        return normalized
    normalized_source = normalize_argv(source_actual)
    normalized_repeat = normalize_argv(actual)
    if normalized_source != normalized_repeat:
        raise PreparationError("seed-repeat generated argv differs from source beyond frozen paths")
    commands = update_commands(read_json(bundle / "COMMANDS.json", "copied COMMANDS.json"), plan, actual)
    write_json(bundle / "COMMANDS.json", commands)
    update_budget(bundle / "BUDGET_POLICY.json")
    server = server_command(plan)
    write_json(bundle / "SERVER_COMMAND.json", server)
    plan["generator_argv_sha256"] = canonical(actual)
    plan["control_generator_argv_sha256"] = canonical(actual)
    plan["treatment_generator_argv_sha256"] = canonical(actual)
    write_json(bundle / "PLAN.json", plan)

    cache_dir = bundle / "scripts" / "__pycache__"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    changed = changed_paths(SOURCE_BUNDLE, bundle)
    expected_changed = {"PLAN.json", "COMMANDS.json", "INPUT_RECEIPT.json", "BUDGET_POLICY.json", "SERVER_COMMAND.json", POLICY}
    if set(changed) != expected_changed:
        raise PreparationError(f"unexpected changed paths: {changed}")

    diff = {
        "schema": "opencode-rlm27-nowrite6-nonthinking-seed-repeat-diff-v1",
        "status": "prepared_not_dispatched",
        "source_run_id": SOURCE_RUN_ID,
        "run_id": RUN_ID,
        "changed_paths": changed,
        "exact_deltas": {
            "sampling_seed": {"source": SOURCE_SEED, "treatment": SEED, "transport": "ARC_OPENCODE_SAMPLING_SEED set from PLAN.json before generation"},
            "public_seed_validator": {"source": SOURCE_SEED, "treatment": SEED, "file": POLICY},
            "identity_paths": {"container": CONTAINER, "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT},
            "predecessor": {"path": PREDECESSOR, "success_marker": "TERMINAL", "failure_policy": "continue_independent_after_terminal"},
            "fixed": {"panel_sha256": PANEL_SHA256, "task_count": TASK_COUNT, "query_count": QUERY_COUNT, "concurrency": CONCURRENCY, "root_context_size": ROOT_CONTEXT, "root_output_limit": ROOT_OUTPUT, "server_context_limit": SERVER_CONTEXT, "solver_cutoff_seconds": SOLVER_CUTOFF, "acceptance_budget_seconds": ACCEPTANCE_BUDGET, "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE, "terminal_artifact_recovery": False, "solver_tool_first": True, "max_unmodified_solver_steps": 6, "no_write_rescue_timeout": "inf", "no_write_rescue_variant": "xhigh", "no_write_rescue_max_steps": 0, "teacher_stage": False},
        },
        "inherited_native_proof": {"path": str(OUTPUT_ROOT / "INHERITED_NATIVE_SAME_SESSION_VERIFICATION.json"), "sha256": native_proof_sha256, "status": "PASS", "rerun": False},
        "argv_validation": {"source_argv_sha256": canonical(source_actual), "repeat_argv_sha256": canonical(actual), "normalized_equal": True},
        "unchanged_runtime_files": [RUNNER, "scripts/run_nvarc_opencode_fallback.py", "scripts/eval_opencode_precommit_reconcile_arc2.py", "scripts/arc_rlm_support.py"],
        "query_labels_deployed": False,
        "query_outputs_read": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
    }
    write_json(OUTPUT_ROOT / "NORMALIZED_DIFF_RECEIPT.json", diff)
    manifest_sha = rewrite_manifest(bundle)
    manifest_entries = verify_manifest(bundle)
    if sha_file(SOURCE_BUNDLE / "SHA256SUMS") != source_manifest_sha or len(verify_manifest(SOURCE_BUNDLE)) != len(source_entries):
        raise PreparationError("source frozen bundle changed")

    local_python = str(REPO / ".venv/bin/python") if (REPO / ".venv/bin/python").is_file() else "python3"
    write_json(OUTPUT_ROOT / "PREPARED_COMMAND.json", {
        "schema": "opencode-rlm27-nowrite6-nonthinking-seed-repeat-command-v1",
        "prepared_only": True,
        "run_id": RUN_ID,
        "validation_argv": [local_python, str(bundle / "scripts/run_rlm_halfbudget_controller.py"), "--bundle", str(bundle)],
        "remote_validation_argv": server["validate_argv"],
        "remote_launch_argv": server["launch_argv"],
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "controller_argv_requires_run": server["controller_argv"][-1] == "--run",
        "validate_argv_excludes_run": "--run" not in server["validate_argv"],
        "actual_argv_sha256": canonical(actual),
        "source_argv_sha256": canonical(source_actual),
        "normalized_argv_equal": True,
        "seed": SEED,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "terminal_artifact_recovery": False,
        "teacher_stage": False,
        "query_labels_deployed": False,
    })
    receipt = {
        "schema": "opencode-rlm27-nowrite6-nonthinking-seed-repeat-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "source_control_bundle": str(SOURCE_BUNDLE),
        "source_control_plan_sha256": sha_file(SOURCE_BUNDLE / "PLAN.json"),
        "source_control_manifest_sha256": source_manifest_sha,
        "bundle": str(bundle),
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "plan_sha256": sha_file(bundle / "PLAN.json"),
        "bundle_manifest_sha256": manifest_sha,
        "bundle_manifest_file_count": len(manifest_entries),
        "normalized_diff_receipt": str(OUTPUT_ROOT / "NORMALIZED_DIFF_RECEIPT.json"),
        "prepared_command": str(OUTPUT_ROOT / "PREPARED_COMMAND.json"),
        "inherited_native_verification": str(OUTPUT_ROOT / "INHERITED_NATIVE_SAME_SESSION_VERIFICATION.json"),
        "inherited_native_verification_sha256": native_proof_sha256,
        "inherited_native_verification_status": "PASS",
        "panel_sha256": PANEL_SHA256,
        "seed": SEED,
        "source_seed": SOURCE_SEED,
        "same_panel_as_source": True,
        "task_count": TASK_COUNT,
        "query_count": QUERY_COUNT,
        "model_id": MODEL_ID,
        "concurrency": CONCURRENCY,
        "root_context_size": ROOT_CONTEXT,
        "root_output_limit": ROOT_OUTPUT,
        "server_context_limit": SERVER_CONTEXT,
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "terminal_artifact_recovery": False,
        "solver_tool_first": True,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "no_write_rescue_disable_thinking": True,
        "teacher_stage": False,
        "runner_unchanged": True,
        "support_module_unchanged_sha256": sha_file(bundle / "scripts/arc_rlm_support.py"),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
        "prepared_utc": prepared_utc,
    }
    write_json(OUTPUT_ROOT / "PREPARATION_RECEIPT.json", receipt)
    (OUTPUT_ROOT / "PREPARATION_NOTES.md").write_text(
        "Prepared only; root owns remote validation, deployment, and queueing.\n"
        "This is a precommitted seed-09 repeat of nowrite6 on the same 15 tasks.\n"
        "Only sampling seed, matching public-seed validator constant, and identity/gate metadata differ.\n",
        encoding="utf-8",
    )
    return {"status": "prepared_not_dispatched", "run_id": RUN_ID, "bundle": str(bundle), "manifest_sha256": manifest_sha, "plan_sha256": receipt["plan_sha256"], "changed_paths": changed, "actual_argv_sha256": canonical(actual)}


if __name__ == "__main__":
    try:
        print(json.dumps(build(), indent=2, sort_keys=True))
    except (OSError, PreparationError, ValueError, ImportError) as exc:
        raise SystemExit(f"preparation_error: {exc}")
