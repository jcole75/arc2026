#!/usr/bin/env python3
"""Prepare the bounded Qwen3.8-27B RLM no-write-rescue treatment.

This is a prepare-only clone of the verified importfix1 half-budget bundle.  It
keeps the frozen panel, model, seed, context, concurrency, outer budget, and
RLM prompt intact.  The one runtime treatment replaces terminal artifact
recovery with the existing no-write rescue controls: six unchanged solver
steps, an unlimited rescue wall time, and no rescue step cap.  It never
contacts a remote host, launches a container, queues a controller, or reads
query labels/solutions.
"""
from __future__ import annotations

import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


REPO = Path(__file__).resolve().parents[1]
RUNS_ROOT = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_RUN_ID = "opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910_importfix1"
SOURCE_ROOT = RUNS_ROOT / f"{SOURCE_RUN_ID}_prepared"
SOURCE_BUNDLE = SOURCE_ROOT / "bundle"
RUN_ID = "opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910"
OUTPUT_ROOT = RUNS_ROOT / f"{RUN_ID}_prepared"

REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_OUTPUT = f"{REMOTE_ROOT}/{RUN_ID}"
REMOTE_BUNDLE = f"{REMOTE_OUTPUT}/bundle"
PREDECESSOR = f"{REMOTE_ROOT}/opencode_rlm27_earlycode_recovery_halfbudget_seed09_random15_20260910_validationfix2"
CONTAINER = "arc-rlm27-nowrite6-resume-halfbudget-20260910"

IMPORTFIX_MANIFEST_SHA256 = ""  # bound at runtime from the verified source
PANEL_SHA256 = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
SEED = 20260910
TASK_COUNT = 15
QUERY_COUNT = 23
CONCURRENCY = 15
MODEL_ID = "qwen38-nvfp4"
ROOT_CONTEXT = 262144
ROOT_OUTPUT = 32768
SERVER_CONTEXT = 262144
SOLVER_CUTOFF = 990.0
ACCEPTANCE_BUDGET = 1049.0468481779099
SHUTDOWN_RESERVE = 59.04684817790985

IMPORT_PATH = "scripts/eval_opencode_precommit_reconcile_arc2.py"
RUNNER_PATH = "scripts/run_rlm_vision_pair.py"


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
        raise PreparationError(f"invalid source bundle: {bundle}")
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
        raise PreparationError(f"manifest validation failed: {detail.strip()}") from exc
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


def patch_existing_runtime_flag_propagation(path: Path) -> dict[str, Any]:
    """Replace the existing terminal recovery append with existing rescue flags."""
    original = path.read_text(encoding="utf-8")
    old4 = (
        "    if plan.get('terminal_artifact_recovery') is True:\n"
        "        run.append('--terminal-artifact-recovery')\n"
    )
    new4 = (
        "    if plan.get('max_unmodified_solver_steps') is not None:\n"
        "        run.extend(['--max-unmodified-solver-steps', str(plan['max_unmodified_solver_steps'])])\n"
        "    if plan.get('no_write_rescue_timeout') is not None:\n"
        "        run.extend(['--no-write-rescue-timeout', str(plan['no_write_rescue_timeout'])])\n"
        "        run.extend(['--no-write-rescue-variant', str(plan.get('no_write_rescue_variant', 'xhigh'))])\n"
        "        run.extend(['--no-write-rescue-max-steps', str(plan.get('no_write_rescue_max_steps', 0))])\n"
    )
    old8 = (
        "        if plan.get('terminal_artifact_recovery') is True:\n"
        "            run.append('--terminal-artifact-recovery')\n"
    )
    new8 = (
        "        if plan.get('max_unmodified_solver_steps') is not None:\n"
        "            run.extend(['--max-unmodified-solver-steps', str(plan['max_unmodified_solver_steps'])])\n"
        "        if plan.get('no_write_rescue_timeout') is not None:\n"
        "            run.extend(['--no-write-rescue-timeout', str(plan['no_write_rescue_timeout'])])\n"
        "            run.extend(['--no-write-rescue-variant', str(plan.get('no_write_rescue_variant', 'xhigh'))])\n"
        "            run.extend(['--no-write-rescue-max-steps', str(plan.get('no_write_rescue_max_steps', 0))])\n"
    )
    if original.count(old4) != 1 or original.count(old8) != 1:
        raise PreparationError("expected exactly two existing terminal-recovery append sites")
    patched = original.replace(old8, new8, 1).replace(old4, new4, 1)
    if "--terminal-artifact-recovery" in patched:
        raise PreparationError("terminal artifact recovery append survived treatment patch")
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding="utf-8")
    return {
        "path": RUNNER_PATH,
        "before_sha256": sha_bytes(original.encode()),
        "after_sha256": sha_file(path),
        "delta": "replace plan-selected terminal artifact recovery with existing no-write rescue flags",
    }


def update_predecessor(plan: dict[str, Any], commands: dict[str, Any], server: dict[str, Any]) -> None:
    for payload in (plan, commands, server):
        payload["predecessor"] = PREDECESSOR
        payload["predecessor_success_marker"] = "TERMINAL"
        payload["predecessor_failure_policy"] = "continue_independent_after_terminal"
    plan["predecessor_summary_path"] = f"{PREDECESSOR}/TERMINAL"
    plan["predecessor_terminal_marker"] = "TERMINAL"
    plan["predecessor_assignment"] = "wait for the validationfix2 predecessor TERMINAL marker; admit independently after terminal"
    plan["predecessor_assignment_note"] = "The predecessor is a separate validation repair run. This arm uses the explicit terminal-only independent gate and does not require predecessor score success."
    plan["gate_scope"] = "Wait for validationfix2 predecessor TERMINAL, then use the frozen empty-GPU gate; no completion or score gate is required."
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


def update_plan(plan: dict[str, Any], source_plan_sha256: str, source_manifest_sha256: str, runner_patch: dict[str, Any]) -> dict[str, Any]:
    plan = replace_strings(plan, SOURCE_RUN_ID, RUN_ID)
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "container": CONTAINER,
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "prepared_artifact_root": str(OUTPUT_ROOT),
        "dispatch_status": "prepared_not_dispatched",
        "status_at_freeze": "prepared_not_dispatched",
        "purpose": "Direct Qwen3.8-27B text RLM half-budget pilot using the existing six-unchanged-step no-write rescue on the frozen random15 panel.",
        "teacher_stage": False,
        "solver_tool_first": True,
        "terminal_artifact_recovery": False,
        "terminal_artifact_recovery_status": "replaced_by_existing_no_write_rescue",
        "max_unmodified_solver_steps": 6,
        "max_unmodified_solver_steps_semantics": "Six completed OpenCode step_finish turns while solver.py remains byte-identical to the seeded stub; this existing harness bound transitions to the same-session no-write rescue.",
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "no_write_rescue_timeout_semantics": "Unlimited per-task rescue wall time and no rescue step cap; the outer startup-inclusive run budget remains the only global censor.",
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "external_budget_seconds": SOLVER_CUTOFF,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "cutoff_submission_semantics": "last host-published submission checkpoint at SIGTERM; unfinished solver files retained for training-only audit and never post-cutoff backfilled",
        "matched_pair_id": f"{SOURCE_RUN_ID}_nowrite6_repair",
        "matched_control_run_id": SOURCE_RUN_ID,
        "matched_treatment_run_id": RUN_ID,
        "matched_pair_role": "treatment",
        "repair_of_run_id": SOURCE_RUN_ID,
        "historical_match_status": "infrastructure_repair_followup",
        "official_score_claimed": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_outputs_on_remote": False,
        "query_solution_file_read": False,
        "source_control_bundle": str(SOURCE_BUNDLE),
        "source_control_plan_sha256": source_plan_sha256,
        "source_control_manifest_sha256": source_manifest_sha256,
        "dispatch_source_manifest_sha256": source_manifest_sha256,
        "frozen_source_manifest_sha256": source_manifest_sha256,
        "driver_patch": {
            **(plan.get("driver_patch") if isinstance(plan.get("driver_patch"), dict) else {}),
            "path": RUNNER_PATH,
            "changes": ["existing solver-tool-first propagation retained", "existing no-write rescue flag propagation"],
            "treatment_sha256": runner_patch["after_sha256"],
        },
        "import_fix_revision": "importfix1_inherited",
        "no_write_rescue_treatment_revision": "nowrite6_resume_v1",
        "no_write_rescue_treatment": {
            "max_unmodified_solver_steps": 6,
            "no_write_rescue_timeout": "inf",
            "no_write_rescue_max_steps": 0,
            "no_write_rescue_variant": "xhigh",
            "session_reused": True,
            "solver_abandonment": False,
            "reasoning_output_caps_added": False,
        },
        "comparison_limits": [
            "This is a runtime-policy repair/follow-up to the failed importfix1 half-budget arm; the source arm failed before model solving and supplies no accuracy baseline.",
            "Only the existing no-write rescue treatment and run identity/gate metadata differ from the working importfix1 bundle. Panel, seed, model, server profile, concurrency, RLM prompt, context, output, solver-tool-first, and outer budget remain fixed.",
            "Six unchanged completed model steps trigger the existing same-session no-write rescue. The rescue has no per-task wall or step cap; SIGTERM at the 990-second solver cutoff remains the global censor.",
            "No hidden labels, query answers, or query outputs are attached or used for selection.",
        ],
    })
    update_predecessor(plan, {}, {})
    plan["source_ancestry"] = {
        **(plan.get("source_ancestry") if isinstance(plan.get("source_ancestry"), dict) else {}),
        "prepared_from_bundle": str(SOURCE_BUNDLE),
        "prepared_from_run_id": SOURCE_RUN_ID,
        "prepared_from_plan_sha256": source_plan_sha256,
        "prepared_from_manifest_sha256": source_manifest_sha256,
        "followup_treatment": "existing no-write rescue, six unchanged steps, unlimited rescue timeout, zero rescue step cap",
    }
    snapshot = source_snapshot(OUTPUT_ROOT / "bundle")
    plan["source_snapshot"] = snapshot
    plan["source_snapshot_sha256"] = snapshot["sha256"]
    overrides = plan.get("source_overrides")
    if isinstance(overrides, dict):
        overrides["base_bundle"] = str(SOURCE_BUNDLE)
        overrides["base_manifest_sha256"] = source_manifest_sha256
        overrides["patch_scope"] = "inherited importfix1 plus existing no-write rescue flag propagation"
        overrides["source_snapshot_sha256"] = snapshot["sha256"]
        files = overrides.get("patched_files")
        if isinstance(files, dict):
            entry = files.setdefault(RUNNER_PATH, {"path": RUNNER_PATH})
            entry["patched_sha256"] = runner_patch["after_sha256"]
            changes = entry.setdefault("changes", [])
            if "existing no-write rescue flag propagation" not in changes:
                changes.append("existing no-write rescue flag propagation")
    return plan


def update_commands(commands: dict[str, Any], plan: dict[str, Any], actual_argv: list[str]) -> dict[str, Any]:
    commands = replace_strings(commands, SOURCE_RUN_ID, RUN_ID)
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
        "solver_tool_first": True,
        "terminal_artifact_recovery": False,
        "teacher_stage": False,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "root_context_size": ROOT_CONTEXT,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "external_budget_seconds": SOLVER_CUTOFF,
        "argv": actual_argv,
        "argv_sha256": canonical(actual_argv),
    })
    parser = commands.get("parser_receipt")
    if not isinstance(parser, dict):
        parser = {}
        commands["parser_receipt"] = parser
    parser["argv"] = actual_argv
    parser["argv_sha256"] = canonical(actual_argv)
    parser["parser"] = {
        "autonomous_artifact_contract": True,
        "concurrency": CONCURRENCY,
        "context_size": ROOT_CONTEXT,
        "deadline_seconds": 0.0,
        "early_runnable_hypothesis": False,
        "native_compaction_continue": False,
        "no_task_timeout": True,
        "output_limit": ROOT_OUTPUT,
        "seed": None,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "terminal_artifact_recovery": False,
    }
    return commands


def update_budget(policy: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    policy = replace_strings(policy, SOURCE_RUN_ID, RUN_ID)
    policy.update({
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "baseline_run_id": "opencode_original_current_source_random15_20260909",
        "acceptance_budget_seconds": ACCEPTANCE_BUDGET,
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "terminal_artifact_recovery": False,
        "teacher_stage": False,
        "cutoff_submission_semantics": "official score uses the last host-published submission checkpoint at SIGTERM; unfinished solver files are retained for training-only audit and are never post-cutoff backfilled",
        "treatment": "existing no-write rescue after six unchanged solver steps; same session; no per-task timeout or rescue step cap",
    })
    return policy


def update_server_command(plan: dict[str, Any]) -> dict[str, Any]:
    remote_controller = [str(plan["python"]), "-u", f"{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py", "--bundle", REMOTE_BUNDLE]
    return {
        "schema": "opencode-rlm27-nowrite6-resume-halfbudget-server-command-v1",
        "run_id": RUN_ID,
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "container": CONTAINER,
        "controller_argv": remote_controller + ["--run"],
        "validate_argv": remote_controller,
        "launch_argv": remote_controller + ["--run"],
        "prepared_not_dispatched": True,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "no_task_timeout": True,
        "teacher_stage": False,
        "terminal_artifact_recovery": False,
        "solver_tool_first": True,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "query_labels_deployed": False,
        "gpu_action": False,
        "queue_action": False,
    }


def changed_paths(source: Path, destination: Path) -> list[str]:
    before = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    after = {p.relative_to(destination).as_posix(): p for p in destination.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    return [rel for rel in sorted(set(before) | set(after)) if rel not in before or rel not in after or before[rel].read_bytes() != after[rel].read_bytes()]


def build() -> dict[str, Any]:
    if not SOURCE_BUNDLE.is_dir():
        raise PreparationError(f"known working source bundle missing: {SOURCE_BUNDLE}")
    if OUTPUT_ROOT.exists():
        raise PreparationError(f"refusing to overwrite existing preparation: {OUTPUT_ROOT}")
    source_entries = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha256 = sha_file(SOURCE_BUNDLE / "SHA256SUMS")
    source_plan = read_json(SOURCE_BUNDLE / "PLAN.json", "source PLAN.json")
    if source_plan.get("run_id") != SOURCE_RUN_ID:
        raise PreparationError("source PLAN.json run_id does not identify importfix1 working bundle")
    for key, expected in {
        "seed": SEED,
        "challenge_sha256": PANEL_SHA256,
        "task_count": TASK_COUNT,
        "query_count": QUERY_COUNT,
        "concurrency": CONCURRENCY,
        "root_context_size": ROOT_CONTEXT,
        "root_output_limit": ROOT_OUTPUT,
        "server_context_limit": SERVER_CONTEXT,
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "teacher_stage": False,
        "solver_tool_first": True,
    }.items():
        if source_plan.get(key) != expected:
            raise PreparationError(f"source setting {key}={source_plan.get(key)!r}, expected {expected!r}")
    if source_plan.get("terminal_artifact_recovery") is not True:
        raise PreparationError("source importfix1 bundle is not the expected terminal-recovery arm")
    if source_plan.get("public_eval_comparison") is not True and source_plan.get("single_arm_command_reference") != "matched_public_rlm_plus_compaction":
        raise PreparationError("source is not the frozen single-arm RLM command policy")
    if not source_plan.get("query_solution_file_read") is False:
        raise PreparationError("source plan query-solution provenance is not label-safe")

    prepared_utc = datetime.now(timezone.utc).isoformat()
    OUTPUT_ROOT.mkdir(parents=True)
    bundle = OUTPUT_ROOT / "bundle"
    shutil.copytree(SOURCE_BUNDLE, bundle, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if set(verify_manifest(bundle)) != set(source_entries):
        raise PreparationError("copied bundle membership differs from source")

    runner_patch = patch_existing_runtime_flag_propagation(bundle / RUNNER_PATH)
    plan = update_plan(read_json(bundle / "PLAN.json", "copied PLAN.json"), sha_file(SOURCE_BUNDLE / "PLAN.json"), source_manifest_sha256, runner_patch)
    write_json(bundle / "PLAN.json", plan)

    # Use the copied runner as the sole command authority.  Remote locations
    # here are metadata only; no remote path is accessed during preparation.
    sys.path.insert(0, str(bundle / "scripts"))
    sys.path.insert(0, str(bundle))
    import importlib.util
    spec = importlib.util.spec_from_file_location("frozen_pair_runner_nowrite6", bundle / RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise PreparationError("cannot load copied pair runner")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    actual_argv = [str(value) for value in runner.generation_command(plan, plan["arms"][0], Path(REMOTE_OUTPUT) / "text", Path(REMOTE_BUNDLE))]
    commands = update_commands(read_json(bundle / "COMMANDS.json", "copied COMMANDS.json"), plan, actual_argv)
    write_json(bundle / "COMMANDS.json", commands)
    write_json(bundle / "BUDGET_POLICY.json", update_budget(read_json(bundle / "BUDGET_POLICY.json", "copied BUDGET_POLICY.json"), plan))
    server = update_server_command(plan)
    write_json(bundle / "SERVER_COMMAND.json", server)

    # Recompute command-dependent plan identity after the command receipt is final.
    actual_hash = canonical(actual_argv)
    plan["generator_argv_sha256"] = actual_hash
    plan["control_generator_argv_sha256"] = actual_hash
    plan["treatment_generator_argv_sha256"] = actual_hash
    plan["generation_command_owner"] = {
        "module": RUNNER_PATH,
        "argv_must_match_prepared_bundle_driver": True,
        "patched_driver_sha256": runner_patch["after_sha256"],
    }
    write_json(bundle / "PLAN.json", plan)

    # Importing the copied runtime is a validation step; do not freeze its
    # interpreter cache as part of the runnable bundle.
    cache_dir = bundle / "scripts" / "__pycache__"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    changed = changed_paths(SOURCE_BUNDLE, bundle)
    expected_changed = {"PLAN.json", "COMMANDS.json", "BUDGET_POLICY.json", "SERVER_COMMAND.json", RUNNER_PATH}
    if set(changed) != expected_changed:
        raise PreparationError(f"unexpected changed paths: {changed}")

    diff = {
        "schema": "opencode-rlm27-nowrite6-resume-halfbudget-diff-v1",
        "status": "prepared_not_dispatched",
        "source_run_id": SOURCE_RUN_ID,
        "run_id": RUN_ID,
        "changed_paths": changed,
        "exact_deltas": {
            "runtime_treatment": {
                "source": {"terminal_artifact_recovery": True, "max_unmodified_solver_steps": None, "no_write_rescue_timeout": None, "no_write_rescue_max_steps": None, "no_write_rescue_variant": None},
                "treatment": {"terminal_artifact_recovery": False, "max_unmodified_solver_steps": 6, "no_write_rescue_timeout": "inf", "no_write_rescue_max_steps": 0, "no_write_rescue_variant": "xhigh"},
            },
            "identity": {"source_run_id": SOURCE_RUN_ID, "treatment_run_id": RUN_ID, "container": CONTAINER},
            "predecessor": {"path": PREDECESSOR, "success_marker": "TERMINAL", "failure_policy": "continue_independent_after_terminal"},
            "fixed": {"seed": SEED, "panel_sha256": PANEL_SHA256, "task_count": TASK_COUNT, "query_count": QUERY_COUNT, "concurrency": CONCURRENCY, "root_context_size": ROOT_CONTEXT, "root_output_limit": ROOT_OUTPUT, "server_context_limit": SERVER_CONTEXT, "solver_cutoff_seconds": SOLVER_CUTOFF, "acceptance_budget_seconds": ACCEPTANCE_BUDGET, "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE, "teacher_stage": False, "solver_tool_first": True},
        },
        "runner_patch": runner_patch,
        "support_module_unchanged": True,
        "query_labels_deployed": False,
        "query_outputs_read": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
    }
    write_json(OUTPUT_ROOT / "NORMALIZED_DIFF_RECEIPT.json", diff)

    manifest_sha256 = rewrite_manifest(bundle)
    manifest_entries = verify_manifest(bundle)
    # The current working bundle is a source of truth and must remain byte-identical.
    if sha_file(SOURCE_BUNDLE / "SHA256SUMS") != source_manifest_sha256 or len(verify_manifest(SOURCE_BUNDLE)) != len(source_entries):
        raise PreparationError("source frozen bundle changed during preparation")

    local_validate = [str(REPO / ".venv/bin/python") if (REPO / ".venv/bin/python").is_file() else "python3", str(bundle / "scripts/run_rlm_halfbudget_controller.py"), "--bundle", str(bundle)]
    remote_controller = server["controller_argv"][:-1]
    write_json(OUTPUT_ROOT / "PREPARED_COMMAND.json", {
        "schema": "opencode-rlm27-nowrite6-resume-halfbudget-command-v1",
        "prepared_only": True,
        "run_id": RUN_ID,
        "validation_argv": local_validate,
        "remote_validation_argv": server["validate_argv"],
        "remote_launch_argv": server["launch_argv"],
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "controller_argv_requires_run": server["controller_argv"][-1] == "--run",
        "validate_argv_excludes_run": "--run" not in server["validate_argv"],
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF,
        "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET,
        "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "no_task_timeout": True,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "terminal_artifact_recovery": False,
        "teacher_stage": False,
        "query_labels_deployed": False,
    })
    receipt = {
        "schema": "opencode-rlm27-nowrite6-resume-halfbudget-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "source_control_bundle": str(SOURCE_BUNDLE),
        "source_control_plan_sha256": sha_file(SOURCE_BUNDLE / "PLAN.json"),
        "source_control_manifest_sha256": source_manifest_sha256,
        "bundle": str(bundle),
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "plan_sha256": sha_file(bundle / "PLAN.json"),
        "bundle_manifest_sha256": manifest_sha256,
        "bundle_manifest_file_count": len(manifest_entries),
        "normalized_diff_receipt": str(OUTPUT_ROOT / "NORMALIZED_DIFF_RECEIPT.json"),
        "prepared_command": str(OUTPUT_ROOT / "PREPARED_COMMAND.json"),
        "panel_sha256": PANEL_SHA256,
        "seed": SEED,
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
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_variant": "xhigh",
        "no_write_rescue_max_steps": 0,
        "terminal_artifact_recovery": False,
        "solver_tool_first": True,
        "teacher_stage": False,
        "same_session_rescue": True,
        "solver_abandonment": False,
        "reasoning_output_caps_added": False,
        "support_module_unchanged_sha256": sha_file(bundle / "scripts/arc_rlm_support.py"),
        "evaluator_importfix1_inherited": True,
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
        "Prepared only; root owns validation, deployment, and queueing.\n"
        "The treatment changes only the existing no-write rescue controls: six unchanged solver steps, infinite rescue timeout, zero rescue step cap, xhigh variant.\n"
        "The source bundle and its importfix1 support module remain untouched.\n",
        encoding="utf-8",
    )

    return {
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "bundle": str(bundle),
        "manifest_sha256": manifest_sha256,
        "plan_sha256": receipt["plan_sha256"],
        "changed_paths": changed,
        "actual_argv_sha256": actual_hash,
    }


if __name__ == "__main__":
    try:
        print(json.dumps(build(), indent=2, sort_keys=True))
    except (OSError, PreparationError, ValueError, ImportError) as exc:
        raise SystemExit(f"preparation_error: {exc}")
