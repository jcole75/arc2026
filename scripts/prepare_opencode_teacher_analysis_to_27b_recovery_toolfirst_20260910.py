#!/usr/bin/env python3
"""Prepare a frozen tool-first treatment of the terminal-recovery bundle.

This is a preparation-only operation.  It copies the already frozen terminal
recovery bundle, adds the existing ``--solver-tool-first`` factor to the coder
and controller, and records the exact single-factor diff.  It does not refresh
source from the worktree, read query labels, contact a model, dispatch a GPU,
or overwrite an existing preparation.
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
from typing import Any


BASE_RECOVERY_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_teacher_analysis_to_27b_recovery_random15_20260909_prepared/bundle"
)
BASE_RECOVERY_RUN_ID = "opencode_teacher_analysis_to_27b_recovery_random15_20260909"
RUN_ID = "opencode_teacher_analysis_to_27b_recovery_toolfirst_random15_20260910"
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_OUTPUT = f"{REMOTE_ROOT}/{RUN_ID}"
OWNED_CONTAINER = "arc-teacher-analysis-coder27-20260910-recovery-toolfirst"
OUTPUT_DEFAULT = Path("/media/jcole75/8T/arc2026-runs") / (RUN_ID + "_prepared")
EXPECTED_PANEL_SHA256 = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
EXPECTED_HANDOFF_SHA256 = "be8f3a49d103336a545949fb51fca3c6b0d584e23c5371235511826f9a0795e0"
EXPECTED_SEED = 20260910
EXPECTED_TASK_COUNT = 15
EXPECTED_QUERY_COUNT = 23
EXPECTED_MODEL_ID = "qwen38-nvfp4"
CODER_BUDGET_SECONDS = 3600.0
TOOL_FIRST_CONSTANT = "SOLVER_TOOL_FIRST_REQUIREMENT"


class PreparationError(ValueError):
    """Raised when the frozen recovery bundle cannot be safely reused."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha(path.read_bytes())


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def _read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f"invalid {label}: {exc}") from exc


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify_manifest(bundle: Path) -> None:
    manifest = bundle / "SHA256SUMS"
    if manifest.is_symlink() or not manifest.is_file():
        raise PreparationError(f"source manifest is missing: {manifest}")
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
        raise PreparationError(f"source manifest verification failed: {exc}") from exc


def _source_plan(source: Path) -> dict[str, Any]:
    _verify_manifest(source)
    plan = _read_json(source / "PLAN.json", "source PLAN.json")
    if not isinstance(plan, dict) or plan.get("run_id") != BASE_RECOVERY_RUN_ID:
        raise PreparationError("source is not the frozen terminal-recovery bundle")
    required = {
        "challenge_sha256": EXPECTED_PANEL_SHA256,
        "task_count": EXPECTED_TASK_COUNT,
        "query_count": EXPECTED_QUERY_COUNT,
        "concurrency": 15,
        "context_size": 262144,
        "output_limit": 32768,
        "no_task_timeout": True,
        "coder_startup_inclusive_budget_seconds": CODER_BUDGET_SECONDS,
        "startup_inclusive_budget_seconds": CODER_BUDGET_SECONDS,
        "seed": EXPECTED_SEED,
    }
    for key, expected in required.items():
        if plan.get(key) != expected:
            raise PreparationError(f"source plan differs for {key}: {plan.get(key)!r} != {expected!r}")
    profile = plan.get("server_profile")
    if not isinstance(profile, dict) or profile.get("model_id") != EXPECTED_MODEL_ID:
        raise PreparationError("source server profile does not contain the frozen 27B model")
    if plan.get("teacher_analysis_handoff_sha256") != EXPECTED_HANDOFF_SHA256:
        raise PreparationError("source teacher handoff hash differs")
    if plan.get("terminal_artifact_recovery") is not True:
        raise PreparationError("source recovery factor is not enabled")
    if plan.get("solver_tool_first") is True:
        raise PreparationError("source recovery bundle already contains tool-first")
    if plan.get("query_labels_deployed") is not False or plan.get("query_outputs_available") is not False:
        raise PreparationError("source recovery bundle is not label-safe")
    if profile.get("expected_server_argv_sha256") != "db3bf41a680ded0e796535ae2689ccce73336094f119fcef7fce7c475c3b25ba":
        raise PreparationError("source server argv hash differs")
    panel = source / str(plan.get("challenges"))
    handoff = source / str(plan.get("teacher_analysis_handoff"))
    if _sha_file(panel) != EXPECTED_PANEL_SHA256 or _sha_file(handoff) != EXPECTED_HANDOFF_SHA256:
        raise PreparationError("source panel or teacher handoff bytes differ")
    for name in (
        "scripts/run_teacher_analysis_to_27b_coder.py",
        "scripts/run_teacher_analysis_to_27b_server_controller.py",
        "scripts/eval_opencode_precommit_reconcile_arc2.py",
        "scripts/run_nvarc_opencode_fallback.py",
    ):
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise PreparationError(f"source file is missing or symlinked: {name}")
    coder = (source / "scripts/run_teacher_analysis_to_27b_coder.py").read_text(encoding="utf-8")
    controller = (source / "scripts/run_teacher_analysis_to_27b_server_controller.py").read_text(encoding="utf-8")
    if "solver_tool_first" in coder or "--solver-tool-first" in controller:
        raise PreparationError("source recovery code already contains tool-first")
    if "--terminal-artifact-recovery" not in coder or "--terminal-artifact-recovery" not in controller:
        raise PreparationError("source recovery propagation is missing")
    return plan


def _extract_prompt(path: Path) -> tuple[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == TOOL_FIRST_CONSTANT for target in node.targets):
            continue
        try:
            prompt = ast.literal_eval(node.value)
        except (ValueError, TypeError) as exc:
            raise PreparationError(f"tool-first prompt is not a literal: {exc}") from exc
        if not isinstance(prompt, str) or not prompt.strip():
            raise PreparationError("tool-first prompt is empty or not text")
        return prompt, _sha(prompt.encode("utf-8"))
    raise PreparationError(f"{TOOL_FIRST_CONSTANT} was not found in {path}")


def _insert_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise PreparationError(f"{label} marker not found exactly once")
    return text.replace(old, new, 1)


def _patch_coder(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    if "solver_tool_first" in original or "--solver-tool-first" in original:
        raise PreparationError("coder source already contains tool-first")
    patches = (
        (
            '        "repair_or_direct_grid_fallback": False,\n',
            '        "repair_or_direct_grid_fallback": False,\n'
            '        "solver_tool_first": bool(args.solver_tool_first),\n',
            "coder policy record",
        ),
        (
            '        "--opencode-sandbox",\n'
            '        "--terminal-artifact-recovery",\n'
            '        "--sandbox-network-mode",\n',
            '        "--opencode-sandbox",\n'
            '        "--solver-tool-first",\n'
            '        "--terminal-artifact-recovery",\n'
            '        "--sandbox-network-mode",\n',
            "coder fallback argv (recovery marker)",
        ),
        (
            '        "bwrap_bin": str(args.bwrap_bin),\n'
            '        "board_encoding": str(args.board_encoding),\n',
            '        "bwrap_bin": str(args.bwrap_bin),\n'
            '        "board_encoding": str(args.board_encoding),\n'
            '        "solver_tool_first": bool(args.solver_tool_first),\n',
            "coder configuration record",
        ),
        (
            '    parser.add_argument("--sandbox-network-mode", default="isolated")\n',
            '    parser.add_argument("--sandbox-network-mode", default="isolated")\n'
            '    parser.add_argument("--solver-tool-first", action="store_true")\n',
            "coder parser",
        ),
    )
    patched = original
    applied: list[str] = []
    for old, new, label in patches:
        patched = _insert_once(patched, old, new, label)
        applied.append(label)
    marker = '    if not args.opencode_sandbox or args.sandbox_network_mode != "isolated":\n'
    check = (
        '    if args.solver_tool_first is not True:\n'
        '        raise CoderArmError("recovery tool-first treatment requires --solver-tool-first")\n'
    )
    patched = _insert_once(patched, marker, check + marker, "coder tool-first validation")
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding="utf-8")
    return {
        "path": "scripts/run_teacher_analysis_to_27b_coder.py",
        "baseline_sha256": _sha(original.encode()),
        "treatment_sha256": _sha(patched.encode()),
        "added_policy_markers": applied + ["tool-first policy validation"],
    }


def _patch_controller(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    if "--solver-tool-first" in original:
        raise PreparationError("controller source already contains tool-first")
    # Recovery already occupies the slot before --opencode-sandbox; preserve it
    # and add the existing tool-first flag immediately before the sandbox flag.
    marker = '            "--terminal-artifact-recovery",\n            "--opencode-sandbox"]\n'
    replacement = '            "--terminal-artifact-recovery",\n            "--solver-tool-first",\n            "--opencode-sandbox"]\n'
    patched = _insert_once(original, marker, replacement, "controller coder argv (recovery marker)")
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding="utf-8")
    return {
        "path": "scripts/run_teacher_analysis_to_27b_server_controller.py",
        "baseline_sha256": _sha(original.encode()),
        "treatment_sha256": _sha(patched.encode()),
        "added_policy_markers": ["--solver-tool-first"],
    }


def _replace_run_id(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(BASE_RECOVERY_RUN_ID, RUN_ID)
    if isinstance(value, list):
        return [_replace_run_id(item) for item in value]
    if isinstance(value, dict):
        return {key: _replace_run_id(item) for key, item in value.items()}
    return value


def _prepare_plan(source_plan: dict[str, Any], source: Path, prompt_sha256: str) -> dict[str, Any]:
    plan = _replace_run_id(copy.deepcopy(source_plan))
    original_control = source_plan.get("matched_control_run_id")
    plan.update({
        "run_id": RUN_ID,
        "remote_output": REMOTE_OUTPUT,
        "status_at_freeze": "prepared_not_dispatched",
        "dispatch_status": "prepared_not_dispatched",
        "purpose": (
            "Matched treatment of terminal artifact recovery: add the existing solver-tool-first "
            "policy to the frozen Qwen3.8-27B coder on the same public random15 panel."
        ),
        "matched_control_run_id": BASE_RECOVERY_RUN_ID,
        "matched_recovery_run_id": BASE_RECOVERY_RUN_ID,
        "matched_original_control_run_id": original_control,
        "matched_treatment_run_id": RUN_ID,
        "matched_pair_id": RUN_ID,
        "matched_pair_role": "treatment",
        "terminal_artifact_recovery": True,
        "solver_tool_first": True,
        "solver_tool_first_prompt_source": (
            "scripts/eval_opencode_precommit_reconcile_arc2.py:SOLVER_TOOL_FIRST_REQUIREMENT"
        ),
        "solver_tool_first_prompt_sha256": prompt_sha256,
        "single_factor": "terminal artifact recovery plus one existing solver-tool-first factor",
        "single_factor_treatment": {
            "factor": "existing solver-tool-first executable artifact checkpoint instruction",
            "flag": "--solver-tool-first",
            "base_recovery_enabled": True,
            "control_enabled": False,
            "treatment_enabled": True,
            "terminal_artifact_recovery": True,
            "prompt_constant": TOOL_FIRST_CONSTANT,
            "prompt_sha256": prompt_sha256,
            "model_or_server_settings_changed": False,
            "input_or_prompt_settings_changed": True,
            "query_labels_used_for_selection": False,
        },
        "source_recovery_bundle": str(source),
        "source_recovery_plan_sha256": _sha_file(source / "PLAN.json"),
        "source_recovery_manifest_sha256": _sha_file(source / "SHA256SUMS"),
        "official_score_claimed": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "prior_prediction_artifacts_attached": False,
        "comparison_limits": [
            "The public panel, teacher handoff, empty baseline, model, server argv, seed, concurrency, and coder budget are byte-identical to the frozen terminal-recovery source.",
            "Treatment adds only the existing solver-tool-first prompt policy and its required command propagation; terminal artifact recovery remains enabled.",
            "No reasoning ceiling, per-task timeout, hidden label, query prediction, or prior answer artifact is introduced.",
            "The 3600-second startup-inclusive global budget and budget_censored classification remain unchanged.",
        ],
    })
    profile = plan.get("server_profile")
    if not isinstance(profile, dict):
        raise PreparationError("source plan has no server profile")
    profile["container_name"] = OWNED_CONTAINER
    plan["server_profile"] = profile
    return plan


def _rewrite_manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path.is_symlink() or "__pycache__" in path.parts or path.suffix == ".pyc":
            raise PreparationError(f"unsafe/cache file in treatment bundle: {path}")
        rows.append(f"{_sha_file(path)}  {path.relative_to(bundle).as_posix()}")
    data = ("\n".join(rows) + "\n").encode()
    (bundle / "SHA256SUMS").write_bytes(data)
    return _sha(data)


def _diff_receipt(source: Path, bundle: Path, coder_patch: dict[str, Any], controller_patch: dict[str, Any], prompt_sha256: str) -> dict[str, Any]:
    source_files = [
        "scripts/run_teacher_analysis_to_27b_coder.py",
        "scripts/run_teacher_analysis_to_27b_server_controller.py",
    ]
    source_diffs: dict[str, Any] = {}
    only_solver_lines = True
    for name in source_files:
        before = (source / name).read_text(encoding="utf-8").splitlines()
        after = (bundle / name).read_text(encoding="utf-8").splitlines()
        diff = list(difflib.ndiff(before, after))
        added = [line[2:] for line in diff if line.startswith("+ ") and line[2:].strip()]
        removed = [line[2:] for line in diff if line.startswith("- ") and line[2:].strip()]
        allowed = all("solver_tool_first" in line or "--solver-tool-first" in line for line in added + removed)
        only_solver_lines = only_solver_lines and allowed and not removed
        source_diffs[name] = {
            "baseline_sha256": _sha_file(source / name),
            "treatment_sha256": _sha_file(bundle / name),
            "added_nonblank_lines": added,
            "removed_nonblank_lines": removed,
            "only_solver_tool_first_factor": allowed and not removed,
        }
    immutable_candidates = [
        "challenges.json",
        "empty_baseline.json",
        "teacher_analysis_handoff.json",
        "scripts/eval_opencode_precommit_reconcile_arc2.py",
        "scripts/run_nvarc_opencode_fallback.py",
        "scripts/opencode_teacher_analysis_notes.py",
        "scripts/opencode_rlm_pseudocode_handoff.py",
    ]
    immutable = {
        name: (source / name).is_file() and (bundle / name).is_file() and _sha_file(source / name) == _sha_file(bundle / name)
        for name in immutable_candidates
    }
    return {
        "schema": "opencode-teacher-analysis-27b-recovery-toolfirst-normalized-diff-v1",
        "baseline_run_id": BASE_RECOVERY_RUN_ID,
        "treatment_run_id": RUN_ID,
        "policy_factor": "--solver-tool-first",
        "tool_first_prompt_constant": TOOL_FIRST_CONSTANT,
        "tool_first_prompt_sha256": prompt_sha256,
        "source_files_changed": source_files,
        "source_diffs": source_diffs,
        "immutable_solver_and_runner_files_equal": immutable,
        "only_policy_factor_and_run_identity_changed": only_solver_lines and all(immutable.values()),
        "terminal_artifact_recovery_preserved": True,
        "run_identity_changes": {
            "remote_output": REMOTE_OUTPUT,
            "owned_container": OWNED_CONTAINER,
            "matched_treatment_run_id": RUN_ID,
        },
        "no_model_or_server_argv_change": True,
        "no_panel_handoff_or_baseline_change": all(immutable.get(name, False) for name in (
            "challenges.json", "empty_baseline.json", "teacher_analysis_handoff.json"
        )),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "inference_executed": False,
        "patch_receipts": {"coder": coder_patch, "controller": controller_patch},
    }


def prepare(source: Path, output: Path) -> dict[str, Any]:
    source = source.resolve()
    output = output.resolve()
    if output.exists():
        raise PreparationError(f"refusing to replace existing preparation: {output}")
    source_plan = _source_plan(source)
    prompt, prompt_sha256 = _extract_prompt(source / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    output.mkdir(parents=True)
    bundle = output / "bundle"
    shutil.copytree(source, bundle, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    coder_patch = _patch_coder(bundle / "scripts/run_teacher_analysis_to_27b_coder.py")
    controller_patch = _patch_controller(bundle / "scripts/run_teacher_analysis_to_27b_server_controller.py")
    _write_json(bundle / "PLAN.json", _prepare_plan(source_plan, source, prompt_sha256))

    metadata = _read_json(bundle / "run_metadata.json", "source run metadata")
    if not isinstance(metadata, dict):
        raise PreparationError("source run metadata is not an object")
    metadata.update({
        "solver_tool_first": True,
        "terminal_artifact_recovery": True,
        "solver_tool_first_prompt_constant": TOOL_FIRST_CONSTANT,
        "solver_tool_first_prompt_sha256": prompt_sha256,
        "matched_control_run_id": BASE_RECOVERY_RUN_ID,
        "matched_recovery_run_id": BASE_RECOVERY_RUN_ID,
        "matched_original_control_run_id": source_plan.get("matched_control_run_id"),
        "matched_treatment_run_id": RUN_ID,
        "source_recovery_plan_sha256": _sha_file(source / "PLAN.json"),
        "source_recovery_manifest_sha256": _sha_file(source / "SHA256SUMS"),
        "official_score_claimed": False,
        "query_labels_in_bundle": False,
        "query_outputs_available": False,
    })
    _write_json(bundle / "run_metadata.json", metadata)

    _write_json(bundle / "TOOL_FIRST_PROMPT_RECEIPT.json", {
        "schema": "opencode-teacher-analysis-27b-recovery-toolfirst-prompt-v1",
        "constant": TOOL_FIRST_CONSTANT,
        "source": "scripts/eval_opencode_precommit_reconcile_arc2.py",
        "prompt_sha256": prompt_sha256,
        "prompt_utf8_bytes": len(prompt.encode("utf-8")),
        "prompt_text": prompt,
        "base_recovery_evaluator_sha256": _sha_file(source / "scripts/eval_opencode_precommit_reconcile_arc2.py"),
        "treatment_evaluator_sha256": _sha_file(bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py"),
        "query_labels_deployed": False,
    })

    server_command = _read_json(bundle / "SERVER_COMMAND.json", "source SERVER_COMMAND.json")
    if not isinstance(server_command, dict):
        raise PreparationError("source server command is not an object")
    server_command = _replace_run_id(server_command)
    argv = server_command.get("coder_argv")
    if not isinstance(argv, list) or "--solver-tool-first" in argv or "--terminal-artifact-recovery" not in argv:
        raise PreparationError("source server coder argv is unexpected")
    try:
        solver_index = argv.index("--opencode-sandbox")
    except ValueError as exc:
        raise PreparationError("source server coder argv lacks --opencode-sandbox") from exc
    argv.insert(solver_index, "--solver-tool-first")
    server_command.update({
        "run_id": RUN_ID,
        "owned_container": OWNED_CONTAINER,
        "solver_tool_first": True,
        "terminal_artifact_recovery": True,
        "tool_first_prompt_sha256": prompt_sha256,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "matched_control_run_id": BASE_RECOVERY_RUN_ID,
        "matched_treatment_run_id": RUN_ID,
    })
    command_profile = server_command.get("server_profile")
    if not isinstance(command_profile, dict):
        raise PreparationError("source server command has no profile")
    command_profile["container_name"] = OWNED_CONTAINER
    server_command["server_profile"] = command_profile
    _write_json(bundle / "SERVER_COMMAND.json", server_command)

    diff_receipt = _diff_receipt(source, bundle, coder_patch, controller_patch, prompt_sha256)
    _write_json(output / "NORMALIZED_DIFF_RECEIPT.json", diff_receipt)
    if not diff_receipt["only_policy_factor_and_run_identity_changed"]:
        raise PreparationError("normalized diff found a change beyond the solver-tool-first factor and run identity")

    manifest_sha256 = _rewrite_manifest(bundle)
    plan = _read_json(bundle / "PLAN.json", "treatment PLAN.json")
    controller_remote = [
        plan["python"], "-u",
        f"{REMOTE_OUTPUT}/bundle/scripts/run_teacher_analysis_to_27b_server_controller.py",
        "--bundle", f"{REMOTE_OUTPUT}/bundle", "--run",
    ]
    _write_json(output / "PREPARED_COMMAND.json", {
        "schema": "opencode-teacher-analysis-27b-recovery-toolfirst-command-v1",
        "prepared_only": True,
        "run_id": RUN_ID,
        "controller_argv": controller_remote,
        "coder_argv": argv,
        "owned_container": OWNED_CONTAINER,
        "terminal_artifact_recovery": True,
        "solver_tool_first": True,
        "tool_first_prompt_sha256": prompt_sha256,
        "coder_startup_inclusive_budget_seconds": CODER_BUDGET_SECONDS,
        "startup_inclusive_budget_seconds": CODER_BUDGET_SECONDS,
        "no_task_timeout": True,
        "query_labels_deployed": False,
        "official_score_claimed": False,
    })
    receipt = {
        "schema": "opencode-teacher-analysis-27b-recovery-toolfirst-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "source_recovery_bundle": str(source),
        "source_recovery_plan_sha256": _sha_file(source / "PLAN.json"),
        "source_recovery_manifest_sha256": _sha_file(source / "SHA256SUMS"),
        "bundle": str(bundle),
        "plan_sha256": _sha_file(bundle / "PLAN.json"),
        "bundle_manifest_sha256": manifest_sha256,
        "normalized_diff_receipt": str(output / "NORMALIZED_DIFF_RECEIPT.json"),
        "prompt_receipt": str(bundle / "TOOL_FIRST_PROMPT_RECEIPT.json"),
        "tool_first_prompt_sha256": prompt_sha256,
        "tool_first_prompt_utf8_bytes": len(prompt.encode("utf-8")),
        "panel_sha256": EXPECTED_PANEL_SHA256,
        "handoff_sha256": EXPECTED_HANDOFF_SHA256,
        "task_count": EXPECTED_TASK_COUNT,
        "query_count": EXPECTED_QUERY_COUNT,
        "model_id": EXPECTED_MODEL_ID,
        "server_profile_sha256": _sha(_canonical(plan["server_profile"])),
        "server_argv_sha256": plan["server_profile"]["expected_server_argv_sha256"],
        "seed": EXPECTED_SEED,
        "concurrency": 15,
        "context_size": 262144,
        "output_limit": 32768,
        "coder_startup_inclusive_budget_seconds": CODER_BUDGET_SECONDS,
        "startup_inclusive_budget_seconds": CODER_BUDGET_SECONDS,
        "no_task_timeout": True,
        "terminal_artifact_recovery": True,
        "solver_tool_first": True,
        "owned_container": OWNED_CONTAINER,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "prior_prediction_artifacts_attached": False,
        "official_score_claimed": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output / "PREPARATION_RECEIPT.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE_RECOVERY_BUNDLE)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    try:
        prepare(args.source, args.output)
    except (OSError, PreparationError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
