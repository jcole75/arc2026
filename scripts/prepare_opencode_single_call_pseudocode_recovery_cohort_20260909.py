#!/usr/bin/env python3
"""Prepare a coder-only recovery bundle from a terminal single-call teacher.

This is a prepare-only operation.  It validates every task in a completed
single-call teacher panel, admits only naturally finished and independently
validated pseudocode artifacts, and builds a fresh strict handoff for the
eligible subset.  The original panel and teacher receipts remain separate;
excluded tasks contribute zero on the original denominator.  No model,
queue, remote, GPU, score, or query-label action is performed.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any

if __package__:
    from scripts.opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        build_handoff,
        canonical_json,
        sha256_bytes,
        validate_pseudocode_text,
        write_handoff,
    )
    from scripts.run_rlm_pseudocode_crossmodel_queue import validate_plan
    from scripts.validate_rlm_recovered_handoff import validate_recovery
else:  # Allow the documented `python scripts/<file>` invocation as well.
    from opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        build_handoff,
        canonical_json,
        sha256_bytes,
        validate_pseudocode_text,
        write_handoff,
    )
    from run_rlm_pseudocode_crossmodel_queue import validate_plan
    from validate_rlm_recovered_handoff import validate_recovery


SOURCE_RUN_ID = "opencode_single_call_teacher_coders_random15_20260909_importfix2"
SOURCE_SEED = 20260910
RECOVERY_SCHEMA = "opencode-pseudocode-recovery-cohort-v1"
PREPARATION_SCHEMA = "opencode-single-call-pseudocode-recovery-preparation-v1"
NATURAL_FINISH_REASONS = frozenset({"stop", "eos_token", "end_turn"})
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
REMOTE_RUN_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"


class RecoveryPreparationError(ValueError):
    """Raised when a teacher recovery cannot be prepared safely."""


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise RecoveryPreparationError(f"{label} must be a regular file: {path}")
    return path


def _json(path: Path, label: str) -> Any:
    try:
        return json.loads(_regular(path, label).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecoveryPreparationError(f"{label} is not valid JSON: {exc}") from exc


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify_manifest(bundle: Path) -> dict[str, str]:
    manifest_path = _regular(bundle / "SHA256SUMS", "source SHA256SUMS")
    entries: dict[str, str] = {}
    for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise RecoveryPreparationError(f"invalid manifest line {line_number}")
        expected, name = parts
        name = name.lstrip("*")
        relative = Path(name)
        if not HEX64.fullmatch(expected) or relative.is_absolute() or ".." in relative.parts or name in entries:
            raise RecoveryPreparationError(f"unsafe or duplicate manifest entry: {name}")
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle.resolve()) or path.is_symlink() or not path.is_file():
            raise RecoveryPreparationError(f"manifest path missing or escaping bundle: {name}")
        observed = _sha_file(path)
        if observed != expected:
            raise RecoveryPreparationError(f"manifest mismatch for {name}: {observed} != {expected}")
        entries[name] = expected
    if not entries:
        raise RecoveryPreparationError("source SHA256SUMS is empty")
    return entries


def _rewrite_manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path.is_symlink() or "__pycache__" in path.parts:
            raise RecoveryPreparationError(f"refusing symlink/cache in recovery bundle: {path}")
        rows.append(f"{_sha_file(path)}  {path.relative_to(bundle).as_posix()}")
    if not rows:
        raise RecoveryPreparationError("recovery bundle has no files")
    data = ("\n".join(rows) + "\n").encode("utf-8")
    (bundle / "SHA256SUMS").write_bytes(data)
    return sha256_bytes(data)


def _source_info(source_bundle: Path) -> tuple[dict[str, Any], bytes, dict[str, Any], str, str]:
    source_bundle = source_bundle.resolve()
    source_manifest = _verify_manifest(source_bundle)
    plan = _json(source_bundle / "PLAN.json", "source PLAN.json")
    if not isinstance(plan, dict):
        raise RecoveryPreparationError("source PLAN.json must contain an object")
    if plan.get("run_id") != SOURCE_RUN_ID:
        raise RecoveryPreparationError(f"source run_id is not the frozen importfix2 run: {plan.get('run_id')!r}")
    if plan.get("teacher_mode") != "single_call":
        raise RecoveryPreparationError("source bundle is not the frozen single-call teacher bundle")
    if plan.get("seed") != SOURCE_SEED or plan.get("import_fix_revision") != "importfix2":
        raise RecoveryPreparationError("source seed/importfix2 provenance differs")
    if plan.get("public_eval") is not True:
        raise RecoveryPreparationError("source bundle must be public_eval=true")
    for key in ("query_labels_deployed", "query_outputs_available", "query_solution_file_read", "official_score_claimed"):
        if plan.get(key) not in (False, None):
            raise RecoveryPreparationError(f"source bundle is unsafe: {key}")
    challenge_path = source_bundle / str(plan.get("challenges", ""))
    raw_panel = _regular(challenge_path, "source challenge panel").read_bytes()
    try:
        panel = _checked_panel(json.loads(raw_panel))
    except (HandoffError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecoveryPreparationError(f"source challenge panel is invalid: {exc}") from exc
    if _sha_file(challenge_path) != plan.get("challenge_sha256"):
        raise RecoveryPreparationError("source challenge panel digest differs from PLAN.json")
    if plan.get("task_count") != len(panel) or plan.get("query_count") != sum(len(task["test"]) for task in panel.values()):
        raise RecoveryPreparationError("source task/query counts differ from the challenge panel")
    script_hashes = plan.get("script_sha256") or {}
    for key, relative in (plan.get("scripts") or {}).items():
        if key not in script_hashes:
            continue
        path = _regular(source_bundle / str(relative), f"source script {key}")
        if _sha_file(path) != script_hashes[key]:
            raise RecoveryPreparationError(f"source script hash differs for {key}")
    return plan, raw_panel, panel, _sha_file(source_bundle / "SHA256SUMS"), source_manifest["PLAN.json"]


def _load_teacher_script(source_bundle: Path):
    """Load frozen helper functions without importing any model/runtime code."""
    script = _regular(
        source_bundle / "scripts/run_opencode_single_call_pseudocode_teacher.py",
        "frozen single-call teacher script",
    )
    if str(script.parent) not in sys.path:
        sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location("_frozen_single_call_teacher_for_recovery", script)
    if spec is None or spec.loader is None:
        raise RecoveryPreparationError("cannot load frozen teacher helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _task_usage(result: Mapping[str, Any]) -> Mapping[str, Any]:
    response = result.get("response")
    usage = response.get("usage") if isinstance(response, Mapping) else None
    return dict(usage) if isinstance(usage, Mapping) else {}


def _teacher_charge(records: Mapping[str, Any], task_ids: list[str], clock: Mapping[str, Any]) -> dict[str, Any]:
    start = clock.get("container_create_invoked_unix", clock.get("container_create_invoked"))
    finish = clock.get("terminal_unix")
    totals: dict[str, int] = {}
    usage_by_task: dict[str, dict[str, Any]] = {}
    for task_id in task_ids:
        usage = _task_usage(records[task_id])
        usage_by_task[task_id] = usage
        for key, value in usage.items():
            if isinstance(value, int) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    return {
        "task_count": len(task_ids),
        "task_ids": list(task_ids),
        "startup_inclusive_seconds": finish - start if _finite(start) and _finite(finish) else None,
        "usage_by_task": usage_by_task,
        "numeric_usage_totals": totals,
        "includes_rejected_and_failed_tasks": True,
        "cost_accounting": "all original teacher tasks are charged; excluded tasks remain zero on the original denominator",
    }


def _validate_teacher_output(
    source_bundle: Path,
    panel: Mapping[str, Any],
    panel_raw: bytes,
    teacher_output: Path,
    teacher_clock: Path,
    source_plan: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str], dict[str, Any], dict[str, Any], dict[str, Any], str, str]:
    teacher_output = teacher_output.resolve()
    final = _json(teacher_output / "RESULT.json", "single-call teacher RESULT.json")
    record_file = _json(teacher_output / "records.json", "single-call teacher records.json")
    clock = _json(teacher_clock, "teacher clock")
    if not isinstance(final, dict) or final.get("status") not in {"complete", "failed"}:
        raise RecoveryPreparationError("single-call teacher RESULT.json is not terminal")
    if not isinstance(record_file, dict) or not isinstance(record_file.get("tasks"), dict):
        raise RecoveryPreparationError("single-call teacher records.json has no task mapping")
    records = record_file["tasks"]
    task_ids = sorted(panel)
    if set(records) != set(task_ids):
        raise RecoveryPreparationError("teacher records do not cover the exact original panel")
    expected_panel_sha = sha256_bytes(panel_raw)
    expected_task_digest = sha256_bytes(canonical_json(dict(panel)))
    for metadata in (final, record_file):
        if metadata.get("panel_sha256") != expected_panel_sha or metadata.get("task_digest") != expected_task_digest:
            raise RecoveryPreparationError("teacher metadata differs from the original panel")
        if metadata.get("task_count") != len(panel):
            raise RecoveryPreparationError("teacher metadata has the wrong task denominator")
        if any(metadata.get(key) is not False for key in ("query_labels_deployed", "query_outputs_available")):
            raise RecoveryPreparationError("teacher label-safety metadata is not false")
    result_model_id = final.get("model_id")
    result_family = final.get("model_family")
    result_endpoint = final.get("endpoint")
    result_seed = final.get("seed")
    stage = source_plan.get("stages", {}).get("teacher27", {})
    expected_model_id = stage.get("model_id")
    expected_family = stage.get("model_family")
    if result_model_id != expected_model_id or result_seed != SOURCE_SEED:
        raise RecoveryPreparationError("teacher model identity/seed differs from importfix2 plan")
    if not isinstance(result_family, str) or not result_family.strip() or not isinstance(result_endpoint, str) or not result_endpoint.strip():
        raise RecoveryPreparationError("teacher RESULT lacks model family or endpoint")
    if expected_family and result_family != expected_family:
        raise RecoveryPreparationError("teacher model family differs from importfix2 plan")
    included: dict[str, str] = {}
    excluded: dict[str, str] = {}
    request_budgets: set[Any] = set()
    request_started: list[float] = []
    response_finished: list[float] = []
    for task_id in task_ids:
        record = records[task_id]
        if not isinstance(record, dict):
            raise RecoveryPreparationError(f"teacher record is not an object: {task_id}")
        status = record.get("status")
        if status not in {"complete", "rejected", "failed"}:
            raise RecoveryPreparationError(f"teacher task is not terminal: {task_id}")
        started = record.get("request_started_unix")
        finished = record.get("response_received_unix")
        if not _finite(started) or not _finite(finished) or finished < started:
            raise RecoveryPreparationError(f"teacher task has invalid timestamps: {task_id}")
        request_started.append(float(started))
        response_finished.append(float(finished))
        if record.get("model_id") != result_model_id or record.get("seed") != SOURCE_SEED or record.get("endpoint") != result_endpoint:
            raise RecoveryPreparationError(f"teacher identity differs for {task_id}")
        if any(record.get(key) is not False for key in ("query_labels_deployed", "query_outputs_available")):
            raise RecoveryPreparationError(f"teacher task has unsafe label provenance: {task_id}")
        response = record.get("response")
        request = record.get("request")
        if not isinstance(response, dict) or not isinstance(request, dict):
            raise RecoveryPreparationError(f"teacher response/request missing for {task_id}")
        request_budgets.add(request.get("thinking_token_budget"))
        reason = response.get("finish_reason")
        if status != "complete":
            excluded[task_id] = f"status={status!r}; finish_reason={reason!r}; error={record.get('error')!r}"
            continue
        if reason not in NATURAL_FINISH_REASONS:
            excluded[task_id] = f"non-natural finish_reason={reason!r}"
            continue
        content = response.get("content")
        try:
            validate_pseudocode_text(content)
        except HandoffError as exc:
            excluded[task_id] = f"pseudocode validation failed: {exc}"
            continue
        artifact = record.get("teacher_artifact")
        expected_artifact = (teacher_output / task_id / "workspace" / "pseudocode.txt").resolve()
        if not isinstance(artifact, dict) or artifact.get("validated") is not True:
            excluded[task_id] = "validated final pseudocode artifact is missing"
            continue
        try:
            artifact_path = Path(str(artifact.get("path"))).resolve()
        except (OSError, TypeError):
            artifact_path = Path("/")
        if artifact_path != expected_artifact or artifact_path.is_symlink() or not artifact_path.is_file():
            excluded[task_id] = "final pseudocode artifact path is not the teacher task workspace"
            continue
        artifact_bytes = artifact_path.read_bytes()
        if sha256_bytes(artifact_bytes) != artifact.get("sha256") or artifact_bytes.decode("utf-8") != content:
            excluded[task_id] = "final pseudocode artifact/content hash mismatch"
            continue
        raw_path_value = response.get("raw_path")
        raw_sha = response.get("raw_sha256")
        if raw_path_value and raw_sha:
            raw_path = Path(str(raw_path_value))
            if raw_path.is_file() and not raw_path.is_symlink() and sha256_bytes(raw_path.read_bytes()) != raw_sha:
                excluded[task_id] = "teacher raw response hash mismatch"
                continue
        included[task_id] = content
    if request_budgets != {None}:
        raise RecoveryPreparationError("teacher request thinking-token budgets differ or are unexpectedly bounded")
    if not isinstance(clock, dict) or clock.get("stage") != "teacher27":
        raise RecoveryPreparationError("teacher clock must be the teacher27 clock")
    clock_start = clock.get("container_create_invoked_unix", clock.get("container_create_invoked"))
    clock_finish = clock.get("terminal_unix")
    panel_started = min(request_started)
    tasks_finished = max(response_finished)
    if not _finite(clock_start) or not _finite(clock_finish) or clock_finish <= clock_start:
        raise RecoveryPreparationError("teacher clock lacks a finite startup-inclusive interval")
    if clock_start > panel_started or clock_finish < tasks_finished:
        raise RecoveryPreparationError("teacher clock does not cover all teacher requests")
    return included, excluded, records, final, record_file, result_endpoint, result_family


def _safe_run_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or not SAFE_NAME.fullmatch(value):
        raise RecoveryPreparationError("run_id must contain only safe nonempty characters")
    return value


def _prepare_zero_coverage(
    output: Path,
    *,
    source_bundle: Path,
    teacher_output: Path,
    teacher_clock: Path,
    panel: Mapping[str, Any],
    records: Mapping[str, Any],
    clock: Mapping[str, Any],
    final: Mapping[str, Any],
    excluded: Mapping[str, str],
    run_id: str,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    task_ids = sorted(panel)
    charge = _teacher_charge(records, task_ids, clock)
    receipt = {
        "schema": PREPARATION_SCHEMA,
        "status": "zero_coverage_terminal",
        "run_id": run_id,
        "source_bundle": str(source_bundle),
        "teacher_output": str(teacher_output),
        "teacher_clock": str(teacher_clock),
        "teacher_result_sha256": _sha_file(teacher_output / "RESULT.json"),
        "teacher_records_sha256": _sha_file(teacher_output / "records.json"),
        "teacher_clock_sha256": _sha_file(teacher_clock),
        "original_task_denominator": len(panel),
        "original_query_count": sum(len(task["test"]) for task in panel.values()),
        "included_task_ids": [],
        "excluded_task_reasons": dict(excluded),
        "teacher_charge": charge,
        "no_coder_bundle_created": True,
        "no_empty_coder_panel_created": True,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
        "modifies_original_run": False,
    }
    _write_json(output / "ZERO_COVERAGE.json", receipt)
    _write_json(output / "PREPARATION_RECEIPT.json", receipt)
    (output / "TERMINAL").write_text("zero_coverage_terminal\n", encoding="utf-8")
    return receipt


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    source_bundle = Path(args.source_bundle).resolve()
    teacher_output = Path(args.teacher_output).resolve()
    teacher_clock_path = Path(args.teacher_clock).resolve()
    output = Path(args.output).resolve()
    source_plan, panel_raw, panel, source_manifest_sha, source_plan_sha = _source_info(source_bundle)
    if output == source_bundle or source_bundle in output.parents:
        raise RecoveryPreparationError("recovery output must be separate from the immutable source bundle")
    if output == teacher_output or teacher_output in output.parents:
        raise RecoveryPreparationError("recovery output must be separate from the teacher output")
    included, excluded, records, final, record_file, teacher_endpoint, teacher_family = _validate_teacher_output(
        source_bundle, panel, panel_raw, teacher_output, teacher_clock_path, source_plan
    )
    clock = _json(teacher_clock_path, "teacher clock")
    task_ids = sorted(panel)
    run_id = _safe_run_id(args.run_id or output.name)
    remote_output = str(args.remote_output or f"{REMOTE_RUN_ROOT}/{run_id}")
    charge = _teacher_charge(records, task_ids, clock)
    if not included:
        return _prepare_zero_coverage(
            output,
            source_bundle=source_bundle,
            teacher_output=teacher_output,
            teacher_clock=teacher_clock_path,
            panel=panel,
            records=records,
            clock=clock,
            final=final,
            excluded=excluded,
            run_id=run_id,
        )
    if output.exists():
        raise RecoveryPreparationError(f"recovery output already exists: {output}")
    teacher_module = _load_teacher_script(source_bundle)
    budgets = {records[task_id]["request"].get("thinking_token_budget") for task_id in task_ids}
    thinking_budget = next(iter(budgets))
    if thinking_budget is not None:
        raise RecoveryPreparationError("bounded teacher thinking budget is not accepted for this recovery")
    teacher_model_id = str(final["model_id"])
    prompt_sha = sha256_bytes(str(teacher_module.SYSTEM_PROMPT).encode("utf-8"))
    config_sha = teacher_module._config_hash(
        model_id=teacher_model_id,
        output_limit=int(source_plan["output_limit"]),
        thinking_token_budget=None,
    )
    subset = {task_id: panel[task_id] for task_id in sorted(included)}
    subset_raw = canonical_json(subset)
    handoff = build_handoff(
        subset_raw,
        included,
        teacher_model_family=teacher_family,
        teacher_model_id=teacher_model_id,
        teacher_endpoint=teacher_endpoint,
        seed=SOURCE_SEED,
        prompt_sha256=prompt_sha,
        rlm_config_sha256=config_sha,
        helper_journal_sha256=[],
        teacher_records_sha256=_sha_file(teacher_output / "records.json"),
        query_inputs_visible_to_teacher=True,
    )
    output.mkdir(parents=True, exist_ok=False)
    bundle = output / "bundle"
    shutil.copytree(source_bundle, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _verify_manifest(bundle)
    (bundle / "original_challenges.json").write_bytes(panel_raw)
    (bundle / "challenges.json").write_bytes(subset_raw)
    baseline = {
        task_id: [{"attempt_1": [], "attempt_2": []} for _ in task["test"]]
        for task_id, task in subset.items()
    }
    (bundle / "empty_baseline.json").write_bytes(canonical_json(baseline))
    (bundle / "teacher_clock.json").write_bytes(teacher_clock_path.read_bytes())
    handoff_sha = write_handoff(bundle / "handoff.json", handoff)
    teacher_charge = dict(charge)
    teacher_charge["startup_inclusive_seconds"] = float(charge["startup_inclusive_seconds"])
    provenance = {
        "original_panel_sha256": sha256_bytes(panel_raw),
        "teacher_panel_result_sha256": _sha_file(teacher_output / "RESULT.json"),
        "teacher_result_sha256": _sha_file(teacher_output / "RESULT.json"),
        "teacher_records_sha256": _sha_file(teacher_output / "records.json"),
        "teacher_panel_started_unix": min(float(records[task_id]["request_started_unix"]) for task_id in task_ids),
        "teacher_tasks_finished_unix": max(float(records[task_id]["response_received_unix"]) for task_id in task_ids),
        "teacher_clock_sha256": _sha_file(teacher_clock_path),
        "teacher_charge": teacher_charge,
    }
    recovery = {
        "schema": RECOVERY_SCHEMA,
        "status": "prepared_not_run",
        "source": provenance,
        "teacher_mode": "single_call",
        "included_task_ids": sorted(included),
        "excluded_task_reasons": dict(excluded),
        "original_task_denominator": len(panel),
        "coder_cohort_tasks": len(included),
        "original_query_count": sum(len(task["test"]) for task in panel.values()),
        "cohort_query_count": sum(len(task["test"]) for task in subset.values()),
        "cohort_panel_sha256": sha256_bytes(subset_raw),
        "selection_policy": "natural completion, natural-stop final content, protocol-clean validated pseudocode and matching artifact hash only; no score or difficulty selection",
        "official_equivalent_policy": "host scorer must retain original task denominator; excluded tasks contribute zero; task score averages its query correctness",
        "runtime_policy": "charge full original teacher startup-inclusive clock and all 15 teacher usages to each coder arm, plus each coder startup/run",
        "matched_comparison_policy": "both coders consume exactly the same frozen subset panel and handoff; subset and full-denominator results must be reported separately",
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "modifies_original_run": False,
        "starts_model_server": False,
        "handoff_sha256": handoff_sha,
    }
    _write_json(bundle / "RECOVERY_COHORT.json", recovery)
    plan = _json(bundle / "PLAN.json", "copied recovery PLAN.json")
    plan.pop("teacher_mode", None)  # queue recovery mode skips the teacher stage
    plan["run_id"] = run_id
    plan["output"] = remote_output
    plan["remote_output"] = remote_output
    plan["challenges"] = "challenges.json"
    plan["challenge_sha256"] = sha256_bytes(subset_raw)
    plan["nvarc_submission"] = "empty_baseline.json"
    plan["empty_baseline"] = "empty_baseline.json"
    plan["empty_baseline_sha256"] = _sha_file(bundle / "empty_baseline.json")
    plan["task_count"] = len(included)
    plan["query_count"] = sum(len(task["test"]) for task in subset.values())
    plan["task_ids"] = sorted(included)
    plan["stage_order"] = ["coder27", "coder9"]
    plan["status_at_freeze"] = "prepared_not_dispatched"
    plan["official_score_claimed"] = False
    plan["query_labels_deployed"] = False
    plan["query_outputs_available"] = False
    plan["query_solution_file_read"] = False
    plan["preparation_kind"] = "single_call_teacher_recovery_coder_only"
    plan["teacher_source_mode"] = "single_call"
    plan["source_input_bundle"] = str(source_bundle)
    plan["source_input_plan_sha256"] = source_plan_sha
    plan["source_input_manifest_sha256"] = source_manifest_sha
    plan["panel_selection"] = {
        **dict(plan.get("panel_selection") or {}),
        "panel": "random15_recovery_cohort",
        "task_count": len(included),
        "query_count": plan["query_count"],
        "original_task_denominator": len(panel),
        "original_query_count": sum(len(task["test"]) for task in panel.values()),
        "included_task_ids": sorted(included),
        "excluded_task_ids": sorted(excluded),
        "cohort_selection": "natural completion and validated pseudocode only; no score or difficulty selection",
    }
    plan["host_scoring"] = {
        "mode": "recovery_original_denominator_host_only",
        "original_panel": "original_challenges.json",
        "original_task_denominator": len(panel),
        "original_query_count": sum(len(task["test"]) for task in panel.values()),
        "excluded_task_ids": sorted(excluded),
        "teacher_clock": "teacher_clock.json",
        "teacher_charge": teacher_charge,
        "official_equivalent_policy": recovery["official_equivalent_policy"],
        "runtime_policy": recovery["runtime_policy"],
        "observer_implementation_status": "not_dispatched",
    }
    plan["comparison_limits"] = list(plan.get("comparison_limits") or []) + [
        "This is a coder-only recovery from a single-call teacher; it is not a complete full-panel teacher comparison.",
        "Only natural-stop, validated pseudocode entries are handed off; rejected, failed, and length-finished teacher tasks remain excluded and contribute zero on the original 15-task denominator.",
        "Teacher request usage and the complete startup-inclusive teacher clock for all 15 tasks are charged to both coder arms.",
    ]
    plan["purpose"] = "Matched 27B and 9B coders on the same natural, protocol-clean subset from a single-call 27B teacher; original denominator 15 and all teacher cost retained."
    plan["public_eval_comparison"] = False
    plan["public_eval_single_experiment"] = True
    plan["recovery_cohort"] = {
        "manifest": "RECOVERY_COHORT.json",
        "manifest_sha256": _sha_file(bundle / "RECOVERY_COHORT.json"),
        "handoff": "handoff.json",
        "handoff_sha256": handoff_sha,
        "original_panel": "original_challenges.json",
        "original_panel_sha256": sha256_bytes(panel_raw),
        "teacher_clock": "teacher_clock.json",
        "teacher_clock_sha256": _sha_file(bundle / "teacher_clock.json"),
    }
    short = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
    for stage_name, stage in (plan.get("stages") or {}).items():
        if isinstance(stage, dict) and isinstance(stage.get("container_name"), str):
            stage["container_name"] = f"{stage['container_name']}-r{short}"
    validate_plan(plan)
    _write_json(bundle / "PLAN.json", plan)
    manifest_sha = _rewrite_manifest(bundle)
    _verify_manifest(bundle)
    plan_sha = _sha_file(bundle / "PLAN.json")
    # Re-run the existing recovery contract against the freshly written files
    # before exposing the preparation receipt.  This is read-only validation;
    # it does not inspect labels or start a queue.
    validate_recovery({
        "_bundle": str(bundle),
        "challenges": "challenges.json",
        "recovery_cohort": plan["recovery_cohort"],
    })
    receipt = {
        "schema": PREPARATION_SCHEMA,
        "status": "prepared_not_run",
        "run_id": run_id,
        "bundle": str(bundle),
        "source_bundle": str(source_bundle),
        "source_bundle_manifest_sha256": source_manifest_sha,
        "source_bundle_plan_sha256": source_plan_sha,
        "teacher_output": str(teacher_output),
        "teacher_clock": str(teacher_clock_path),
        "teacher_result_sha256": provenance["teacher_result_sha256"],
        "teacher_records_sha256": provenance["teacher_records_sha256"],
        "teacher_clock_sha256": provenance["teacher_clock_sha256"],
        "included_task_ids": sorted(included),
        "excluded_task_reasons": dict(excluded),
        "original_task_denominator": len(panel),
        "original_query_count": recovery["original_query_count"],
        "cohort_query_count": recovery["cohort_query_count"],
        "teacher_charge": teacher_charge,
        "plan_sha256": plan_sha,
        "bundle_manifest_sha256": manifest_sha,
        "handoff_sha256": handoff_sha,
        "preserved_seed": SOURCE_SEED,
        "preserved_import_fix_revision": "importfix2",
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
        "modifies_original_run": False,
    }
    _write_json(output / "PREPARATION_RECEIPT.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--teacher-output", type=Path, required=True)
    parser.add_argument("--teacher-clock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--remote-output")
    args = parser.parse_args()
    print(json.dumps(prepare(args), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
