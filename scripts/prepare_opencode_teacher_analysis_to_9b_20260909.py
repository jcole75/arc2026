#!/usr/bin/env python3
"""Prepare a status-aware 27B-analysis to 9B-coder ARC pilot.

The input teacher run is read-only.  Naturally completed teacher content is
validated by the existing pseudocode gate; every other task is represented by
the raw reasoning from its frozen response, explicitly as unfinished notes.
The copied coder bundle uses a new handoff protocol and the existing isolated
OpenCode/sandbox/training-verifier runner.  This command never starts a model,
queue, remote process, GPU, or score calculation.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
# Direct script execution places ``scripts/`` on sys.path rather than the
# repository root.  Keep imports of the existing label-safe helpers stable in
# both direct and module-style invocation.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SOURCE_RUN_ID = "opencode_single_call_teacher_coders_random15_20260909_importfix2"
RUN_ID = "opencode_teacher_analysis_to_9b_random15_20260909"
SOURCE_SEED = 20260910
PROTOCOL_SCHEMA = "opencode-teacher-analysis-to-9b-v1"
PREPARATION_SCHEMA = "opencode-teacher-analysis-to-9b-preparation-v1"
REMOTE_RUN_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
NATURAL_FINISH_REASONS = frozenset({"stop", "eos_token", "end_turn"})


class PreparationError(ValueError):
    """Raised when a frozen source cannot produce a safe pilot."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha(path.read_bytes())


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f"{label} is not valid JSON: {exc}") from exc


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f"{label} must be a regular file: {path}")
    return path


def _load_panel(bundle: Path) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    plan = _json(bundle / "PLAN.json", "source PLAN.json")
    if not isinstance(plan, dict) or plan.get("run_id") != SOURCE_RUN_ID:
        raise PreparationError("source bundle is not the frozen importfix2 teacher bundle")
    if plan.get("teacher_mode") != "single_call" or plan.get("seed") != SOURCE_SEED:
        raise PreparationError("source teacher mode/seed differs from the frozen run")
    if plan.get("public_eval") is not True:
        raise PreparationError("source bundle must be public_eval=true")
    for key in ("query_labels_deployed", "query_outputs_available", "query_solution_file_read", "official_score_claimed"):
        if plan.get(key) not in (False, None):
            raise PreparationError(f"source bundle is unsafe: {key}")
    challenge = _regular(bundle / str(plan.get("challenges", "")), "source challenges")
    raw = challenge.read_bytes()
    if _sha(raw) != plan.get("challenge_sha256"):
        raise PreparationError("source challenge hash differs from PLAN.json")
    try:
        from scripts.opencode_rlm_pseudocode_handoff import _checked_panel
        panel = _checked_panel(json.loads(raw))
    except (ImportError, OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise PreparationError(f"source challenge panel is not label-safe: {exc}") from exc
    if len(panel) != 15 or sum(len(task["test"]) for task in panel.values()) != 23:
        raise PreparationError("source panel is not the frozen random15/23-query panel")
    if plan.get("task_count") != len(panel) or plan.get("query_count") != 23:
        raise PreparationError("source panel counts differ")
    return raw, panel, plan


def _verify_manifest(bundle: Path) -> None:
    manifest = _regular(bundle / "SHA256SUMS", "source SHA256SUMS")
    entries = set()
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise PreparationError(f"invalid source manifest line {line_number}")
        expected, name = parts
        name = name.lstrip("*")
        path = Path(name)
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise PreparationError(f"invalid source digest: {name}")
        if path.is_absolute() or ".." in path.parts or name in entries:
            raise PreparationError(f"unsafe/duplicate source manifest entry: {name}")
        target = bundle / path
        if target.is_symlink() or not target.is_file() or _sha_file(target) != expected:
            raise PreparationError(f"source manifest mismatch: {name}")
        entries.add(name)
    if not entries:
        raise PreparationError("source manifest is empty")


def _load_teacher_module(bundle: Path):
    path = _regular(bundle / "scripts/run_opencode_single_call_pseudocode_teacher.py", "frozen teacher script")
    spec = importlib.util.spec_from_file_location("_teacher_analysis_source", path)
    if spec is None or spec.loader is None:
        raise PreparationError("unable to load frozen teacher helper")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(path.parent))
        except ValueError:
            pass
    return module


def _task_hash(task: Mapping[str, Any]) -> str:
    return _sha(_canonical(task))


def _teacher_charge(records: Mapping[str, Any], clock: Mapping[str, Any], task_ids: list[str]) -> dict[str, Any]:
    start = clock.get("container_create_invoked_unix")
    finish = clock.get("terminal_unix")
    if not isinstance(start, (int, float)) or isinstance(start, bool) or not math.isfinite(start):
        raise PreparationError("teacher clock has no finite startup timestamp")
    if not isinstance(finish, (int, float)) or isinstance(finish, bool) or not math.isfinite(finish) or finish <= start:
        raise PreparationError("teacher clock has no valid terminal timestamp")
    usage_totals: dict[str, int] = {}
    usage_by_task: dict[str, dict[str, Any]] = {}
    for task_id in task_ids:
        record = records[task_id]
        usage = ((record.get("response") or {}).get("usage") if isinstance(record, Mapping) else None) or {}
        if not isinstance(usage, Mapping) or not usage:
            raw = _json(Path(record["response"]["raw_path"]), f"teacher response for {task_id}") if False else None
            del raw
        usage_by_task[task_id] = dict(usage) if isinstance(usage, Mapping) else {}
        for key, value in usage_by_task[task_id].items():
            if isinstance(value, int) and not isinstance(value, bool):
                usage_totals[key] = usage_totals.get(key, 0) + value
    return {
        "startup_inclusive_seconds": round(float(finish - start), 6),
        "numeric_usage_totals_from_raw_responses": usage_totals,
        "usage_by_task_from_records": usage_by_task,
        "task_count": len(task_ids),
        "task_ids": task_ids,
        "includes_naturally_completed_and_unfinished_tasks": True,
        "cost_scope": "full original 15-task teacher startup-inclusive run is charged to this coder arm",
    }


def _raw_usage(raw: Mapping[str, Any]) -> dict[str, Any]:
    usage = raw.get("usage")
    return dict(usage) if isinstance(usage, Mapping) else {}


def _extract_entries(panel: Mapping[str, Any], teacher_output: Path, teacher_module: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records_payload = _json(teacher_output / "records.json", "teacher records")
    if not isinstance(records_payload, dict) or not isinstance(records_payload.get("tasks"), dict):
        raise PreparationError("teacher records has no task mapping")
    records = records_payload["tasks"]
    task_ids = sorted(panel)
    if set(records) != set(task_ids):
        raise PreparationError("teacher records do not cover exact panel")
    expected_panel_sha = _sha_file(teacher_output / "../.." / "bundle/challenges.json") if False else None
    del expected_panel_sha
    entries: list[dict[str, Any]] = []
    usage_totals: dict[str, int] = {}
    for task_id in task_ids:
        task_root = _regular(teacher_output / task_id / "response.raw.json", f"teacher raw response {task_id}").parent
        raw_path = task_root / "response.raw.json"
        result_path = _regular(task_root / "result.json", f"teacher result {task_id}")
        raw_bytes = raw_path.read_bytes()
        result_bytes = result_path.read_bytes()
        raw = _json(raw_path, f"teacher raw response {task_id}")
        result = _json(result_path, f"teacher task result {task_id}")
        if not isinstance(raw, Mapping) or not isinstance(result, Mapping):
            raise PreparationError(f"teacher response/result is not an object: {task_id}")
        if result.get("response", {}).get("raw_sha256") not in (None, _sha(raw_bytes)):
            raise PreparationError(f"teacher raw response hash differs: {task_id}")
        choice_list = raw.get("choices")
        if not isinstance(choice_list, list) or len(choice_list) != 1 or not isinstance(choice_list[0], Mapping):
            raise PreparationError(f"teacher response choices malformed: {task_id}")
        choice = choice_list[0]
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise PreparationError(f"teacher response message malformed: {task_id}")
        finish_reason = choice.get("finish_reason")
        content = message.get("content")
        reasoning = message.get("reasoning")
        record = records[task_id]
        if not isinstance(record, Mapping):
            raise PreparationError(f"teacher task record malformed: {task_id}")
        record_response = record.get("response") or {}
        if result.get("task_id") not in (None, task_id) or record.get("task_id") not in (None, task_id):
            raise PreparationError(f"teacher task identity differs: {task_id}")
        for field in ("query_labels_deployed", "query_outputs_available"):
            if result.get(field) is not False or record.get(field) is not False:
                raise PreparationError(f"teacher label provenance is unsafe: {task_id}:{field}")
        usage = _raw_usage(raw)
        for key, value in usage.items():
            if isinstance(value, int) and not isinstance(value, bool):
                usage_totals[key] = usage_totals.get(key, 0) + value

        status = "unavailable"
        text_kind = "unavailable"
        text = ""
        source_error = record.get("error")
        if source_error is not None and not isinstance(source_error, str):
            source_error = str(source_error)
        if record.get("status") == "complete" and finish_reason in NATURAL_FINISH_REASONS and isinstance(content, str) and content.strip():
            try:
                teacher_module.validate_pseudocode_text(content)
            except Exception:
                # A naturally stopped but invalid final is still useful only as
                # unfinished reasoning; it is never admitted as pseudocode.
                status = "unfinished_reasoning" if isinstance(reasoning, str) and reasoning.strip() else "unavailable"
                text_kind = "unfinished_teacher_reasoning" if status == "unfinished_reasoning" else "unavailable"
                text = reasoning if status == "unfinished_reasoning" else ""
                source_error = source_error or "natural final failed the existing pseudocode gate"
            else:
                artifact = record.get("teacher_artifact")
                artifact_path = teacher_output / task_id / "workspace/pseudocode.txt"
                if not isinstance(artifact, Mapping) or artifact.get("validated") is not True or artifact.get("path") is None:
                    raise PreparationError(f"natural final artifact metadata missing: {task_id}")
                # The frozen record stores the remote runtime path while the
                # archived teacher output is mounted locally.  Bind the
                # artifact by its exact task-relative suffix and verify the
                # local copy's bytes; never trust the path alone.
                recorded_path = Path(str(artifact["path"]))
                expected_suffix = Path(task_id) / "workspace" / "pseudocode.txt"
                if (recorded_path.name != expected_suffix.name or
                        recorded_path.parts[-len(expected_suffix.parts):] != expected_suffix.parts or
                        artifact_path.is_symlink() or not artifact_path.is_file()):
                    raise PreparationError(f"natural final artifact path differs: {task_id}")
                artifact_bytes = artifact_path.read_bytes()
                if artifact.get("sha256") != _sha(artifact_bytes) or artifact_bytes.decode("utf-8") != content:
                    raise PreparationError(f"natural final artifact/content differs: {task_id}")
                status = "natural_final"
                text_kind = "validated_final_pseudocode"
                text = content
        elif isinstance(reasoning, str) and reasoning.strip():
            status = "unfinished_reasoning"
            text_kind = "unfinished_teacher_reasoning"
            text = reasoning
        entry = {
            "task_id": task_id,
            "task_sha256": _task_hash(panel[task_id]),
            "status": status,
            "text_kind": text_kind,
            "text": text,
            "text_sha256": _sha(text.encode("utf-8")),
            "source_status": str(record.get("status") or "unknown"),
            "finish_reason": finish_reason if isinstance(finish_reason, str) else None,
            "source_result_sha256": _sha(result_bytes),
            "source_response_sha256": _sha(raw_bytes),
            "source_response_relpath": f"{task_id}/response.raw.json",
            "source_error": source_error,
        }
        entries.append(entry)
    return entries, usage_totals


def _teacher_provenance(bundle: Path, teacher_output: Path, teacher_clock: Path, source_plan: Mapping[str, Any], records: Mapping[str, Any], entries: list[dict[str, Any]], usage_totals: Mapping[str, Any]) -> dict[str, Any]:
    final = _json(teacher_output / "RESULT.json", "teacher panel RESULT")
    clock = _json(teacher_clock, "teacher CLOCK")
    stage = source_plan.get("stages", {}).get("teacher27", {})
    if not isinstance(final, Mapping) or final.get("model_id") != stage.get("model_id") or final.get("seed") != SOURCE_SEED:
        raise PreparationError("teacher model/seed provenance differs")
    if final.get("query_labels_deployed") is not False or final.get("query_outputs_available") is not False:
        raise PreparationError("teacher panel RESULT has unsafe label provenance")
    if not isinstance(clock, Mapping) or clock.get("stage") != "teacher27":
        raise PreparationError("teacher CLOCK stage differs")
    start = clock.get("container_create_invoked_unix")
    finish = clock.get("terminal_unix")
    if not isinstance(start, (int, float)) or not isinstance(finish, (int, float)) or finish <= start:
        raise PreparationError("teacher CLOCK interval is invalid")
    teacher_module = _load_teacher_module(bundle)
    return {
        "model_family": str(final.get("model_family") or stage.get("model_family")),
        "model_id": str(final["model_id"]),
        "endpoint": str(final.get("endpoint") or "http://127.0.0.1:8007"),
        "seed": SOURCE_SEED,
        "prompt_sha256": _sha(teacher_module.SYSTEM_PROMPT.encode("utf-8")),
        "rlm_config_sha256": teacher_module._config_hash(model_id=str(final["model_id"]), output_limit=32768, thinking_token_budget=None),
        "teacher_records_sha256": _sha_file(teacher_output / "records.json"),
        "teacher_result_sha256": _sha_file(teacher_output / "RESULT.json"),
        "teacher_clock_sha256": _sha_file(teacher_clock),
        "startup_inclusive_seconds": round(float(finish - start), 6),
        "numeric_usage_totals": dict(usage_totals),
        "charge_scope": "full original 15-task teacher startup-inclusive run, including rejected/length-finished tasks",
    }


def _build_payload(panel_raw: bytes, panel: Mapping[str, Any], teacher: Mapping[str, Any], entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": PROTOCOL_SCHEMA,
        "version": 1,
        "panel_sha256": _sha(panel_raw),
        "task_digest": _sha(_canonical(panel)),
        "coverage": len(panel),
        "original_task_denominator": len(panel),
        "original_query_count": sum(len(task["test"]) for task in panel.values()),
        "teacher": dict(teacher),
        "entries": entries,
        "query_inputs_visible_to_teacher": True,
        "query_inputs_as_separate_fields": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "prior_prediction_artifacts_attached": False,
        "analysis_text_may_contain_unverified_guesses": True,
    }


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise PreparationError(f"expected one {label} insertion point, found {count}")
    return text.replace(old, new, 1)


def _patch_fallback(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = _replace_once(
        text,
        "def bind_pseudocode_handoff(args, challenges):\n",
        '''def bind_teacher_analysis_handoff(args, challenges):
    """Bind the status-aware teacher analysis without touching the old gate."""
    path = getattr(args, "teacher_analysis_handoff", None)
    if path is None:
        return
    if getattr(args, "pseudocode_handoff", None) is not None:
        raise ValueError("teacher analysis and strict pseudocode handoffs are mutually exclusive")
    if (not args.single_code_only or args.airv_mode != "single" or
            not args.prompt_only_test_inputs or not args.opencode_sandbox or
            getattr(args, "initial_solver_sources", None)):
        raise ValueError("teacher analysis requires sandboxed single-code-only, prompt-only queries and no initial solver sources")
    from opencode_teacher_analysis_notes import load_handoff, sha256_bytes
    raw_panel = Path(args.challenges).read_bytes()
    if json.loads(raw_panel) != challenges:
        raise ValueError("challenge file changed before teacher analysis binding")
    raw_handoff = Path(path).read_bytes()
    payload = load_handoff(path, raw_panel)
    if sha256_bytes(raw_handoff) != getattr(args, "analysis_handoff_sha256", sha256_bytes(raw_handoff)):
        raise ValueError("teacher analysis handoff hash differs")
    args.teacher_analysis_handoff_sha256 = sha256_bytes(raw_handoff)
    args._teacher_analysis_entries = {row["task_id"]: dict(row) for row in payload["entries"]}
    args._teacher_analysis_task_sha256 = {task_id: _canonical_sha256(task)
                                          for task_id, task in challenges.items()}
    args._teacher_analysis_teacher_charge = dict(payload["teacher"])


def bind_pseudocode_handoff(args, challenges):
''',
        "teacher analysis binding",
    )
    text = _replace_once(
        text,
        "    parser.add_argument('--pseudocode-handoff', type=Path,\n                        help='Frozen RLM pseudocode handoff to implement with this coder; no teacher source or query answers.')\n",
        "    parser.add_argument('--pseudocode-handoff', type=Path,\n                        help='Frozen RLM pseudocode handoff to implement with this coder; no teacher source or query answers.')\n"
        "    parser.add_argument('--teacher-analysis-handoff', type=Path,\n                        help='Status-aware 27B teacher final/unfinished analysis for this separate 9B coder protocol.')\n"
        "    parser.add_argument('--analysis-handoff-sha256',\n                        help='Expected SHA-256 for the status-aware teacher analysis handoff.')\n",
        "teacher analysis CLI options",
    )
    text = _replace_once(text, "    bind_pseudocode_handoff(args, challenges)\n", "    bind_pseudocode_handoff(args, challenges)\n    bind_teacher_analysis_handoff(args, challenges)\n", "teacher analysis main binding")
    text = _replace_once(
        text,
        '            **({\'pseudocode_handoff_sha256\': args.pseudocode_handoff_sha256}\n               if getattr(args, \'pseudocode_handoff_sha256\', None) else {}),\n',
        '            **({\'pseudocode_handoff_sha256\': args.pseudocode_handoff_sha256}\n               if getattr(args, \'pseudocode_handoff_sha256\', None) else {}),\n'
        '            **({\'teacher_analysis_handoff_sha256\': args.teacher_analysis_handoff_sha256}\n               if getattr(args, \'teacher_analysis_handoff_sha256\', None) else {}),\n',
        "teacher analysis resume identity",
    )
    path.write_text(text, encoding="utf-8")


def _patch_evaluator(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = _replace_once(
        text,
        "    pseudocode_entry = None\n    if getattr(args, 'pseudocode_handoff', None) is not None:\n",
        """    pseudocode_entry = None
    teacher_analysis_entry = None
    teacher_analysis_expected_task = None
    if getattr(args, 'teacher_analysis_handoff', None) is not None:
        entries = getattr(args, '_teacher_analysis_entries', {})
        teacher_analysis_expected_task = getattr(args, '_teacher_analysis_task_sha256', {}).get(task_id)
        actual_task = hashlib.sha256(json.dumps(task, sort_keys=True,
            separators=(',', ':')).encode()).hexdigest()
        if task_id not in entries or teacher_analysis_expected_task != actual_task:
            raise ValueError('Coder task differs from the validated teacher analysis handoff')
        teacher_analysis_entry = entries[task_id]
    if getattr(args, 'pseudocode_handoff', None) is not None:
""",
        "teacher analysis evaluator binding",
    )
    text = _replace_once(
        text,
        """    if pseudocode_entry is not None:
        workspace_preflight['pseudocode_handoff'] = {
            'handoff_sha256': args.pseudocode_handoff_sha256,
            'pseudocode_sha256': pseudocode_entry['pseudocode_sha256'],
            'task_sha256': expected_task,
            'payload': 'per-task pseudocode text',
        }
    set_workspace_phase(
        scratch_dir,
""",
        """    if teacher_analysis_entry is not None:
        workspace_preflight['teacher_analysis_handoff'] = {
            'handoff_sha256': args.teacher_analysis_handoff_sha256,
            'text_sha256': teacher_analysis_entry['text_sha256'],
            'task_sha256': teacher_analysis_expected_task,
            'status': teacher_analysis_entry['status'],
            'text_kind': teacher_analysis_entry['text_kind'],
            'payload': 'status-aware final-or-unfinished teacher text',
        }
    set_workspace_phase(
        scratch_dir,
""",
        "teacher analysis evaluator preflight",
    )
    text = _replace_once(
        text,
        "    if prompt_only_test_inputs:\n        host_application = (\n",
        """    if teacher_analysis_entry is not None:
        from opencode_teacher_analysis_notes import prompt_addendum
        solver_prompt_used += prompt_addendum(teacher_analysis_entry)
    if prompt_only_test_inputs:
        host_application = (
""",
        "teacher analysis prompt injection",
    )
    text = _replace_once(
        text,
        "            **({'pseudocode_handoff_sha256': args.pseudocode_handoff_sha256}\n               if pseudocode_entry is not None else {}),\n",
        """            **({'pseudocode_handoff_sha256': args.pseudocode_handoff_sha256}
               if pseudocode_entry is not None else {}),
            **({'teacher_analysis_handoff_sha256': args.teacher_analysis_handoff_sha256,
                'teacher_analysis_status': teacher_analysis_entry['status']}
               if teacher_analysis_entry is not None else {}),
""",
        "teacher analysis evaluator settings",
    )
    path.write_text(text, encoding="utf-8")


def _patch_coder_arm(source: Path, target: Path) -> None:
    text = source.read_text(encoding="utf-8")
    text = text.replace("Run one frozen RLM-pseudocode OpenCode coder arm.", "Run one status-aware teacher-analysis OpenCode 9B coder arm.")
    text = text.replace("SCHEMA = \"opencode-rlm-pseudocode-coder-arm-v1\"", "SCHEMA = \"opencode-teacher-analysis-9b-coder-arm-v1\"")
    text = text.replace("DEFAULT_CONTEXT_SIZE = 65536", "DEFAULT_CONTEXT_SIZE = 131072")
    text = text.replace("pseudocode_handoff", "teacher_analysis_handoff")
    text = text.replace("pseudocode handoff", "teacher analysis handoff")
    text = text.replace("args.handoff_sha256", "args.analysis_handoff_sha256")
    text = text.replace("handoff_sha256", "analysis_handoff_sha256")
    text = text.replace("validate_handoff_payload", "validate_payload")
    text = text.replace("opencode_rlm_pseudocode_handoff", "opencode_teacher_analysis_notes")
    text = text.replace("decoded_handoff", "decoded_analysis")
    text = text.replace("handoff = validate_payload(decoded_analysis, panel_bytes)", "handoff = validate_payload(decoded_analysis, panel_bytes)")
    text = text.replace("handoff[\"entries\"]", "handoff[\"entries\"]")
    text = text.replace("pseudocode", "teacher_analysis")
    text = text.replace("--handoff-sha256", "--analysis-handoff-sha256")
    text = text.replace('"handoff_coverage": handoff["coverage"],', '"analysis_coverage": handoff["coverage"],\n        "analysis_status_counts": {status: sum(entry.get("status") == status for entry in handoff["entries"]) for status in ("natural_final", "unfinished_reasoning", "unavailable")},')
    text = text.replace('"teacher": {\n            "model_family": handoff["teacher"]["model_family"],', '"teacher": {\n            "model_family": handoff["teacher"]["model_family"],')
    text = text.replace('"analysis_handoff": str(Path(args.teacher_analysis_handoff).resolve()),', '"teacher_analysis_handoff": str(Path(args.teacher_analysis_handoff).resolve()),')
    text = text.replace('"teacher_analysis_handoff": str(Path(args.teacher_analysis_handoff).resolve()),\n        "nvarc_submission"', '"teacher_analysis_handoff": str(Path(args.teacher_analysis_handoff).resolve()),\n        "nvarc_submission"')
    text = text.replace('parser.add_argument("--teacher_analysis_handoff", type=Path, required=True)', 'parser.add_argument("--teacher-analysis-handoff", type=Path, required=True)')
    # The original parser uses hyphenated option spelling; the replacements
    # above leave the required positional attribute name intact.
    text = text.replace('parser.add_argument("--pseudocode_handoff", type=Path, required=True)', 'parser.add_argument("--teacher-analysis-handoff", type=Path, required=True)')
    text = text.replace('parser.add_argument("--handoff_sha256", required=True)', 'parser.add_argument("--analysis-handoff-sha256", required=True)')
    text = text.replace('expected = {\n        "seed": DEFAULT_SEED,\n        "concurrency": DEFAULT_CONCURRENCY,\n        "context_size": DEFAULT_CONTEXT_SIZE,', 'expected = {\n        "seed": DEFAULT_SEED,\n        "concurrency": DEFAULT_CONCURRENCY,\n        "context_size": DEFAULT_CONTEXT_SIZE,')
    target.write_text(text, encoding="utf-8")


def _patch_arm_cleanly(source: Path, target: Path) -> None:
    """Create the new arm with explicit replacements rather than aliasing the old gate."""
    text = source.read_text(encoding="utf-8")
    text = text.replace("Run one frozen RLM-pseudocode OpenCode coder arm.", "Run one status-aware teacher-analysis OpenCode 9B coder arm.")
    text = text.replace("SCHEMA = \"opencode-rlm-pseudocode-coder-arm-v1\"", "SCHEMA = \"opencode-teacher-analysis-9b-coder-arm-v1\"")
    text = text.replace("DEFAULT_CONTEXT_SIZE = 65536", "DEFAULT_CONTEXT_SIZE = 131072")
    start = text.index("def _load_label_safe_inputs")
    end = text.index("\n\ndef _validate_baseline_shape", start)
    loader = r'''def _load_label_safe_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Validate the new status-aware handoff and the empty baseline."""
    panel_path = _regular_file(Path(args.challenges), "challenge panel")
    handoff_path = _regular_file(Path(args.teacher_analysis_handoff), "teacher analysis handoff")
    panel_bytes = panel_path.read_bytes()
    handoff_bytes = handoff_path.read_bytes()
    panel_sha = _sha256_bytes(panel_bytes)
    handoff_sha = _sha256_bytes(handoff_bytes)
    if panel_sha != args.panel_sha256:
        raise CoderArmError(f"challenge panel SHA-256 differs: expected {args.panel_sha256}, got {panel_sha}")
    if handoff_sha != args.analysis_handoff_sha256:
        raise CoderArmError(f"teacher analysis handoff SHA-256 differs: expected {args.analysis_handoff_sha256}, got {handoff_sha}")
    try:
        from opencode_rlm_pseudocode_handoff import _checked_panel
    except ModuleNotFoundError:
        from scripts.opencode_rlm_pseudocode_handoff import _checked_panel
    try:
        from opencode_teacher_analysis_notes import validate_payload
        checked_panel = _checked_panel(json.loads(panel_bytes))
        payload = validate_payload(json.loads(handoff_bytes), panel_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CoderArmError(f"label-safe teacher analysis validation failed: {exc}") from exc
    if set(checked_panel) != {entry["task_id"] for entry in payload["entries"]}:
        raise CoderArmError("teacher analysis coverage does not match the exact challenge panel")
    baseline_path = _regular_file(Path(args.nvarc_submission), "NVARC baseline")
    try:
        baseline = json.loads(baseline_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CoderArmError(f"NVARC baseline is not valid JSON: {exc}") from exc
    _validate_baseline_shape(baseline, checked_panel)
    return {
        "panel_sha256": panel_sha,
        "analysis_handoff_sha256": handoff_sha,
        "task_digest": payload["task_digest"],
        "task_count": len(checked_panel),
        "analysis_coverage": payload["coverage"],
        "analysis_status_counts": {status: sum(entry.get("status") == status for entry in payload["entries"])
                                   for status in ("natural_final", "unfinished_reasoning", "unavailable")},
        "baseline_sha256": _sha256_file(baseline_path),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "teacher": {
            "model_family": payload["teacher"]["model_family"],
            "model_id": payload["teacher"]["model_id"],
            "endpoint": payload["teacher"]["endpoint"],
        },
    }
'''
    text = text[:start] + loader + text[end:]
    text = text.replace('"pseudocode_handoff": str(Path(args.pseudocode_handoff).resolve()),', '"teacher_analysis_handoff": str(Path(args.teacher_analysis_handoff).resolve()),')
    text = text.replace('"handoff_sha256":', '"analysis_handoff_sha256":')
    text = text.replace('"pseudocode_handoff":', '"teacher_analysis_handoff":')
    text = text.replace('"handoff-sha256"', '"analysis-handoff-sha256"')
    text = text.replace('args.pseudocode_handoff', 'args.teacher_analysis_handoff')
    text = text.replace('args.handoff_sha256', 'args.analysis_handoff_sha256')
    text = text.replace('str(Path(args.pseudocode_handoff).resolve())', 'str(Path(args.teacher_analysis_handoff).resolve())')
    text = text.replace('"--pseudocode-handoff",', '"--teacher-analysis-handoff",')
    text = text.replace('"--handoff-sha256",', '"--analysis-handoff-sha256",')
    text = text.replace('    parser.add_argument("--pseudocode-handoff", type=Path, required=True)', '    parser.add_argument("--teacher-analysis-handoff", type=Path, required=True)')
    text = text.replace('    parser.add_argument("--handoff-sha256", required=True)', '    parser.add_argument("--analysis-handoff-sha256", required=True)')
    text = text.replace('pseudocode handoff', 'teacher analysis handoff')
    text = text.replace('pseudocode_handoff', 'teacher_analysis_handoff')
    text = text.replace('handoff_sha256', 'analysis_handoff_sha256')
    # The broad compatibility replacements above intentionally start from the
    # frozen arm, but must not re-prefix names introduced by an earlier
    # replacement.  Normalize those two derived spellings before freezing.
    text = text.replace('analysis_analysis_handoff_sha256', 'analysis_handoff_sha256')
    text = text.replace('opencode_rlm_teacher_analysis_handoff', 'opencode_rlm_pseudocode_handoff')
    # Ensure the 131072 setting is required by the new 9B arm.
    text = text.replace('"context_size": 65536,', '"context_size": 131072,')
    text = text.replace(
        'str(Path(args.teacher_analysis_handoff).resolve()),\n        "--opencode-bin",',
        'str(Path(args.teacher_analysis_handoff).resolve()),\n        "--analysis-handoff-sha256",\n        str(args.analysis_handoff_sha256),\n        "--opencode-bin",',
    )
    target.write_text(text, encoding="utf-8")


def _rewrite_manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path.is_symlink() or "__pycache__" in path.parts:
            raise PreparationError(f"refusing symlink/cache in pilot bundle: {path}")
        rows.append(f"{_sha_file(path)}  {path.relative_to(bundle).as_posix()}")
    if not rows:
        raise PreparationError("pilot bundle is empty")
    data = ("\n".join(rows) + "\n").encode("utf-8")
    (bundle / "SHA256SUMS").write_bytes(data)
    return _sha(data)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    source_bundle = Path(args.source_bundle).resolve()
    teacher_output = Path(args.teacher_output).resolve()
    teacher_clock = Path(args.teacher_clock).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise PreparationError(f"refusing to reuse existing output: {output}")
    _verify_manifest(source_bundle)
    panel_raw, panel, source_plan = _load_panel(source_bundle)
    records_payload = _json(teacher_output / "records.json", "teacher records")
    records = records_payload["tasks"]
    teacher_module = _load_teacher_module(source_bundle)
    entries, usage_totals = _extract_entries(panel, teacher_output, teacher_module)
    teacher = _teacher_provenance(source_bundle, teacher_output, teacher_clock, source_plan, records, entries, usage_totals)
    payload = _build_payload(panel_raw, panel, teacher, entries)
    from opencode_teacher_analysis_notes import validate_payload
    validate_payload(payload, panel_raw)

    output.mkdir(parents=True)
    bundle = output / "bundle"
    # Do not carry interpreter caches from the source archive into the
    # reproducible bundle; they are machine/version-specific and would also
    # bypass the manifest's source-only file policy.
    shutil.copytree(
        source_bundle,
        bundle,
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    # Preserve the unmodified source plan before writing the direct-coder plan.
    shutil.copy2(bundle / "PLAN.json", bundle / "SOURCE_PLAN.json")
    (bundle / "teacher_analysis_handoff.json").write_bytes(_canonical(payload) + b"\n")
    shutil.copy2(ROOT / "scripts/opencode_teacher_analysis_notes.py", bundle / "scripts/opencode_teacher_analysis_notes.py")
    shutil.copy2(ROOT / "scripts/run_teacher_analysis_to_9b_server_controller.py",
                 bundle / "scripts/run_teacher_analysis_to_9b_server_controller.py")
    _patch_fallback(bundle / "scripts/run_nvarc_opencode_fallback.py")
    _patch_evaluator(bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    _patch_arm_cleanly(bundle / "scripts/run_rlm_pseudocode_coder_arm.py", bundle / "scripts/run_teacher_analysis_to_9b_coder.py")
    (bundle / "run_metadata.json").write_text(
        json.dumps({"schema": "opencode-teacher-analysis-source-metadata-v1", "protocol": PROTOCOL_SCHEMA,
                    "teacher_analysis_handoff": "teacher_analysis_handoff.json", "source_teacher_run": SOURCE_RUN_ID,
                    "query_labels_in_bundle": False, "query_outputs_available": False,
                    "prior_prediction_artifacts_attached": False}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    stage = dict(source_plan["stages"]["coder9"])
    stage["container_name"] = "arc-teacher-analysis-coder9-20260909"
    new_plan = {
        "schema": "opencode-teacher-analysis-to-9b-plan-v1",
        "run_id": RUN_ID,
        "status_at_freeze": "prepared_not_dispatched",
        "dispatch_mode": "direct_existing_coder_arm",
        "purpose": "Use one frozen 27B final-or-unfinished analysis entry per task as fallible context for the existing isolated 9B executable coder.",
        "source": "ARC-AGI-2 public evaluation",
        "public_eval": True,
        "board_encoding": "digits",
        "python": source_plan.get("python"),
        "opencode": source_plan.get("opencode"),
        "bwrap": source_plan.get("bwrap"),
        "remote_output": f"{REMOTE_RUN_ROOT}/{RUN_ID}",
        "seed": SOURCE_SEED,
        "concurrency": 15,
        "context_size": 131072,
        "output_limit": 32768,
        "opencode_variant": "xhigh",
        "no_task_timeout": True,
        "single_code_only": True,
        "prompt_only_test_inputs": True,
        "sandbox_network_mode": "isolated",
        "challenges": "challenges.json",
        "challenge_sha256": _sha(panel_raw),
        "empty_baseline": "empty_baseline.json",
        "empty_baseline_sha256": _sha_file(bundle / "empty_baseline.json"),
        "nvarc_submission": "empty_baseline.json",
        "task_count": len(panel),
        "query_count": sum(len(task["test"]) for task in panel.values()),
        "task_ids": sorted(panel),
        "original_task_denominator": len(panel),
        "teacher_analysis_handoff": "teacher_analysis_handoff.json",
        "teacher_analysis_handoff_sha256": _sha_file(bundle / "teacher_analysis_handoff.json"),
        "teacher_analysis_status_counts": {status: sum(entry["status"] == status for entry in entries)
                                            for status in ("natural_final", "unfinished_reasoning", "unavailable")},
        "teacher": teacher,
        "teacher_cost_charge": "all 15 teacher tasks and 582720 raw-response tokens are charged; no score is implied by the handoff",
        "teacher_cost": teacher,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "prior_prediction_artifacts_attached": False,
        "official_score_claimed": False,
        "source_bundle_plan_sha256": _sha_file(source_bundle / "PLAN.json"),
        "source_bundle_manifest_sha256": _sha_file(source_bundle / "SHA256SUMS"),
        "source_teacher_result_sha256": _sha_file(teacher_output / "RESULT.json"),
        "source_teacher_records_sha256": _sha_file(teacher_output / "records.json"),
        "source_teacher_clock_sha256": _sha_file(teacher_clock),
        "server_profile": stage,
        "scripts": {
            "coder_arm": "scripts/run_teacher_analysis_to_9b_coder.py",
            "fallback": "scripts/run_nvarc_opencode_fallback.py",
            "evaluator": "scripts/eval_opencode_precommit_reconcile_arc2.py",
            "analysis_protocol": "scripts/opencode_teacher_analysis_notes.py",
            "original_strict_coder_arm": "scripts/run_rlm_pseudocode_coder_arm.py",
            "server_controller": "scripts/run_teacher_analysis_to_9b_server_controller.py",
        },
        "comparison_limits": [
            "The raw unfinished entries are budget-censored analysis, never naturally completed pseudocode.",
            "The one natural final is validated with the old pseudocode gate; all other tasks use the new status-aware branch.",
            "Teacher text may contain abandoned hypotheses or unverified guesses; the coder must independently verify training pairs.",
            "Full original teacher startup-inclusive time and all raw teacher usage, including rejected tasks, are charged to this arm.",
            "The full 15-task denominator is retained; no query labels, query outputs, prior predictions, or score are in this bundle.",
        ],
    }
    _write_json(bundle / "PLAN.json", new_plan)
    # The command uses the capture proxy port from the frozen server profile.
    remote_root = f"{REMOTE_RUN_ROOT}/{RUN_ID}"
    command = [
        "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        f"{remote_root}/bundle/scripts/run_teacher_analysis_to_9b_coder.py",
        "--challenges", f"{remote_root}/bundle/challenges.json",
        "--teacher-analysis-handoff", f"{remote_root}/bundle/teacher_analysis_handoff.json",
        "--panel-sha256", _sha(panel_raw),
        "--analysis-handoff-sha256", _sha_file(bundle / "teacher_analysis_handoff.json"),
        "--nvarc-submission", f"{remote_root}/bundle/empty_baseline.json",
        "--output", f"{remote_root}/coder9/output",
        "--scratch-root", f"{remote_root}/coder9/scratch",
        "--base-url", "http://127.0.0.1:8007",
        "--model-id", stage["model_id"], "--arm-name", "teacher_analysis_to_9b",
        "--fallback-script", f"{remote_root}/bundle/scripts/run_nvarc_opencode_fallback.py",
        "--python-executable", "/lambda/nfs/east-3/arc2026-drm/venv/bin/python",
        "--repo-root", f"{remote_root}/bundle",
        "--opencode-bin", "/home/ubuntu/.opencode/bin/opencode", "--bwrap-bin", "/usr/bin/bwrap",
        "--board-encoding", "digits", "--seed", str(SOURCE_SEED), "--concurrency", "15",
        "--context-size", "131072", "--output-limit", "32768", "--opencode-variant", "xhigh",
        "--sandbox-network-mode", "isolated", "--opencode-sandbox",
    ]
    _write_json(output / "PREPARED_COMMAND.json", {
        "schema": "opencode-teacher-analysis-to-9b-command-v1", "prepared_only": True,
        "run_id": RUN_ID, "argv": command, "query_labels_deployed": False,
        "official_score_claimed": False, "requires_existing_9b_server_profile": stage,
    })
    server_controller_argv = [
        source_plan.get("python") or "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
        f"{remote_root}/bundle/scripts/run_teacher_analysis_to_9b_server_controller.py",
        "--bundle", f"{remote_root}/bundle", "--run",
    ]
    _write_json(bundle / "SERVER_COMMAND.json", {
        "schema": "opencode-teacher-analysis-9b-server-command-v1",
        "prepared_only": True,
        "run_id": RUN_ID,
        "controller_argv": server_controller_argv,
        "validate_argv": server_controller_argv[:-1],
        "server_profile": stage,
        "source_container": stage.get("source_container"),
        "owned_container": stage.get("container_name"),
        "model_port": stage.get("model_port"),
        "capture_port": stage.get("capture_port"),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "lifecycle": "controller validates immutable source identity, creates an owned read-only 9B vLLM container, starts the capture proxy, then invokes the prepared status-aware coder arm; --run is required",
    })
    # Include the controller handoff in the bundle manifest after every
    # generated file has been written.
    manifest_sha = _rewrite_manifest(bundle)
    receipt = {
        "schema": PREPARATION_SCHEMA, "status": "prepared_not_dispatched", "run_id": RUN_ID,
        "bundle": str(bundle), "source_bundle": str(source_bundle), "teacher_output": str(teacher_output),
        "teacher_clock": str(teacher_clock), "teacher_analysis_handoff": str(bundle / "teacher_analysis_handoff.json"),
        "server_command": str(bundle / "SERVER_COMMAND.json"),
        "plan_sha256": _sha_file(bundle / "PLAN.json"), "bundle_manifest_sha256": manifest_sha,
        "challenge_sha256": _sha(panel_raw), "handoff_sha256": _sha_file(bundle / "teacher_analysis_handoff.json"),
        "task_count": len(panel), "query_count": sum(len(task["test"]) for task in panel.values()),
        "task_ids": sorted(panel), "teacher_status_counts": new_plan["teacher_analysis_status_counts"],
        "teacher_cost": teacher, "teacher_usage_totals": dict(usage_totals),
        "context_size": 131072, "output_limit": 32768, "concurrency": 15,
        "server_profile_sha256": _sha(_canonical(stage)),
        "query_labels_deployed": False, "query_outputs_available": False,
        "prior_prediction_artifacts_attached": False, "official_score_claimed": False,
        "remote_action": False, "queue_action": False, "gpu_action": False, "inference_executed": False,
    }
    _write_json(output / "PREPARATION_RECEIPT.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--teacher-output", type=Path, required=True)
    parser.add_argument("--teacher-clock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = prepare(args)
    except (OSError, PreparationError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
