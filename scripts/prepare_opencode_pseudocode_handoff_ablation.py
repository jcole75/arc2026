#!/usr/bin/env python3
"""Prepare a CPU-only matched pseudocode-handoff ablation.

The utility copies an already frozen autonomous RLM bundle, adds a label-safe
teacher handoff envelope and a common eligible-task filter, and derives both
commands from the copied driver's generation_command. It never starts a model,
proxy, solver, Docker container, queue, or remote process. The pair is marked
prepare-only because the teacher charge already exceeds the current runtime
target.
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
import shutil
import subprocess
import sys
from typing import Any


ARCHIVE_ROOT = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_SOURCE_BUNDLE = ARCHIVE_ROOT / "opencode_rlm_27b_autonomous_random15_20260908/bundle_dispatch"
DEFAULT_COHORT_HANDOFF = ARCHIVE_ROOT / "opencode_rlm_pseudocode_clean_handoff_recovery_random15_20260909/handoff.json"
DEFAULT_OUTPUT_ROOT = ARCHIVE_ROOT / "opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909"
CONTROL_RUN_ID = "opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909_control"
TREATMENT_RUN_ID = "opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909_handoff"
PAIR_ID = "opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909"

ORIGINAL_TASK_DENOMINATOR = 15
ORIGINAL_QUERY_COUNT = 23
EXCLUDED_TASK_ID = "dd6b8c4b"
TEACHER_CHARGE_SECONDS = 3964.9109160900116
MATCHED_ORIGINAL_SECONDS = 2100.5326447486877
RUNTIME_TARGET_SECONDS = 1050.2663223743439
EXCLUDED_SENTINEL = (
    "Excluded from the 14-task teacher cohort; this task is never scheduled "
    "by the frozen allowed-task list."
)
INSTRUMENTATION_FILES = (
    "scripts/analyze_opencode_source_delivery_timing.py",
    "scripts/opencode_rlm_pseudocode_handoff.py",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(bundle: Path) -> dict[str, str]:
    manifest = bundle / "SHA256SUMS"
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError(f"missing regular SHA256SUMS: {manifest}")
    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in entries:
            raise ValueError(f"unsafe or duplicate manifest path: {name}")
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle.resolve()) or not path.is_file():
            raise ValueError(f"manifest path is missing or escapes bundle: {name}")
        if sha256_file(path) != digest:
            raise ValueError(f"manifest mismatch for {name}")
        entries[name] = digest
    if not entries:
        raise ValueError(f"empty bundle manifest: {manifest}")
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.name == "SHA256SUMS":
            continue
        if "__pycache__" in path.parts:
            continue
        rows.append(f"{sha256_file(path)}  {path.relative_to(bundle).as_posix()}")
    if not rows:
        raise ValueError(f"bundle has no regular files: {bundle}")
    content = "\n".join(rows) + "\n"
    (bundle / "SHA256SUMS").write_text(content, encoding="utf-8")
    return sha256_bytes(content.encode())


def _copy_tree(source: Path, target: Path) -> None:
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f"source bundle is not a regular directory: {source}")
    if target.exists():
        raise FileExistsError(f"refusing to overwrite prepared bundle: {target}")
    target.parent.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, target, symlinks=True)


def _checked_panel(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    panel = json.loads(raw)
    if not isinstance(panel, dict) or len(panel) != ORIGINAL_TASK_DENOMINATOR:
        raise ValueError("source panel must contain exactly 15 tasks")
    query_count = 0
    for task_id, task in panel.items():
        if not isinstance(task_id, str) or not isinstance(task, dict):
            raise ValueError("panel task shape is invalid")
        if set(task) != {"train", "test"}:
            raise ValueError(f"panel task has unexpected fields: {task_id}")
        if not isinstance(task["train"], list) or not task["train"]:
            raise ValueError(f"panel task lacks training pairs: {task_id}")
        if not isinstance(task["test"], list) or not task["test"]:
            raise ValueError(f"panel task lacks test inputs: {task_id}")
        for query in task["test"]:
            if not isinstance(query, dict) or set(query) != {"input"}:
                raise ValueError(f"panel contains a test output/label: {task_id}")
        query_count += len(task["test"])
    if query_count != ORIGINAL_QUERY_COUNT:
        raise ValueError(f"source panel query count is {query_count}, expected 23")
    return raw, panel


def build_full_handoff(panel_path: Path, cohort_handoff_path: Path) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    """Expand the validated 14-task handoff to the exact 15-task panel."""

    try:
        from scripts.opencode_rlm_pseudocode_handoff import (
            build_handoff,
            serialize_handoff,
            validate_handoff_payload,
        )
    except ModuleNotFoundError:  # pragma: no cover
        from opencode_rlm_pseudocode_handoff import (
            build_handoff,
            serialize_handoff,
            validate_handoff_payload,
        )

    panel_raw, panel = _checked_panel(panel_path)
    cohort = load_json(cohort_handoff_path)
    if not isinstance(cohort, dict) or cohort.get("coverage") != 14:
        raise ValueError("expected a validated 14-task teacher handoff")
    entries = cohort.get("entries")
    if not isinstance(entries, list) or len(entries) != 14:
        raise ValueError("cohort handoff does not contain 14 entries")
    by_task = {row.get("task_id"): row.get("pseudocode") for row in entries}
    if any(not isinstance(task_id, str) or not isinstance(text, str)
           for task_id, text in by_task.items()):
        raise ValueError("cohort handoff entry shape is invalid")
    if len(by_task) != 14 or set(by_task) - set(panel) or EXCLUDED_TASK_ID in by_task:
        raise ValueError("cohort handoff tasks do not match the expected 14-task split")
    by_task[EXCLUDED_TASK_ID] = EXCLUDED_SENTINEL
    teacher = cohort.get("teacher")
    if not isinstance(teacher, dict):
        raise ValueError("cohort handoff lacks teacher provenance")
    payload = build_handoff(
        panel_raw, by_task,
        teacher_model_family=teacher["model_family"],
        teacher_model_id=teacher["model_id"],
        teacher_endpoint=teacher["endpoint"],
        seed=teacher["seed"],
        prompt_sha256=teacher["prompt_sha256"],
        rlm_config_sha256=teacher["rlm_config_sha256"],
        helper_journal_sha256=teacher["helper_journal_sha256"],
        teacher_records_sha256=teacher["teacher_records_sha256"],
        query_inputs_visible_to_teacher=bool(cohort["query_inputs_visible_to_teacher"]),
    )
    raw = serialize_handoff(payload)
    validate_handoff_payload(json.loads(raw), panel_raw)
    return payload, raw, {
        "cohort_handoff_sha256": sha256_file(cohort_handoff_path),
        "full_handoff_sha256": sha256_bytes(raw),
        "full_handoff_coverage": payload["coverage"],
        "real_entry_count": 14,
        "sentinel_entry_count": 1,
        "excluded_task_ids": [EXCLUDED_TASK_ID],
    }


def _driver_helper() -> str:
    return '''
def pseudocode_handoff_ablation_arguments(plan, arm, bundle):
    """Return the common 14-task filter and optional frozen handoff flag."""
    eligible = plan.get("eligible_task_ids")
    if (not isinstance(eligible, list) or not eligible
            or any(not isinstance(item, str) or not item for item in eligible)):
        raise ValueError("handoff ablation requires eligible_task_ids")
    if eligible != sorted(set(eligible)):
        raise ValueError("eligible_task_ids must be sorted and unique")
    excluded = plan.get("excluded_task_ids")
    if not isinstance(excluded, list) or set(eligible) & set(excluded):
        raise ValueError("eligible and excluded task IDs overlap")
    arguments = ["--allowed-task-ids", ",".join(eligible)]
    enabled = arm.get("pseudocode_handoff", False)
    if type(enabled) is not bool:
        raise ValueError("arm.pseudocode_handoff must be boolean")
    if enabled:
        relative = plan.get("pseudocode_handoff_path")
        if (not isinstance(relative, str) or not relative
                or Path(relative).is_absolute() or ".." in Path(relative).parts):
            raise ValueError("pseudocode_handoff_path must be bundle-relative")
        arguments.extend(["--pseudocode-handoff", str(Path(bundle) / relative)])
    return arguments


'''


def patch_driver(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    if "def pseudocode_handoff_ablation_arguments" in original:
        raise ValueError(f"driver already contains handoff patch: {path}")
    marker = "\n\ndef generation_command(plan, arm, folder, bundle):\n"
    if original.count(marker) != 1:
        raise ValueError("frozen driver generation marker not found exactly once")
    patched = original.replace(marker, _driver_helper() + marker, 1)

    public_old = "        return build_generation_command(plan, arm, folder, bundle)\n"
    public_new = (
        "        run = build_generation_command(plan, arm, folder, bundle)\n"
        "        run.extend(pseudocode_handoff_ablation_arguments(plan, arm, bundle))\n"
        "        return run\n"
    )
    if patched.count(public_old) != 1:
        raise ValueError("frozen public command return marker not found exactly once")
    patched = patched.replace(public_old, public_new, 1)

    matched_old = (
        "        if bool(plan.get('autonomous_artifact_contract', False)):\n"
        "            run.insert(run.index('--detailed-training-feedback'), '--autonomous-artifact-contract')\n"
        "        return run\n"
    )
    matched_new = matched_old.replace(
        "        return run\n",
        "        run.extend(pseudocode_handoff_ablation_arguments(plan, arm, bundle))\n"
        "        return run\n",
    )
    if patched.count(matched_old) != 1:
        raise ValueError("frozen matched command block not found exactly once")
    patched = patched.replace(matched_old, matched_new, 1)

    generic_old = (
        "    if bool(plan.get('autonomous_artifact_contract', False)):\n"
        "        run.insert(run.index('--detailed-training-feedback'), '--autonomous-artifact-contract')\n"
        "    return run\n"
    )
    generic_new = generic_old.replace(
        "    return run\n",
        "    run.extend(pseudocode_handoff_ablation_arguments(plan, arm, bundle))\n"
        "    return run\n",
    )
    if patched.count(generic_old) != 1:
        raise ValueError("frozen generic command block not found exactly once")
    patched = patched.replace(generic_old, generic_new, 1)
    path.write_text(patched, encoding="utf-8")
    return {
        "path": "scripts/run_rlm_vision_pair.py",
        "baseline_sha256": sha256_bytes(original.encode()),
        "patched_sha256": sha256_file(path),
        "changes": ["common allowed-task filter", "treatment-only pseudocode handoff argv"],
    }


def patch_fallback(path: Path) -> dict[str, Any]:
    """Add only the handoff parser/binding to the older frozen fallback."""

    original = path.read_text(encoding="utf-8")
    if "def bind_pseudocode_handoff" in original or "--pseudocode-handoff" in original:
        raise ValueError(f"fallback already contains a handoff patch: {path}")
    parser_marker = "    return parser.parse_args()\n"
    parser_add = (
        "    parser.add_argument('--pseudocode-handoff', type=Path,\n"
        "                        help='Frozen label-safe pseudocode handoff for the coder.')\n"
    )
    if original.count(parser_marker) != 1:
        raise ValueError("frozen fallback parser return marker not found exactly once")
    patched = original.replace(parser_marker, parser_add + parser_marker, 1)
    bind = "\n".join((
        "",
        "",
        "def bind_pseudocode_handoff(args, challenges):",
        "    \"\"\"Bind one frozen full-panel handoff before any coder task starts.\"\"\"",
        "    path = getattr(args, \"pseudocode_handoff\", None)",
        "    if path is None:",
        "        return",
        "    if (not args.single_code_only or args.airv_mode != \"single\"",
        "            or not args.prompt_only_test_inputs or not args.opencode_sandbox",
        "            or getattr(args, \"initial_solver_sources\", None)):",
        "        raise ValueError(\"Pseudocode handoff requires sandboxed single-code-only, \"",
        "                         \"prompt-only queries, and no initial solver sources\")",
        "    from opencode_rlm_pseudocode_handoff import validate_handoff_payload, sha256_bytes",
        "    raw_panel = Path(args.challenges).read_bytes()",
        "    if json.loads(raw_panel) != challenges:",
        "        raise ValueError(\"Challenge file changed before pseudocode handoff binding\")",
        "    raw_handoff = Path(path).read_bytes()",
        "    payload = validate_handoff_payload(json.loads(raw_handoff), raw_panel)",
        "    args.pseudocode_handoff_sha256 = sha256_bytes(raw_handoff)",
        "    args._pseudocode_entries = {row[\"task_id\"]: dict(row) for row in payload[\"entries\"]}",
        "    args._pseudocode_task_sha256 = {",
        "        task_id: _canonical_sha256(task) for task_id, task in challenges.items()",
        "    }",
        "",
        "",
    ))
    marker = "\n\ndef publish_progress(\n"
    if patched.count(marker) != 1:
        raise ValueError("frozen fallback publish marker not found exactly once")
    patched = patched.replace(marker, bind + "def publish_progress(\n", 1)
    call_marker = "    if bool(args.task_panel_manifest) != bool(args.task_panel):\n"
    if patched.count(call_marker) != 1:
        raise ValueError("frozen fallback task-panel marker not found exactly once")
    patched = patched.replace(call_marker, "    bind_pseudocode_handoff(args, challenges)\n" + call_marker, 1)
    metadata_marker = "        **protocol.autonomous_artifact_identity(args),\n"
    metadata_add = (
        metadata_marker
        + "        **({'pseudocode_handoff_sha256': args.pseudocode_handoff_sha256}\n"
        + "           if getattr(args, 'pseudocode_handoff_sha256', None) else {}),\n"
    )
    if patched.count(metadata_marker) < 1:
        raise ValueError("frozen fallback metadata marker was not found")
    patched = patched.replace(metadata_marker, metadata_add)
    path.write_text(patched, encoding="utf-8")
    return {
        "path": "scripts/run_nvarc_opencode_fallback.py",
        "baseline_sha256": sha256_bytes(original.encode()),
        "patched_sha256": sha256_file(path),
        "changes": ["handoff CLI", "full-panel binding", "resume metadata hash"],
    }


def patch_evaluator(path: Path) -> dict[str, Any]:
    """Add the per-task handoff prompt without changing the base coder policy."""

    original = path.read_text(encoding="utf-8")
    if "PSEUDOCODE FROM THE PRECEDING MODEL" in original:
        raise ValueError(f"evaluator already contains a handoff patch: {path}")
    function_start = original.index("def evaluate_code_only_task(")
    function_end = original.index("\ndef evaluate_task(", function_start)
    section = original[function_start:function_end]
    start_marker = "    started = time.time()\n    test_count = len(task.get(\"test\", []))\n"
    start_add = (
        "    started = time.time()\n"
        "    pseudocode_entry = None\n"
        "    if getattr(args, \"pseudocode_handoff\", None) is not None:\n"
        "        entries = getattr(args, \"_pseudocode_entries\", {})\n"
        "        expected_task = getattr(args, \"_pseudocode_task_sha256\", {}).get(task_id)\n"
        "        actual_task = hashlib.sha256(json.dumps(\n"
        "            task, sort_keys=True, separators=(\",\", \":\")\n"
        "        ).encode()).hexdigest()\n"
        "        if task_id not in entries or expected_task != actual_task:\n"
        "            raise ValueError(\"Coder task differs from the validated pseudocode handoff\")\n"
        "        pseudocode_entry = entries[task_id]\n"
        "    test_count = len(task.get(\"test\", []))\n"
    )
    if section.count(start_marker) != 1:
        raise ValueError("frozen evaluator task-start marker not found exactly once")
    section = section.replace(start_marker, start_add, 1)
    preflight_marker = "    workspace_preflight['initial_solver'] = initial_solver\n"
    preflight_add = (
        preflight_marker
        + "    if pseudocode_entry is not None:\n"
        + "        workspace_preflight[\"pseudocode_handoff\"] = {\n"
        + "            \"handoff_sha256\": args.pseudocode_handoff_sha256,\n"
        + "            \"pseudocode_sha256\": pseudocode_entry[\"pseudocode_sha256\"],\n"
        + "            \"task_sha256\": expected_task,\n"
        + "            \"payload\": \"per-task pseudocode text\",\n"
        + "        }\n"
    )
    if section.count(preflight_marker) != 1:
        raise ValueError("frozen evaluator preflight marker not found exactly once")
    section = section.replace(preflight_marker, preflight_add, 1)
    prompt_marker = "    if prompt_only_test_inputs:\n        solver_prompt_used += (\n"
    prompt_add = (
        "    if pseudocode_entry is not None:\n"
        "        solver_prompt_used += (\n"
        "            \"\\n\\nImplement the proposed transformation below as transform(grid). \"\n"
        "            \"Check it against the supplied training pairs, correcting the rule when needed.\\n\\n\"\n"
        "            \"PSEUDOCODE FROM THE PRECEDING MODEL:\\n\" + pseudocode_entry[\"pseudocode\"]\n"
        "        )\n"
    )
    if section.count(prompt_marker) != 1:
        raise ValueError("frozen evaluator prompt marker not found exactly once")
    section = section.replace(prompt_marker, prompt_add + prompt_marker, 1)
    patched = original[:function_start] + section + original[function_end:]
    path.write_text(patched, encoding="utf-8")
    return {
        "path": "scripts/eval_opencode_precommit_reconcile_arc2.py",
        "baseline_sha256": sha256_bytes(original.encode()),
        "patched_sha256": sha256_file(path),
        "changes": ["per-task handoff identity", "handoff prompt append", "preflight provenance"],
    }


def _load_runner(bundle: Path, tag: str):
    source = bundle / "scripts" / "run_rlm_vision_pair.py"
    spec = importlib.util.spec_from_file_location(
        f"_handoff_driver_{tag}_{sha256_file(source)[:10]}", source
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to import frozen driver: {source}")
    sys.dont_write_bytecode = True
    old_path = list(sys.path)
    sys.path[:0] = [str(bundle / "scripts"), str(bundle)]
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = old_path


def actual_command(bundle: Path) -> list[str]:
    plan = load_json(bundle / "PLAN.json")
    arms = plan.get("arms")
    if not isinstance(arms, list) or len(arms) != 1:
        raise ValueError("prepared bundle must contain one arm")
    arm = arms[0]
    module = _load_runner(bundle, arm["name"])
    folder = Path(plan["remote_output"]) / arm["name"]
    old_path = list(sys.path)
    sys.path[:0] = [str(bundle / "scripts"), str(bundle)]
    try:
        return [str(v) for v in module.generation_command(
            plan, arm, folder, Path(plan["remote_bundle"])
        )]
    finally:
        sys.path[:] = old_path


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
    "allowed_task_ids": args.allowed_task_ids,
    "pseudocode_handoff": str(args.pseudocode_handoff) if args.pseudocode_handoff else None,
    "autonomous_artifact_contract": bool(args.autonomous_artifact_contract),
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
        text=True, capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"copied fallback parser rejected command: {result.stderr or result.stdout}")
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"unexpected copied parser output: {result.stdout!r}")
    return json.loads(lines[0])


def update_commands(bundle: Path, plan: dict[str, Any], command: list[str], parsed: dict[str, Any]) -> None:
    data = load_json(bundle / "COMMANDS.json")
    data.update({
        "argv": command,
        "argv_sha256": canonical_sha(command),
        "dispatch_status": "prepared_not_dispatched",
        "generated_by": "scripts/prepare_opencode_pseudocode_handoff_ablation.py:frozen_driver",
        "source_runner_sha256": sha256_file(bundle / "scripts/run_rlm_vision_pair.py"),
        "predecessor": None,
        "predecessor_gate_schema": None,
        "predecessor_contract_schema": "unassigned-future-dispatch-v1",
        "predecessor_success_marker": None,
        "predecessor_terminal_marker": None,
        "gpu_gate": "unassigned_until_explicit_dispatch_receipt",
        "parser_receipt": parsed,
        "allowed_task_ids_sha256": canonical_sha(plan["eligible_task_ids"]),
        "pseudocode_handoff_enabled": bool(plan["arms"][0]["pseudocode_handoff"]),
    })
    (bundle / "COMMANDS.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def build_plan(base: dict[str, Any], *, role: str, run_id: str, root: Path,  # noqa: PLR0913
               model_port: int, capture_port: int, handoff_sha: str,
               cohort_sha: str, eligible: list[str], excluded: list[str],
               eligible_query_count: int, source_bundle: Path,
               source_manifest_sha: str, patch_info: dict[str, Any],
               prepared_utc: str) -> dict[str, Any]:
    treatment = role == "handoff"
    plan = copy.deepcopy(base)
    plan.pop("_eligible_query_count", None)
    plan["arms"] = [{
        "name": "text",
        "policy": "rlm",
        "vision": False,
        "compaction_policy": "qwen27_nonthinking_matched",
        "pseudocode_handoff": treatment,
    }]
    remote_bundle = f"/lambda/nfs/east-3/arc2026-drm/bundles/{run_id}"
    remote_output = f"/lambda/nfs/east-3/arc2026-drm/runs/{run_id}"
    plan.update({
        "run_id": run_id,
        "experiment": PAIR_ID,
        "matched_pair_id": PAIR_ID,
        "matched_pair_role": role,
        "prepared_artifact_root": str(root),
        "prepared_on_8t": True,
        "prepared_utc": prepared_utc,
        "status_at_freeze": "prepared_not_dispatched",
        "dispatch_status": "prepared_not_dispatched",
        "remote_bundle": remote_bundle,
        "remote_output": remote_output,
        "model_port": model_port,
        "capture_port": capture_port,
        "container": f"arc-rlm-27b-pseudocode-handoff-{role}-random15-20260909",
        "predecessor": None,
        "predecessor_summary_path": None,
        "predecessor_success_marker": None,
        "predecessor_terminal_marker": None,
        "predecessor_gate": None,
        "predecessor_contract": {
            "schema": "unassigned-future-dispatch-v1",
            "status": "unassigned",
            "require_successful_predecessor": True,
            "note": (
                "Assign a concrete terminal+completed predecessor before any future dispatch; "
                "this CPU preparation has no queue gate."
            ),
        },
        "predecessor_assignment": "unassigned_prepare_only",
        "eligible_task_ids": eligible,
        "excluded_task_ids": excluded,
        "original_task_denominator": ORIGINAL_TASK_DENOMINATOR,
        "original_query_count": ORIGINAL_QUERY_COUNT,
        "eligible_task_count": len(eligible),
        "eligible_query_count": eligible_query_count,
        "excluded_query_count": ORIGINAL_QUERY_COUNT - eligible_query_count,
        "eligible_task_filter_scope": (
            "same allowed-task list in both arms; excluded task remains in full "
            "challenge/baseline and scores zero host-side"
        ),
        "pseudocode_handoff_path": "handoff_full15.json",
        "pseudocode_handoff_sha256": handoff_sha,
        "source_cohort_handoff_sha256": cohort_sha,
        "pseudocode_handoff_real_entry_count": 14,
        "pseudocode_handoff_sentinel_entry_count": 1,
        "pseudocode_handoff_excluded_task_ids": [EXCLUDED_TASK_ID],
        "teacher_charge_seconds": TEACHER_CHARGE_SECONDS,
        "teacher_charge_included": True,
        "teacher_charge_separate": True,
        "matched_original_seconds": MATCHED_ORIGINAL_SECONDS,
        "runtime_target_seconds": RUNTIME_TARGET_SECONDS,
        "theoretical_minimum_charged_seconds": TEACHER_CHARGE_SECONDS,
        "runtime_target_reachable": TEACHER_CHARGE_SECONDS <= RUNTIME_TARGET_SECONDS,
        "dispatch_recommendation": "do_not_dispatch_for_runtime_target",
        "score_per_hour_objective_status": "blocked_by_teacher_charge_until_budget_policy_changes",
        "autonomous_artifact_contract": True,
        "native_compaction_continue": False,
        "root_thinking_preserved": True,
        "public_eval_single_arm": True,
        "public_eval_comparison": False,
        "single_arm_command_reference": "matched_public_rlm_plus_compaction",
        "single_arm_command_reference_role": (
            "operational command-template selector only; not a historical result reference"
        ),
        "pair_execution_mode": "separate single-arm bundles; same 15-task panel and 14-task allowlist",
        "single_factor_treatment": {
            "factor": "teacher pseudocode handoff",
            "control_enabled": False,
            "treatment_enabled": True,
            "arm_enabled": treatment,
            "treatment_flag": "--pseudocode-handoff",
            "common_flag": "--allowed-task-ids",
            "model_or_server_settings_changed": False,
            "prompt_policy_changed_only_by_handoff": True,
            "native_compaction_continue": False,
        },
        "first_solver_write_instrumentation": {
            "module": "scripts/analyze_opencode_source_delivery_timing.py",
            "event_relative_path": "<task>/.sandbox/solver.events.jsonl",
            "classification": "first completed native write/edit of solver.py; shell candidates do not count",
            "payloads_emitted": False,
            "run_after_terminal": True,
        },
        "source_ancestry": {
            "base_bundle": str(source_bundle),
            "base_plan_sha256": sha256_file(source_bundle / "PLAN.json"),
            "base_manifest_sha256": source_manifest_sha,
            "patch_scope": "driver command wiring plus label-safe handoff/instrumentation modules",
            "same_runtime_files_between_arms": True,
            "query_answers_used_for_selection": False,
        },
        "source_overrides": patch_info,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_answers_used_for_selection": False,
        "query_solution_file_read": False,
        "query_outputs_on_remote": False,
        "no_inference_executed": True,
        "no_remote_staging": True,
    })
    return plan


def write_bundle(bundle: Path, plan: dict[str, Any], handoff_raw: bytes,
                 source_manifest_sha: str) -> dict[str, Any]:
    (bundle / "handoff_full15.json").write_bytes(handoff_raw)
    (bundle / "ELIGIBLE_TASK_IDS.json").write_text(
        json.dumps({
            "schema": "opencode-pseudocode-handoff-eligible-tasks-v1",
            "original_task_denominator": ORIGINAL_TASK_DENOMINATOR,
            "eligible_task_ids": plan["eligible_task_ids"],
            "excluded_task_ids": plan["excluded_task_ids"],
            "query_labels_deployed": False,
            "query_outputs_available": False,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (bundle / "PLAN.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    command = actual_command(bundle)
    parsed = parse_fallback(bundle, command)
    if parsed["allowed_task_ids"] != ",".join(plan["eligible_task_ids"]):
        raise ValueError("copied fallback parser did not preserve the 14-task allowlist")
    if parsed["autonomous_artifact_contract"] is not True:
        raise ValueError("autonomous artifact contract disappeared from copied command")
    if parsed["context_size"] != 65536 or parsed["output_limit"] != 32768 or parsed["concurrency"] != 15:
        raise ValueError("copied command changed frozen resource settings")
    if parsed["deadline_seconds"] != 0 or parsed["no_task_timeout"] is not True:
        raise ValueError("copied command changed uncapped settings")
    expected_treatment = bool(plan["arms"][0]["pseudocode_handoff"])
    if command.count("--pseudocode-handoff") != int(expected_treatment):
        raise ValueError("pseudocode handoff flag count does not match arm")
    update_commands(bundle, plan, command, parsed)
    manifest_sha = rewrite_manifest(bundle)
    return {
        "argv": command,
        "argv_sha256": canonical_sha(command),
        "manifest_sha256": manifest_sha,
        "driver_sha256": sha256_file(bundle / "scripts/run_rlm_vision_pair.py"),
        "source_manifest_sha256": source_manifest_sha,
        "parser": parsed,
    }


def normalize_command(command: list[str], plan: dict[str, Any], *, drop_handoff: bool = False) -> list[str]:
    replacements = {
        str(plan["remote_bundle"]): "<BUNDLE>",
        str(plan["remote_output"]): "<OUTPUT>",
        f"http://127.0.0.1:{plan['capture_port']}": "<CAPTURE>",
    }
    result: list[str] = []
    skip_next = False
    for value in command:
        if skip_next:
            skip_next = False
            continue
        if drop_handoff and value == "--pseudocode-handoff":
            skip_next = True
            continue
        item = str(value)
        for source, target in replacements.items():
            item = item.replace(source, target)
        result.append(item)
    return result


def prepare(*, source_bundle: Path, cohort_handoff: Path, output_root: Path,
            write: bool = False) -> dict[str, Any]:
    if not write:
        raise ValueError("preparation is write-protected; pass --write explicitly")
    if not os.path.ismount("/media/jcole75/8T"):
        raise RuntimeError("refusing preparation because /media/jcole75/8T is not mounted")
    source_bundle = source_bundle.resolve()
    cohort_handoff = cohort_handoff.resolve()
    if not source_bundle.is_dir() or not cohort_handoff.is_file():
        raise FileNotFoundError("source bundle or cohort handoff is unavailable")
    source_manifest = verify_manifest(source_bundle)
    panel_path = source_bundle / "challenges.json"
    _panel_raw, panel = _checked_panel(panel_path)
    full_handoff, handoff_raw, handoff_meta = build_full_handoff(panel_path, cohort_handoff)
    eligible = sorted(task_id for task_id in panel if task_id != EXCLUDED_TASK_ID)
    excluded = [EXCLUDED_TASK_ID]
    if any(entry["task_id"] not in set(eligible) | set(excluded) for entry in full_handoff["entries"]):
        raise ValueError("full handoff contains an unexpected task")
    eligible_queries = sum(len(panel[task_id]["test"]) for task_id in eligible)
    if eligible_queries != 21:
        raise ValueError(f"expected 21 eligible query inputs, observed {eligible_queries}")
    prepared_utc = datetime.now(timezone.utc).isoformat()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite pair root: {output_root}")
    output_root.mkdir(parents=True)
    roots = {
        "control": (output_root.parent / CONTROL_RUN_ID, 8044, 8045, CONTROL_RUN_ID),
        "handoff": (output_root.parent / TREATMENT_RUN_ID, 8046, 8047, TREATMENT_RUN_ID),
    }
    result: dict[str, Any] = {
        "schema": "opencode-pseudocode-handoff-ablation-preparation-v1",
        "status": "prepared_not_dispatched",
        "pair_id": PAIR_ID,
        "inference_executed": False,
        "remote_staging": False,
        "query_solutions_read": False,
        "source_bundle": str(source_bundle),
        "source_manifest_sha256": sha256_file(source_bundle / "SHA256SUMS"),
        "source_manifest_files": len(source_manifest),
        "cohort_handoff": str(cohort_handoff),
        "cohort_handoff_sha256": handoff_meta["cohort_handoff_sha256"],
        "full_handoff_sha256": handoff_meta["full_handoff_sha256"],
        "original_task_denominator": ORIGINAL_TASK_DENOMINATOR,
        "eligible_task_count": len(eligible),
        "eligible_query_count": eligible_queries,
        "excluded_task_ids": excluded,
        "excluded_query_count": ORIGINAL_QUERY_COUNT - eligible_queries,
        "teacher_charge_seconds": TEACHER_CHARGE_SECONDS,
        "runtime_target_seconds": RUNTIME_TARGET_SECONDS,
        "runtime_target_reachable": False,
        "dispatch_recommendation": "do_not_dispatch_for_runtime_target",
        "arms": {},
    }
    arm_plans: dict[str, dict[str, Any]] = {}
    for role, (root, model_port, capture_port, run_id) in roots.items():
        bundle = root / "bundle"
        _copy_tree(source_bundle, bundle)
        for relative in INSTRUMENTATION_FILES:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source = Path(__file__).resolve().parent.parent / relative
            shutil.copy2(source, target)
        patch_info = {
            "scripts/run_rlm_vision_pair.py": patch_driver(
                bundle / "scripts/run_rlm_vision_pair.py"
            ),
            "scripts/run_nvarc_opencode_fallback.py": patch_fallback(
                bundle / "scripts/run_nvarc_opencode_fallback.py"
            ),
            "scripts/eval_opencode_precommit_reconcile_arc2.py": patch_evaluator(
                bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py"
            ),
        }
        base = load_json(source_bundle / "PLAN.json")
        plan = build_plan(
            base, role=role, run_id=run_id, root=root, model_port=model_port,
            capture_port=capture_port, handoff_sha=handoff_meta["full_handoff_sha256"],
            cohort_sha=handoff_meta["cohort_handoff_sha256"], eligible=eligible,
            excluded=excluded, eligible_query_count=eligible_queries,
            source_bundle=source_bundle,
            source_manifest_sha=sha256_file(source_bundle / "SHA256SUMS"),
            patch_info=patch_info, prepared_utc=prepared_utc,
        )
        arm_plans[role] = plan
        receipt = write_bundle(bundle, plan, handoff_raw, sha256_file(source_bundle / "SHA256SUMS"))
        result["arms"][role] = {
            "run_id": run_id,
            "root": str(root),
            "bundle": str(bundle),
            "plan_sha256": sha256_file(bundle / "PLAN.json"),
            "manifest_sha256": receipt["manifest_sha256"],
            "command_sha256": receipt["argv_sha256"],
            "driver_sha256": receipt["driver_sha256"],
            "parser": receipt["parser"],
        }

    control_bundle = Path(result["arms"]["control"]["bundle"])
    handoff_bundle = Path(result["arms"]["handoff"]["bundle"])
    control_cmd = load_json(control_bundle / "COMMANDS.json")["argv"]
    handoff_cmd = load_json(handoff_bundle / "COMMANDS.json")["argv"]
    if normalize_command(control_cmd, arm_plans["control"]) != normalize_command(
        handoff_cmd, arm_plans["handoff"], drop_handoff=True
    ):
        raise ValueError("control and handoff commands differ beyond identities and treatment flag")
    result["normalized_argv_equal_after_dropping_handoff"] = True
    result["normalized_command_sha256"] = canonical_sha(
        normalize_command(control_cmd, arm_plans["control"])
    )
    result["prepared_utc"] = prepared_utc
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "PAIR_PREPARATION.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "PAIR_SPEC.json").write_text(json.dumps({
        "schema": "opencode-pseudocode-handoff-pair-spec-v1",
        "pair_id": PAIR_ID,
        "control_run_id": CONTROL_RUN_ID,
        "treatment_run_id": TREATMENT_RUN_ID,
        "factor": "same autonomous RLM coder with optional frozen teacher pseudocode handoff",
        "common": {
            "source_panel_sha256": sha256_file(panel_path),
            "original_task_denominator": ORIGINAL_TASK_DENOMINATOR,
            "eligible_task_ids": eligible,
            "excluded_task_ids": excluded,
            "same_challenges_and_empty_baseline": True,
            "same_allowed_task_ids": True,
            "same_model_server_and_root_policy": True,
            "query_labels_deployed": False,
            "query_outputs_available": False,
        },
        "control": {"pseudocode_handoff": False},
        "treatment": {"pseudocode_handoff": True, "handoff_sha256": handoff_meta["full_handoff_sha256"]},
        "accounting": {
            "teacher_charge_seconds": TEACHER_CHARGE_SECONDS,
            "teacher_charge_included": True,
            "coder_seconds_are_separate": True,
            "runtime_target_seconds": RUNTIME_TARGET_SECONDS,
            "charged_target_reachable": False,
            "dispatch_recommendation": "do_not_dispatch_for_runtime_target",
        },
        "first_solver_write": {
            "module": "scripts/analyze_opencode_source_delivery_timing.py",
            "input": "<task>/.sandbox/solver.events.jsonl",
            "measure": "first completed native solver.py write/edit timestamp and event ordinal",
            "source_payloads_emitted": False,
        },
        "limitations": [
            (
                "The 14-task handoff is a prepared teacher artifact; one excluded task is "
                "a schema sentinel and is never scheduled."
            ),
            "Any future host score must retain the 15-task denominator and count the excluded task as zero.",
            (
                "Teacher startup-inclusive time already exceeds the current "
                "1,050.266322-second charged target, even with zero coder time."
            ),
            (
                "The handoff pair would test attribution/quality, not the present "
                "score-per-hour target; it is intentionally not queued."
            ),
        ],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, default=DEFAULT_SOURCE_BUNDLE)
    parser.add_argument("--cohort-handoff", type=Path, default=DEFAULT_COHORT_HANDOFF)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--write", action="store_true", help="Create the new prepare-only pair; never dispatches it")
    args = parser.parse_args()
    result = prepare(source_bundle=args.source_bundle, cohort_handoff=args.cohort_handoff,
                     output_root=args.output_root, write=args.write)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
