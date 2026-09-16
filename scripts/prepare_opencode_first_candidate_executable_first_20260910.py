#!/usr/bin/env python3
"""Freeze the executable-first prompt ablation for the Qwen3.8-27B RLM pilot.

Preparation is local and read-only with respect to the source bundle.  The
generated bundle changes one solver prompt constant and run identity metadata;
it never dispatches a server, starts a GPU job, or reads query answers.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

sys.dont_write_bytecode = True

RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_RUN = "opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910"
RUN_ID = "opencode_rlm27_first_candidate_executable_first_halfbudget_random15_20260910"
SOURCE_ROOT = RUNS / f"{SOURCE_RUN}_prepared"
SOURCE_BUNDLE = SOURCE_ROOT / "bundle"
OUTPUT_ROOT = RUNS / f"{RUN_ID}_prepared"
BUNDLE = OUTPUT_ROOT / "bundle"
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_OUTPUT = f"{REMOTE_ROOT}/{RUN_ID}"
REMOTE_BUNDLE = f"{REMOTE_OUTPUT}/bundle"
PREDECESSOR = f"{REMOTE_ROOT}/opencode_rlm27_first_candidate_text_only_runtime_halfbudget_random15_20260910"
CONTAINER = "arc-rlm27-first-candidate-executable-first-20260910"
SEED = 20260910
PANEL_SHA = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
EVAL_PATH = "scripts/eval_opencode_precommit_reconcile_arc2.py"
RUNNER_PATH = "scripts/run_rlm_vision_pair.py"
FALLBACK_PATH = "scripts/run_nvarc_opencode_fallback.py"

OLD_REQUIREMENT = '''SOLVER_TOOL_FIRST_REQUIREMENT = """After the initial workspace reads,
your next tool phase must replace the stub in `solver.py` with a rough executable hypothesis
and run `python3 tests.py`. Keep refining `solver.py`; do not spend multiple analysis rounds
only creating auxiliary scripts. Work from the current workspace using relative file paths;
do not probe absolute host paths.
"""'''

NEW_REQUIREMENT = '''SOLVER_TOOL_FIRST_REQUIREMENT = """After reading the required workspace files
(`solver.py`, `tests.py`, `arc_data.json`, and `arc_training_repl.py`), make your first
substantive action an executable checkpoint: write or edit `solver.py` with a provisional
`transform(grid)` hypothesis, then immediately run `python3 tests.py`. This first hypothesis
may be rough. After that checkpoint, freely use the REPL, helper scripts, and analysis to
inspect training-only diagnostics and refine `solver.py`. Work from the current workspace
using relative file paths; do not probe absolute host paths.
"""'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fsha(path: Path) -> str:
    return sha(path.read_bytes())


def canon(value: Any) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())


def readj(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def writej(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_manifest(bundle: Path) -> dict[str, str]:
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    entries: dict[str, str] = {}
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or name in entries:
            raise RuntimeError(f"unsafe manifest entry: {name}")
        entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path.is_symlink() or "__pycache__" in path.parts or path.suffix == ".pyc":
            raise RuntimeError(f"cache/symlink in bundle: {path}")
        rows.append(f"{fsha(path)}  {path.relative_to(bundle).as_posix()}")
    raw = ("\n".join(rows) + "\n").encode()
    (bundle / "SHA256SUMS").write_bytes(raw)
    return sha(raw)


def replace_identity(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(SOURCE_RUN, RUN_ID)
    if isinstance(value, list):
        return [replace_identity(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_identity(item) for key, item in value.items()}
    return value


def arg_value(argv: list[str], flag: str) -> str:
    index = argv.index(flag)
    return argv[index + 1]


def normalized_argv(argv: list[str], run_id: str) -> list[str]:
    return [item.replace(run_id, "<RUN>") for item in argv]


def main() -> None:
    if not SOURCE_BUNDLE.is_dir() or SOURCE_BUNDLE.is_symlink():
        raise RuntimeError(f"missing source bundle: {SOURCE_BUNDLE}")
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f"refusing to overwrite: {OUTPUT_ROOT}")

    source_manifest = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha = fsha(SOURCE_BUNDLE / "SHA256SUMS")
    source_plan = readj(SOURCE_BUNDLE / "PLAN.json")
    required = {
        "run_id": SOURCE_RUN,
        "seed": SEED,
        "challenge_sha256": PANEL_SHA,
        "task_count": 15,
        "query_count": 23,
        "concurrency": 15,
        "root_context_size": 262144,
        "root_output_limit": 32768,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_max_steps": 0,
        "no_write_rescue_disable_thinking": True,
        "first_candidate_thinking_repair": True,
    }
    for key, expected in required.items():
        if source_plan.get(key) != expected:
            raise RuntimeError(f"source control mismatch for {key}: {source_plan.get(key)!r} != {expected!r}")
    source_eval = (SOURCE_BUNDLE / EVAL_PATH).read_text(encoding="utf-8")
    if source_eval.count(OLD_REQUIREMENT) != 1:
        raise RuntimeError("source prompt constant is not the expected one-factor control")
    source_prompt_sha = sha(OLD_REQUIREMENT.encode())
    treatment_prompt_sha = sha(NEW_REQUIREMENT.encode())

    OUTPUT_ROOT.mkdir(parents=True)
    (OUTPUT_ROOT / "preparation_sources").mkdir()
    shutil.copy2(Path(__file__), OUTPUT_ROOT / "preparation_sources" / Path(__file__).name)
    shutil.copytree(SOURCE_BUNDLE, BUNDLE, symlinks=False,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if set(verify_manifest(BUNDLE)) != set(source_manifest):
        raise RuntimeError("copied bundle membership differs")

    for name in ("PLAN.json", "COMMANDS.json", "SERVER_COMMAND.json", "BUDGET_POLICY.json"):
        writej(BUNDLE / name, replace_identity(readj(BUNDLE / name)))

    eval_path = BUNDLE / EVAL_PATH
    treatment_eval = source_eval.replace(OLD_REQUIREMENT, NEW_REQUIREMENT, 1)
    eval_path.write_text(treatment_eval, encoding="utf-8")
    if treatment_eval.count(NEW_REQUIREMENT) != 1 or OLD_REQUIREMENT in treatment_eval:
        raise RuntimeError("prompt-only evaluator patch did not apply exactly once")
    treatment_eval_sha = fsha(eval_path)

    plan = readj(BUNDLE / "PLAN.json")
    plan.update({
        "run_id": RUN_ID,
        "experiment": RUN_ID,
        "container": CONTAINER,
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "prepared_artifact_root": str(OUTPUT_ROOT),
        "dispatch_status": "prepared_not_dispatched",
        "status_at_freeze": "prepared_not_dispatched",
        "source_run_id": SOURCE_RUN,
        "source_control_bundle": str(SOURCE_BUNDLE),
        "source_control_plan_sha256": fsha(SOURCE_BUNDLE / "PLAN.json"),
        "source_control_manifest_sha256": source_manifest_sha,
        "predecessor": PREDECESSOR,
        "predecessor_summary_path": PREDECESSOR + "/TERMINAL",
        "predecessor_terminal_marker": "TERMINAL",
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "predecessor_assignment": "wait for text-only runtime pilot TERMINAL marker; admit independently after terminal",
        "predecessor_assignment_note": "Prompt ablation is independently gated by predecessor terminal state.",
        "treatment": "executable-first initial prompt with full xhigh reasoning and existing rescue/repair",
        "purpose": "Test whether requiring an early provisional solver.py before extended exploration reduces rescue/repair latency and increases correct programs per 990-second run.",
        "solver_prompt_delta": {
            "factor": "initial executable-first instruction",
            "source_prompt_sha256": source_prompt_sha,
            "treatment_prompt_sha256": treatment_prompt_sha,
            "source_constant": "SOLVER_TOOL_FIRST_REQUIREMENT",
            "source_semantics": "next tool phase may follow multiple exploratory REPL rounds",
            "treatment_semantics": "after required reads, first substantive action writes provisional solver.py and runs tests.py; later REPL/helper analysis remains allowed",
            "runtime_code_change": True,
            "query_labels_deployed": False,
        },
        "single_factor_treatment": {
            "factor": "solver prompt executable-first ordering",
            "control": "existing solver-tool-first requirement",
            "treatment": "first substantive action after required reads writes provisional solver.py and runs training verifier",
            "prompt_changed": True,
            "model_or_server_settings_changed": False,
            "panel_changed": False,
            "seed_changed": False,
            "reasoning_or_output_cap_changed": False,
            "no_task_timeout": True,
        },
        "comparison_limits": [
            "Only the SOLVER_TOOL_FIRST_REQUIREMENT wording changes behavior; no model, server, seed, panel, context, output, concurrency, rescue, repair, AIRV, or budget setting changes.",
            "The treatment requests a provisional executable hypothesis earlier but retains full xhigh reasoning, REPL/helper use, unrestricted same-session rescue/repair, and the six-step watchdog.",
            "The prompt does not expose query labels or query answers and does not cap total reasoning.",
            "The text-only runtime predecessor is a queue gate only; its server-runtime result is not folded into this solver comparison.",
        ],
        "query_labels_deployed": False,
        "query_solution_file_read": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
        "source_snapshot_role": "existing first-candidate control plus one prompt-only executable-first delta",
        "source_overrides": {
            "patch_scope": "one prompt constant in eval_opencode_precommit_reconcile_arc2.py",
            "patched_files": [EVAL_PATH],
            "source_prompt_sha256": source_prompt_sha,
            "treatment_prompt_sha256": treatment_prompt_sha,
        },
    })
    snapshot = dict(plan.get("source_snapshot") or {})
    files = dict(snapshot.get("files") or {})
    files[EVAL_PATH] = treatment_eval_sha
    snapshot["files"] = files
    snapshot["sha256"] = canon(files)
    plan["source_snapshot"] = snapshot
    plan["source_snapshot_sha256"] = snapshot["sha256"]
    plan["evaluator_patch"] = {
        "path": EVAL_PATH,
        "source_sha256": fsha(SOURCE_BUNDLE / EVAL_PATH),
        "treatment_sha256": treatment_eval_sha,
        "prompt_source_sha256": source_prompt_sha,
        "prompt_treatment_sha256": treatment_prompt_sha,
        "changed_lines": "SOLVER_TOOL_FIRST_REQUIREMENT only",
    }
    writej(BUNDLE / "PLAN.json", plan)

    commands = readj(BUNDLE / "COMMANDS.json")
    commands.update({
        "run_id": RUN_ID,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "predecessor_terminal_marker": "TERMINAL",
        "dispatch_status": "prepared_not_dispatched",
        "generated_by": Path(__file__).name,
        "prompt_delta": plan["solver_prompt_delta"],
    })
    writej(BUNDLE / "COMMANDS.json", commands)

    budget = readj(BUNDLE / "BUDGET_POLICY.json")
    budget.update({
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN,
        "predecessor": PREDECESSOR,
        "treatment": plan["treatment"],
        "solver_prompt_delta": plan["solver_prompt_delta"],
        "query_labels_deployed": False,
    })
    writej(BUNDLE / "BUDGET_POLICY.json", budget)

    server = readj(BUNDLE / "SERVER_COMMAND.json")
    server.update({
        "run_id": RUN_ID,
        "container": CONTAINER,
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "predecessor_terminal_marker": "TERMINAL",
        "prepared_not_dispatched": True,
        "gpu_action": False,
        "queue_action": False,
        "query_labels_deployed": False,
    })
    controller = [str(plan["python"]), "-u", f"{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py", "--bundle", REMOTE_BUNDLE]
    server["controller_argv"] = controller + ["--run"]
    server["launch_argv"] = controller + ["--run"]
    server["validate_argv"] = controller
    writej(BUNDLE / "SERVER_COMMAND.json", server)

    sys.path[:0] = [str(BUNDLE / "scripts"), str(BUNDLE)]
    runner = load_module("executable_first_pair_runner", BUNDLE / RUNNER_PATH)
    actual = [str(v) for v in runner.generation_command(
        plan, plan["arms"][0], Path(REMOTE_OUTPUT) / "text", Path(REMOTE_BUNDLE))]
    source_commands = readj(SOURCE_BUNDLE / "COMMANDS.json")
    source_actual = [str(v) for v in source_commands.get("actual_argv") or source_commands.get("argv")]
    if normalized_argv(source_actual, SOURCE_RUN) != normalized_argv(actual, RUN_ID):
        raise RuntimeError("generated argv differs from control outside run identity/paths")
    expected_paths = {
        "--challenges": f"{REMOTE_BUNDLE}/challenges.json",
        "--nvarc-submission": f"{REMOTE_BUNDLE}/empty_baseline.json",
        "--output": f"{REMOTE_OUTPUT}/text/pilot/submission.json",
        "--records-output": f"{REMOTE_OUTPUT}/text/pilot/records.json",
        "--scratch-root": f"{REMOTE_OUTPUT}/text/pilot/scratch",
    }
    for flag, expected in expected_paths.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f"argv path mismatch for {flag}")
    if actual[2] != f"{REMOTE_BUNDLE}/{FALLBACK_PATH}" or any(SOURCE_RUN in value for value in actual):
        raise RuntimeError("generated argv has stale identity")
    for flag, expected in {
        "--context-size": "262144", "--output-limit": "32768", "--concurrency": "15",
        "--max-unmodified-solver-steps": "6", "--no-write-rescue-timeout": "inf",
        "--no-write-rescue-max-steps": "0", "--no-write-rescue-variant": "xhigh",
    }.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f"argv value mismatch for {flag}")
    for flag in ("--single-code-only", "--prompt-only-test-inputs", "--rlm-training-context",
                 "--no-task-timeout", "--solver-tool-first", "--detailed-training-feedback",
                 "--no-write-rescue-disable-thinking"):
        if flag not in actual:
            raise RuntimeError(f"inherited control flag missing: {flag}")
    argv_sha = canon(actual)

    old_argv = list(sys.argv)
    try:
        sys.argv = actual[2:]
        fallback = load_module("executable_first_fallback", BUNDLE / FALLBACK_PATH)
        parsed = fallback.parse_args()
        worker = fallback._bounded_worker_args(parsed, "http://127.0.0.1:8043")
    finally:
        sys.argv = old_argv
    import math
    if parsed.context_size != 262144 or parsed.output_limit != 32768 or parsed.concurrency != 15:
        raise RuntimeError("fallback parser context/output/concurrency mismatch")
    if parsed.max_unmodified_solver_steps != 6 or not math.isinf(parsed.no_write_rescue_timeout):
        raise RuntimeError("fallback parser lost control watchdog/rescue values")
    if parsed.solver_tool_first is not True or parsed.no_write_rescue_disable_thinking is not True:
        raise RuntimeError("fallback parser lost inherited solver/rescue controls")
    if worker.max_unmodified_solver_steps != 6 or worker.no_write_rescue_disable_thinking is not True:
        raise RuntimeError("bounded worker did not propagate inherited controls")
    parser_receipt = {
        "status": "passed", "context_size": parsed.context_size, "output_limit": parsed.output_limit,
        "concurrency": parsed.concurrency, "max_unmodified_solver_steps": parsed.max_unmodified_solver_steps,
        "no_write_rescue_timeout_is_inf": math.isinf(parsed.no_write_rescue_timeout),
        "no_write_rescue_max_steps": parsed.no_write_rescue_max_steps,
        "no_write_rescue_disable_thinking": parsed.no_write_rescue_disable_thinking,
        "solver_tool_first": parsed.solver_tool_first,
        "bounded_worker": {"max_unmodified_solver_steps": worker.max_unmodified_solver_steps,
                            "no_write_rescue_disable_thinking": worker.no_write_rescue_disable_thinking},
    }
    runner.validate_public_inputs(plan, BUNDLE)
    if hasattr(runner, "validate_early_source_capture"):
        runner.validate_early_source_capture(plan)
    compile(eval_path.read_text(encoding="utf-8"), str(eval_path), "exec")

    input_validation: dict[str, Any] = {}
    for name in ("challenges.json", "empty_baseline.json", "SOURCE_PANEL_MANIFEST.json", "INPUT_RECEIPT.json"):
        src, dst = SOURCE_BUNDLE / name, BUNDLE / name
        identical = src.read_bytes() == dst.read_bytes()
        input_validation[name] = {"source_sha256": fsha(src), "treatment_sha256": fsha(dst), "identical": identical}
        if not identical:
            raise RuntimeError(f"public input changed: {name}")

    # Inspect one censored panel member without opening any task input/output.
    source_records = RUNS / SOURCE_RUN / "text/pilot/records.json"
    source_budget = RUNS / SOURCE_RUN / "BUDGET_RESULT.json"
    recorded_ids: list[str] = []
    if source_records.is_file():
        records = readj(source_records).get("records", [])
        recorded_ids = sorted({str(item.get("task_id")) for item in records if isinstance(item, dict) and item.get("task_id")})
    task_ids = [str(v) for v in plan.get("task_ids", [])]
    censored = next((task_id for task_id in task_ids if task_id not in recorded_ids), None)
    if censored is None:
        raise RuntimeError("source control has no absent/censored panel task to review")
    budget_status = readj(source_budget).get("status") if source_budget.is_file() else None
    writej(OUTPUT_ROOT / "CENSORED_TRAJECTORY_REVIEW.json", {
        "schema": "opencode-executable-first-censored-review-v1",
        "source_run": SOURCE_RUN,
        "source_records": str(source_records),
        "source_budget_result": str(source_budget),
        "panel_task_count": len(task_ids),
        "recorded_unique_task_count": len(recorded_ids),
        "selected_censored_task_id": censored,
        "record_present": False,
        "budget_status": budget_status,
        "query_inputs_or_answers_read": False,
        "finding": "The selected task has no published model trace or grid artifact in the censored source checkpoint; it was unavailable for task-level trajectory inference. The pilot decision is therefore based on the observed six-step no-solver-mutation bottleneck and explicitly does not treat this missing task as a quality result.",
    })

    diff_text = "".join(difflib.unified_diff(
        source_eval.splitlines(keepends=True), treatment_eval.splitlines(keepends=True),
        fromfile=f"a/{EVAL_PATH}", tofile=f"b/{EVAL_PATH}"))
    (OUTPUT_ROOT / "SOURCE_BYTE_DIFF.patch").write_text(diff_text, encoding="utf-8")
    normalized_diff = {
        "schema": "opencode-rlm27-executable-first-diff-v1",
        "status": "prepared_not_dispatched",
        "source_run_id": SOURCE_RUN,
        "run_id": RUN_ID,
        "source_bundle": str(SOURCE_BUNDLE),
        "bundle": str(BUNDLE),
        "changed_runtime_paths": [EVAL_PATH],
        "changed_metadata_paths": ["PLAN.json", "COMMANDS.json", "SERVER_COMMAND.json", "BUDGET_POLICY.json"],
        "prompt_delta": plan["solver_prompt_delta"],
        "source_evaluator_sha256": fsha(SOURCE_BUNDLE / EVAL_PATH),
        "treatment_evaluator_sha256": treatment_eval_sha,
        "source_manifest_sha256": source_manifest_sha,
        "input_validation": input_validation,
        "unchanged": ["seed", "random15 panel", "server/source command", "model", "xhigh reasoning", "full 262144 context", "full 32768 output", "concurrency 15", "six-step watchdog", "unrestricted no-write rescue", "same-session thinking repair", "990-second solver cutoff"],
        "parser_validation": parser_receipt,
        "actual_argv_sha256": argv_sha,
        "query_labels_deployed": False,
        "query_outputs_read": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
    }
    writej(OUTPUT_ROOT / "NORMALIZED_DIFF_RECEIPT.json", normalized_diff)

    commands = readj(BUNDLE / "COMMANDS.json")
    commands.update({"actual_argv": actual, "argv": actual, "actual_argv_sha256": argv_sha, "argv_sha256": argv_sha,
                     "parser_receipt": parser_receipt, "prompt_delta": plan["solver_prompt_delta"]})
    writej(BUNDLE / "COMMANDS.json", commands)
    plan = readj(BUNDLE / "PLAN.json")
    plan["actual_argv_sha256"] = argv_sha
    plan["generator_argv_sha256"] = argv_sha
    plan["treatment_generator_argv_sha256"] = argv_sha
    plan["parser_validation"] = parser_receipt
    writej(BUNDLE / "PLAN.json", plan)

    manifest_sha = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)
    if fsha(SOURCE_BUNDLE / "SHA256SUMS") != source_manifest_sha:
        raise RuntimeError("source manifest changed during preparation")
    writej(OUTPUT_ROOT / "PREPARED_COMMAND.json", {
        "schema": "opencode-rlm27-executable-first-command-v1",
        "prepared_only": True,
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN,
        "remote_validation_argv": server["validate_argv"],
        "remote_launch_argv": server["launch_argv"],
        "controller_argv_requires_run": server["controller_argv"][-1] == "--run",
        "validate_argv_excludes_run": "--run" not in server["validate_argv"],
        "predecessor": PREDECESSOR,
        "seed": SEED,
        "panel_sha256": PANEL_SHA,
        "prompt_delta": plan["solver_prompt_delta"],
        "actual_argv_sha256": argv_sha,
        "gpu_action": False,
        "queue_action": False,
    })
    receipt = {
        "schema": "opencode-rlm27-executable-first-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN,
        "source_control_bundle": str(SOURCE_BUNDLE),
        "source_control_manifest_sha256": source_manifest_sha,
        "bundle": str(BUNDLE),
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": REMOTE_OUTPUT,
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "seed": SEED,
        "panel_sha256": PANEL_SHA,
        "task_count": 15,
        "query_count": 23,
        "concurrency": 15,
        "root_context_size": 262144,
        "root_output_limit": 32768,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_max_steps": 0,
        "same_session_thinking_repair_unrestricted": True,
        "vision_server_command_unchanged": True,
        "prompt_delta": plan["solver_prompt_delta"],
        "source_evaluator_sha256": fsha(SOURCE_BUNDLE / EVAL_PATH),
        "treatment_evaluator_sha256": treatment_eval_sha,
        "plan_sha256": fsha(BUNDLE / "PLAN.json"),
        "bundle_manifest_sha256": manifest_sha,
        "bundle_manifest_file_count": len(verify_manifest(BUNDLE)),
        "normalized_diff_receipt": str(OUTPUT_ROOT / "NORMALIZED_DIFF_RECEIPT.json"),
        "source_byte_diff": str(OUTPUT_ROOT / "SOURCE_BYTE_DIFF.patch"),
        "prepared_command": str(OUTPUT_ROOT / "PREPARED_COMMAND.json"),
        "preparation_script": str(OUTPUT_ROOT / "preparation_sources" / Path(__file__).name),
        "actual_argv": actual,
        "actual_argv_sha256": argv_sha,
        "parser_validation": parser_receipt,
        "censored_trajectory_review": str(OUTPUT_ROOT / "CENSORED_TRAJECTORY_REVIEW.json"),
        "input_validation": input_validation,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
        "prepared_utc": time.time(),
    }
    # Final receipt: do not mutate BUNDLE after this point.
    writej(OUTPUT_ROOT / "PREPARATION_RECEIPT.json", receipt)
    (OUTPUT_ROOT / "PREPARATION_NOTES.md").write_text(
        "Prepared only; root owns remote validation, deployment, and queueing.\n"
        "This bundle changes only the initial solver-tool-first prompt ordering.\n"
        "The first substantive action after required reads writes a provisional solver.py and runs tests.py; later reasoning, REPL, helpers, rescue, and repair remain available.\n"
        "Panel, seed, model/server, context/output, concurrency, watchdog, rescue, repair, and budget remain inherited from the strong control.\n"
        "No remote action, GPU action, service action, queue action, or inference occurred.\n", encoding="utf-8")
    print(json.dumps({"run_id": RUN_ID, "bundle": str(BUNDLE), "plan_sha256": receipt["plan_sha256"],
                      "bundle_manifest_sha256": manifest_sha, "argv_sha256": argv_sha,
                      "source_evaluator_sha256": receipt["source_evaluator_sha256"],
                      "treatment_evaluator_sha256": treatment_eval_sha}, sort_keys=True))


if __name__ == "__main__":
    main()
