#!/usr/bin/env python3
"""Build the audited v4 30-minute solver-diff feasibility bundle."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest
from run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
REMOTE = Path("/lambda/nfs/east-3/arc2026-drm/runs")
V1_ID = "opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v1"
TARGET_ID = "opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v4"
PREDECESSOR_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1"
SOURCE = RUNS / f"{V1_ID}_prepared/bundle"
TARGET = RUNS / f"{TARGET_ID}_prepared/bundle"
RECEIPT = ROOT / "docs/experiments/opencode_second_guess_diff_30min_v4_preparation_20260915.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"{label}: expected one anchor, got {text.count(old)}")
    return text.replace(old, new, 1)


def function(source: str, start: str, end: str) -> str:
    return source[source.index(start):source.index(end)]


def patch_evaluator(path: Path) -> None:
    text = path.read_text()
    current = (ROOT / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    text = (
        text[:text.index("def execute_task_solver(")]
        + function(current, "def execute_task_solver(", "_SHELL_COMMAND_START =")
        + text[text.index("_SHELL_COMMAND_START ="):]
    )
    text = (
        text[:text.index("def run_second_guess_solver_diff(")]
        + function(current, "def run_second_guess_solver_diff(", "def _extract_delivery_python(")
        + text[text.index("def _extract_delivery_python("):]
    )
    text = replace_once(
        text,
        "    second_guess_candidates, second_guess_diff = run_second_guess_solver_diff(\n"
        "        task=task,\n",
        "    second_guess_candidates, second_guess_diff = run_second_guess_solver_diff(\n"
        "        task_id=task_id,\n        task=task,\n        query_specs=query_specs,\n",
        "audited diff caller",
    )
    text = replace_once(
        text,
        '        primary_candidates=code_final.get("candidates"),\n'
        '        primary_training_verified=training_verified,\n',
        '        primary_candidates=code_final.get("candidates"),\n'
        '        primary_execution_receipt=code_final,\n'
        '        primary_training_verified=training_verified,\n',
        "audited primary execution receipt",
    )
    text = replace_once(
        text,
        '    parser.add_argument("--second-guess-diff-max-chars", type=int, default=6000)\n',
        '    parser.add_argument("--second-guess-diff-max-chars", type=int, default=6000)\n'
        '    parser.add_argument("--second-guess-primary-publish-timeout", type=float, default=15.0)\n',
        "evaluator publish timeout arg",
    )
    text = replace_once(
        text,
        '            "second_guess_diff_max_chars": int(getattr(args, "second_guess_diff_max_chars", 6000)),\n',
        '            "second_guess_diff_max_chars": int(getattr(args, "second_guess_diff_max_chars", 6000)),\n'
        '            "second_guess_primary_publish_timeout": float(getattr(args, "second_guess_primary_publish_timeout", 15.0)),\n',
        "evaluator publish timeout setting",
    )
    path.write_text(text)


def patch_runner(path: Path) -> None:
    text = path.read_text()
    current = (ROOT / "scripts/run_nvarc_opencode_fallback.py").read_text()
    drain = function(current, "def drain_primary_commit_requests(", "def _checkpoint_journal_path(")
    text = replace_once(
        text,
        "def _checkpoint_journal_path(records_path: Path) -> Path:\n",
        drain + "def _checkpoint_journal_path(records_path: Path) -> Path:\n",
        "outer primary drain",
    )
    text = replace_once(
        text,
        '    parser.add_argument("--second-guess-diff-max-chars", type=int, default=6000)\n',
        '    parser.add_argument("--second-guess-diff-max-chars", type=int, default=6000)\n'
        '    parser.add_argument("--second-guess-primary-publish-timeout", type=float, default=15.0)\n',
        "runner publish timeout arg",
    )
    text = replace_once(
        text,
        '    if args.second_guess_diff_timeout <= 0 or args.second_guess_diff_max_chars < 256:\n'
        '        raise SystemExit("invalid second-guess diff bounds")\n',
        '    if (args.second_guess_diff_timeout <= 0 or args.second_guess_diff_max_chars < 256\n'
        '            or args.second_guess_primary_publish_timeout <= 0):\n'
        '        raise SystemExit("invalid second-guess diff bounds")\n',
        "runner bound validation",
    )
    text = replace_once(
        text,
        "    records_path.parent.mkdir(parents=True, exist_ok=True)\n",
        "    records_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    primary_commit_queue = None\n"
        "    if bool(getattr(args, 'second_guess_solver_diff', False)):\n"
        "        primary_commit_queue = records_path.with_name(f'{records_path.stem}.primary_before_optional')\n"
        "        primary_commit_queue.mkdir(parents=True, exist_ok=True)\n"
        "        args._primary_commit_queue = primary_commit_queue\n",
        "runner queue setup",
    )
    text = replace_once(
        text,
        '        "started_unix": started,\n',
        '        "started_unix": started,\n'
        '        "primary_before_optional_queue": (str(primary_commit_queue) if primary_commit_queue is not None else None),\n',
        "runner metadata",
    )
    text = replace_once(
        text,
        "                completed, _ = wait(active, return_when=FIRST_COMPLETED)\n",
        "                completed, _ = wait(active, timeout=0.2 if primary_commit_queue is not None else None, return_when=FIRST_COMPLETED)\n"
        "                if primary_commit_queue is not None:\n"
        "                    records, committed = drain_primary_commit_requests(\n"
        "                        queue_root=primary_commit_queue, records=records,\n"
        "                        nvarc_submission=nvarc_submission, challenges=challenges,\n"
        "                        slot_report=slot_report, output_path=args.output, records_path=records_path,\n"
        "                        metadata=metadata, require_clean_protocol=not args.allow_unclean_protocol)\n"
        "                    if committed:\n"
        "                        print(f'Published {committed} primary task checkpoint(s) before optional inference', flush=True)\n",
        "runner live primary drain",
    )
    path.write_text(text)


def patch_controller(path: Path) -> None:
    text = path.read_text()
    text = replace_once(
        text,
        '                        "--second-guess-diff-max-chars", str(plan.get("second_guess_diff_max_chars", 6000))])\n',
        '                        "--second-guess-diff-max-chars", str(plan.get("second_guess_diff_max_chars", 6000)),\n'
        '                        "--second-guess-primary-publish-timeout", str(plan.get("second_guess_primary_publish_timeout", 15.0))])\n',
        "controller publish timeout forwarding",
    )
    path.write_text(text)


def main() -> None:
    if TARGET.parent.exists() or RECEIPT.exists():
        raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE, check=True)
    shutil.copytree(SOURCE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    patch_evaluator(TARGET / "scripts/eval_opencode_precommit_reconcile_arc2.py")
    patch_runner(TARGET / "scripts/run_nvarc_opencode_fallback.py")
    patch_controller(TARGET / "scripts/run_rlm_vision_pair.py")
    shutil.copy2(ROOT / "scripts/opencode_second_guess_diff.py", TARGET / "scripts/opencode_second_guess_diff.py")
    plan_path = TARGET / "PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan.update(
        {
            "run_id": TARGET_ID,
            "experiment": TARGET_ID,
            "remote_output": str(REMOTE / TARGET_ID),
            "remote_bundle": str(REMOTE / TARGET_ID / "bundle"),
            "container": "arc-second-guess-diff-30min-s20-v4",
            "predecessor": str(REMOTE / PREDECESSOR_ID),
            "source_run_id": V1_ID,
            "source_bundle": str(SOURCE),
            "second_guess_primary_publish_timeout": 15.0,
            "dispatch_status": "prepared_not_uploaded_not_queued",
            "purpose": "Audited pilot: primary durable before inference and attempt 2 durable inside its 120-second stage.",
            "protocol_revision": "gpt6-pro-source-audit-v4-alternative-publication",
            "policy_frozen": True,
        }
    )
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    manifest(TARGET)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=TARGET, check=True)
    validate_bundle(TARGET)
    subprocess.run(
        [str(ROOT / ".venv/bin/python"), "-m", "py_compile",
         str(TARGET / "scripts/eval_opencode_precommit_reconcile_arc2.py"),
         str(TARGET / "scripts/run_nvarc_opencode_fallback.py"),
         str(TARGET / "scripts/run_rlm_vision_pair.py"),
         str(TARGET / "scripts/opencode_second_guess_diff.py")],
        check=True,
    )
    receipt = {
        "schema": "opencode-second-guess-diff-30min-preparation-v4",
        "status": "prepared_not_uploaded_not_queued_not_scored",
        "prepared_unix": time.time(),
        "run_id": TARGET_ID,
        "source_run_id": V1_ID,
        "predecessor_run_id": PREDECESSOR_ID,
        "bundle": str(TARGET),
        "manifest_sha256": sha(TARGET / "SHA256SUMS"),
        "task_count": plan["task_count"],
        "query_count": plan["query_count"],
        "concurrency": plan["concurrency"],
        "budget_seconds": plan["external_budget_seconds"],
        "query_labels_deployed": False,
        "query_outputs_on_remote": False,
        "gates": {
            "primary_checkpoint_before_optional": True,
            "stage_local_tools_denied_before_dispatch": True,
            "one_generation_required_from_event_log": True,
            "end_to_end_optional_deadline": True,
            "alternative_checkpoint_ack_within_deadline": True,
            "strict_raw_unified_diff": True,
            "candidate_hash_bound_verification": True,
        },
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(RECEIPT)


if __name__ == "__main__":
    main()
