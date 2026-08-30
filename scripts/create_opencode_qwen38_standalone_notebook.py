#!/usr/bin/env python3
"""Build the standalone OpenCode Qwen3.8 offline L4x4 Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path

import create_nvarc_opencode_ensemble_notebook as ensemble_builder


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NOTEBOOK = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-kaggle.ipynb"

INTRO = """# ARC Prize 2026 — standalone OpenCode Qwen3.8

Offline L4x4 submission. Four independent Qwen3.8-27B UD-Q4_K_XL llama.cpp
servers expose four 16K worker slots each, so up to sixteen complete ARC tasks
run in parallel. A task with multiple test inputs
always uses one workspace and one shared transform(grid).

For each task, OpenCode implements and verifies executable transformation code
using training pairs only. Test inputs are visible in the model message but are
not written to executable workspace files. The host executes the frozen code
on all test inputs only after the agent stops. A separate host sandbox also
watches stable solver snapshots and stops the agent immediately when the
immutable training-only verifier passes, returning saved time to the unfinished
identity queue. If code remains missing, a bounded direct task-level fallback
fills attempt_1; it never replaces a valid executable candidate. The notebook
atomically rewrites submission.json after every completed task.

The standalone default is a coverage-first progressive code pass. The previous
65K/single-slot configuration scored 5.00 after twelve hours because it could
not admit all hidden tasks even once. This version keeps the proven executable
xhigh protocol but removes the duplicate no-tools precommit, bounds each task
to a 16K context and one hour, and raises task concurrency from four to sixteen.
With 120 hidden tasks, even eight worst-case one-hour waves fit inside the
submission budget after startup and finalization. Only after the identity pass
has checkpointed every task may the scheduler use rotations: first only to
repair missing/placeholder candidates, and then broadly only if every identity
candidate was already useful.
"""

SETTINGS = r'''%%writefile settings.py
"""Single user-editable settings cell for the standalone OpenCode submission."""
from __future__ import annotations

import os
from pathlib import Path
import time

# -----------------------------------------------------------------------------
# Kaggle execution and visible smoke behavior
# -----------------------------------------------------------------------------
NUM_GPUS = 4
TOTAL_RUN_SECONDS = 12 * 3600
FINAL_BUFFER_SECONDS = 10 * 60
# Fixed label-free development panel for a visible solves/hour measurement.
# This allowlist is ignored during a competition rerun, which processes every
# hidden challenge task.
EVAL_ONLY_KEYS = [
    "16b78196", "16de56c4", "247ef758", "36a08778", "3dc255db",
    "409aa875", "4a21e3da", "4c416de3", "62593bfd", "7b3084d4",
    "9385bd28", "abc82100", "c7f57c3e", "d35bdbdc", "f560132c",
]

COMPETITION_DIR = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
TEST_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_test_challenges.json"
EVALUATION_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_challenges.json"
OUTPUT_DIR = "/kaggle/working/opencode_outputs"
SUBMISSION_PATH = "/kaggle/working/submission.json"
OPENCODE_CLOCK_PATH = "/kaggle/working/opencode_clock.json"

# -----------------------------------------------------------------------------
# Qwen3.8 model, four L4 servers, and task-level concurrency
# -----------------------------------------------------------------------------
ENSEMBLE_OPENCODE_MODEL_ID = "qwen3.8-27b-ud-q4-k-xl"
ENSEMBLE_OPENCODE_SERVER_COUNT = 4
ENSEMBLE_OPENCODE_CONCURRENCY = 16
ENSEMBLE_OPENCODE_REQUIRE_L4X4 = True
ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"
# Progressive2 has a hard phase barrier: every identity/code task is admitted
# before any rot90 upgrade. It therefore cannot sacrifice first-pass coverage
# for ensemble width.
ENSEMBLE_OPENCODE_AIRV_MODE = "progressive2"
ENSEMBLE_OPENCODE_CONTEXT_SIZE = 16384
ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536
ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 12288
# Four 16K slots per GPU give sixteen task workers. A one-hour task cap gives
# 120 tasks at most eight admission waves, leaving more than three hours for
# model startup, skew between workers, finalization, and the Kaggle cutoff.
ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 3600
ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1
ENSEMBLE_OPENCODE_RECOVERY_TIMEOUT = 1
# If the executable pass times out or leaves a hole, allow one bounded direct
# task-level guess to populate the otherwise-empty slot.  This never replaces
# a valid code candidate.  Even if every task consumes two full five-minute
# fallback/formatting requests, eight 70-minute admission waves take 9h20m and
# remain inside the twelve-hour competition window.
ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT = 5 * 60
ENSEMBLE_OPENCODE_RECONCILE_OUTPUT_LIMIT = 12288
ENSEMBLE_OPENCODE_RECONCILE_TIMEOUT = 900
ENSEMBLE_OPENCODE_RECONCILE_VALID_CODE_DISCREPANCY = False
ENSEMBLE_OPENCODE_RECONCILE_AFTER_FAILED_RUNTIME_RECOVERY = False
ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = False
ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING = False
ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 8192
ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = True
ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR = False
ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1
ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT = 8192
ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT = 12288
ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET = 2048
ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192
ENSEMBLE_OPENCODE_VARIANT = "xhigh"
# A matched 16K/c8 first-eight gate tied at one fully solved task but xhigh
# produced useful code for 3 tasks/5 queries versus medium's 1 task/1 query.
# Keep xhigh for identity and for the later unresolved-task repair path.
ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT = "xhigh"
# Keep the llama.cpp default aligned with the request-level OpenCode variant.
# This is explicit so a promoted medium/low coverage configuration cannot leave
# an undocumented xhigh server default behind.
ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT = ENSEMBLE_OPENCODE_VARIANT
ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = False
ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = False
# Keep visible test grids in the model message but out of executable workspace
# files. The host applies the frozen solver only after the agent exits.
ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS = True
ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS = True
ENSEMBLE_OPENCODE_SERVER_PARALLEL = 4
ENSEMBLE_OPENCODE_PROGRESSIVE_MULTIPLEX_ENDPOINTS = True
# Matched L4 fixed-prompt tests retained q8 KV, batch 2048, ubatch 512, and two
# MTP draft tokens as the fastest output-equivalent production configuration.
ENSEMBLE_OPENCODE_SERVER_BATCH_SIZE = 2048
ENSEMBLE_OPENCODE_SERVER_UBATCH_SIZE = 512
ENSEMBLE_OPENCODE_KV_CACHE_TYPE = "q8_0"
ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT = 1800
ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH = True

# "auto" prefers bubblewrap/Landlock and then uses the bundled hardened PRoot
# when Kaggle blocks both namespace creation and Landlock. The kernel is
# offline, model URLs must be loopback, foreign procfs paths are denied, and
# Kaggle inputs/host files stay outside the guest root. No unsandboxed fallback.
ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE = "auto"


def is_rerun() -> bool:
    return bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))


def challenges_path() -> str:
    return TEST_CHALLENGES_PATH if is_rerun() else EVALUATION_CHALLENGES_PATH


def persist_clock() -> dict:
    now = time.time()
    payload = {
        "start": now,
        "total_seconds": int(TOTAL_RUN_SECONDS),
        "opencode_reserve_seconds": int(TOTAL_RUN_SECONDS),
        "hard_stop": now + int(TOTAL_RUN_SECONDS),
    }
    path = Path(OPENCODE_CLOCK_PATH)
    if path.is_file():
        try:
            existing = __import__("json").loads(path.read_text())
            if isinstance(existing, dict) and existing.get("hard_stop"):
                return existing
        except Exception:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(__import__("json").dumps(payload) + "\n")
    return payload


persist_clock()
print("Standalone OpenCode settings loaded; rerun=", is_rerun())
'''


def _bootstrap_cell() -> dict:
    return ensemble_builder._code(r'''import json
from pathlib import Path

import settings as CFG
from src.modules.nvarc_opencode_ensemble import (
    atomic_write_json,
    build_opencode_jobs,
    classify_nvarc_slots,
    empty_submission,
    summarize_slot_report,
)

working = Path("/kaggle/working")
challenges = json.loads(Path(CFG.challenges_path()).read_text())
empty = empty_submission(challenges)
slots = classify_nvarc_slots(empty, challenges)
allowed = None if CFG.is_rerun() else CFG.EVAL_ONLY_KEYS
jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)
atomic_write_json(working / "nvarc_submission.json", empty)
atomic_write_json(working / "nvarc_slot_report.json", {
    "summary": summarize_slot_report(slots),
    "slots": slots,
})
atomic_write_json(working / "opencode_fallback_plan.json", {
    "format_version": 1,
    "summary": summarize_slot_report(slots),
    "jobs": jobs,
})
atomic_write_json(working / "nvarc_opencode_clock.json", CFG.persist_clock())
atomic_write_json(working / "submission.json", empty)
print("Standalone OpenCode atomic task plan:", len(jobs), "tasks")
''')


def _visible_throughput_source() -> str:
    """Score only after inference, for the visible dev15 throughput run."""
    return r'''
# --- Visible dev15 solves/hour report (post-inference only) ---
# Gold outputs are opened only after every model process has stopped. They are
# never mounted in, or fed back to, an OpenCode workspace. Competition reruns
# skip this block entirely.
if not CFG.is_rerun():
    solutions_path = Path(CFG.COMPETITION_DIR) / "arc-agi_evaluation_solutions.json"
    if solutions_path.is_file():
        solutions = json.loads(solutions_path.read_text())
        selected_ids = [task_id for task_id in CFG.EVAL_ONLY_KEYS if task_id in solutions]
        top1_points = 0.0
        top2_points = 0.0
        full_top1 = 0
        full_top2 = 0
        query_top1 = 0
        query_top2 = 0
        query_total = 0
        for task_id in selected_ids:
            gold_rows = solutions[task_id]
            predicted_rows = submission[task_id]
            task_top1 = []
            task_top2 = []
            for query_index, gold in enumerate(gold_rows):
                row = predicted_rows[query_index]
                hit1 = row["attempt_1"] == gold
                hit2 = hit1 or row["attempt_2"] == gold
                task_top1.append(hit1)
                task_top2.append(hit2)
                query_top1 += int(hit1)
                query_top2 += int(hit2)
                query_total += 1
            top1_points += sum(task_top1) / len(task_top1)
            top2_points += sum(task_top2) / len(task_top2)
            full_top1 += int(all(task_top1))
            full_top2 += int(all(task_top2))

        records_path = working / "opencode_fallback_records.json"
        completed_ids = set()
        if records_path.is_file():
            records_payload = json.loads(records_path.read_text())
            rows = (
                records_payload
                if isinstance(records_payload, list)
                else records_payload.get("records", [])
            )
            completed_ids = {
                row.get("task_id") for row in rows
                if isinstance(row, dict) and row.get("task_id") in selected_ids
            }
        elapsed_seconds = max(0.001, time.time() - float(CFG.persist_clock()["start"]))
        elapsed_hours = elapsed_seconds / 3600.0
        throughput = {
            "protocol": "standalone-opencode-dev15-solves-per-hour-v1",
            "elapsed_seconds_including_server_startup": elapsed_seconds,
            "selected_tasks": len(selected_ids),
            "selected_queries": query_total,
            "completed_tasks": len(completed_ids),
            "fully_solved_top1_tasks": full_top1,
            "fully_solved_top2_tasks": full_top2,
            "fractional_top1_task_points": top1_points,
            "fractional_top2_task_points": top2_points,
            "query_top1_hits": query_top1,
            "query_top2_hits": query_top2,
            "fully_solved_top1_tasks_per_hour": full_top1 / elapsed_hours,
            "fully_solved_top2_tasks_per_hour": full_top2 / elapsed_hours,
            "fractional_top1_task_points_per_hour": top1_points / elapsed_hours,
            "fractional_top2_task_points_per_hour": top2_points / elapsed_hours,
            "completed_tasks_per_hour": len(completed_ids) / elapsed_hours,
        }
        throughput_path = working / "opencode_visible_throughput.json"
        throughput_path.write_text(json.dumps(throughput, indent=2) + "\n")
        print("Visible OpenCode solves/hour:", json.dumps(throughput, sort_keys=True))
    else:
        print("Visible solves/hour report skipped: evaluation solutions unavailable")
'''


def _label_free_coverage_source() -> str:
    """Report hidden-safe useful breadth before any visible-only scoring."""
    return r'''
# --- Label-free first-pass coverage report ---
# This reads only generation/checkpoint metadata. It is safe on hidden reruns
# and deliberately distinguishes completed timeouts from useful candidates.
records_path = working / "opencode_fallback_records.json"
records_payload = {}
if records_path.is_file():
    loaded_records = json.loads(records_path.read_text())
    if isinstance(loaded_records, dict):
        records_payload = loaded_records
records_metadata = records_payload.get("metadata") or {}
progressive_completion = records_metadata.get("progressive_completion") or {}
planned_tasks = int(records_metadata.get("planned_task_count") or len(jobs))
identity_completed_tasks = int(
    progressive_completion.get("identity_completed_task_count") or 0
)
identity_useful_tasks = int(
    progressive_completion.get("identity_useful_task_count") or 0
)
coverage_useful_tasks = int(
    progressive_completion.get("coverage_useful_task_count")
    or identity_useful_tasks
)
coverage_useful_queries = int(
    progressive_completion.get("coverage_useful_query_count") or 0
)
coverage_expected_queries = int(
    progressive_completion.get("coverage_expected_query_count")
    or sum(len(job.get("queries") or []) for job in jobs)
)
coverage_elapsed_seconds = max(
    0.001,
    time.time() - float(CFG.persist_clock()["start"]),
)
coverage_elapsed_hours = coverage_elapsed_seconds / 3600.0
useful_tasks_per_hour = coverage_useful_tasks / coverage_elapsed_hours
coverage_report = {
    "protocol": "standalone-opencode-label-free-coverage-v1",
    "elapsed_seconds_including_server_startup": coverage_elapsed_seconds,
    "planned_tasks": planned_tasks,
    "identity_completed_tasks": identity_completed_tasks,
    "identity_useful_tasks": identity_useful_tasks,
    "coverage_useful_tasks": coverage_useful_tasks,
    "coverage_useful_queries": coverage_useful_queries,
    "coverage_expected_queries": coverage_expected_queries,
    "identity_useful_barrier_complete": bool(
        progressive_completion.get("identity_useful_barrier_complete")
    ),
    "coverage_barrier_complete": bool(
        progressive_completion.get("coverage_barrier_complete")
    ),
    "useful_tasks_per_hour": useful_tasks_per_hour,
    "projected_useful_tasks_at_12h": min(120.0, useful_tasks_per_hour * 12.0),
    "projected_hours_for_120_useful_tasks": (
        120.0 / useful_tasks_per_hour if useful_tasks_per_hour > 0 else None
    ),
}
coverage_path = working / "opencode_coverage_report.json"
coverage_path.write_text(json.dumps(coverage_report, indent=2) + "\n")
print("OpenCode label-free coverage:", json.dumps(coverage_report, sort_keys=True))
'''


def build_notebook() -> dict:
    runtime = ensemble_builder._runtime_cell()
    runtime["source"] = ensemble_builder._lines(
        ensemble_builder._text(runtime["source"]).rstrip()
        + "\n"
        + _label_free_coverage_source().strip()
        + "\n"
        + _visible_throughput_source().strip()
        + "\n"
    )
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ensemble_builder._lines(INTRO)},
        ensemble_builder._code(SETTINGS),
        ensemble_builder._embedded_files_cell(),
        _bootstrap_cell(),
        runtime,
    ]
    ensemble_builder._with_cell_ids(cells)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.13"},
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    for path in ensemble_builder.EMBEDDED_FILES.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    OUTPUT_NOTEBOOK.write_text(json.dumps(build_notebook(), indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT_NOTEBOOK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
