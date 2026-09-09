#!/usr/bin/env python3
"""Account for a shared teacher comparison without treating its cost as free.

Consumes timing receipts only. It never reads tasks, solutions, or scores and
does not dispatch work. Reconstructed candidate times are exploratory: a
shared-teacher experiment cannot prove a matched end-to-end speed target.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def timestamp(receipt: dict, key: str) -> float:
    value = receipt.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a measured numeric Unix timestamp")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be finite and positive")
    return float(value)


def phase_timing(receipt: dict) -> dict:
    """Retain startup, predispatch delay, and generation as distinct intervals."""
    if receipt.get("status") != "complete":
        raise ValueError("Interrupted or incomplete phases cannot enter a completed comparison")
    expected = receipt.get("expected_tasks")
    completed = receipt.get("completed_tasks")
    if (
        type(expected) is not int
        or expected <= 0
        or type(completed) is not int
        or completed != expected
        or receipt.get("terminal") is not True
        or type(receipt.get("exit_code")) is not int
        or receipt["exit_code"] != 0
    ):
        raise ValueError("phase needs successful terminal and complete task coverage evidence")
    dispatch = timestamp(receipt, "dispatch_unix")
    finish = timestamp(receipt, "finished_unix")
    if finish < dispatch:
        raise ValueError("phase finishes before dispatch")
    mode = receipt.get("startup_mode")
    if mode == "fresh":
        start = timestamp(receipt, "server_started_unix")
        ready = timestamp(receipt, "server_ready_unix")
        if not start <= ready <= dispatch:
            raise ValueError("expected server start <= readiness <= dispatch")
        startup = ready - start
        setup = dispatch - ready
    elif mode == "reused":
        # No assertion about a cold launch can be inferred from a reused server.
        start = dispatch
        startup = None
        setup = None
    else:
        raise ValueError("startup_mode must explicitly be fresh or reused")
    return {
        "startup_mode": mode,
        "measurement_start_unix": start,
        "dispatch_unix": dispatch,
        "finished_unix": finish,
        "server_startup_seconds": startup,
        "ready_to_dispatch_seconds": setup,
        "generation_seconds": finish - dispatch,
        "observed_phase_seconds": finish - start,
        "cold_start_measured": mode == "fresh",
        "expected_tasks": expected,
    }


def account_comparison(receipt: dict) -> dict:
    if receipt.get("schema") != "rlm-crossmodel-phase-clocks-v1":
        raise ValueError("unknown phase-clock schema")
    teacher = phase_timing(receipt["teacher"])
    clock_domain = receipt.get("clock_domain")
    if not isinstance(clock_domain, str) or not clock_domain.strip():
        raise ValueError("explicit common controller clock domain required")
    if receipt["teacher"].get("clock_domain") != clock_domain:
        raise ValueError("teacher clock domain mismatch")
    arms = receipt.get("coders")
    if not isinstance(arms, dict) or len(arms) != 2:
        raise ValueError("expected exactly two named coder arms")
    handoff = receipt.get("handoff_sha256")
    if not isinstance(handoff, str) or len(handoff) != 64 or any(c not in "0123456789abcdef" for c in handoff):
        raise ValueError("missing shared handoff SHA256")
    freeze = timestamp(receipt, "handoff_frozen_unix")
    if freeze < teacher["finished_unix"]:
        raise ValueError("handoff frozen before teacher completed")
    freeze_seconds = freeze - teacher["finished_unix"]
    reports = {}
    for name, phase in arms.items():
        if phase.get("clock_domain") != clock_domain:
            raise ValueError(f"{name}: clock domain mismatch")
        if phase.get("handoff_sha256") != handoff:
            raise ValueError(f"{name}: coder did not bind the common handoff")
        coder = phase_timing(phase)
        if coder["dispatch_unix"] < freeze:
            raise ValueError(f"{name}: coder dispatched before handoff freeze")
        if coder["measurement_start_unix"] < freeze:
            raise ValueError(f"{name}: prewarmed overlap is not a sequential phase")
        if coder["expected_tasks"] != teacher["expected_tasks"]:
            raise ValueError(f"{name}: task coverage differs from teacher")
        cold_measured = teacher["cold_start_measured"] and coder["cold_start_measured"]
        reconstructed = teacher["observed_phase_seconds"] + freeze_seconds + coder["observed_phase_seconds"]
        reports[name] = {
            "coder": coder,
            "teacher_generation_seconds_charged": teacher["generation_seconds"],
            "reconstructed_generation_seconds": teacher["generation_seconds"] + coder["generation_seconds"],
            "reconstructed_cold_inclusive_seconds": reconstructed if cold_measured else None,
            "reconstructed_incremental_window_seconds": reconstructed,
            "both_cold_starts_measured": cold_measured,
            "teacher_start_to_arm_finish_receipt_span_seconds": (
                coder["finished_unix"] - teacher["measurement_start_unix"]
            ),
        }
    all_phases = [teacher] + [v["coder"] for v in reports.values()]
    return {
        "schema": "rlm-crossmodel-timing-account-v1",
        "handoff_sha256": handoff,
        "clock_domain": clock_domain,
        "teacher": teacher,
        "shared_teacher_observed_seconds_counted_once": teacher["observed_phase_seconds"],
        "handoff_freeze_seconds": freeze_seconds,
        "arms": reports,
        "observed_experiment_receipt_span_seconds": max(p["finished_unix"] for p in all_phases)
        - min(p["measurement_start_unix"] for p in all_phases),
        "promotion_eligible": False,
        "limitations": [
            "Reconstructed candidate totals charge the full shared teacher to each arm; "
            "they are not independently measured end-to-end candidate runs.",
            "Reconstructed totals include measured phase startup and setup, but exclude gaps between phases "
            "other than handoff freeze; actual arm finish spans and experiment wall time retain those gaps.",
            "Reused servers have unknown cold startup cost, not zero cold startup cost.",
            "Terminal and coverage fields are producer evidence; this timing-only report does not independently "
            "audit results or official scores. Timestamps must originate from the declared controller clock.",
            "Score and half-time promotion require a separate matched held-out end-to-end run.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = account_comparison(json.loads(args.receipt.read_text()))
    # Do not overwrite an existing research receipt.
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
