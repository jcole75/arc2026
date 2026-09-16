#!/usr/bin/env python3
"""Audit the first live request wave for every fresh rescue replication arm.

This observer is label-free and read-only.  It waits for each run's local STARTED
marker, reads the first 15 root request bodies from the GH200 capture, and compares
them with the matching frozen seed-20260910 reference after normalizing only seed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

try:
    from .audit_opencode_rescue_replication_wire_20260915 import fetch, indexed
except ImportError:  # direct script execution
    from audit_opencode_rescue_replication_wire_20260915 import fetch, indexed


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs/experiments/opencode_c15_rescue_replication_wire"
SUMMARY = ROOT / "docs/experiments/opencode_c15_rescue_replication_wire_audit_20260915.json"
REFERENCE = {
    "off": "opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1",
    "on": "opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1",
}
ARMS = (
    ("off", 20260915, "opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260915_replication_20260915_v1"),
    ("on", 20260915, "opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260915_replication_20260915_v1"),
    ("on", 20260916, "opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260916_replication_20260915_v1"),
    ("off", 20260916, "opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260916_replication_20260915_v1"),
)


def compare(arm: str, seed: int, run_id: str, reference_rows: list[dict], current_rows: list[dict]) -> dict:
    reference = indexed(reference_rows, REFERENCE[arm])
    current = indexed(current_rows, run_id)
    reference_keys = set(reference)
    current_keys = set(current)
    comparisons = []
    for prompt_hash in sorted(current_keys):
        now = current[prompt_hash]
        prior = reference.get(prompt_hash, {})
        comparisons.append({
            "user_prompt_sha256": prompt_hash,
            "current_request_id": now["request_id"],
            "reference_request_id": prior.get("request_id"),
            "normalized_body_equal": now.get("normalized_body_sha256") == prior.get("normalized_body_sha256"),
            "current_seed": now.get("seed"),
            "reference_seed": prior.get("seed"),
        })
    matched = (
        len(reference) == 15
        and len(current) == 15
        and reference_keys == current_keys
        and all(row["normalized_body_equal"] for row in comparisons)
        and all(row["current_seed"] == seed and row["reference_seed"] == 20260910 for row in comparisons)
    )
    return {
        "schema": "opencode-c15-rescue-fresh-arm-live-wire-v1",
        "status": "first_wave_live_wire_match" if matched else "live_wire_mismatch",
        "captured_unix": time.time(),
        "arm": arm,
        "seed": seed,
        "reference_run_id": REFERENCE[arm],
        "current_run_id": run_id,
        "reference_initial_root_requests": len(reference),
        "current_initial_root_requests": len(current),
        "current_prompts_missing_from_reference": sorted(current_keys - reference_keys),
        "reference_prompts_missing_from_current": sorted(reference_keys - current_keys),
        "all_current_normalized_bodies_equal_reference": bool(comparisons) and all(
            row["normalized_body_equal"] for row in comparisons
        ),
        "all_seeds_changed_from_20260910_to_expected": bool(comparisons) and all(
            row["current_seed"] == seed and row["reference_seed"] == 20260910 for row in comparisons
        ),
        "comparisons": comparisons,
        "query_labels_deployed": False,
        "limit": (
            "Matches the 15 initial root requests admitted before any task returned. It does not cover "
            "later continuations, later task admission, terminal scoring, or live batching equivalence."
        ),
    }


def receipt_path(run_id: str) -> Path:
    return OUT_DIR / f"{run_id}.json"


def read_receipt(run_id: str) -> dict | None:
    path = receipt_path(run_id)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if value.get("current_run_id") != run_id:
        raise RuntimeError(f"receipt identity mismatch: {path}")
    return value


def write_summary(states: list[dict]) -> dict:
    terminal = [state for state in states if state.get("status") in {"first_wave_live_wire_match", "live_wire_mismatch"}]
    mismatch = any(state.get("status") == "live_wire_mismatch" for state in terminal)
    complete = len(terminal) == len(ARMS)
    status = "wire_mismatch" if mismatch else ("all_four_first_waves_match" if complete else "waiting_for_remaining_arms")
    result = {
        "schema": "opencode-c15-rescue-replication-live-wire-summary-v1",
        "status": status,
        "updated_unix": time.time(),
        "arms": states,
        "query_labels_deployed": False,
        "limit": "First-wave forwarded-request identity only; terminal outcomes and later requests are outside this audit.",
    }
    SUMMARY.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def audit_once() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    references: dict[str, list[dict]] = {}
    states = []
    for arm, seed, run_id in ARMS:
        existing = read_receipt(run_id)
        if existing is not None:
            states.append(existing)
            continue
        started = ROOT / "eval_out" / run_id / "STARTED"
        if not started.exists():
            states.append({"arm": arm, "seed": seed, "current_run_id": run_id, "status": "waiting_for_started"})
            continue
        try:
            current = fetch(run_id)
        except Exception as exc:  # transient SSH/capture availability is not a failed wire audit
            states.append({
                "arm": arm,
                "seed": seed,
                "current_run_id": run_id,
                "status": "waiting_for_capture",
                "last_error": f"{type(exc).__name__}: {exc}",
            })
            continue
        if len(current) < 15:
            states.append({
                "arm": arm,
                "seed": seed,
                "current_run_id": run_id,
                "status": "waiting_for_first_wave",
                "captured_root_requests": len(current),
            })
            continue
        if arm not in references:
            references[arm] = fetch(REFERENCE[arm])
        receipt = compare(arm, seed, run_id, references[arm], current)
        receipt_path(run_id).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        states.append(receipt)
    return write_summary(states)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true", help="poll until all four arms are audited or a mismatch is found")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    args = parser.parse_args()
    while True:
        result = audit_once()
        print(json.dumps({"status": result["status"], "updated_unix": result["updated_unix"]}), flush=True)
        if result["status"] == "wire_mismatch":
            raise SystemExit(2)
        if result["status"] == "all_four_first_waves_match" or not args.wait:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
