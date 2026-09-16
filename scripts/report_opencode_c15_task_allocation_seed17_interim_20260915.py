#!/usr/bin/env python3
"""Seal the first paired-seed allocation result without changing seed 18."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
CHALLENGE_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1"
RANDOM_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1"
WIRE = ROOT / "docs/experiments/opencode_c15_task_allocation_wire/seed20260917.json"
OUTPUT = ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_interim_result_20260915.json"
NOTE = ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_interim_result_20260915.md"


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(challenge: dict, random: dict, challenge_seconds: float,
              random_seconds: float) -> dict:
    left = {row["task_id"]: row for row in challenge["task_rows"]}
    right = {row["task_id"]: row for row in random["task_rows"]}
    if set(left) != set(right) or len(left) != 30:
        raise RuntimeError("seed17 panels do not contain the same 30 tasks")
    contributions = []
    for task_id in left:
        a, b = left[task_id], right[task_id]
        contributions.append({
            "task_id": task_id,
            "query_count": int(a["query_count"]),
            "challenge_complete": bool(a["complete"]),
            "random_complete": bool(b["complete"]),
            "challenge_top2_hits": int(a["top2_hits"]),
            "random_top2_hits": int(b["top2_hits"]),
            "challenge_minus_random_top2_hits": (
                int(a["top2_hits"]) - int(b["top2_hits"])
            ),
        })
    delta = sum(row["challenge_minus_random_top2_hits"] for row in contributions)
    max_gain = max(row["challenge_minus_random_top2_hits"] for row in contributions)
    max_rows = [row for row in contributions
                if row["challenge_minus_random_top2_hits"] == max_gain]
    return {
        "challenge": {
            "top2_correct_outputs": int(challenge["top2_hits"]),
            "returned_tasks": int(challenge["complete_tasks"]),
            "charged_seconds": challenge_seconds,
            "correct_outputs_per_charged_hour": (
                float(challenge["top2_hits"]) * 3600 / challenge_seconds
            ),
        },
        "random": {
            "top2_correct_outputs": int(random["top2_hits"]),
            "returned_tasks": int(random["complete_tasks"]),
            "charged_seconds": random_seconds,
            "correct_outputs_per_charged_hour": (
                float(random["top2_hits"]) * 3600 / random_seconds
            ),
        },
        "paired_top2_output_delta_challenge_minus_random": delta,
        "paired_rate_delta_per_charged_hour": (
            float(challenge["top2_hits"]) * 3600 / challenge_seconds
            - float(random["top2_hits"]) * 3600 / random_seconds
        ),
        "returned_task_delta_challenge_minus_random": (
            int(challenge["complete_tasks"]) - int(random["complete_tasks"])
        ),
        "both_returned_task_count": sum(
            row["challenge_complete"] and row["random_complete"]
            for row in contributions
        ),
        "largest_positive_task_contribution": max_gain,
        "largest_positive_contributor_task_ids": [row["task_id"] for row in max_rows],
        "delta_after_removing_one_largest_positive_contributor": delta - max_gain,
        "delta_after_removing_all_tied_largest_positive_contributors": (
            delta - sum(row["challenge_minus_random_top2_hits"] for row in max_rows)
        ),
        "task_contributions": contributions,
    }


def main() -> None:
    paths = {}
    values = {}
    for name, run_id in (("challenge", CHALLENGE_ID), ("random", RANDOM_ID)):
        run = ROOT / "eval_out" / run_id
        paths[name] = {
            "host_score": run / "HOST_SCORE.json",
            "budget_result": run / "BUDGET_RESULT.json",
            "observer_terminal": run / "OBSERVER_TERMINAL.json",
            "score_curve": run / "score_curve.jsonl",
        }
        values[name] = {
            "score": read(paths[name]["host_score"]),
            "budget": read(paths[name]["budget_result"]),
            "terminal": read(paths[name]["observer_terminal"]),
        }
        if (
            values[name]["budget"].get("status") != "budget_censored"
            or values[name]["terminal"].get("terminal") is not True
            or values[name]["score"].get("query_count") != 43
        ):
            raise RuntimeError(f"{name} run is not a sealed comparable endpoint")
    wire = read(WIRE)
    if (
        wire.get("status") != "shared_task_payloads_match"
        or wire.get("shared_task_payloads") != 30
        or wire.get("all_shared_normalized_bodies_equal") is not True
    ):
        raise RuntimeError("seed17 task-matched wire identity is not proven")
    result = summarize(
        values["challenge"]["score"], values["random"]["score"],
        float(values["challenge"]["budget"]["actual_elapsed_seconds"]),
        float(values["random"]["budget"]["actual_elapsed_seconds"]),
    )
    payload = {
        "schema": "opencode-c15-task-allocation-seed17-interim-result-v1",
        "status": "interim_one_seed_complete_second_seed_in_flight",
        "generated_unix": time.time(),
        "seed": 20260917,
        "challenge_run_id": CHALLENGE_ID,
        "random_run_id": RANDOM_ID,
        **result,
        "wire_identity": {
            "status": wire["status"],
            "shared_task_payloads": wire["shared_task_payloads"],
            "control_exact_duplicate_requests": wire["control_exact_duplicate_requests"],
            "treatment_exact_duplicate_requests": wire["treatment_exact_duplicate_requests"],
        },
        "decision": "continue_frozen_seed18_pair_unchanged",
        "promotion_authorized": False,
        "query_labels_deployed": False,
        "limits": [
            "This is one paired exposed-development seed and cannot establish expected gain.",
            "The counterbalanced seed18 pair is already running and remains unchanged.",
            "Task order changes contention, admission, censoring, and later trajectories by design.",
        ],
        "input_sha256": {
            str(path.relative_to(ROOT)): sha(path)
            for group in paths.values() for path in group.values()
        } | {str(WIRE.relative_to(ROOT)): sha(WIRE)},
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    NOTE.write_text(
        "# Task-allocation seed17 interim result\n\n"
        f"Challenge order produced **{result['challenge']['top2_correct_outputs']}/43** "
        f"correct top-2 outputs in {result['challenge']['charged_seconds']:.2f} charged seconds; "
        f"seeded random produced **{result['random']['top2_correct_outputs']}/43** in "
        f"{result['random']['charged_seconds']:.2f} seconds. The paired difference is "
        f"**+{result['paired_top2_output_delta_challenge_minus_random']} outputs** and "
        f"{result['paired_rate_delta_per_charged_hour']:+.2f} outputs/hour for challenge order.\n\n"
        "All 30 shared initial task payloads match after normalizing only the frozen seed. "
        f"Removing one largest contributing task leaves a +"
        f"{result['delta_after_removing_one_largest_positive_contributor']} difference; removing "
        f"all tied largest contributors leaves +"
        f"{result['delta_after_removing_all_tied_largest_positive_contributors']}.\n\n"
        "This is one exposed paired seed. It does not promote challenge order or reject random "
        "order. The counterbalanced seed18 reverse-random then challenge pair continues unchanged.\n"
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
