#!/usr/bin/env python3
"""Compare frozen YES/NO votes with prior host-side OpenCode outcomes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCREEN = ROOT / "eval_out/qwen27_selfassess_yesno_public30_d4x4_20260919_v1/screen/SUMMARY.json"
CHALLENGES = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260918_20260915_v1_prepared/bundle/challenges.json")
RUNS = {
    "challenge_seed17": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1/HOST_SCORE.json",
    "random_seed17": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1/HOST_SCORE.json",
    "reverse_random_seed18": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_reverse_random_seed20260918_20260915_v1/HOST_SCORE.json",
    "multi_test_first_seed18": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260918_20260915_v1/live_score/LIVE_SCORE.json",
}
RECORDS = {
    "challenge_seed17": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1/text/pilot/records.json",
    "random_seed17": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1/text/pilot/records.json",
    "reverse_random_seed18": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_reverse_random_seed20260918_20260915_v1/text/pilot/records.json",
    "multi_test_first_seed18": Path("/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260918_20260915_v1/text/pilot/records.json"),
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(sum((a - left_mean) ** 2 for a in left) *
                            sum((b - right_mean) ** 2 for b in right))
    return numerator / denominator if denominator else None


def spearman(left: list[float], right: list[float]) -> float | None:
    return pearson(average_ranks(left), average_ranks(right))


def auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = average_ranks(scores)
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def outcome_rows(task_ids: list[str], query_counts: dict[str, int]) -> tuple[list[dict], dict]:
    outcomes = {task_id: {"attempt_exposures": 0, "solve_exposures": 0, "correct_outputs": 0.0,
                          "successful_seconds": [],
                          "runs": {}} for task_id in task_ids}
    run_totals = {}
    for name, path in RUNS.items():
        data = read(path)
        rows = ((data.get("arms") or {}).get("text") or {}).get("task_rows")
        if rows is None:
            rows = data.get("task_rows") or []
        by_id = {row["task_id"]: row for row in rows}
        record_data = read(RECORDS[name])
        seconds_by_id = {}
        for record in record_data.get("records") or []:
            task_id = record.get("task_id")
            seconds = record.get("seconds")
            if task_id in outcomes and isinstance(seconds, (int, float)):
                seconds_by_id.setdefault(task_id, float(seconds))
        solved_tasks = 0
        attempted_tasks = 0
        correct_outputs = 0.0
        for task_id in task_ids:
            row = by_id.get(task_id, {})
            attempted = bool(row.get("complete") or row.get("ready"))
            if "top2_hits" in row:
                hits = float(row.get("top2_hits") or 0)
            else:
                hits = float(row.get("top2_points") or 0) * query_counts[task_id]
            solved = attempted and hits > 0
            outcomes[task_id]["attempt_exposures"] += int(attempted)
            outcomes[task_id]["solve_exposures"] += int(solved)
            outcomes[task_id]["correct_outputs"] += hits
            if solved and task_id in seconds_by_id:
                outcomes[task_id]["successful_seconds"].append(seconds_by_id[task_id])
            outcomes[task_id]["runs"][name] = {
                "attempted": attempted, "solved": solved, "correct_outputs": hits,
                "task_seconds": seconds_by_id.get(task_id),
            }
            attempted_tasks += int(attempted)
            solved_tasks += int(solved)
            correct_outputs += hits
        run_totals[name] = {"attempted_tasks": attempted_tasks,
                            "solved_tasks": solved_tasks,
                            "correct_outputs": correct_outputs}
    return [dict(task_id=task_id, **outcomes[task_id]) for task_id in task_ids], run_totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=DEFAULT_SCREEN)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/experiments/qwen27_selfassess_yesno_public30_result_20260919.json")
    args = parser.parse_args()
    screen = read(args.screen)
    if screen.get("status") != "COMPLETE" or screen.get("task_count") != 30:
        raise RuntimeError("screen is not complete public30 evidence")
    challenges = read(CHALLENGES)
    votes = {row["task_id"]: row for row in screen["tasks"]}
    if set(votes) != set(challenges):
        raise RuntimeError("screen and frozen panel task IDs differ")
    if any(row.get("valid_votes", 0) > 32 for row in votes.values()):
        raise RuntimeError("vote denominator exceeds preregistered count")
    task_ids = list(challenges)
    query_counts = {task_id: len(challenges[task_id]["test"]) for task_id in task_ids}
    outcomes, run_totals = outcome_rows(task_ids, query_counts)
    outcome_by_id = {row["task_id"]: row for row in outcomes}
    joined = []
    for task_id in task_ids:
        vote = votes[task_id]
        outcome = outcome_by_id[task_id]
        joined.append({
            "task_id": task_id,
            "query_count": query_counts[task_id],
            "yes_votes": vote["yes_votes"],
            "valid_votes": vote["valid_votes"],
            "invalid_votes": vote["invalid_votes"],
            "yes_fraction": vote["yes_fraction"],
            "attempt_exposures": outcome["attempt_exposures"],
            "solve_exposures": outcome["solve_exposures"],
            "conditional_task_solve_rate": (
                outcome["solve_exposures"] / outcome["attempt_exposures"]
                if outcome["attempt_exposures"] else None
            ),
            "conditional_output_accuracy": (
                outcome["correct_outputs"] /
                (outcome["attempt_exposures"] * query_counts[task_id])
                if outcome["attempt_exposures"] else None
            ),
            "successful_task_seconds": outcome["successful_seconds"],
            "median_successful_task_seconds": (
                statistics.median(outcome["successful_seconds"])
                if outcome["successful_seconds"] else None
            ),
            "repeatedly_solved_within_1200s": (
                outcome["solve_exposures"] >= 2
                and len(outcome["successful_seconds"]) >= 2
                and statistics.median(outcome["successful_seconds"]) <= 1200.0
            ),
            "ever_solved": outcome["solve_exposures"] > 0,
            "correct_outputs": outcome["correct_outputs"],
            "historical_runs": outcome["runs"],
        })
    valid = [row for row in joined
             if row["yes_fraction"] is not None and row["attempt_exposures"] > 0]
    historically_unobserved = [row["task_id"] for row in joined
                               if row["attempt_exposures"] == 0]
    scores = [row["yes_fraction"] for row in valid]
    labels = [int(row["ever_solved"]) for row in valid]
    repeated_fast_labels = [int(row["repeatedly_solved_within_1200s"]) for row in valid]
    exposures = [row["solve_exposures"] for row in valid]
    conditional_solve_rates = [row["conditional_task_solve_rate"] for row in valid]
    conditional_output_accuracies = [row["conditional_output_accuracy"] for row in valid]
    measured_auc = auc(scores, labels)
    measured_repeated_fast_auc = auc(scores, repeated_fast_labels)
    measured_rho = spearman(scores, exposures)
    measured_conditional_rho = spearman(scores, conditional_solve_rates)
    measured_output_rho = spearman(scores, conditional_output_accuracies)
    rng = random.Random(20260919)
    permuted_aucs = []
    permuted_repeated_fast_aucs = []
    permuted_conditional_rhos = []
    permuted_output_rhos = []
    if measured_auc is not None:
        for _ in range(10000):
            shuffled = labels[:]
            rng.shuffle(shuffled)
            permuted_aucs.append(auc(scores, shuffled))
    if measured_repeated_fast_auc is not None:
        for _ in range(10000):
            shuffled = repeated_fast_labels[:]
            rng.shuffle(shuffled)
            permuted_repeated_fast_aucs.append(auc(scores, shuffled))
    for _ in range(10000):
        shuffled_scores = scores[:]
        rng.shuffle(shuffled_scores)
        permuted_conditional_rhos.append(spearman(shuffled_scores, conditional_solve_rates))
        permuted_output_rhos.append(spearman(shuffled_scores, conditional_output_accuracies))
    bins = []
    edges = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0000001)]
    for low, high in edges:
        selected = [row for row in valid if low <= row["yes_fraction"] < high]
        bins.append({
            "yes_fraction_min": low,
            "yes_fraction_max_inclusive": min(high, 1.0),
            "tasks": len(selected),
            "ever_solved_tasks": sum(row["ever_solved"] for row in selected),
            "ever_solved_rate": (sum(row["ever_solved"] for row in selected) / len(selected)
                                   if selected else None),
            "mean_solve_exposures": (statistics.fmean(row["solve_exposures"] for row in selected)
                                     if selected else None),
        })
    ranked = sorted(valid, key=lambda row: (-row["yes_fraction"], row["task_id"]))
    total_solved = sum(row["ever_solved"] for row in valid)
    top_k = []
    for k in (5, 10, 15, 20, 25, 30):
        selected = ranked[:k]
        captured = sum(row["ever_solved"] for row in selected)
        top_k.append({
            "k": k,
            "ever_solved_captured": captured,
            "ever_solved_total": total_solved,
            "capture_rate": captured / total_solved if total_solved else None,
            "solve_exposures": sum(row["solve_exposures"] for row in selected),
            "correct_outputs": sum(row["correct_outputs"] for row in selected),
            "task_ids": [row["task_id"] for row in selected],
        })
    payload = {
        "schema": "qwen27-selfassess-yesno-retrospective-result-v1",
        "status": "complete_retrospective_not_a_prospective_router_validation",
        "screen_summary": str(args.screen),
        "screen_challenge_sha256": screen.get("challenge_sha256"),
        "task_count": len(task_ids),
        "valid_task_count": len(valid),
        "historically_unobserved_task_count": len(historically_unobserved),
        "historically_unobserved_task_ids": historically_unobserved,
        "historical_run_count": len(RUNS),
        "historical_run_totals": run_totals,
        "metrics": {
            "ever_solved_auc": measured_auc,
            "auc_permutation_p_ge": ((1 + sum(value >= measured_auc for value in permuted_aucs)) /
                                      (1 + len(permuted_aucs))) if measured_auc is not None else None,
            "spearman_yes_fraction_vs_solve_exposures": measured_rho,
            "spearman_yes_fraction_vs_conditional_task_solve_rate": measured_conditional_rho,
            "conditional_task_solve_rate_permutation_p_ge": (
                (1 + sum(value >= measured_conditional_rho for value in permuted_conditional_rhos)) /
                (1 + len(permuted_conditional_rhos))
                if measured_conditional_rho is not None else None
            ),
            "spearman_yes_fraction_vs_conditional_output_accuracy": measured_output_rho,
            "conditional_output_accuracy_permutation_p_ge": (
                (1 + sum(value >= measured_output_rho for value in permuted_output_rhos)) /
                (1 + len(permuted_output_rhos))
                if measured_output_rho is not None else None
            ),
            "ever_solved_tasks": total_solved,
            "repeated_fast_definition": "solved in at least 2 historical runs with median successful task seconds <= 1200",
            "repeated_fast_tasks": sum(repeated_fast_labels),
            "repeated_fast_auc": measured_repeated_fast_auc,
            "repeated_fast_auc_permutation_p_ge": (
                (1 + sum(value >= measured_repeated_fast_auc for value in permuted_repeated_fast_aucs)) /
                (1 + len(permuted_repeated_fast_aucs))
                if measured_repeated_fast_auc is not None else None
            ),
        },
        "calibration_bins": bins,
        "top_k_capture": top_k,
        "tasks_ranked": ranked,
        "interpretation_constraint": (
            "Retrospective association only. Do not change competition routing without a frozen "
            "prospective run retaining at least 20 percent exploration."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload["metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
