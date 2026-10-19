#!/usr/bin/env python3
"""Evaluate grounded public30 routing features against frozen historical targets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH = ROOT / "eval_out/qwen27_public30_router_k4_20260919_v1/search"
SELF_RESULT = ROOT / "docs/experiments/qwen27_selfassess_yesno_public30_result_20260919.json"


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


def auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = average_ranks(scores)
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def percentile_ranks(values: list[float]) -> list[float]:
    ranks = average_ranks(values)
    denominator = max(len(values) - 1, 1)
    return [(rank - 1) / denominator for rank in ranks]


def permutation_p(scores: list[float], labels: list[int], measured: float | None, seed: int) -> float | None:
    if measured is None:
        return None
    rng = random.Random(seed)
    exceed = 0
    for _ in range(10000):
        shuffled = labels[:]
        rng.shuffle(shuffled)
        value = auc(scores, shuffled)
        exceed += int(value is not None and value >= measured)
    return (1 + exceed) / 10001


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "docs/experiments/qwen27_public30_router_k4_result_20260919.json",
    )
    args = parser.parse_args()
    summary = json.loads((args.search / "summary.json").read_text())
    if summary.get("status") != "COMPLETE" or summary.get("samples_per_task") != 4:
        raise RuntimeError("grounded router search is not a complete k=4 run")
    historical = json.loads(SELF_RESULT.read_text())
    targets = {row["task_id"]: row for row in historical["tasks_ranked"]}
    attempts_by_task: dict[str, list[dict]] = {}
    with (args.search / "scored_attempts.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            attempts_by_task.setdefault(row["task_id"], []).append(row)
    missing_targets = set(targets) - set(attempts_by_task)
    if missing_targets:
        raise RuntimeError(
            f"grounded screen is missing historical target tasks: {sorted(missing_targets)}"
        )
    historically_unobserved = set(attempts_by_task) - set(targets)
    rows = []
    for task_id in summary["task_ids"]:
        if task_id not in targets:
            continue
        target = targets[task_id]
        attempts = attempts_by_task[task_id]
        candidate_features = []
        for attempt in attempts:
            verification = ((attempt.get("normalized") or {}).get("verification") or {})
            accuracies = [float(value) for value in verification.get("train_pair_pixel_accuracy") or []]
            exact = [bool(value) for value in verification.get("train_pair_exact") or []]
            candidate_features.append({
                "mean_training_pixel_accuracy": statistics.fmean(accuracies) if accuracies else 0.0,
                "min_training_pixel_accuracy": min(accuracies) if accuracies else 0.0,
                "training_pair_pass_fraction": sum(exact) / len(exact) if exact else 0.0,
                "all_training_pass": bool(exact) and all(exact),
                "syntax_ok": bool(verification.get("syntax_ok")),
                "contract_ok": bool(verification.get("contract_ok")),
                "execution_ok": bool(verification.get("execution_ok")),
                "code_sha256": verification.get("code_sha256"),
                "query_solved": bool(verification.get("solved")),
            })
        rows.append({
            "task_id": task_id,
            "yes_fraction": float(target["yes_fraction"]),
            "attempt_exposures": target["attempt_exposures"],
            "ever_solved": bool(target["ever_solved"]),
            "repeatedly_solved_within_1200s": bool(target["repeatedly_solved_within_1200s"]),
            "max_mean_training_pixel_accuracy": max(row["mean_training_pixel_accuracy"] for row in candidate_features),
            "max_min_training_pixel_accuracy": max(row["min_training_pixel_accuracy"] for row in candidate_features),
            "max_training_pair_pass_fraction": max(row["training_pair_pass_fraction"] for row in candidate_features),
            "any_all_training_pass": any(row["all_training_pass"] for row in candidate_features),
            "valid_candidate_count": sum(row["syntax_ok"] and row["contract_ok"] for row in candidate_features),
            "execution_ok_candidate_count": sum(row["execution_ok"] for row in candidate_features),
            "distinct_code_count": len({row["code_sha256"] for row in candidate_features if row["code_sha256"]}),
            "query_solved_by_any_probe_candidate": any(row["query_solved"] for row in candidate_features),
        })
    yes_percentiles = percentile_ranks([row["yes_fraction"] for row in rows])
    pixel_percentiles = percentile_ranks([row["max_mean_training_pixel_accuracy"] for row in rows])
    for row, yes_rank, pixel_rank in zip(rows, yes_percentiles, pixel_percentiles):
        row["predeclared_combined_score"] = (yes_rank + pixel_rank) / 2
    valid = [row for row in rows if row["attempt_exposures"] > 0]
    feature_names = [
        "yes_fraction",
        "max_mean_training_pixel_accuracy",
        "max_min_training_pixel_accuracy",
        "max_training_pair_pass_fraction",
        "any_all_training_pass",
        "valid_candidate_count",
        "execution_ok_candidate_count",
        "distinct_code_count",
        "predeclared_combined_score",
    ]
    metrics = {}
    for feature_index, name in enumerate(feature_names):
        scores = [float(row[name]) for row in valid]
        metrics[name] = {}
        for target_index, target_name in enumerate(("ever_solved", "repeatedly_solved_within_1200s")):
            labels = [int(row[target_name]) for row in valid]
            measured = auc(scores, labels)
            metrics[name][target_name] = {
                "auc": measured,
                "permutation_p_ge": permutation_p(
                    scores, labels, measured, 20260919 + feature_index * 17 + target_index
                ),
                "positive_tasks": sum(labels),
            }
    ranked = sorted(valid, key=lambda row: (-row["predeclared_combined_score"], row["task_id"]))
    top_k = []
    for k in (5, 10, 15, 20, 25, 30):
        selected = ranked[:k]
        top_k.append({
            "k": k,
            "ever_solved": sum(row["ever_solved"] for row in selected),
            "repeated_fast": sum(row["repeatedly_solved_within_1200s"] for row in selected),
            "probe_query_solves": sum(row["query_solved_by_any_probe_candidate"] for row in selected),
            "task_ids": [row["task_id"] for row in selected],
        })
    repeated_metric = metrics["predeclared_combined_score"]["repeatedly_solved_within_1200s"]
    payload = {
        "schema": "qwen27-public30-grounded-router-k4-result-v1",
        "status": "complete_retrospective_not_deployable",
        "screen_summary": summary,
        "valid_historical_tasks": len(valid),
        "historically_unobserved_tasks": len(historically_unobserved),
        "historically_unobserved_task_ids": sorted(historically_unobserved),
        "metrics": metrics,
        "top_k_predeclared_combined": top_k,
        "tasks": rows,
        "decision": (
            "freeze_for_task_disjoint_prospective_validation"
            if repeated_metric["auc"] is not None
            and repeated_metric["auc"] >= 0.70
            and repeated_metric["permutation_p_ge"] <= 0.10
            else "do_not_promote_combined_router"
        ),
        "interpretation_constraint": (
            "Retrospective development only. Query exactness is reported but never used in the router score."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"decision": payload["decision"], "metrics": metrics["predeclared_combined_score"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
