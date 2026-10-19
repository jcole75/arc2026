#!/usr/bin/env python3
"""Posthoc foreground/change-aware analysis of the completed k=4 router probe."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics

from analyze_qwen27_public30_router_k4_20260919 import auc, percentile_ranks, permutation_p


ROOT = Path(__file__).resolve().parents[1]
SEARCH = ROOT / "eval_out/qwen27_public30_router_k4_20260919_v2/search"
CHALLENGES = ROOT / "eval_out/qwen27_public30_router_k4_20260919_v2/challenges.json"
HISTORICAL = ROOT / "docs/experiments/qwen27_selfassess_yesno_public30_result_20260919.json"
OUTPUT = ROOT / "docs/experiments/qwen27_public30_router_structural_features_20260919.json"


def same_shape(left: list[list[int]], right: list[list[int]]) -> bool:
    return (len(left) == len(right)
            and all(len(a) == len(b) for a, b in zip(left, right)))


def flatten(grid: list[list[int]]) -> list[int]:
    return [value for row in grid for value in row]


def candidate_features(task: dict, predictions: list) -> dict[str, float]:
    shape_matches = 0
    balanced_color = []
    nonmodal = []
    changed = []
    change_f1 = []
    for pair, predicted in zip(task["train"], predictions):
        expected = pair["output"]
        source = pair["input"]
        if not isinstance(predicted, list) or not same_shape(predicted, expected):
            continue
        shape_matches += 1
        target = flatten(expected)
        guess = flatten(predicted)
        for color in sorted(set(target)):
            positions = [index for index, value in enumerate(target) if value == color]
            balanced_color.append(sum(guess[index] == color for index in positions) / len(positions))
        background = Counter(target).most_common(1)[0][0]
        foreground_positions = [index for index, value in enumerate(target) if value != background]
        if foreground_positions:
            nonmodal.append(sum(guess[index] == target[index] for index in foreground_positions)
                            / len(foreground_positions))
        if same_shape(source, expected):
            original = flatten(source)
            changed_positions = [index for index, value in enumerate(target)
                                 if value != original[index]]
            if changed_positions:
                changed.append(sum(guess[index] == target[index] for index in changed_positions)
                               / len(changed_positions))
            expected_mask = {index for index, value in enumerate(target) if value != original[index]}
            predicted_mask = {index for index, value in enumerate(guess) if value != original[index]}
            if expected_mask or predicted_mask:
                overlap = len(expected_mask & predicted_mask)
                precision = overlap / len(predicted_mask) if predicted_mask else 0.0
                recall = overlap / len(expected_mask) if expected_mask else 0.0
                change_f1.append(2 * precision * recall / (precision + recall)
                                 if precision + recall else 0.0)
    pair_count = len(task["train"])
    return {
        "shape_match_fraction": shape_matches / pair_count if pair_count else 0.0,
        "balanced_target_color_accuracy": statistics.fmean(balanced_color) if balanced_color else 0.0,
        "nonmodal_target_accuracy": statistics.fmean(nonmodal) if nonmodal else 0.0,
        "changed_cell_accuracy": statistics.fmean(changed) if changed else 0.0,
        "change_mask_f1": statistics.fmean(change_f1) if change_f1 else 0.0,
    }


def main() -> int:
    challenges = json.loads(CHALLENGES.read_text())
    historical = json.loads(HISTORICAL.read_text())
    targets = {row["task_id"]: row for row in historical["tasks_ranked"]}
    attempts: dict[str, list[dict]] = {}
    for line in (SEARCH / "scored_attempts.jsonl").read_text().splitlines():
        row = json.loads(line)
        attempts.setdefault(row["task_id"], []).append(row)
    feature_names = (
        "shape_match_fraction",
        "balanced_target_color_accuracy",
        "nonmodal_target_accuracy",
        "changed_cell_accuracy",
        "change_mask_f1",
    )
    rows = []
    for task_id in sorted(set(targets) & set(attempts)):
        per_candidate = []
        for attempt in attempts[task_id]:
            verification = ((attempt.get("normalized") or {}).get("verification") or {})
            per_candidate.append(candidate_features(
                challenges[task_id], verification.get("train_pair_predictions") or []
            ))
        target = targets[task_id]
        rows.append({
            "task_id": task_id,
            "attempt_exposures": target["attempt_exposures"],
            "yes_fraction": float(target["yes_fraction"]),
            "ever_solved": bool(target["ever_solved"]),
            "repeatedly_solved_within_1200s": bool(target["repeatedly_solved_within_1200s"]),
            **{f"max_{name}": max(candidate[name] for candidate in per_candidate)
               for name in feature_names},
        })
    valid = [row for row in rows if row["attempt_exposures"] > 0]
    yes_ranks = percentile_ranks([row["yes_fraction"] for row in valid])
    changed_ranks = percentile_ranks([row["max_changed_cell_accuracy"] for row in valid])
    for row, yes_rank, changed_rank in zip(valid, yes_ranks, changed_ranks):
        row["posthoc_yes_changed_equal_rank"] = (yes_rank + changed_rank) / 2
    metrics = {}
    metric_names = [*(f"max_{name}" for name in feature_names),
                    "yes_fraction", "posthoc_yes_changed_equal_rank"]
    for feature_index, name in enumerate(metric_names):
        scores = [float(row[name]) for row in valid]
        metrics[name] = {}
        for target_index, target_name in enumerate(
            ("ever_solved", "repeatedly_solved_within_1200s")
        ):
            labels = [int(row[target_name]) for row in valid]
            measured = auc(scores, labels)
            metrics[name][target_name] = {
                "auc": measured,
                "permutation_p_ge": permutation_p(
                    scores, labels, measured, 2026091900 + feature_index * 17 + target_index
                ),
                "positive_tasks": sum(labels),
            }
    ranked_yes = sorted(valid, key=lambda row: (-row["yes_fraction"], row["task_id"]))
    total_ever = sum(row["ever_solved"] for row in valid)
    total_repeated = sum(row["repeatedly_solved_within_1200s"] for row in valid)
    yes_top_k = []
    for k in (5, 10, 15, 20, len(ranked_yes)):
        selected = ranked_yes[:k]
        ever = sum(row["ever_solved"] for row in selected)
        repeated = sum(row["repeatedly_solved_within_1200s"] for row in selected)
        yes_top_k.append({
            "k": k,
            "ever_solved": ever,
            "ever_solved_precision": ever / k,
            "ever_solved_recall": ever / total_ever if total_ever else None,
            "repeated_fast": repeated,
            "repeated_fast_recall": repeated / total_repeated if total_repeated else None,
            "task_ids": [row["task_id"] for row in selected],
        })
    payload = {
        "schema": "qwen27-public30-router-structural-features-posthoc-v1",
        "status": "complete_posthoc_exploratory",
        "task_count": len(valid),
        "samples_per_task": 4,
        "metrics": metrics,
        "base_rates": {
            "ever_solved": total_ever / len(valid),
            "repeated_fast": total_repeated / len(valid),
        },
        "yes_fraction_top_k": yes_top_k,
        "tasks": rows,
        "decision_constraint": (
            "Exploratory analysis on historical outcomes. No feature is promoted without a frozen "
            "task-disjoint prospective validation. Query labels were not used as features."
        ),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
