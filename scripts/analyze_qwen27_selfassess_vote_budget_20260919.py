#!/usr/bin/env python3
"""Retrospectively test smaller vote budgets for the Qwen-27B YES/NO screen."""

from __future__ import annotations

import json
from pathlib import Path
import random
import statistics

from analyze_qwen27_public30_router_k4_20260919 import auc


ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "eval_out/qwen27_selfassess_yesno_public30_d4x4_20260919_v1/screen"
TARGETS = ROOT / "docs/experiments/qwen27_selfassess_yesno_public30_result_20260919.json"
OUTPUT = ROOT / "docs/experiments/qwen27_selfassess_vote_budget_20260919.json"


def rank_ids(values: dict[str, float]) -> list[str]:
    return sorted(values, key=lambda task_id: (-values[task_id], task_id))


def tie_randomized_top15(values: dict[str, float], targets: dict[str, dict], seed: int) -> dict:
    groups: dict[float, list[str]] = {}
    for task_id, value in values.items():
        groups.setdefault(value, []).append(task_id)
    rng = random.Random(seed)
    ever_counts = []
    fast_counts = []
    for _ in range(10000):
        ordered = []
        for value in sorted(groups, reverse=True):
            group = groups[value][:]
            rng.shuffle(group)
            ordered.extend(group)
        selected = ordered[:15]
        ever_counts.append(sum(targets[task_id]["ever_solved"] for task_id in selected))
        fast_counts.append(sum(
            targets[task_id]["repeatedly_solved_within_1200s"] for task_id in selected
        ))
    return {
        "ever_solved_mean": statistics.fmean(ever_counts),
        "ever_solved_min": min(ever_counts),
        "ever_solved_max": max(ever_counts),
        "repeated_fast_mean": statistics.fmean(fast_counts),
        "repeated_fast_min": min(fast_counts),
        "repeated_fast_max": max(fast_counts),
    }


def main() -> int:
    summary = json.loads((SCREEN / "SUMMARY.json").read_text())
    target_rows = json.loads(TARGETS.read_text())["tasks_ranked"]
    targets = {row["task_id"]: row for row in target_rows if row["attempt_exposures"] > 0}
    votes: dict[str, list[dict]] = {}
    for line in (SCREEN / "votes.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("valid") and row["task_id"] in targets:
            votes.setdefault(row["task_id"], []).append(row)
    for rows in votes.values():
        rows.sort(key=lambda row: (row["view_index"], row["sample_index"]))
    if set(votes) != set(targets) or any(len(rows) != 32 for rows in votes.values()):
        raise RuntimeError("expected 32 valid votes for every historically observed task")
    full_fraction = {
        task_id: sum(row["vote"] == "YES" for row in rows) / len(rows)
        for task_id, rows in votes.items()
    }
    full_top15 = set(rank_ids(full_fraction)[:15])
    four_vote_by_view = []
    for view_index in range(8):
        fractions = {
            task_id: sum(row["vote"] == "YES" for row in rows
                         if row["view_index"] == view_index) / 4
            for task_id, rows in votes.items()
        }
        ordered = rank_ids(fractions)
        scores = [fractions[task_id] for task_id in ordered]
        top15 = ordered[:15]
        four_vote_by_view.append({
            "view_index": view_index,
            "view": next(row["view"] for row in votes[ordered[0]]
                         if row["view_index"] == view_index),
            "ever_solved_auc": auc(
                scores, [int(targets[task_id]["ever_solved"]) for task_id in ordered]
            ),
            "repeated_fast_auc": auc(
                scores,
                [int(targets[task_id]["repeatedly_solved_within_1200s"])
                 for task_id in ordered],
            ),
            "top15_ever_solved": sum(targets[task_id]["ever_solved"] for task_id in top15),
            "top15_repeated_fast": sum(
                targets[task_id]["repeatedly_solved_within_1200s"] for task_id in top15
            ),
            "top15_overlap_with_full": len(set(top15) & full_top15),
            "top15_tie_randomized": tie_randomized_top15(
                fractions, targets, 2026091900 + view_index
            ),
        })
    payload_rows = []
    for budget in (4, 8, 12, 16, 24, 32):
        fractions = {
            task_id: sum(row["vote"] == "YES" for row in rows[:budget]) / budget
            for task_id, rows in votes.items()
        }
        ordered = rank_ids(fractions)
        labels_ever = [int(targets[task_id]["ever_solved"]) for task_id in ordered]
        labels_fast = [int(targets[task_id]["repeatedly_solved_within_1200s"])
                       for task_id in ordered]
        scores = [fractions[task_id] for task_id in ordered]
        top15 = ordered[:15]
        payload_rows.append({
            "votes_per_task": budget,
            "views_per_task": budget / 4,
            "request_count_for_30_tasks": budget * 30,
            "linear_wall_seconds_projection_from_32_vote_run": summary["wall_seconds"] * budget / 32,
            "linear_prompt_tokens_projection_from_32_vote_run": summary["prompt_tokens"] * budget / 32,
            "ever_solved_auc": auc(scores, labels_ever),
            "repeated_fast_auc": auc(scores, labels_fast),
            "top15_ever_solved": sum(targets[task_id]["ever_solved"] for task_id in top15),
            "top15_repeated_fast": sum(
                targets[task_id]["repeatedly_solved_within_1200s"] for task_id in top15
            ),
            "top15_overlap_with_full": len(set(top15) & full_top15),
            "top15_tie_randomized": tie_randomized_top15(
                fractions, targets, 2026092000 + budget
            ),
            "top15_task_ids": top15,
        })
    payload = {
        "schema": "qwen27-selfassess-vote-budget-retrospective-v1",
        "status": "complete_retrospective",
        "historically_observed_tasks": len(targets),
        "full_screen_wall_seconds": summary["wall_seconds"],
        "full_screen_prompt_tokens": summary["prompt_tokens"],
        "budgets": payload_rows,
        "four_vote_by_view": four_vote_by_view,
        "interpretation_constraint": (
            "Development-only deterministic prefixes of one 32-vote run. Runtime and token figures "
            "are linear projections, not measured smaller runs. Freeze a budget before prospective use."
        ),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps(payload_rows, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
