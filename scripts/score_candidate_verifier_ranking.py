#!/usr/bin/env python3
"""Independently score a frozen reverse-reconstruction ranking."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def score(submission: dict[str, list[dict[str, Any]]], solutions: dict, task_ids: list[str]) -> dict:
    points1 = points2 = 0.0
    query1 = query2 = 0
    exact1: list[str] = []
    exact2: list[str] = []
    task_rows = []
    for task_id in task_ids:
        predicted = submission[task_id]
        gold = solutions[task_id]
        if len(predicted) != len(gold):
            raise ValueError(f"query count drift for {task_id}")
        hits1 = [row["attempt_1"] == answer for row, answer in zip(predicted, gold, strict=True)]
        hits2 = [
            first or row["attempt_2"] == answer
            for row, answer, first in zip(predicted, gold, hits1, strict=True)
        ]
        point1 = sum(hits1) / len(hits1)
        point2 = sum(hits2) / len(hits2)
        points1 += point1
        points2 += point2
        query1 += sum(hits1)
        query2 += sum(hits2)
        if all(hits1):
            exact1.append(task_id)
        if all(hits2):
            exact2.append(task_id)
        task_rows.append(
            {
                "task_id": task_id,
                "top1_points": point1,
                "top2_points": point2,
                "query_top1": sum(hits1),
                "query_top2": sum(hits2),
            }
        )
    return {
        "official_top1_points": points1,
        "official_top2_points": points2,
        "official_task_macro_top1": points1 / len(task_ids),
        "official_task_macro_top2": points2 / len(task_ids),
        "query_top1": query1,
        "query_top2": query2,
        "query_count": sum(len(solutions[task_id]) for task_id in task_ids),
        "fully_solved_tasks_top1": len(exact1),
        "fully_solved_tasks_top2": len(exact2),
        "exact_top1_task_ids": exact1,
        "exact_top2_task_ids": exact2,
        "tasks": task_rows,
    }


def source_submission(bank: dict[str, Any], source_name: str) -> dict[str, list[dict[str, Any]]]:
    submission = {}
    for task_id in bank["task_ids"]:
        rows = []
        for query in bank["tasks"][task_id]:
            choices: dict[str, Any] = {}
            for candidate in query["candidates"]:
                for origin in candidate["origins"]:
                    if origin["source"] == source_name:
                        choices[origin["attempt"]] = candidate["grid"]
            first = choices.get("attempt_1") or choices.get("attempt_2")
            if first is None:
                # The bank intentionally excludes invalid/placeholder candidates.
                # Preserve that source's missing coverage as an always-wrong empty
                # grid instead of silently borrowing another source's candidate.
                first = []
            rows.append(
                {
                    "attempt_1": first,
                    "attempt_2": choices.get("attempt_2", first),
                }
            )
        submission[task_id] = rows
    return submission


def source_coverage(bank: dict[str, Any], source_name: str) -> dict[str, int]:
    covered = 0
    total = 0
    for task_id in bank["task_ids"]:
        for query in bank["tasks"][task_id]:
            total += 1
            if any(
                origin["source"] == source_name
                for candidate in query["candidates"]
                for origin in candidate["origins"]
            ):
                covered += 1
    return {
        "candidate_queries": covered,
        "missing_candidate_queries": total - covered,
        "query_count": total,
    }


def oracle_submission(bank: dict[str, Any], solutions: dict) -> dict[str, list[dict[str, Any]]]:
    submission = {}
    for task_id in bank["task_ids"]:
        rows = []
        for query, gold in zip(bank["tasks"][task_id], solutions[task_id], strict=True):
            grids = [candidate["grid"] for candidate in query["candidates"]]
            correct = next((grid for grid in grids if grid == gold), grids[0])
            rows.append({"attempt_1": correct, "attempt_2": correct})
        submission[task_id] = rows
    return submission


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-key", default="dev_task_ids")
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    receipt = load(args.receipt)
    submission = load(args.submission)
    details = load(args.details)
    bank = load(args.candidate_bank)
    panel = load(args.panel)
    solutions = load(args.solutions)
    task_ids = [str(value) for value in panel[args.panel_key]]
    if task_ids != bank["task_ids"] or task_ids != details["task_ids"]:
        raise ValueError("panel ordering differs across frozen artifacts")
    required_receipt = {
        "status": "ranking_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "candidate_bank_sha256": sha256(args.candidate_bank),
        "ranked_submission_sha256": sha256(args.submission),
        "ranking_details_sha256": sha256(args.details),
    }
    for key, expected in required_receipt.items():
        if receipt.get(key) != expected:
            raise ValueError(f"ranking receipt mismatch for {key}")

    selected = score(submission, solutions, task_ids)
    source_scores = {}
    for source in bank["sources"]:
        name = source["name"]
        source_scores[name] = {
            **score(source_submission(bank, name), solutions, task_ids),
            **source_coverage(bank, name),
        }
    oracle = score(oracle_submission(bank, solutions), solutions, task_ids)

    discriminating = selected_correct = 0
    reciprocal_rank_sum = 0.0
    for task_id in task_ids:
        for query, gold in zip(details["tasks"][task_id], solutions[task_id], strict=True):
            correctness = [candidate["grid"] == gold for candidate in query["ranking"]]
            if any(correctness) and not all(correctness):
                discriminating += 1
                selected_correct += int(correctness[0])
                reciprocal_rank_sum += 1.0 / (correctness.index(True) + 1)

    payload = {
        "format_version": 1,
        "protocol": "candidate-input-reconstruction-independent-score-v1",
        "ranking_frozen_before_solution_access": True,
        "selection_used_solution_labels": False,
        "task_ids": task_ids,
        "selected": selected,
        "source_controls": source_scores,
        "candidate_bank_oracle": oracle,
        "ranking_diagnostics": {
            "discriminating_queries": discriminating,
            "top1_correct_on_discriminating_queries": selected_correct,
            "top1_selection_accuracy": (
                selected_correct / discriminating if discriminating else None
            ),
            "mean_reciprocal_rank_of_first_correct": (
                reciprocal_rank_sum / discriminating if discriminating else None
            ),
        },
        "artifact_sha256": {
            "receipt": sha256(args.receipt),
            "submission": sha256(args.submission),
            "details": sha256(args.details),
            "candidate_bank": sha256(args.candidate_bank),
            "panel": sha256(args.panel),
        },
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"verifier official top1={selected['official_top1_points']:.3f}/{len(task_ids)} "
        f"top2={selected['official_top2_points']:.3f}/{len(task_ids)}; "
        f"oracle={oracle['official_top2_points']:.3f}/{len(task_ids)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
