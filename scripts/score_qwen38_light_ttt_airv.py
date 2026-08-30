#!/usr/bin/env python3
"""Offline scorer for a completed challenges-only Qwen3.8 TTT/AIRV run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _grid_key(value: Any) -> tuple[tuple[int, ...], ...] | None:
    if not isinstance(value, list) or not value:
        return None
    try:
        key = tuple(tuple(int(cell) for cell in row) for row in value)
    except (TypeError, ValueError):
        return None
    if not key or any(not row or len(row) != len(key[0]) for row in key):
        return None
    if any(cell < 0 or cell > 9 for row in key for cell in row):
        return None
    return key


def _score_arm(
    arm: dict[str, Any],
    task_ids: list[str],
    solutions: dict[str, Any],
    training_seconds: float,
) -> dict[str, Any]:
    consensus = arm.get("consensus") or {}
    top1 = 0.0
    top2 = 0.0
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    query_hits_top1 = 0
    query_hits_top2 = 0
    for task_id in task_ids:
        gold = solutions.get(task_id)
        row = consensus.get(task_id) or {}
        if not isinstance(gold, list) or not gold:
            raise ValueError(f"missing solutions for {task_id}")
        attempt_1 = row.get("attempt_1")
        attempt_2 = row.get("attempt_2")
        first_hits = []
        second_hits = []
        for index, target in enumerate(gold):
            target_key = _grid_key(target)
            first = (
                isinstance(attempt_1, list)
                and index < len(attempt_1)
                and _grid_key(attempt_1[index]) == target_key
            )
            second = first or (
                isinstance(attempt_2, list)
                and index < len(attempt_2)
                and _grid_key(attempt_2[index]) == target_key
            )
            first_hits.append(first)
            second_hits.append(second)
        top1 += sum(first_hits) / len(gold)
        top2 += sum(second_hits) / len(gold)
        query_hits_top1 += sum(first_hits)
        query_hits_top2 += sum(second_hits)
        if all(first_hits):
            exact_top1.append(task_id)
        if all(second_hits):
            exact_top2.append(task_id)
    inference_seconds = float(arm.get("elapsed_seconds", 0.0) or 0.0)
    selection_seconds = inference_seconds + training_seconds
    return {
        "task_count": len(task_ids),
        "official_top1": top1,
        "official_top2": top2,
        "strict_top1": float(len(exact_top1)),
        "strict_top2": float(len(exact_top2)),
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "query_hits_top1": query_hits_top1,
        "query_hits_top2": query_hits_top2,
        "parsed_rows": int(arm.get("parsed_rows", 0)),
        "capped_rows": int(arm.get("capped_rows", 0)),
        "generated_tokens": int(arm.get("generated_tokens", 0)),
        "inference_seconds": inference_seconds,
        "training_seconds": training_seconds,
        "selection_seconds": selection_seconds,
        "official_top2_points_per_hour": top2 * 3600 / selection_seconds if selection_seconds > 0 else 0.0,
        "strict_top2_solves_per_hour": len(exact_top2) * 3600 / selection_seconds if selection_seconds > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run = json.loads(args.run.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    solutions = json.loads(args.solutions.read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise ValueError("generator run is not complete")
    if protocol.get("query_labels_used_for_training") is not False:
        raise ValueError("protocol is not label-safe")
    if protocol.get("solution_file_argument_supported") is not False:
        raise ValueError("generator accepted a solution-file argument")
    task_ids = [str(value) for value in protocol.get("task_ids") or []]
    arms = run.get("arms") or {}
    if set(arms) != {"base_airv4", "ttt1_airv4"}:
        raise ValueError("expected exactly the base and one-update arms")
    training_seconds = float((run.get("training") or {}).get("elapsed_seconds", 0.0) or 0.0)
    base = _score_arm(arms["base_airv4"], task_ids, solutions, 0.0)
    ttt1 = _score_arm(arms["ttt1_airv4"], task_ids, solutions, training_seconds)
    gained = sorted(set(ttt1["exact_top2_task_ids"]) - set(base["exact_top2_task_ids"]))
    lost = sorted(set(base["exact_top2_task_ids"]) - set(ttt1["exact_top2_task_ids"]))
    agreement_gain = sum(
        bool((arms["ttt1_airv4"]["consensus"].get(task_id) or {}).get("accepted"))
        for task_id in task_ids
    ) - sum(
        bool((arms["base_airv4"]["consensus"].get(task_id) or {}).get("accepted"))
        for task_id in task_ids
    )
    promote = (
        (ttt1["official_top2"] > base["official_top2"] or bool(gained))
        and not lost
        and ttt1["selection_seconds"] * 15 / len(task_ids) <= 2700
        and ttt1["official_top2_points_per_hour"] >= 1.1 * base["official_top2_points_per_hour"]
    )
    report = {
        "status": "passed",
        "query_labels_used_for_training": False,
        "base_airv4": base,
        "ttt1_airv4": ttt1,
        "delta_official_top1": ttt1["official_top1"] - base["official_top1"],
        "delta_official_top2": ttt1["official_top2"] - base["official_top2"],
        "delta_agreement_tasks": agreement_gain,
        "gained_exact_top2_task_ids": gained,
        "lost_exact_top2_task_ids": lost,
        "projected_ttt1_seconds_for_15_tasks": ttt1["selection_seconds"] * 15 / len(task_ids),
        "promote_to_ttt3": promote,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
