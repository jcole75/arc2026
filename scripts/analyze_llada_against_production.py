#!/usr/bin/env python3
"""Score LLaDA alone and its candidate-bank upper bound over production."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def shape(grid: Any) -> list[int] | None:
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) for row in grid):
        return None
    widths = {len(row) for row in grid}
    if len(widths) != 1 or not widths or next(iter(widths)) == 0:
        return None
    return [len(grid), next(iter(widths))]


def row_hits(row: dict[str, Any], gold: Any) -> tuple[bool, bool]:
    top1 = row.get("attempt_1") == gold
    return top1, top1 or row.get("attempt_2") == gold


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llada-submission", type=Path, required=True)
    parser.add_argument("--production-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    llada = load(args.llada_submission)
    solutions = load(args.solutions)
    plan = load(args.plan)
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    totals = {
        "production_top2_points": 0.0,
        "llada_top1_points": 0.0,
        "llada_top2_points": 0.0,
        "candidate_bank_union_points": 0.0,
        "production_query_hits": 0,
        "llada_top1_query_hits": 0,
        "llada_top2_query_hits": 0,
        "candidate_bank_union_query_hits": 0,
        "llada_shape_correct_attempt1": 0,
        "llada_shape_correct_either": 0,
        "query_count": 0,
    }
    rows = []
    production_exact: list[str] = []
    llada_exact: list[str] = []
    union_exact: list[str] = []
    new_exact: list[str] = []
    unique_llada_hit_keys: list[str] = []

    for task_id in task_ids:
        production_file = args.production_root / task_id / "submission.json"
        production = load(production_file)[task_id]
        predicted = llada[task_id]
        gold_rows = solutions[task_id]
        if len(production) != len(gold_rows) or len(predicted) != len(gold_rows):
            raise SystemExit(f"query-count drift for {task_id}")
        production_hits = []
        llada_top1_hits = []
        llada_top2_hits = []
        union_hits = []
        shape1_hits = []
        shape2_hits = []
        for index, (primary_row, llada_row, gold) in enumerate(
            zip(production, predicted, gold_rows, strict=True)
        ):
            _, primary_top2 = row_hits(primary_row, gold)
            llada_top1, llada_top2 = row_hits(llada_row, gold)
            union = primary_top2 or llada_top2
            production_hits.append(primary_top2)
            llada_top1_hits.append(llada_top1)
            llada_top2_hits.append(llada_top2)
            union_hits.append(union)
            gold_shape = shape(gold)
            shape1 = shape(llada_row.get("attempt_1")) == gold_shape
            shape2 = shape(llada_row.get("attempt_2")) == gold_shape
            shape1_hits.append(shape1)
            shape2_hits.append(shape1 or shape2)
            if llada_top2 and not primary_top2:
                unique_llada_hit_keys.append(f"{task_id}_{index}")

        query_count = len(gold_rows)
        production_points = sum(production_hits) / query_count
        llada_top1_points = sum(llada_top1_hits) / query_count
        llada_top2_points = sum(llada_top2_hits) / query_count
        union_points = sum(union_hits) / query_count
        totals["production_top2_points"] += production_points
        totals["llada_top1_points"] += llada_top1_points
        totals["llada_top2_points"] += llada_top2_points
        totals["candidate_bank_union_points"] += union_points
        totals["production_query_hits"] += sum(production_hits)
        totals["llada_top1_query_hits"] += sum(llada_top1_hits)
        totals["llada_top2_query_hits"] += sum(llada_top2_hits)
        totals["candidate_bank_union_query_hits"] += sum(union_hits)
        totals["llada_shape_correct_attempt1"] += sum(shape1_hits)
        totals["llada_shape_correct_either"] += sum(shape2_hits)
        totals["query_count"] += query_count
        if all(production_hits):
            production_exact.append(task_id)
        if all(llada_top2_hits):
            llada_exact.append(task_id)
        if all(union_hits):
            union_exact.append(task_id)
            if not all(production_hits):
                new_exact.append(task_id)
        rows.append(
            {
                "task_id": task_id,
                "query_count": query_count,
                "production_top2_points": production_points,
                "llada_top1_points": llada_top1_points,
                "llada_top2_points": llada_top2_points,
                "candidate_bank_union_points": union_points,
                "union_delta": union_points - production_points,
                "llada_shape_correct_attempt1": sum(shape1_hits),
                "llada_shape_correct_either": sum(shape2_hits),
            }
        )

    totals.update(
        {
            "production_exact_tasks": production_exact,
            "llada_exact_tasks": llada_exact,
            "candidate_bank_union_exact_tasks": union_exact,
            "new_union_exact_tasks": new_exact,
            "unique_llada_hit_keys": unique_llada_hit_keys,
            "official_union_delta": totals["candidate_bank_union_points"]
            - totals["production_top2_points"],
            "candidate_bank_is_oracle_upper_bound": True,
            "query_labels_used_for_generation": False,
            "task_count": len(task_ids),
            "tasks": rows,
        }
    )
    args.output.write_text(json.dumps(totals, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "production": totals["production_top2_points"],
                "llada": totals["llada_top2_points"],
                "union_upper_bound": totals["candidate_bank_union_points"],
                "delta": totals["official_union_delta"],
                "new_exact": new_exact,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
