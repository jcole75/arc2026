#!/usr/bin/env python3
"""Score frozen task-consistent W512 source rankings, selecting on dev15 only."""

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


def metric(rows: list[tuple[int, int]]) -> dict[str, float | int]:
    points = sum(hits / count for hits, count in rows)
    return {
        "official_points": points,
        "official_task_macro": points / len(rows),
        "fully_solved_tasks": sum(hits == count for hits, count in rows),
        "query_hits": sum(hits for hits, _ in rows),
        "task_count": len(rows),
        "query_count": sum(count for _, count in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    rankings = load(args.rankings)
    receipt = load(args.receipt)
    bank = load(args.candidate_bank)
    split = load(args.split)
    solutions = load(args.solutions)
    contract = plan["ranking_input"]
    if receipt["status"] != "task_consistent_rankings_frozen_without_query_labels":
        raise ValueError("rankings lack the label-free freeze receipt")
    if receipt["selection_used_solution_labels"] is not False:
        raise ValueError("rankings used solution labels")
    if sha256(args.plan) != receipt["plan_sha256"]:
        raise ValueError("plan receipt mismatch")
    if sha256(args.rankings) != receipt["rankings_sha256"]:
        raise ValueError("ranking receipt mismatch")
    if sha256(args.candidate_bank) != contract["candidate_bank_sha256"]:
        raise ValueError("candidate-bank mismatch")
    if sha256(args.split) != contract["paired_split_sha256"]:
        raise ValueError("split mismatch")
    if sha256(args.solutions) != plan["scoring"]["solution_sha256"]:
        raise ValueError("solution mismatch")
    if bank["solutions_present"] is not False or bank["selection_used_solution_labels"] is not False:
        raise ValueError("candidate bank is not label safe")

    primary_source = plan["selection"]["primary_source"]
    formula_order = rankings["formula_order"]
    metric_names = ("primary_top1", "source_hybrid_top2", "candidate_oracle")
    per_formula = {
        formula: {
            task_id: {name: (0, 0) for name in metric_names}
            for task_id in bank["task_ids"]
        }
        for formula in formula_order
    }

    for task_id in bank["task_ids"]:
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = {
                candidate["candidate_sha256"]: candidate
                for candidate in bank_query["candidates"]
            }
            primary = next(
                (
                    candidate["grid"]
                    for candidate in candidates.values()
                    if any(
                        origin["source"] == primary_source
                        for origin in candidate["origins"]
                    )
                ),
                bank_query["input"],
            )
            gold = solutions[task_id][query_index]
            for formula in formula_order:
                order = rankings["tasks"][task_id][query_index]["formulas"][formula]
                if set(order) != set(candidates) or len(order) != len(candidates):
                    raise ValueError(
                        f"candidate order mismatch: {task_id}/{query_index}/{formula}"
                    )
                selected_second = candidates[order[0]]["grid"]
                checks = {
                    "primary_top1": primary == gold,
                    "source_hybrid_top2": primary == gold or selected_second == gold,
                    "candidate_oracle": any(
                        candidate["grid"] == gold for candidate in candidates.values()
                    ),
                }
                for name, correct in checks.items():
                    hits, count = per_formula[formula][task_id][name]
                    per_formula[formula][task_id][name] = (
                        hits + int(correct),
                        count + 1,
                    )

    panels = {
        "dev15": split["dev_task_ids"],
        "confirm15": split["confirm_task_ids"],
        "full30": split["dev_task_ids"] + split["confirm_task_ids"],
    }
    results = {
        formula: {
            panel_name: {
                name: metric(
                    [per_formula[formula][task_id][name] for task_id in task_ids]
                )
                for name in metric_names
            }
            for panel_name, task_ids in panels.items()
        }
        for formula in formula_order
    }

    def dev_key(formula: str) -> tuple[float, int, int, int]:
        row = results[formula]["dev15"]["source_hybrid_top2"]
        return (
            float(row["official_points"]),
            int(row["fully_solved_tasks"]),
            int(row["query_hits"]),
            -formula_order.index(formula),
        )

    selected = max(formula_order, key=dev_key)
    payload = {
        "format_version": 1,
        "protocol": "w512-task-consistent-source-dev15-gate-v1",
        "rankings_frozen_before_solution_access": True,
        "confirmation_labels_used_for_selection": False,
        "plan_sha256": sha256(args.plan),
        "rankings_sha256": sha256(args.rankings),
        "solution_sha256": sha256(args.solutions),
        "selected_formula": selected,
        "selected_dev15": results[selected]["dev15"],
        "selected_confirmation": results[selected]["confirm15"],
        "selected_full30": results[selected]["full30"],
        "formulas": results,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "selected_formula": selected,
                "dev15": results[selected]["dev15"]["source_hybrid_top2"],
                "confirm15": results[selected]["confirm15"]["source_hybrid_top2"],
                "full30": results[selected]["full30"]["source_hybrid_top2"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
