#!/usr/bin/env python3
"""Select source-budgeted W512 candidate ensembles on dev and audit confirmation."""

from __future__ import annotations

import argparse
import hashlib
import itertools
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


def source_names(candidate: dict[str, Any]) -> set[str]:
    return {str(origin["source"]) for origin in candidate["origins"]}


def score_subset(
    *,
    bank: dict[str, Any],
    rankings: dict[str, Any],
    solutions: dict[str, Any],
    formula: str,
    primary_source: str,
    extra_sources: tuple[str, ...],
    panels: dict[str, list[str]],
) -> dict[str, Any]:
    allowed = {primary_source, *extra_sources}
    task_rows: dict[str, tuple[int, int]] = {}
    oracle_rows: dict[str, tuple[int, int]] = {}
    eligible_hashes: set[str] = set()
    selected_second_hashes: set[str] = set()
    for task_id in bank["task_ids"]:
        hits = 0
        oracle_hits = 0
        count = 0
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = bank_query["candidates"]
            by_hash = {candidate["candidate_sha256"]: candidate for candidate in candidates}
            primary_candidate = next(
                (
                    candidate
                    for candidate in candidates
                    if primary_source in source_names(candidate)
                ),
                None,
            )
            primary_grid = (
                primary_candidate["grid"] if primary_candidate else bank_query["input"]
            )
            order = rankings["tasks"][task_id][query_index]["formulas"][formula]
            if set(order) != set(by_hash) or len(order) != len(by_hash):
                raise ValueError(f"candidate-order mismatch: {task_id}/{query_index}")
            eligible = [
                candidate_hash
                for candidate_hash in order
                if source_names(by_hash[candidate_hash]) & allowed
            ]
            eligible_hashes.update(eligible)
            second_hash = next(
                (
                    candidate_hash
                    for candidate_hash in eligible
                    if by_hash[candidate_hash]["grid"] != primary_grid
                ),
                None,
            )
            if second_hash is not None:
                selected_second_hashes.add(second_hash)
            second_grid = by_hash[second_hash]["grid"] if second_hash else primary_grid
            gold = solutions[task_id][query_index]
            hits += int(primary_grid == gold or second_grid == gold)
            oracle_hits += int(
                any(by_hash[candidate_hash]["grid"] == gold for candidate_hash in eligible)
            )
            count += 1
        task_rows[task_id] = (hits, count)
        oracle_rows[task_id] = (oracle_hits, count)
    return {
        "extra_sources": list(extra_sources),
        "extra_source_count": len(extra_sources),
        "eligible_candidate_count": len(eligible_hashes),
        "selected_second_candidate_count": len(selected_second_hashes),
        "panels": {
            panel_name: {
                "hybrid_top2": metric([task_rows[task_id] for task_id in task_ids]),
                "candidate_oracle": metric(
                    [oracle_rows[task_id] for task_id in task_ids]
                ),
            }
            for panel_name, task_ids in panels.items()
        },
    }


def selection_key(row: dict[str, Any]) -> tuple[float, int, int]:
    score = row["panels"]["dev15"]["hybrid_top2"]
    return (
        float(score["official_points"]),
        int(score["fully_solved_tasks"]),
        int(score["query_hits"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    bank = load(args.candidate_bank)
    rankings = load(args.rankings)
    receipt = load(args.receipt)
    split = load(args.split)
    solutions = load(args.solutions)
    inputs = plan["inputs"]
    for path, key in (
        (args.candidate_bank, "candidate_bank_sha256"),
        (args.rankings, "rankings_sha256"),
        (args.receipt, "receipt_sha256"),
        (args.split, "split_sha256"),
    ):
        if sha256(path) != inputs[key]:
            raise ValueError(f"{key} mismatch")
    if receipt["rankings_sha256"] != sha256(args.rankings):
        raise ValueError("ranking receipt mismatch")
    if receipt["selection_used_solution_labels"] is not False:
        raise ValueError("rankings were not frozen label-free")
    if bank["selection_used_solution_labels"] is not False:
        raise ValueError("candidate bank was not frozen label-free")
    if bank["solutions_present"] is not False:
        raise ValueError("candidate bank contains solutions")
    if rankings["selection_used_solution_labels"] is not False:
        raise ValueError("rankings used solution labels")

    formula = plan["selection"]["formula"]
    if formula not in rankings["formula_order"]:
        raise ValueError("formula not present in frozen rankings")
    primary_source = plan["selection"]["primary_source"]
    all_sources = [str(source["name"]) for source in bank["sources"]]
    if primary_source not in all_sources:
        raise ValueError("primary source missing from bank")
    extras = sorted(source for source in all_sources if source != primary_source)
    if extras != sorted(plan["selection"]["eligible_extra_sources"]):
        raise ValueError("eligible source set drift")
    max_extra = int(plan["selection"]["max_extra_sources"])
    panels = {
        "dev15": [str(value) for value in split["dev_task_ids"]],
        "confirm15": [str(value) for value in split["confirm_task_ids"]],
    }
    panels["full30"] = panels["dev15"] + panels["confirm15"]

    by_budget: dict[str, Any] = {}
    total_subsets = 0
    for budget in range(max_extra + 1):
        rows = []
        for subset in itertools.combinations(extras, budget):
            rows.append(
                score_subset(
                    bank=bank,
                    rankings=rankings,
                    solutions=solutions,
                    formula=formula,
                    primary_source=primary_source,
                    extra_sources=subset,
                    panels=panels,
                )
            )
        rows.sort(key=lambda row: tuple(row["extra_sources"]))
        total_subsets += len(rows)
        selected = max(rows, key=selection_key)
        by_budget[str(budget)] = {
            "subset_count": len(rows),
            "selected_on_dev15": selected,
            "top_dev15": sorted(rows, key=selection_key, reverse=True)[
                : int(plan["reporting"]["top_rows_per_budget"])
            ],
        }

    payload = {
        "format_version": 1,
        "protocol": "w512-source-budget-frontier-dev-select-confirm-audit-v1",
        "plan_sha256": sha256(args.plan),
        "rankings_frozen_before_frontier_scoring": True,
        "selection_formula": formula,
        "selection_panel": "dev15",
        "confirmation_labels_used_for_selection": False,
        "primary_source": primary_source,
        "eligible_extra_sources": extras,
        "total_subsets_scored": total_subsets,
        "by_budget": by_budget,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
