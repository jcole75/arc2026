#!/usr/bin/env python3
"""Freeze label-free switches between per-query and task-consistent W512 ranks."""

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


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--per-query-rankings", type=Path, required=True)
    parser.add_argument("--task-rankings", type=Path, required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    per_query = load(args.per_query_rankings)
    task = load(args.task_rankings)
    bank = load(args.candidate_bank)
    frozen = plan["ranking_input"]
    checks = {
        args.per_query_rankings: frozen["per_query_rankings_sha256"],
        args.task_rankings: frozen["task_rankings_sha256"],
        args.candidate_bank: frozen["candidate_bank_sha256"],
    }
    for path, expected in checks.items():
        if sha256(path) != expected:
            raise ValueError(f"frozen input hash mismatch: {path}")
    for document in (per_query, task):
        if document["selection_used_solution_labels"] is not False:
            raise ValueError("an input ranking used solution labels")
        if document["candidate_bank_sha256"] != frozen["candidate_bank_sha256"]:
            raise ValueError("candidate-bank mismatch")
        if document["task_ids"] != bank["task_ids"]:
            raise ValueError("task-order mismatch")
    if bank["selection_used_solution_labels"] is not False or bank["solutions_present"] is not False:
        raise ValueError("candidate bank is not label safe")

    primary_source = plan["selection"]["primary_source"]
    per_query_formula = plan["selection"]["per_query_formula"]
    task_formula = plan["selection"]["task_formula"]
    switch_order = [row["name"] for row in plan["switches"]]
    choices: dict[str, list[dict[str, Any]]] = {}
    diagnostics: dict[str, Any] = {}

    for task_id in bank["task_ids"]:
        task_diag = task["diagnostics"][task_id][task_formula]
        selected_source = task_diag["selected_source"]
        votes = task_diag["seed_votes"]
        max_votes = max(votes.values(), default=0)
        values = sorted(
            [float(value) for value in task_diag["source_aggregate"].values()],
            reverse=True,
        )
        source_gap = values[0] - values[1] if len(values) >= 2 else float("inf")
        query_count = len(bank["tasks"][task_id])
        base_ids = []
        task_candidate_ids = []

        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = {
                row["candidate_sha256"]: row for row in bank_query["candidates"]
            }
            primary_id = next(
                (
                    candidate_id
                    for candidate_id, candidate in candidates.items()
                    if any(
                        origin["source"] == primary_source
                        for origin in candidate["origins"]
                    )
                ),
                None,
            )
            order = per_query["tasks"][task_id][query_index]["formulas"][
                per_query_formula
            ]
            if set(order) != set(candidates):
                raise ValueError("per-query candidate-set mismatch")
            base_id = next(
                (
                    candidate_id
                    for candidate_id in order
                    if primary_id is None
                    or candidates[candidate_id]["grid"] != candidates[primary_id]["grid"]
                ),
                primary_id or order[0],
            )
            task_order = task["tasks"][task_id][query_index]["formulas"][task_formula]
            if set(task_order) != set(candidates):
                raise ValueError("task candidate-set mismatch")
            base_ids.append(base_id)
            task_candidate_ids.append(task_order[0])

        changed = sum(
            base != task_candidate
            for base, task_candidate in zip(base_ids, task_candidate_ids)
        )
        rows = []
        selected_by_switch: dict[str, str] = {}
        for switch in plan["switches"]:
            use_task = False
            mode = switch["mode"]
            if mode == "per_query":
                use_task = False
            elif mode == "task_all":
                use_task = selected_source is not None
            elif mode == "task_multi":
                use_task = selected_source is not None and query_count > 1
            elif mode == "task_vote":
                use_task = (
                    selected_source is not None
                    and query_count >= int(switch.get("minimum_queries", 1))
                    and max_votes >= int(switch["minimum_votes"])
                    and (changed > 0 or not switch.get("require_change", False))
                )
            elif mode == "task_gap":
                use_task = (
                    selected_source is not None
                    and query_count >= int(switch.get("minimum_queries", 1))
                    and source_gap >= float(switch["minimum_gap"])
                    and (changed > 0 or not switch.get("require_change", False))
                )
            else:
                raise ValueError(f"unknown switch mode: {mode}")
            selected_by_switch[switch["name"]] = "task" if use_task else "per_query"
            rows.append(use_task)

        query_rows = []
        for query_index, (base_id, task_candidate) in enumerate(
            zip(base_ids, task_candidate_ids)
        ):
            query_rows.append(
                {
                    "test_index": query_index,
                    "selected_second": {
                        switch_name: task_candidate if use_task else base_id
                        for switch_name, use_task in zip(switch_order, rows)
                    },
                }
            )
        choices[task_id] = query_rows
        diagnostics[task_id] = {
            "query_count": query_count,
            "selected_task_source": selected_source,
            "maximum_seed_votes": max_votes,
            "source_gap": None if source_gap == float("inf") else source_gap,
            "changed_query_count": changed,
            "selected_method": selected_by_switch,
        }

    payload = {
        "format_version": 1,
        "protocol": "w512-label-free-consistency-switches-v1",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "candidate_bank_sha256": frozen["candidate_bank_sha256"],
        "task_ids": bank["task_ids"],
        "switch_order": switch_order,
        "tasks": choices,
        "diagnostics": diagnostics,
    }
    atomic_json(args.output, payload)
    receipt = {
        "format_version": 1,
        "status": "consistency_switches_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "rankings_sha256": sha256(args.output),
        "input_sha256": checks.values(),
    }
    # Convert dict_values explicitly so the receipt is portable JSON.
    receipt["input_sha256"] = list(receipt["input_sha256"])
    atomic_json(args.receipt, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
