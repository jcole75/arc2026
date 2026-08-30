#!/usr/bin/env python3
"""Merge independently frozen label-free W512 ranking policies."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:  # noqa: PLR0912 - explicit fail-closed merge validation
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--ranking", type=Path, action="append", required=True)
    parser.add_argument("--input-receipt", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    if len(args.ranking) != len(args.input_receipt):
        raise ValueError("ranking and receipt counts differ")
    plan = load(args.plan)
    expected_formula_order = plan["expected_formula_order"]
    bank_sha = plan["ranking_input"]["candidate_bank_sha256"]
    task_ids: list[str] | None = None
    merged_tasks: dict[str, list[dict[str, Any]]] = {}
    merged_formula_order: list[str] = []
    input_rows = []

    for ranking_path, receipt_path in zip(
        args.ranking, args.input_receipt, strict=True
    ):
        ranking = load(ranking_path)
        receipt = load(receipt_path)
        if receipt["selection_used_solution_labels"] is not False:
            raise ValueError("an input receipt used solution labels")
        if receipt["rankings_sha256"] != sha256(ranking_path):
            raise ValueError("input ranking receipt hash mismatch")
        if ranking["selection_used_solution_labels"] is not False:
            raise ValueError("an input ranking used solution labels")
        if ranking["candidate_bank_sha256"] != bank_sha:
            raise ValueError("candidate bank differs across input rankings")
        if task_ids is None:
            task_ids = ranking["task_ids"]
            merged_tasks = {
                task_id: [
                    {"test_index": row["test_index"], "formulas": {}}
                    for row in ranking["tasks"][task_id]
                ]
                for task_id in task_ids
            }
        if ranking["task_ids"] != task_ids:
            raise ValueError("task ordering differs across input rankings")
        for task_id in task_ids:
            source_rows = ranking["tasks"][task_id]
            target_rows = merged_tasks[task_id]
            if len(source_rows) != len(target_rows):
                raise ValueError(f"query count differs for {task_id}")
            for source_row, target_row in zip(source_rows, target_rows, strict=True):
                if source_row["test_index"] != target_row["test_index"]:
                    raise ValueError(f"test-index drift for {task_id}")
                for name, ordered in source_row["formulas"].items():
                    if name in target_row["formulas"]:
                        raise ValueError(f"duplicate formula name: {name}")
                    target_row["formulas"][name] = ordered
        for name in ranking["formula_order"]:
            if name in merged_formula_order:
                raise ValueError(f"duplicate formula order entry: {name}")
            merged_formula_order.append(name)
        input_rows.append(
            {
                "ranking_path": str(ranking_path),
                "ranking_sha256": sha256(ranking_path),
                "receipt_path": str(receipt_path),
                "receipt_sha256": sha256(receipt_path),
            }
        )

    if task_ids is None:
        raise ValueError("no input rankings")
    if merged_formula_order != expected_formula_order:
        raise ValueError("merged formula order differs from preregistered order")
    for task_id in task_ids:
        for row in merged_tasks[task_id]:
            if set(row["formulas"]) != set(expected_formula_order):
                raise ValueError(f"formula coverage drift for {task_id}")
            row["formulas"] = {
                name: row["formulas"][name] for name in expected_formula_order
            }

    payload = {
        "format_version": 1,
        "protocol": "w512-merged-label-free-formula-rankings-v1",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "candidate_bank_sha256": bank_sha,
        "task_ids": task_ids,
        "formula_order": merged_formula_order,
        "inputs": input_rows,
        "tasks": merged_tasks,
    }
    atomic_json(args.output, payload)
    receipt = {
        "format_version": 1,
        "status": "formula_rankings_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "rankings_sha256": sha256(args.output),
        "input_ranking_sha256": [row["ranking_sha256"] for row in input_rows],
    }
    atomic_json(args.receipt, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
