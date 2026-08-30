#!/usr/bin/env python3
"""Freeze a label-free candidate ranking by averaging W512 metrics across seeds."""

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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--details", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    contract = plan["ranking_input"]
    expected_hashes = contract["ranking_details_sha256"]
    if len(args.details) != len(expected_hashes):
        raise ValueError("details count does not match frozen seed count")
    if [sha256(path) for path in args.details] != expected_hashes:
        raise ValueError("ranking details hash mismatch")
    documents = [load(path) for path in args.details]
    candidate_bank_sha = contract["candidate_bank_sha256"]
    mask_rates = [float(value) for value in contract["mask_rates"]]
    task_ids = documents[0]["task_ids"]
    for document, checkpoint_sha in zip(documents, contract["checkpoint_sha256"]):
        if document["selection_used_solution_labels"] is not False:
            raise ValueError("input ranking used solution labels")
        if document["candidate_bank_sha256"] != candidate_bank_sha:
            raise ValueError("candidate bank mismatch across seeds")
        if document["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError("checkpoint mismatch across seeds")
        if [float(value) for value in document["mask_rates"]] != mask_rates:
            raise ValueError("mask-rate mismatch across seeds")
        if document["task_ids"] != task_ids:
            raise ValueError("task panel mismatch across seeds")

    formula_name = plan["formula"]["name"]
    field = plan["formula"]["field"]
    tasks: dict[str, list[dict[str, Any]]] = {}
    diagnostics: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        query_count = len(documents[0]["tasks"][task_id])
        if any(len(document["tasks"][task_id]) != query_count for document in documents):
            raise ValueError(f"query-count mismatch for {task_id}")
        task_rows = []
        diagnostic_rows = []
        for query_index in range(query_count):
            per_seed = []
            for document in documents:
                entries = document["tasks"][task_id][query_index]["ranking"]
                per_seed.append({entry["candidate_sha256"]: entry for entry in entries})
            candidate_ids = set(per_seed[0])
            if any(set(seed) != candidate_ids for seed in per_seed[1:]):
                raise ValueError(f"candidate-set mismatch for {task_id}/{query_index}")
            scores = {}
            for candidate_id in candidate_ids:
                values = []
                for seed in per_seed:
                    metrics = seed[candidate_id]["mask_metrics"]
                    selected = [row for row in metrics if float(row["rate"]) in mask_rates]
                    if len(selected) != len(mask_rates):
                        raise ValueError("missing frozen mask rate")
                    values.extend(float(row[field]) for row in selected)
                scores[candidate_id] = sum(values) / len(values)
            ordered = sorted(candidate_ids, key=lambda candidate_id: (-scores[candidate_id], candidate_id))
            task_rows.append({"test_index": query_index, "formulas": {formula_name: ordered}})
            diagnostic_rows.append(
                {
                    "test_index": query_index,
                    "ordered": [
                        {"candidate_sha256": candidate_id, "mean_input_accuracy": scores[candidate_id]}
                        for candidate_id in ordered
                    ],
                }
            )
        tasks[task_id] = task_rows
        diagnostics[task_id] = diagnostic_rows

    payload = {
        "format_version": 1,
        "protocol": "w512-label-free-input-accuracy-ensemble-rankings-v1",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "details_sha256": expected_hashes,
        "candidate_bank_sha256": candidate_bank_sha,
        "task_ids": task_ids,
        "formula_order": [formula_name],
        "tasks": tasks,
        "diagnostics": diagnostics,
    }
    atomic_json(args.output, payload)
    receipt = {
        "format_version": 1,
        "status": "formula_rankings_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "details_sha256": expected_hashes,
        "rankings_sha256": sha256(args.output),
    }
    atomic_json(args.receipt, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
