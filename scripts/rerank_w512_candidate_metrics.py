#!/usr/bin/env python3
"""Freeze preregistered label-free rerankings from W512 mask metrics."""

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


def formula_score(entry: dict[str, Any], formula: dict[str, Any]) -> float:
    wanted = {float(rate) for rate in formula["rates"]}
    metrics = [row for row in entry["mask_metrics"] if float(row["rate"]) in wanted]
    if len(metrics) != len(wanted):
        raise ValueError(f"missing mask metrics for {formula['name']}")
    kind = formula["kind"]
    if kind == "loss_mean":
        return sum(float(row[formula["field"]]) for row in metrics) / len(metrics)
    if kind == "accuracy_mean":
        return -sum(float(row[formula["field"]]) for row in metrics) / len(metrics)
    if kind == "weighted_loss_mean":
        iw = float(formula["input_weight"])
        ow = float(formula["output_weight"])
        if abs(iw + ow - 1.0) > 1e-9:
            raise ValueError("weighted loss coefficients must sum to one")
        return sum(
            iw * float(row["input_loss"]) + ow * float(row["output_loss"])
            for row in metrics
        ) / len(metrics)
    raise ValueError(f"unknown formula kind: {kind}")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    details = load(args.details)
    contract = plan["ranking_input"]
    if sha256(args.details) != contract["ranking_details_sha256"]:
        raise ValueError("ranking details hash mismatch")
    if details["checkpoint_sha256"] != contract["checkpoint_sha256"]:
        raise ValueError("checkpoint hash mismatch")
    if details["candidate_bank_sha256"] != contract["candidate_bank_sha256"]:
        raise ValueError("candidate bank hash mismatch")
    if details["selection_used_solution_labels"] is not False:
        raise ValueError("input ranking was not label-safe")
    if [float(x) for x in details["mask_rates"]] != [float(x) for x in contract["mask_rates"]]:
        raise ValueError("mask-rate contract mismatch")

    rankings: dict[str, Any] = {}
    for task_id in details["task_ids"]:
        task_rows = []
        for query in details["tasks"][task_id]:
            formulas = {}
            for formula in plan["formulas"]:
                ordered = sorted(
                    query["ranking"],
                    key=lambda entry: (formula_score(entry, formula), entry["candidate_sha256"]),
                )
                formulas[formula["name"]] = [entry["candidate_sha256"] for entry in ordered]
            task_rows.append({"test_index": query["test_index"], "formulas": formulas})
        rankings[task_id] = task_rows

    payload = {
        "format_version": 1,
        "protocol": "w512-preregistered-formula-rankings-v1",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "details_sha256": sha256(args.details),
        "candidate_bank_sha256": contract["candidate_bank_sha256"],
        "task_ids": details["task_ids"],
        "formula_order": [formula["name"] for formula in plan["formulas"]],
        "tasks": rankings,
    }
    atomic_json(args.output, payload)
    receipt = {
        "format_version": 1,
        "status": "formula_rankings_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "details_sha256": sha256(args.details),
        "rankings_sha256": sha256(args.output),
    }
    atomic_json(args.receipt, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
