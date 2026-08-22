#!/usr/bin/env python3
"""Combine matched reduced-dev50 TTT exposure curves across learning rates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_STEPS = (50, 100, 200, 400, 800)


def selection_key(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(row["arc2_holdout30"]["pass@2"]),
        float(row["arc2_holdout30"]["pass@8"]),
        float(row["combined"]["pass@2"]),
        float(row["cell_accuracy"]),
        -float(row["effective_ttt_examples"]),
        -float(row.get("learning_rate", 0.0)),
    )


def _reference_signature(row: dict[str, Any]) -> str:
    fields = {
        key: row[key]
        for key in (
            "tag",
            "checkpoint_sha256",
            "effective_ttt_examples",
            "combined",
            "arc15_hard20",
            "arc2_holdout30",
            "cell_accuracy",
            "shape_accuracy",
        )
    }
    return json.dumps(fields, sort_keys=True)


def summarize(run_roots: list[Path]) -> dict[str, Any]:
    if len(run_roots) < 2:
        raise ValueError("cross-LR summary requires at least two curve runs")
    learning_rates: set[float] = set()
    references: dict[str, dict[str, Any]] = {}
    reference_signatures: dict[str, str] = {}
    short_rows: list[dict[str, Any]] = []
    per_lr: list[dict[str, Any]] = []

    for run_root in run_roots:
        summary_path = run_root / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "complete":
            raise ValueError(f"incomplete curve summary: {summary_path}")
        if summary.get("airv") != 8 or "reduced dev50" not in summary.get(
            "evaluation_scope", ""
        ):
            raise ValueError(f"wrong evaluation scope: {summary_path}")
        learning_rate = float(summary["learning_rate"])
        if learning_rate in learning_rates:
            raise ValueError(f"duplicate learning rate: {learning_rate}")
        learning_rates.add(learning_rate)

        new_rows = [
            dict(row, learning_rate=learning_rate, run_root=str(run_root))
            for row in summary["rows"]
            if row["kind"] == "new_short_curve"
        ]
        if tuple(sorted(int(row["optimizer_steps"]) for row in new_rows)) != EXPECTED_STEPS:
            raise ValueError(f"incomplete exposure checkpoints: {summary_path}")
        for row in new_rows:
            row["checkpoint_available"] = Path(row["checkpoint"]).is_file()
        short_rows.extend(new_rows)
        measured_best = max(new_rows, key=selection_key)
        available = [row for row in new_rows if row["checkpoint_available"]]
        per_lr.append(
            {
                "learning_rate": learning_rate,
                "run_root": str(run_root),
                "best_measured": measured_best,
                "best_available": max(available, key=selection_key) if available else None,
            }
        )

        for row in summary["rows"]:
            if row["kind"] == "new_short_curve":
                continue
            tag = str(row["tag"])
            signature = _reference_signature(row)
            if tag in reference_signatures and reference_signatures[tag] != signature:
                raise ValueError(f"reference drift across LR curves: {tag}")
            reference_signatures[tag] = signature
            references[tag] = dict(row)

    best_measured = max(short_rows, key=selection_key)
    available_rows = [row for row in short_rows if row["checkpoint_available"]]
    best_available = max(available_rows, key=selection_key) if available_rows else None
    overall_rows = list(references.values()) + short_rows
    payload = {
        "status": "complete",
        "evaluation_scope": "reduced dev50 only: ARC-1.5 hard20 plus ARC-2 holdout30",
        "airv": 8,
        "selection": (
            "ARC-2 holdout30 pass@2, then ARC-2 pass@8, combined pass@2, "
            "cell accuracy, lower exposure, lower LR"
        ),
        "selection_uses_query_labels": True,
        "learning_rates": sorted(learning_rates),
        "per_lr": sorted(per_lr, key=lambda row: row["learning_rate"]),
        "best_short_measured": best_measured,
        "best_short_available": best_available,
        "overall_winner": max(overall_rows, key=selection_key),
        "references": references,
        "rows": sorted(
            short_rows,
            key=lambda row: (row["learning_rate"], row["optimizer_steps"]),
        ),
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = summarize([path.resolve() for path in args.run_roots])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
