#!/usr/bin/env python3
"""Aggregate repeated ARC router screens across splits and optimizer seeds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Mapping, Sequence


def _exact_ranks(row: Mapping[str, Any]) -> dict[str, int]:
    return {
        str(item["task"]): int(item["rank"])
        for item in row.get("correct_candidates", [])
    }


def summarize_cells(
    cells: Sequence[tuple[str, Mapping[str, Any]]], arm: str
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for label, payload in cells:
        evaluations = payload["evaluations"]
        correct = evaluations[f"{arm}_correct"]
        shuffled = evaluations[f"{arm}_shuffled"]
        no_read = evaluations[f"{arm}_no_read"]
        geometry = payload["code_geometry"]["checkpoints"][arm]["geometry"]
        correct_ranks = _exact_ranks(correct)
        shuffled_ranks = _exact_ranks(shuffled)
        no_read_ranks = _exact_ranks(no_read)
        rows.append(
            {
                "label": label,
                "correct_lm_loss": float(correct["lm_loss"]),
                "shuffled_lm_loss": float(shuffled["lm_loss"]),
                "no_read_lm_loss": float(no_read["lm_loss"]),
                "shuffled_minus_correct": float(
                    shuffled["lm_loss"] - correct["lm_loss"]
                ),
                "no_read_minus_correct": float(
                    no_read["lm_loss"] - correct["lm_loss"]
                ),
                "correct_exact_tasks": correct_ranks,
                "shuffled_exact_tasks": shuffled_ranks,
                "no_read_exact_tasks": no_read_ranks,
                "correct_exact_count": len(correct_ranks),
                "shuffled_exact_count": len(shuffled_ranks),
                "no_read_exact_count": len(no_read_ranks),
                "correct_only_vs_shuffled": sorted(
                    set(correct_ranks) - set(shuffled_ranks)
                ),
                "centered_effective_rank": float(
                    geometry["centered_effective_rank"]
                ),
                "selection_effective_atoms": float(
                    geometry["selection_effective_atoms"]
                ),
                "unique_topk_signatures": int(
                    geometry["unique_topk_signatures"]
                ),
            }
        )

    def aggregate(field: str) -> dict[str, float]:
        values = [float(row[field]) for row in rows]
        return {
            "mean": mean(values),
            "sample_std": stdev(values) if len(values) > 1 else 0.0,
            "minimum": min(values),
            "maximum": max(values),
            "positive_cells": sum(value > 0 for value in values),
        }

    return {
        "arm": arm,
        "cell_count": len(rows),
        "cells": rows,
        "aggregate": {
            "shuffled_minus_correct": aggregate("shuffled_minus_correct"),
            "no_read_minus_correct": aggregate("no_read_minus_correct"),
            "exact_noninferior_to_shuffled_cells": sum(
                row["correct_exact_count"] >= row["shuffled_exact_count"]
                for row in rows
            ),
            "exact_strictly_better_than_shuffled_cells": sum(
                row["correct_exact_count"] > row["shuffled_exact_count"]
                for row in rows
            ),
            "correct_only_vs_shuffled_tasks": sorted(
                {
                    task
                    for row in rows
                    for task in row["correct_only_vs_shuffled"]
                }
            ),
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument(
        "--cell",
        action="append",
        required=True,
        metavar="LABEL=SUMMARY_JSON",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cells = []
    sources = {}
    for spec in args.cell:
        label, separator, raw_path = spec.partition("=")
        if not separator or not label or not raw_path:
            raise ValueError(f"invalid --cell {spec!r}; expected LABEL=SUMMARY_JSON")
        path = Path(raw_path).resolve()
        cells.append((label, json.loads(path.read_text(encoding="utf-8"))))
        sources[label] = str(path)
    payload = {
        "format_version": 1,
        "experiment": "rma_router_robustness",
        "sources": sources,
        **summarize_cells(cells, args.arm),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))
    print(f"[router-robustness] output={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
