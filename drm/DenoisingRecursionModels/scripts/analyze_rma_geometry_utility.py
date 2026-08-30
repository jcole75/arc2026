#!/usr/bin/env python3
"""Measure exploratory geometry/utility correlations across ARC router screens."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


GEOMETRY_FIELDS = (
    "centered_effective_rank",
    "off_diagonal_cosine_mean",
    "selection_effective_atoms",
    "unique_topk_signatures",
)


def _correlations(rows: list[dict]) -> dict:
    output = {}
    for field in GEOMETRY_FIELDS:
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        output[field] = {
            control: float(
                np.corrcoef(
                    values,
                    np.asarray([row[control] for row in rows], dtype=np.float64),
                )[0, 1]
            )
            for control in ("shuffled_minus_correct", "no_read_minus_correct")
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for summary in args.results_root.glob("rma_arc1_router*/summary.json"):
        payload = json.loads(summary.read_text(encoding="utf-8"))
        evaluations = payload.get("evaluations", {})
        checkpoints = payload.get("code_geometry", {}).get("checkpoints", {})
        label = summary.parent.name
        for arm, checkpoint in checkpoints.items():
            names = {
                condition: f"{arm}_{condition}"
                for condition in ("correct", "shuffled", "no_read")
            }
            if not all(name in evaluations for name in names.values()):
                continue
            correct = evaluations[names["correct"]]["lm_loss"]
            geometry = checkpoint["geometry"]
            rows.append(
                {
                    "split": 2 if "split2" in label else 1,
                    "result": label,
                    "arm": arm,
                    "shuffled_minus_correct": (
                        evaluations[names["shuffled"]]["lm_loss"] - correct
                    ),
                    "no_read_minus_correct": (
                        evaluations[names["no_read"]]["lm_loss"] - correct
                    ),
                    **{field: geometry[field] for field in GEOMETRY_FIELDS},
                }
            )
    payload = {
        "format_version": 1,
        "experiment": "rma_geometry_utility_exploratory_correlation",
        "caveat": (
            "descriptive only: arms are selected, correlated, and repeated; "
            "split-stratified correlations are not causal estimates"
        ),
        "rows": rows,
        "by_split": {
            str(split): {
                "cells": sum(row["split"] == split for row in rows),
                "pearson": _correlations(
                    [row for row in rows if row["split"] == split]
                ),
            }
            for split in (1, 2)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps(payload["by_split"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
