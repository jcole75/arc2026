#!/usr/bin/env python3
"""Audit prospective selection quality of fixed reconstruction calibration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from typing import Any


SEED = re.compile(r"seed(\d+)")
UTILITY_FIELDS = ("shuffled_minus_correct", "no_read_minus_correct")


def seed_cohort(row: dict[str, Any]) -> str:
    match = SEED.search(row["result"])
    if match is None:
        raise ValueError(f"result lacks optimizer seed: {row['result']}")
    return f"split{row['split']}_seed{match.group(1)}"


def selection_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = {utility: {"concordant": 0, "discordant": 0} for utility in UTILITY_FIELDS}
    for first_index, first in enumerate(rows):
        for second in rows[first_index + 1 :]:
            calibration_delta = (
                first["calibration_lm_loss"] - second["calibration_lm_loss"]
            )
            if calibration_delta == 0:
                continue
            for utility in UTILITY_FIELDS:
                utility_delta = first[utility] - second[utility]
                if utility_delta == 0:
                    continue
                key = "concordant" if calibration_delta * utility_delta < 0 else "discordant"
                pairs[utility][key] += 1
    for utility, counts in pairs.items():
        total = counts["concordant"] + counts["discordant"]
        counts["pairs"] = total
        counts["concordance"] = counts["concordant"] / total if total else None

    selected = min(rows, key=lambda row: row["calibration_lm_loss"])
    selection = {
        "result": selected["result"],
        "arm": selected["arm"],
        "calibration_lm_loss": selected["calibration_lm_loss"],
    }
    for utility in UTILITY_FIELDS:
        ordered = sorted(rows, key=lambda row: row[utility], reverse=True)
        selection[utility] = selected[utility]
        selection[f"{utility}_rank"] = ordered.index(selected) + 1
        selection[f"{utility}_arms"] = len(ordered)
    return {"cells": len(rows), "pairwise": pairs, "selected": selection}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    rows = index["rows"]
    cohorts = sorted({seed_cohort(row) for row in rows})
    output = {
        "format_version": 1,
        "experiment": "rma_fixed_reconstruction_prospective_selection_audit",
        "source": str(args.index.resolve()),
        "all": selection_audit(rows),
        "spectral_family": selection_audit(
            [row for row in rows if "spectral" in row["arm"]]
        ),
        "by_seed_cohort": {
            cohort: selection_audit(
                [row for row in rows if seed_cohort(row) == cohort]
            )
            for cohort in cohorts
        },
        "spectral_family_by_seed_cohort": {
            cohort: selection_audit(
                [
                    row
                    for row in rows
                    if seed_cohort(row) == cohort and "spectral" in row["arm"]
                ]
            )
            for cohort in cohorts
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
