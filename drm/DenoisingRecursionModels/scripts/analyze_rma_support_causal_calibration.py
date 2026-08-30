#!/usr/bin/env python3
"""Audit support-only causal interventions as prospective memory selectors."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_rma_calibration_panel import seed_cohort  # noqa: E402


QUERY_FIELDS = ("shuffled_minus_correct", "no_read_minus_correct")
SUPPORT_FIELDS = (
    "support_shuffled_minus_correct",
    "support_no_read_minus_correct",
    "support_causal_min_gap",
)


def _identity(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["result"], row["arm"], row["report"]


def combine_rows(
    correct: list[dict[str, Any]],
    shuffled: list[dict[str, Any]],
    no_read: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    shuffled_by_id = {_identity(row): row for row in shuffled}
    no_read_by_id = {_identity(row): row for row in no_read}
    rows = []
    for row in correct:
        identity = _identity(row)
        if identity not in shuffled_by_id or identity not in no_read_by_id:
            raise KeyError(f"missing intervention for {identity}")
        shuffled_gap = (
            shuffled_by_id[identity]["calibration_lm_loss"]
            - row["calibration_lm_loss"]
        )
        no_read_gap = (
            no_read_by_id[identity]["calibration_lm_loss"]
            - row["calibration_lm_loss"]
        )
        rows.append(
            {
                **row,
                "support_shuffled_minus_correct": shuffled_gap,
                "support_no_read_minus_correct": no_read_gap,
                # Frozen primary selector: require evidence under both controls.
                "support_causal_min_gap": min(shuffled_gap, no_read_gap),
            }
        )
    return rows


def selection_audit(rows: list[dict[str, Any]], score_field: str) -> dict[str, Any]:
    pairs = {field: {"concordant": 0, "discordant": 0} for field in QUERY_FIELDS}
    for index, first in enumerate(rows):
        for second in rows[index + 1 :]:
            score_delta = first[score_field] - second[score_field]
            if score_delta == 0:
                continue
            for field in QUERY_FIELDS:
                query_delta = first[field] - second[field]
                if query_delta == 0:
                    continue
                key = "concordant" if score_delta * query_delta > 0 else "discordant"
                pairs[field][key] += 1
    for counts in pairs.values():
        total = counts["concordant"] + counts["discordant"]
        counts["pairs"] = total
        counts["concordance"] = counts["concordant"] / total if total else None
    selected = max(rows, key=lambda row: row[score_field])
    selection = {
        "result": selected["result"],
        "arm": selected["arm"],
        "score_field": score_field,
        "score": selected[score_field],
    }
    for field in QUERY_FIELDS:
        ordered = sorted(rows, key=lambda row: row[field], reverse=True)
        selection[field] = selected[field]
        selection[f"{field}_rank"] = ordered.index(selected) + 1
        selection[f"{field}_arms"] = len(rows)
    return {"cells": len(rows), "pairwise": pairs, "selected": selection}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correct", type=Path, required=True)
    parser.add_argument("--shuffled", type=Path, required=True)
    parser.add_argument("--no-read", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in (
            ("correct", args.correct),
            ("shuffled", args.shuffled),
            ("no_read", args.no_read),
        )
    }
    rows = combine_rows(
        sources["correct"]["rows"],
        sources["shuffled"]["rows"],
        sources["no_read"]["rows"],
    )
    cohorts = sorted({seed_cohort(row) for row in rows})
    output = {
        "format_version": 1,
        "experiment": "rma_support_only_causal_calibration",
        "sources": {name: str(path.resolve()) for name, path in (
            ("correct", args.correct), ("shuffled", args.shuffled), ("no_read", args.no_read)
        )},
        "primary_score": "support_causal_min_gap",
        "rows": rows,
        "by_score_and_seed_cohort": {
            score: {
                cohort: selection_audit(
                    [row for row in rows if seed_cohort(row) == cohort], score
                )
                for cohort in cohorts
            }
            for score in SUPPORT_FIELDS
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
