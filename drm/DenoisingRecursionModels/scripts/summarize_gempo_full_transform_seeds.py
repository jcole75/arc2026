#!/usr/bin/env python3
"""Consolidate AIRV-8 evidence across full-transform GeMPO seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


def summarize(source_summary: dict, run_summaries: list[dict]) -> dict:
    source = source_summary["winner"]
    rows = []
    seen = set()
    for summary in run_summaries:
        if summary.get("status") != "complete":
            raise ValueError("full-transform run is not complete")
        seed = int(summary["seed"])
        if seed in seen:
            raise ValueError("duplicate full-transform seed")
        seen.add(seed)
        result = summary["result"]
        rows.append(
            {
                "seed": seed,
                "checkpoint": result["checkpoint"],
                "checkpoint_sha256": result["checkpoint_sha256"],
                "combined": result["combined"],
                "arc15_hard20": result["arc15_hard20"],
                "arc2_holdout30": result["arc2_holdout30"],
                "cell_accuracy": result["cell_accuracy"],
                "shape_accuracy": result["shape_accuracy"],
                "covered": int(result["covered"]),
            }
        )
    if len(rows) < 2:
        raise ValueError("at least two full-transform seeds are required")
    rows.sort(key=lambda row: row["seed"])
    source_p2 = float(source["combined"]["pass@2"])
    source_covered = int(source["oracle_queries"])
    fields = {
        "pass@1": [float(row["combined"]["pass@1"]) for row in rows],
        "pass@2": [float(row["combined"]["pass@2"]) for row in rows],
        "cell_accuracy": [float(row["cell_accuracy"]) for row in rows],
        "covered": [float(row["covered"]) for row in rows],
    }
    aggregate = {
        name: {
            "mean": statistics.mean(values),
            "population_std": statistics.pstdev(values),
            "minimum": min(values),
            "maximum": max(values),
        }
        for name, values in fields.items()
    }
    advance = [
        row["seed"]
        for row in rows
        if float(row["combined"]["pass@2"]) > source_p2
        or int(row["covered"]) > source_covered
    ]
    winner = max(
        rows,
        key=lambda row: (
            float(row["combined"]["pass@2"]),
            float(row["combined"]["pass@1"]),
            int(row["covered"]),
            float(row["cell_accuracy"]),
        ),
    )
    return {
        "status": "complete",
        "scope": "reduced dev50 AIRV-8 training-seed replication",
        "source": {
            "combined": source["combined"],
            "covered": source_covered,
            "checkpoint_sha256": source["checkpoint_sha256"],
        },
        "rows": rows,
        "aggregate": aggregate,
        "seeds_improving_pass2": [
            row["seed"] for row in rows
            if float(row["combined"]["pass@2"]) > source_p2
        ],
        "seeds_improving_coverage": [
            row["seed"] for row in rows if int(row["covered"]) > source_covered
        ],
        "advance_to_airv32": advance,
        "airv8_winner_seed": winner["seed"],
        "selection_uses_query_labels": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--run-summary", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(
        json.loads(args.source_summary.read_text()),
        [json.loads(path.read_text()) for path in args.run_summary],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
