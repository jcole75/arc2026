#!/usr/bin/env python3
"""Summarize the two seed-matched W1280 GeMPO transfer runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(run_roots: list[Path]) -> dict:
    if len(run_roots) != 2:
        raise ValueError("exactly two W1280 replication roots are required")
    rows = []
    for root in run_roots:
        if not (root / "COMPLETE").is_file():
            raise ValueError(f"incomplete W1280 GeMPO run: {root}")
        row = json.loads((root / "summary.json").read_text())
        if row.get("status") != "complete":
            raise ValueError(f"invalid summary: {root}")
        if row["source"]["combined"]["pass@2"] != 0.31:
            raise ValueError("source control is not the replicated 31% top-2 TTT source")
        rows.append(row)
    if {int(row["source_seed"]) for row in rows} != {0, 1}:
        raise ValueError("source seeds are not {0,1}")
    if len({json.dumps(row["settings"], sort_keys=True) for row in rows}) != 1:
        raise ValueError("RL settings differ across replications")

    cutoffs = (1, 2, 5, 8)
    mean_delta = {
        f"pass@{k}": sum(float(row["delta_vs_source"][f"pass@{k}"]) for row in rows) / 2
        for k in cutoffs
    }
    top2_deltas = [float(row["delta_vs_source"]["pass@2"]) for row in rows]
    if all(delta > 0 for delta in top2_deltas):
        verdict = "replicated_improvement"
    elif all(delta >= 0 for delta in top2_deltas) and any(delta > 0 for delta in top2_deltas):
        verdict = "nonnegative_with_one_improvement"
    elif all(delta == 0 for delta in top2_deltas):
        verdict = "no_top2_change"
    elif all(delta < 0 for delta in top2_deltas):
        verdict = "replicated_regression"
    else:
        verdict = "seed_dependent"
    return {
        "status": "complete",
        "scope": "reduced dev50 AIRV-8",
        "rows": sorted(rows, key=lambda row: row["source_seed"]),
        "mean_delta_vs_seed_matched_source": mean_delta,
        "verdict": verdict,
        "larger_airv_gate": verdict in {"replicated_improvement", "nonnegative_with_one_improvement"},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_roots", nargs=2, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = summarize(args.run_roots)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
