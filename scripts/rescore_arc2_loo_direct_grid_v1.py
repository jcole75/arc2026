#!/usr/bin/env python3
"""Rescore saved LOO direct-grid generations with the pinned parser."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_arc2_loo_direct_grid_v1 import parse_grid, score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    screen = root / "screen"
    rows = [
        json.loads(line)
        for line in (screen / "generation_attempts.jsonl").read_text().splitlines()
        if line.strip()
    ]
    solutions = json.loads((root / "heldout_training_solutions.json").read_text())
    scored = []
    for row in rows:
        prediction, parse_mode = parse_grid(row["completion"])
        targets = solutions[row["task_id"]]
        if len(targets) != 1:
            raise RuntimeError("LOO panel must contain exactly one target per task")
        scored.append(
            {
                **row,
                "parse_mode": parse_mode,
                "prediction": prediction,
                "score": score(prediction, targets[0]),
            }
        )
    with (screen / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    summary = json.loads((screen / "summary.json").read_text())
    summary.update(
        parser_revision="numeric-string-normalization-v1",
        parsed_grids=sum(row["prediction"] is not None for row in scored),
        shape_matches=sum(row["score"]["shape_match"] for row in scored),
        exact=sum(row["score"]["exact"] for row in scored),
        mean_pixel_accuracy=sum(row["score"]["pixel_accuracy"] for row in scored) / len(scored),
    )
    (screen / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
