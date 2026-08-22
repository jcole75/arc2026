#!/usr/bin/env python3
"""Validate and summarize the equal-exposure W2048 TTT correction screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_ARMS = (
    "adamatan_3e5",
    "adamatan_6e5",
    "adamatan_1e4_const",
    "adamw_1e4",
    "muon_0015",
    "muon_0020",
)


def summarize(root: Path, arms: tuple[str, ...] = DEFAULT_ARMS) -> dict:
    rows = []
    for arm in arms:
        arm_root = root / arm
        if not (arm_root / "COMPLETE").is_file():
            raise ValueError(f"incomplete arm: {arm}")
        row = json.loads((arm_root / "summary.json").read_text())
        if row.get("status") != "complete" or row.get("arm") != arm:
            raise ValueError(f"invalid summary: {arm}")
        if row.get("protocol") != "dynamic online complete-task leave-one-out; fresh augmentation; no replay":
            raise ValueError(f"protocol mismatch: {arm}")
        if row.get("query_labels_loaded_by_ttt") is not False:
            raise ValueError(f"query-label leakage: {arm}")
        # The initial seed-0 screen launcher predates explicit seed recording;
        # its config default is seed 0. Normalize that historical omission.
        row["train_seed"] = int(row.get("train_seed", 0))
        rows.append(row)

    source_shas = {row["source_sha256"] for row in rows}
    batches = {int(row["batch"]) for row in rows}
    steps = {int(row["optimizer_steps"]) for row in rows}
    seeds = {int(row["train_seed"]) for row in rows}
    if len(source_shas) != 1 or batches != {32} or steps != {414} or seeds != {0}:
        raise ValueError("screen arms are not source/batch/step/seed matched")
    exposures = [int(row["effective_examples"]) for row in rows]
    if max(exposures) - min(exposures) > 64:
        raise ValueError(f"effective exposure mismatch: {exposures}")

    def key(row: dict) -> tuple[float, ...]:
        # This is an explicitly label-informed development-set choice. Combined
        # top-2 is primary because the checkpoint will seed general RL, rather
        # than being selected for ARC2 alone.
        return (
            float(row["combined"]["pass@2"]),
            float(row["combined"]["pass@8"]),
            float(row["combined"]["pass@1"]),
            float(row["arc2_holdout30"]["pass@2"]),
            float(row["cell_accuracy"]),
        )

    winner = max(rows, key=key)
    baseline = next(row for row in rows if row["arm"] == "adamatan_6e5")
    for row in rows:
        row["delta_vs_adamatan_6e5"] = {
            f"pass@{k}": float(row["combined"][f"pass@{k}"])
            - float(baseline["combined"][f"pass@{k}"])
            for k in (1, 2, 8)
        }
    return {
        "status": "complete",
        "evaluation_scope": "reduced dev50 AIRV8",
        "selection_uses_query_labels": True,
        "selection_rule": "combined pass@2, pass@8, pass@1, ARC2 pass@2, cell accuracy",
        "source_sha256": next(iter(source_shas)),
        "rows": rows,
        "winner": winner,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.run_root)
    output = args.output or args.run_root / "summary.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
