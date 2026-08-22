#!/usr/bin/env python3
"""Fail-closed evidence gate for the dense trace-distillation experiment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping


RANK_KEYS = ("pass@2", "pass@1", "pass@5", "pass@10", "cell_accuracy")


def _rank(row: Mapping[str, Any]) -> tuple[float, ...]:
    values = tuple(float(row[key]) for key in RANK_KEYS)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("dOPSD gate metrics must be finite")
    return values


def select_dopsd_gate(
    control: Mapping[str, Any],
    denoising_progress: Mapping[str, Any],
    gdsd_tlc: Mapping[str, Any],
) -> dict[str, Any]:
    """Require at least one dense-credit winner to beat the common control."""

    control_rank = _rank(control)
    comparisons: dict[str, dict[str, Any]] = {}
    for name, winner in (
        ("denoising_progress", denoising_progress),
        ("gdsd_tlc", gdsd_tlc),
    ):
        winner_rank = _rank(winner)
        comparisons[name] = {
            "winner": dict(winner),
            "lexicographically_beats_control": winner_rank > control_rank,
        }
    return {
        "criterion": (
            "at least one dense-credit winner beats the common random AIRV32 "
            "control by pass@2, pass@1, pass@5, pass@10, then cell accuracy"
        ),
        "rank_keys": list(RANK_KEYS),
        "control": dict(control),
        "comparisons": comparisons,
        "run_dopsd": any(
            row["lexicographically_beats_control"]
            for row in comparisons.values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-summary", type=Path, required=True)
    parser.add_argument("--denoising-progress-summary", type=Path, required=True)
    parser.add_argument("--gdsd-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prior = json.loads(args.prior_summary.read_text(encoding="utf-8"))
    denoising_progress = json.loads(
        args.denoising_progress_summary.read_text(encoding="utf-8")
    )
    gdsd = json.loads(args.gdsd_summary.read_text(encoding="utf-8"))
    payload = select_dopsd_gate(
        prior["control"],
        denoising_progress["winner"],
        gdsd["winner"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
