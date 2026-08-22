#!/usr/bin/env python3
"""Select at most one perturbation and one focal arm from a matched screen."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def rank_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(row["pass@2"]),
        float(row["pass@1"]),
        float(row["pass@8"]),
        float(row["dense_accuracy"]),
    )


def passes_gate(candidate: dict[str, Any], control: dict[str, Any]) -> bool:
    """Require no pass@2 regression and a strict preregistered rank gain."""
    return (
        float(candidate["pass@2"]) >= float(control["pass@2"])
        and rank_key(candidate) > rank_key(control)
    )


def validate_row(row: dict[str, Any]) -> None:
    for name in ("arm", "inference"):
        if not isinstance(row.get(name), str) or not row[name]:
            raise ValueError(f"screen row requires a nonempty {name}")
    for name in ("pass@1", "pass@2", "pass@8", "dense_accuracy"):
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"screen row {name} must be numeric")
        if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"screen row {name} must be finite and in [0, 1]")


def select(payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("screen summary requires nonempty rows")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("every screen row must be an object")
        validate_row(row)
    controls = [
        row for row in rows
        if row["arm"] == "control" and row["inference"] == "clean"
    ]
    if len(controls) != 1:
        raise ValueError("screen summary requires exactly one clean control")
    control = controls[0]
    families = {
        "perturbation": [
            row
            for row in rows
            if row["arm"].startswith("noise_")
            or (row["arm"] == "control" and row["inference"] == "noisy")
        ],
        "focal": [row for row in rows if row["arm"].startswith("focal")],
    }
    selected: dict[str, Any] = {}
    for family, candidates in families.items():
        if not candidates:
            raise ValueError(f"screen summary has no {family} candidates")
        winner = max(candidates, key=rank_key)
        selected[family] = {
            "winner": winner,
            "promote": passes_gate(winner, control),
            "control": control,
        }
    return {
        "status": "complete",
        "selection_order": ["pass@2", "pass@1", "pass@8", "dense_accuracy"],
        "gate": "no pass@2 regression and strict lexicographic gain over clean control",
        "families": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = select(json.loads(args.summary.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
