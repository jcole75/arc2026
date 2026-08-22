#!/usr/bin/env python3
"""Retain a generous multi-metric frontier from a cheap AIRV screen.

This is deliberately a pruning rule, not a winner selector.  An arm survives
when it is within ``epsilon`` of the best arm on at least one prespecified
exact-pass metric.  Query labels are used for screening, so every report marks
the selection as label-informed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def select_frontier(
    payloads: dict[str, dict[str, Any]],
    *,
    budget: int,
    epsilon: float = 0.01,
    control_arm: str | None = None,
) -> dict[str, Any]:
    if len(payloads) < 2:
        raise ValueError("AIRV screening requires at least two arms")
    if budget <= 0 or epsilon < 0:
        raise ValueError("budget must be positive and epsilon non-negative")
    if control_arm is not None and control_arm not in payloads:
        raise ValueError(f"unknown control arm: {control_arm}")
    cutoffs = tuple(dict.fromkeys((1, 2, 5, budget)))
    keys = tuple(f"ARC/pass@{cutoff}" for cutoff in cutoffs)
    rows = []
    for arm, payload in payloads.items():
        metrics = payload.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"{arm} is missing metrics")
        scores = {}
        for key in keys:
            value = float(metrics[key])
            if not math.isfinite(value):
                raise ValueError(f"{arm} has non-finite {key}")
            scores[key.removeprefix("ARC/")] = value
        for prefix in ("ARC/arc15_hard100", "ARC/arc2_full120"):
            if f"{prefix}/pass@2" not in metrics:
                raise ValueError(f"{arm} lacks complete full-suite metrics")
        rows.append({"arm": arm, "scores": scores})

    best = {
        metric: max(row["scores"][metric] for row in rows)
        for metric in rows[0]["scores"]
    }
    retained, rejected = [], []
    for row in rows:
        qualifying = [
            metric
            for metric, best_value in best.items()
            if row["scores"][metric] >= best_value - epsilon
        ]
        row["within_epsilon_metrics"] = qualifying
        row["retained"] = bool(qualifying) or row["arm"] == control_arm
        (retained if row["retained"] else rejected).append(row["arm"])
    return {
        "schema_version": 1,
        "protocol": "AIRV multi-metric union noninferiority frontier",
        "screening_only": True,
        "winner_selected": False,
        "selection_uses_query_labels": True,
        "budget": budget,
        "epsilon": epsilon,
        "control_arm": control_arm,
        "metrics": list(best),
        "best": best,
        "retained_arms": retained,
        "rejected_arms": rejected,
        "rows": rows,
    }


def _arm_path(value: str) -> tuple[str, Path]:
    arm, separator, path = value.partition("=")
    if not separator or not arm or not path:
        raise argparse.ArgumentTypeError("arms must use NAME=METRICS_JSON")
    return arm, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", type=_arm_path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--control-arm")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payloads = {name: json.loads(path.read_text()) for name, path in args.arm}
    if len(payloads) != len(args.arm):
        raise ValueError("duplicate AIRV arm name")
    result = select_frontier(
        payloads,
        budget=args.budget,
        epsilon=args.epsilon,
        control_arm=args.control_arm,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
