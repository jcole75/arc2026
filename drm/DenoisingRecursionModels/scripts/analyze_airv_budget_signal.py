#!/usr/bin/env python3
"""Measure whether cheap nested AIRV budgets preserve full-budget arm order."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_METRICS = ("pass@1", "pass@2", "pass@5")


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        average = (start + stop - 1) / 2.0
        for index in order[start:stop]:
            ranks[index] = average
        start = stop
    return ranks


def _correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("correlation requires matching vectors with at least two arms")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left, right)
    )
    left_scale = math.sqrt(sum((a - left_mean) ** 2 for a in left))
    right_scale = math.sqrt(sum((b - right_mean) ** 2 for b in right))
    if left_scale == 0 or right_scale == 0:
        raise ValueError("rank correlation is undefined for a constant arm ranking")
    return numerator / (left_scale * right_scale)


def _rows_by_budget(payload: dict[str, Any]) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    for row in payload.get("rows", []):
        budget = int(row["airv_budget"])
        if budget in rows:
            raise ValueError(f"duplicate AIRV budget {budget}")
        passes = row["pass"]
        rows[budget] = {key: float(passes[key]) for key in DEFAULT_METRICS}
    return rows


def analyze_budget_signal(
    payloads: dict[str, dict[str, Any]], *, reference_budget: int = 128
) -> dict[str, Any]:
    if len(payloads) < 3:
        raise ValueError("budget-signal analysis requires at least three arms")
    arms = sorted(payloads)
    rows = {arm: _rows_by_budget(payloads[arm]) for arm in arms}
    budgets = sorted(set.intersection(*(set(arm_rows) for arm_rows in rows.values())))
    if reference_budget not in budgets:
        raise ValueError("reference budget is not shared by every arm")
    if len(budgets) < 2:
        raise ValueError("at least one smaller shared budget is required")

    correlations: dict[str, dict[str, float]] = {}
    pairwise: dict[str, dict[str, Any]] = {}
    for budget in budgets:
        if budget == reference_budget:
            continue
        correlations[str(budget)] = {}
        pairwise[str(budget)] = {}
        for metric in DEFAULT_METRICS:
            small = [rows[arm][budget][metric] for arm in arms]
            full = [rows[arm][reference_budget][metric] for arm in arms]
            correlations[str(budget)][metric] = _correlation(
                _average_ranks(small), _average_ranks(full)
            )
            concordant = reversed_count = tied = 0
            reversals = []
            for left, right in itertools.combinations(arms, 2):
                small_delta = rows[left][budget][metric] - rows[right][budget][metric]
                full_delta = (
                    rows[left][reference_budget][metric]
                    - rows[right][reference_budget][metric]
                )
                if small_delta == 0 or full_delta == 0:
                    tied += 1
                elif small_delta * full_delta > 0:
                    concordant += 1
                else:
                    reversed_count += 1
                    reversals.append(
                        {
                            "left": left,
                            "right": right,
                            "screen_delta": small_delta,
                            "reference_delta": full_delta,
                        }
                    )
            pairwise[str(budget)][metric] = {
                "concordant": concordant,
                "reversed": reversed_count,
                "tied_or_unresolved": tied,
                "reversals": reversals,
            }
    return {
        "schema_version": 1,
        "protocol": "nested AIRV arm-order stability analysis",
        "selection_uses_query_labels": True,
        "arm_count": len(arms),
        "arms": arms,
        "reference_budget": reference_budget,
        "screen_budgets": [budget for budget in budgets if budget != reference_budget],
        "spearman_rank_correlation": correlations,
        "pairwise_order": pairwise,
    }


def _arm_path(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("arms must use NAME=REPLAY_JSON")
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", type=_arm_path, required=True)
    parser.add_argument("--reference-budget", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payloads = {name: json.loads(path.read_text()) for name, path in args.arm}
    if len(payloads) != len(args.arm):
        raise ValueError("duplicate arm name")
    result = analyze_budget_signal(payloads, reference_budget=args.reference_budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
