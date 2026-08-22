#!/usr/bin/env python3
"""Compare two ARC shape-diagnostic reports with paired task bootstraps."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any


def _key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(row["task_group"]),
        str(row["task_id"]),
        int(row["query_index"]),
    )


def _full_canvas_fraction(row: dict[str, Any]) -> float:
    attempts = row["attempts"]
    if not attempts:
        raise ValueError("shape diagnostic row has no attempts")
    full = sum(tuple(attempt["shape"]) == (30, 30) for attempt in attempts)
    return full / len(attempts)


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot compute an empty quantile")
    ordered = sorted(values)
    index = round(probability * (len(ordered) - 1))
    return ordered[index]


def _two_sided_sign_pvalue(gains: int, losses: int) -> float | None:
    discordant = gains + losses
    if discordant == 0:
        return None
    tail = min(gains, losses)
    probability = sum(math.comb(discordant, index) for index in range(tail + 1))
    return min(1.0, 2.0 * probability / (2**discordant))


def _paired_bootstrap(
    rows: list[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["task_group"], row["task_id"]].append(row)
    tasks = sorted(by_task)
    if not tasks:
        raise ValueError("paired shape comparison has no tasks")
    rng = random.Random(seed)
    shape_deltas: list[float] = []
    cell_deltas: list[float] = []
    for _ in range(samples):
        sampled_rows: list[dict[str, Any]] = []
        for _ in tasks:
            sampled_rows.extend(by_task[tasks[rng.randrange(len(tasks))]])
        shape_deltas.append(
            statistics.fmean(
                float(row["treatment_shape"]) - float(row["source_shape"])
                for row in sampled_rows
            )
        )
        cell_deltas.append(
            statistics.fmean(
                row["treatment_cell"] - row["source_cell"]
                for row in sampled_rows
            )
        )
    return {"shape_delta": shape_deltas, "cell_delta": cell_deltas}


def compare(
    source: dict[str, Any],
    treatment: dict[str, Any],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    source_rows = {_key(row): row for row in source["rows"]}
    treatment_rows = {_key(row): row for row in treatment["rows"]}
    if len(source_rows) != len(source["rows"]):
        raise ValueError("source shape diagnostic has duplicate query keys")
    if len(treatment_rows) != len(treatment["rows"]):
        raise ValueError("treatment shape diagnostic has duplicate query keys")
    if source_rows.keys() != treatment_rows.keys():
        raise ValueError("source and treatment query coverage differ")

    paired: list[dict[str, Any]] = []
    for key in sorted(source_rows):
        source_row = source_rows[key]
        treatment_row = treatment_rows[key]
        paired.append(
            {
                "task_group": key[0],
                "task_id": key[1],
                "query_index": key[2],
                "source_shape": bool(source_row["any_shape_correct"]),
                "treatment_shape": bool(treatment_row["any_shape_correct"]),
                "source_cell": float(source_row["best_aligned_cell_accuracy"]),
                "treatment_cell": float(
                    treatment_row["best_aligned_cell_accuracy"]
                ),
                "source_full_canvas": _full_canvas_fraction(source_row),
                "treatment_full_canvas": _full_canvas_fraction(treatment_row),
            }
        )

    groups: dict[str, Any] = {}
    group_names = ["all", *sorted({row["task_group"] for row in paired})]
    for group_index, group in enumerate(group_names):
        rows = [
            row for row in paired if group == "all" or row["task_group"] == group
        ]
        gains = sum(
            not row["source_shape"] and row["treatment_shape"] for row in rows
        )
        losses = sum(
            row["source_shape"] and not row["treatment_shape"] for row in rows
        )
        bootstrap = _paired_bootstrap(
            rows,
            samples=bootstrap_samples,
            seed=seed + group_index,
        )
        source_shape = statistics.fmean(float(row["source_shape"]) for row in rows)
        treatment_shape = statistics.fmean(
            float(row["treatment_shape"]) for row in rows
        )
        source_cell = statistics.fmean(row["source_cell"] for row in rows)
        treatment_cell = statistics.fmean(row["treatment_cell"] for row in rows)
        groups[group] = {
            "task_count": len({(row["task_group"], row["task_id"]) for row in rows}),
            "query_count": len(rows),
            "shape_transitions": {
                "gain": gains,
                "loss": losses,
                "both_wrong": sum(
                    not row["source_shape"] and not row["treatment_shape"]
                    for row in rows
                ),
                "both_correct": sum(
                    row["source_shape"] and row["treatment_shape"] for row in rows
                ),
            },
            "shape_coverage": {
                "source": source_shape,
                "treatment": treatment_shape,
                "delta": treatment_shape - source_shape,
                "whole_task_bootstrap_95_ci": [
                    _quantile(bootstrap["shape_delta"], 0.025),
                    _quantile(bootstrap["shape_delta"], 0.975),
                ],
                "discordant_query_sign_test_pvalue": _two_sided_sign_pvalue(
                    gains, losses
                ),
            },
            "best_shape_aligned_cell_accuracy": {
                "source": source_cell,
                "treatment": treatment_cell,
                "delta": treatment_cell - source_cell,
                "whole_task_bootstrap_95_ci": [
                    _quantile(bootstrap["cell_delta"], 0.025),
                    _quantile(bootstrap["cell_delta"], 0.975),
                ],
            },
            "full_canvas_attempt_fraction": {
                "source": statistics.fmean(
                    row["source_full_canvas"] for row in rows
                ),
                "treatment": statistics.fmean(
                    row["treatment_full_canvas"] for row in rows
                ),
            },
        }
        groups[group]["full_canvas_attempt_fraction"]["delta"] = (
            groups[group]["full_canvas_attempt_fraction"]["treatment"]
            - groups[group]["full_canvas_attempt_fraction"]["source"]
        )

    return {
        "format_version": 1,
        "analysis_role": "label-informed post-hoc diagnostic; not model selection",
        "bootstrap": {
            "unit": "whole ARC task",
            "samples": bootstrap_samples,
            "seed": seed,
        },
        "groups": groups,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_810)
    args = parser.parse_args()
    result = compare(
        json.loads(args.source.read_text(encoding="utf-8")),
        json.loads(args.treatment.read_text(encoding="utf-8")),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
