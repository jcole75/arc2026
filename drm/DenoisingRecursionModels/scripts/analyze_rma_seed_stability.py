#!/usr/bin/env python3
"""Compare per-task causal loss gaps across optimizer seeds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return zero-based average ranks, including deterministic tie handling."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    if first.size < 2 or np.std(first) == 0 or np.std(second) == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def compare_paired_branches(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> dict[str, Any]:
    first_tasks = first["by_task"]
    second_tasks = second["by_task"]
    if set(first_tasks) != set(second_tasks):
        raise ValueError("paired analyses contain different tasks")
    task_ids = sorted(first_tasks)
    first_gaps = np.asarray(
        [first_tasks[task]["shuffled_minus_correct"] for task in task_ids],
        dtype=np.float64,
    )
    second_gaps = np.asarray(
        [second_tasks[task]["shuffled_minus_correct"] for task in task_ids],
        dtype=np.float64,
    )
    leave_one_out = {}
    for index, task in enumerate(task_ids):
        value = _pearson(
            np.delete(first_gaps, index), np.delete(second_gaps, index)
        )
        leave_one_out[task] = value if np.isfinite(value) else None
    finite_leave_one_out = {
        task: value for task, value in leave_one_out.items() if value is not None
    }
    leave_one_out_values = list(finite_leave_one_out.values())

    def concentration(gaps: np.ndarray) -> float:
        total = float(np.abs(gaps).sum())
        return float(np.abs(gaps).max() / total) if total else 0.0

    return {
        "tasks": len(task_ids),
        "pearson_task_gap": _pearson(first_gaps, second_gaps),
        "spearman_task_gap": _pearson(
            _average_ranks(first_gaps), _average_ranks(second_gaps)
        ),
        "sign_agreement_fraction": float(
            np.mean(np.sign(first_gaps) == np.sign(second_gaps))
        ),
        "mean_absolute_gap_difference": float(
            np.mean(np.abs(first_gaps - second_gaps))
        ),
        "mean_gap": {
            "first": float(first_gaps.mean()),
            "second": float(second_gaps.mean()),
        },
        "largest_absolute_task_share": {
            "first": concentration(first_gaps),
            "second": concentration(second_gaps),
        },
        "leave_one_task_out_pearson": {
            "minimum": min(leave_one_out_values, default=None),
            "maximum": max(leave_one_out_values, default=None),
            "median": (
                float(np.median(leave_one_out_values))
                if leave_one_out_values
                else None
            ),
            "minimum_when_removing": (
                min(finite_leave_one_out, key=finite_leave_one_out.get)
                if finite_leave_one_out
                else None
            ),
            "maximum_when_removing": (
                max(finite_leave_one_out, key=finite_leave_one_out.get)
                if finite_leave_one_out
                else None
            ),
            "by_removed_task": leave_one_out,
        },
        "by_task": {
            task: {
                "first_gap": float(first_gaps[index]),
                "second_gap": float(second_gaps[index]),
                "same_sign": bool(
                    np.sign(first_gaps[index]) == np.sign(second_gaps[index])
                ),
            }
            for index, task in enumerate(task_ids)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        metavar="LABEL=FIRST_JSON,SECOND_JSON",
    )
    parser.add_argument("--branch", default="regularized_router")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparisons = {}
    sources = {}
    for spec in args.pair:
        label, separator, paths = spec.partition("=")
        first_raw, comma, second_raw = paths.partition(",")
        if not separator or not comma:
            raise ValueError(
                f"invalid --pair {spec!r}; expected LABEL=FIRST_JSON,SECOND_JSON"
            )
        first_path, second_path = Path(first_raw).resolve(), Path(second_raw).resolve()
        payloads = [
            json.loads(path.read_text(encoding="utf-8")) for path in (first_path, second_path)
        ]
        comparisons[label] = compare_paired_branches(
            payloads[0]["branches"][args.branch],
            payloads[1]["branches"][args.branch],
        )
        sources[label] = [str(first_path), str(second_path)]
    output = {
        "format_version": 1,
        "experiment": "rma_seed_stability",
        "branch": args.branch,
        "sources": sources,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps(comparisons, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
