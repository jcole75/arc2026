#!/usr/bin/env python3
"""Compare a materialized ARC ensemble with a candidate-diagnostic baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from scripts.compare_arc_candidate_ranks import _paired_task_inference, _task_deltas


def compare_materialized_ensemble(
    ensemble_report: dict[str, Any],
    baseline: dict[str, Any],
    *,
    pass_k: int,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    if pass_k <= 0 or samples <= 0:
        raise ValueError("pass_k and samples must be positive")
    ensemble_queries = {}
    for row in ensemble_report.get("queries", ()):
        key = (str(row["task_name"]), int(row["query_index"]))
        if key in ensemble_queries:
            raise ValueError(f"duplicate ensemble query: {key}")
        ensemble_queries[key] = {
            "task_group": row.get("task_group"),
            "correct_rank": row.get("posthoc_correct_rank"),
        }
    baseline_queries = {
        (str(row["task_name"]), int(row["query_index"])): row
        for row in baseline.get("queries", ())
    }
    if ensemble_queries.keys() != baseline_queries.keys():
        raise ValueError("ensemble and baseline cover different queries")

    task_deltas = _task_deltas(
        baseline_queries, ensemble_queries, k=pass_k
    )
    groups = sorted({group for group, _delta in task_deltas.values()})
    scopes = {"combined": task_deltas}
    for group in groups:
        scopes[group] = {
            task: row for task, row in task_deltas.items() if row[0] == group
        }
    results = {}
    for index, (scope, deltas) in enumerate(scopes.items()):
        # Scope-local seeds make results invariant to future scope ordering.
        results[scope] = _paired_task_inference(
            deltas,
            samples=samples,
            rng=random.Random(seed + index),
        )
    return {
        "format_version": 1,
        "status": "complete",
        "comparison": "materialized_ensemble_minus_baseline",
        "pass_k": pass_k,
        "samples": samples,
        "seed": seed,
        "method": (
            "paired ARC task-cluster bootstrap stratified by task group and "
            "paired task-level sign-flip randomization"
        ),
        "label_policy": (
            "rankings fixed before correctness; labels used only for post-hoc metrics"
        ),
        "results": results,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble-report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--pass-k", type=int, default=2)
    parser.add_argument("--samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = compare_materialized_ensemble(
        json.loads(args.ensemble_report.read_text(encoding="utf-8")),
        json.loads(args.baseline.read_text(encoding="utf-8")),
        pass_k=args.pass_k,
        samples=args.samples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
