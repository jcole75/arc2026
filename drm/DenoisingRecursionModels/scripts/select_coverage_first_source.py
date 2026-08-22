#!/usr/bin/env python3
"""Select an ARC checkpoint by audited fixed-budget candidate coverage."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _query_key(query: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(query.get("task_group", "")),
        str(query["task_name"]),
        int(query["query_index"]),
    )


def select_coverage_first_source(
    metric_paths: list[Path],
    *,
    task_group: str,
    max_k: int,
) -> dict[str, Any]:
    """Rank comparable evaluations by coverage, rank, then early exact pass."""
    if len(metric_paths) < 2 or max_k <= 1:
        raise ValueError("at least two metrics and max_k > 1 are required")

    rows: list[dict[str, Any]] = []
    reference_queries: set[tuple[str, int]] | None = None
    reference_pass_ks: tuple[int, ...] | None = None
    reference_eval_seed: int | None = None
    for path in metric_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        diagnostics_path = (
            path.parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
        )
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        pass_ks = tuple(int(value) for value in diagnostics["pass_Ks"])
        if max_k not in pass_ks:
            raise ValueError(f"{path} does not contain pass@{max_k}")
        selected_queries = [
            query
            for query in diagnostics["queries"]
            if str(query.get("task_group", task_group)) == task_group
        ]
        if not selected_queries:
            raise ValueError(
                f"{diagnostics_path} contains no queries for task group {task_group!r}"
            )
        query_keys = {_query_key(query) for query in selected_queries}
        if len(query_keys) != len(selected_queries):
            raise ValueError(f"{diagnostics_path} contains duplicate query keys")
        if reference_queries is None:
            reference_queries = query_keys
            reference_pass_ks = pass_ks
        elif query_keys != reference_queries or pass_ks != reference_pass_ks:
            raise ValueError("candidate evaluations do not cover the same query cohort")

        parameter_noise = payload.get("benchmark", {}).get("parameter_noise", {})
        eval_seed = parameter_noise.get("seed")
        if eval_seed is not None:
            eval_seed = int(eval_seed)
            if reference_eval_seed is None:
                reference_eval_seed = eval_seed
            elif eval_seed != reference_eval_seed:
                raise ValueError("candidate evaluations use different recorded seeds")

        group = f"ARC/{task_group}"
        required = {
            f"pass@{k}": float(metrics[f"{group}/pass@{k}"])
            for k in (1, 2, 5, 10, max_k)
        }
        cell_accuracy = float(metrics["all"]["accuracy"])
        if not all(math.isfinite(value) for value in (*required.values(), cell_accuracy)):
            raise ValueError(f"{path} contains non-finite selection metrics")
        ranks = [
            int(query["correct_rank"])
            for query in selected_queries
            if query.get("correct_rank") is not None
        ]
        if not ranks:
            raise ValueError(f"{path} has no covered queries")
        checkpoint = str(payload["checkpoint"])
        step = int(payload["step"])
        if not checkpoint or step < 0:
            raise ValueError(f"{path} has invalid checkpoint provenance")
        rows.append(
            {
                "metrics_path": str(path),
                "diagnostics_path": str(diagnostics_path),
                "checkpoint": checkpoint,
                "step": step,
                "pass@1": required["pass@1"],
                "pass@2": required["pass@2"],
                "pass@5": required["pass@5"],
                "pass@10": required["pass@10"],
                "pass@max": required[f"pass@{max_k}"],
                "covered_queries": len(ranks),
                "mean_correct_rank_covered_only": sum(ranks) / len(ranks),
                "cell_accuracy": cell_accuracy,
            }
        )

    winner = max(
        rows,
        key=lambda row: (
            row["pass@max"],
            -row["mean_correct_rank_covered_only"],
            row["pass@2"],
            row["pass@1"],
            row["cell_accuracy"],
        ),
    )
    return {
        "format_version": 1,
        "task_group": task_group,
        "max_k": max_k,
        "selection_uses_query_labels": True,
        "deployable_selection": False,
        "recorded_eval_seed": reference_eval_seed,
        "query_count": len(reference_queries or ()),
        "criterion": (
            f"AIRV{max_k} pass@max, mean covered correct rank, "
            "pass@2, pass@1, cell accuracy"
        ),
        "rows": rows,
        "winner": winner,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, action="append", required=True)
    parser.add_argument("--task-group", required=True)
    parser.add_argument("--max-k", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = select_coverage_first_source(
        args.metrics,
        task_group=args.task_group,
        max_k=args.max_k,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
