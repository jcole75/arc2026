#!/usr/bin/env python3
"""Recover baseline, member, and robust-ensemble metrics from one shared run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Callable


PASS_KS = (1, 2, 4, 8, 16, 32)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _standardize(values: list[float]) -> list[float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return [-1.0 for _ in values]
    mean = statistics.fmean(finite)
    std = statistics.pstdev(finite) or 1.0
    finite_z = [(value - mean) / std for value in finite]
    floor = min(finite_z) - 1.0
    return [
        (value - mean) / std if math.isfinite(value) else floor
        for value in values
    ]


def _rank(
    candidates: list[dict],
    primary_scores: list[float],
) -> int | None:
    ranked_indices = sorted(
        range(len(candidates)),
        key=lambda index: (
            primary_scores[index],
            float(candidates[index]["mean_score"]),
            int(candidates[index]["vote_count"]),
        ),
        reverse=True,
    )
    return next(
        (
            rank
            for rank, index in enumerate(ranked_indices, start=1)
            if candidates[index]["is_correct"]
        ),
        None,
    )


def _summarize_ranks(ranks: list[tuple[str, int | None]]) -> dict:
    task_count = len(ranks)
    return {
        "metrics": {
            f"pass@{k}": sum(rank is not None and rank <= k for _, rank in ranks)
            / task_count
            for k in PASS_KS
        },
        "correct_ranks": {
            task_name: rank for task_name, rank in ranks if rank is not None
        },
    }


def summarize(payload: dict) -> dict:
    queries = payload["queries"]
    if not queries:
        raise ValueError("diagnostics contain no queries")
    if any(len(query["ranked_candidates"]) != query["candidate_count"] for query in queries):
        raise ValueError("shared evaluation diagnostics must contain complete candidate pools")
    first_candidates = queries[0]["ranked_candidates"]
    if not first_candidates or "structure_member_scores" not in first_candidates[0]:
        raise ValueError("diagnostics do not contain shared structure-critic member scores")
    member_count = len(first_candidates[0]["structure_member_scores"])
    if member_count < 2:
        raise ValueError("at least two structure-critic members are required")

    method_ranks: dict[str, list[tuple[str, int | None]]] = {
        "mean_score": [],
        "structure_ensemble_mean_z": [],
        "structure_ensemble_median_z": [],
        "structure_ensemble_min_z": [],
        **{f"structure_member_{member}": [] for member in range(member_count)},
    }
    reducers: dict[str, Callable[[list[float]], float]] = {
        "structure_ensemble_mean_z": statistics.fmean,
        "structure_ensemble_median_z": statistics.median,
        "structure_ensemble_min_z": min,
    }

    for query in queries:
        candidates = query["ranked_candidates"]
        task_name = query["task_name"]
        if any(
            len(candidate.get("structure_member_scores", [])) != member_count
            for candidate in candidates
        ):
            raise ValueError(f"inconsistent member count for {task_name}")
        member_scores = [
            [float(candidate["structure_member_scores"][member]) for candidate in candidates]
            for member in range(member_count)
        ]
        standardized = [_standardize(scores) for scores in member_scores]

        method_ranks["mean_score"].append(
            (task_name, _rank(candidates, [float(item["mean_score"]) for item in candidates]))
        )
        for member, scores in enumerate(member_scores):
            method_ranks[f"structure_member_{member}"].append(
                (task_name, _rank(candidates, scores))
            )
        for method, reducer in reducers.items():
            combined = [
                reducer([scores[index] for scores in standardized])
                for index in range(len(candidates))
            ]
            method_ranks[method].append((task_name, _rank(candidates, combined)))

    return {
        "format_version": 1,
        "task_count": len(queries),
        "member_count": member_count,
        "candidate_generation_runs": 1,
        "methods": {
            method: _summarize_ranks(ranks)
            for method, ranks in method_ranks.items()
        },
    }


def main() -> int:
    args = _args()
    payload = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    summary = summarize(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.name}.tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
