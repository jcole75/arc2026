#!/usr/bin/env python3
"""Evaluate an equal-weight, per-query standardized structure-critic ensemble."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _query_key(query: dict) -> tuple[str, int]:
    return query["task_name"], int(query["query_index"])


def _standardize_scores(candidates: dict[str, dict]) -> dict[str, float]:
    """Z-score finite critic scores while keeping impossible candidates last."""
    finite_values = [
        float(item["structure_score"])
        for item in candidates.values()
        if math.isfinite(float(item["structure_score"]))
    ]
    if not finite_values:
        return {candidate_hash: -1.0 for candidate_hash in candidates}
    mean = statistics.fmean(finite_values)
    std = statistics.pstdev(finite_values) or 1.0
    finite_standardized = [(value - mean) / std for value in finite_values]
    nonfinite_floor = min(finite_standardized) - 1.0
    return {
        candidate_hash: (
            (float(item["structure_score"]) - mean) / std
            if math.isfinite(float(item["structure_score"]))
            else nonfinite_floor
        )
        for candidate_hash, item in candidates.items()
    }


def main() -> int:
    args = _args()
    if len(args.diagnostics) < 2:
        raise ValueError("at least two critic diagnostics files are required")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.diagnostics]
    query_maps = [
        {_query_key(query): query for query in payload["queries"]}
        for payload in payloads
    ]
    query_keys = set(query_maps[0])
    if any(set(query_map) != query_keys for query_map in query_maps[1:]):
        raise ValueError("critic diagnostics contain different query sets")

    pass_ks = [1, 2, 4, 8, 16, 32]
    correct_counts = {k: 0 for k in pass_ks}
    rows = []
    for key in sorted(query_keys):
        seed_candidates = []
        correct_hashes = set()
        for query_map in query_maps:
            candidates = {
                item["prediction_hash"]: item
                for item in query_map[key]["ranked_candidates"]
            }
            seed_candidates.append(candidates)
            correct_hashes.update(
                candidate_hash
                for candidate_hash, item in candidates.items()
                if item["is_correct"]
            )

        candidate_hashes = [set(items) for items in seed_candidates]
        if any(hashes != candidate_hashes[0] for hashes in candidate_hashes[1:]):
            raise ValueError(
                f"critic diagnostics contain different candidate pools for {key}; "
                "rerun with full structure-critic diagnostics and matched inference"
            )
        shared_hashes = candidate_hashes[0]
        standardized_scores = [
            _standardize_scores(candidates) for candidates in seed_candidates
        ]

        ranked = sorted(
            shared_hashes,
            key=lambda candidate_hash: (
                statistics.fmean(
                    scores[candidate_hash] for scores in standardized_scores
                ),
                statistics.fmean(
                    float(candidates[candidate_hash]["mean_score"])
                    for candidates in seed_candidates
                ),
            ),
            reverse=True,
        )
        correct_rank = next(
            (
                rank
                for rank, candidate_hash in enumerate(ranked, start=1)
                if candidate_hash in correct_hashes
            ),
            None,
        )
        for k in pass_ks:
            correct_counts[k] += int(correct_rank is not None and correct_rank <= k)
        rows.append(
            {
                "task_name": key[0],
                "query_index": key[1],
                "shared_candidate_count": len(shared_hashes),
                "correct_rank": correct_rank,
            }
        )

    task_count = len(rows)
    summary = {
        "format_version": 1,
        "method": (
            "equal_weight_mean_of_per_query_standardized_finite_structure_scores;"
            " nonfinite_scores_rank_below_finite_scores"
        ),
        "diagnostics": [str(path) for path in args.diagnostics],
        "candidate_pools_identical": True,
        "task_count": task_count,
        "metrics": {f"pass@{k}": correct_counts[k] / task_count for k in pass_ks},
        "queries": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.name}.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
