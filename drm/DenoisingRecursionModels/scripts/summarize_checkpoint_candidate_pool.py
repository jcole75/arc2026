#!/usr/bin/env python3
"""Summarize label-blind candidate-pool fusion across TTT checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Callable


PASS_KS = (1, 2, 4, 8, 16, 32)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--split-final-intermediate",
        action="store_true",
        help=(
            "Treat the first source-tagged intermediate diagnostic as two "
            "virtual pools (final-only and final-plus-intermediate), while "
            "retaining any additional diagnostics as ordinary pools."
        ),
    )
    return parser.parse_args()


def _query_key(query: dict) -> tuple[str, int]:
    return str(query["task_name"]), int(query["query_index"])


def _standardize_mean_scores(candidates: list[dict]) -> dict[str, float]:
    finite = [
        float(candidate["mean_score"])
        for candidate in candidates
        if math.isfinite(float(candidate["mean_score"]))
    ]
    if not finite:
        return {str(candidate["prediction_hash"]): -1.0 for candidate in candidates}
    mean = statistics.fmean(finite)
    std = statistics.pstdev(finite) or 1.0
    floor = min((value - mean) / std for value in finite) - 1.0
    return {
        str(candidate["prediction_hash"]): (
            (float(candidate["mean_score"]) - mean) / std
            if math.isfinite(float(candidate["mean_score"]))
            else floor
        )
        for candidate in candidates
    }


def _method_summary(
    query_rows: list[dict],
    rank_key: Callable[[dict], tuple],
) -> dict:
    correct_counts = {k: 0 for k in PASS_KS}
    rows = []
    for query in query_rows:
        ranked = sorted(query["candidates"].values(), key=rank_key, reverse=True)
        correct_rank = next(
            (
                rank
                for rank, candidate in enumerate(ranked, start=1)
                if candidate["is_correct"]
            ),
            None,
        )
        for k in PASS_KS:
            correct_counts[k] += int(correct_rank is not None and correct_rank <= k)
        rows.append(
            {
                "task_name": query["task_name"],
                "query_index": query["query_index"],
                "candidate_count": len(ranked),
                "correct_rank": correct_rank,
            }
        )
    count = len(query_rows)
    return {
        "metrics": {f"pass@{k}": correct_counts[k] / count for k in PASS_KS},
        "queries": rows,
    }


def summarize(payloads: list[dict], diagnostics: list[str]) -> dict:
    if len(payloads) < 2:
        raise ValueError("at least two checkpoint diagnostics files are required")
    query_maps = [
        {_query_key(query): query for query in payload["queries"]}
        for payload in payloads
    ]
    query_keys = set(query_maps[0])
    if any(set(query_map) != query_keys for query_map in query_maps[1:]):
        raise ValueError("checkpoint diagnostics contain different query sets")

    query_rows = []
    for key in sorted(query_keys):
        pooled: dict[str, dict] = {}
        for snapshot_index, query_map in enumerate(query_maps):
            candidates = query_map[key]["ranked_candidates"]
            z_scores = _standardize_mean_scores(candidates)
            for fallback_rank, candidate in enumerate(candidates, start=1):
                candidate_hash = str(candidate["prediction_hash"])
                item = pooled.setdefault(
                    candidate_hash,
                    {
                        "prediction_hash": candidate_hash,
                        "is_correct": False,
                        "appearances": 0,
                        "z_scores": [],
                        "ranks": [],
                        "rrf": 0.0,
                        "max_vote_count": 0,
                    },
                )
                rank = int(candidate.get("rank", fallback_rank))
                item["is_correct"] = item["is_correct"] or bool(candidate["is_correct"])
                item["appearances"] += 1
                item["z_scores"].append(z_scores[candidate_hash])
                item["ranks"].append((snapshot_index, rank))
                item["rrf"] += 1.0 / (10.0 + rank)
                item["max_vote_count"] = max(
                    item["max_vote_count"], int(candidate["vote_count"])
                )
        for item in pooled.values():
            item["mean_z"] = statistics.fmean(item["z_scores"])
            item["max_z"] = max(item["z_scores"])
            item["best_rank"] = min(rank for _snapshot, rank in item["ranks"])
        query_rows.append(
            {
                "task_name": key[0],
                "query_index": key[1],
                "candidates": pooled,
            }
        )

    methods = {
        # Frozen primary: prefer candidates reproduced by more TTT snapshots,
        # then compare checkpoint-calibrated Q scores.
        "coverage_then_mean_z": _method_summary(
            query_rows,
            lambda item: (
                item["appearances"],
                item["mean_z"],
                item["max_vote_count"],
                item["prediction_hash"],
            ),
        ),
        "max_z_then_coverage": _method_summary(
            query_rows,
            lambda item: (
                item["max_z"],
                item["appearances"],
                item["mean_z"],
                item["prediction_hash"],
            ),
        ),
        "reciprocal_rank_fusion_k10": _method_summary(
            query_rows,
            lambda item: (
                item["rrf"],
                item["appearances"],
                item["max_z"],
                item["prediction_hash"],
            ),
        ),
        # Exploratory diversity rule: retain candidates that any branch ranks
        # highly before using cross-checkpoint reproduction and calibrated Q
        # scores as tie breakers.  This is useful when branches deliberately
        # trade candidate modes (for example TTT versus post-TTT RL).
        "best_rank_then_coverage": _method_summary(
            query_rows,
            lambda item: (
                -item["best_rank"],
                item["appearances"],
                item["max_z"],
                item["prediction_hash"],
            ),
        ),
    }
    oracle_counts = {
        k: sum(
            any(
                item["is_correct"] and item["best_rank"] <= k
                for item in query["candidates"].values()
            )
            for query in query_rows
        )
        for k in PASS_KS
    }
    return {
        "format_version": 1,
        "diagnostics": diagnostics,
        "checkpoint_count": len(payloads),
        "task_count": len(query_rows),
        "primary_method": "coverage_then_mean_z",
        "oracle_best_snapshot_metrics": {
            f"pass@{k}": oracle_counts[k] / len(query_rows) for k in PASS_KS
        },
        "methods": methods,
    }


def split_final_intermediate_payload(payload: dict) -> tuple[dict, dict]:
    """Recover final-only and combined virtual views from one AIRV run."""
    final_queries = []
    for query in payload["queries"]:
        final_candidates = [
            candidate
            for candidate in query["ranked_candidates"]
            if int(candidate.get("final_vote_count", 0)) > 0
        ]
        if not final_candidates and query["ranked_candidates"]:
            raise ValueError(
                "diagnostic lacks final/intermediate source statistics"
            )
        final_candidates.sort(
            key=lambda candidate: (
                float(candidate["final_mean_score"]),
                int(candidate["final_vote_count"]),
                str(candidate["prediction_hash"]),
            ),
            reverse=True,
        )
        final_queries.append(
            {
                "task_name": query["task_name"],
                "task_group": query.get("task_group"),
                "query_index": query["query_index"],
                "ranked_candidates": [
                    {
                        "rank": rank,
                        "prediction_hash": candidate["prediction_hash"],
                        "vote_count": candidate["final_vote_count"],
                        "mean_score": candidate["final_mean_score"],
                        "is_correct": candidate["is_correct"],
                    }
                    for rank, candidate in enumerate(final_candidates, start=1)
                ],
            }
        )
    final_payload = {"queries": final_queries}
    return final_payload, payload


def expand_first_final_intermediate_payload(
    payloads: list[dict], diagnostics: list[str]
) -> tuple[list[dict], list[str]]:
    """Split the first tagged AIRV source and retain later branch pools."""
    if not payloads:
        raise ValueError("at least one diagnostic is required")
    if len(payloads) != len(diagnostics):
        raise ValueError("payload and diagnostic counts differ")
    final_payload, combined_payload = split_final_intermediate_payload(payloads[0])
    return (
        [final_payload, combined_payload, *payloads[1:]],
        [
            f"{diagnostics[0]}#final-only",
            f"{diagnostics[0]}#final-plus-intermediate",
            *diagnostics[1:],
        ],
    )


def main() -> int:
    args = _parse_args()
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.diagnostics]
    diagnostics = [str(path) for path in args.diagnostics]
    if args.split_final_intermediate:
        payloads, diagnostics = expand_first_final_intermediate_payload(
            payloads, diagnostics
        )
    summary = summarize(payloads, diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.name}.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
