#!/usr/bin/env python3
"""Fuse ARC candidate diagnostics without using labels in the ranking rule."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Named candidate_diagnostics.json input; repeat as needed.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pass-k",
        type=int,
        action="append",
        default=None,
        help="Reported pass cutoff; defaults to 1, 2, 5, 10, and 32.",
    )
    return parser.parse_args()


def load_inputs(items: list[str]) -> list[tuple[str, dict[str, Any]]]:
    loaded = []
    for item in items:
        name, separator, path_text = item.partition("=")
        if not separator or not name or not path_text:
            raise ValueError(f"expected NAME=PATH, got {item!r}")
        path = Path(path_text)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload.get("queries"), list):
            raise ValueError(f"{path} has no query diagnostics")
        loaded.append((name, payload))
    return loaded


def query_key(query: dict[str, Any]) -> tuple[str, int]:
    return str(query["task_name"]), int(query["query_index"])


def main() -> int:
    args = parse_args()
    pass_ks = sorted(set(args.pass_k or [1, 2, 5, 10, 32]))
    inputs = load_inputs(args.input)
    indexed = [
        (name, {query_key(query): query for query in payload["queries"]})
        for name, payload in inputs
    ]
    expected = set(indexed[0][1])
    for name, queries in indexed[1:]:
        if set(queries) != expected:
            raise ValueError(f"query set mismatch for {name}")

    fused_queries = []
    task_hits: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    source_solved: dict[str, set[str]] = defaultdict(set)
    fused_solved: set[str] = set()

    for key in sorted(expected):
        task_name, query_index = key
        candidates: dict[str, dict[str, Any]] = {}
        for source_name, queries in indexed:
            query = queries[key]
            correct_rank = query.get("correct_rank")
            if correct_rank is not None and int(correct_rank) <= max(pass_ks):
                source_solved[source_name].add(task_name)
            for candidate in query["ranked_candidates"]:
                prediction_hash = str(candidate["prediction_hash"])
                votes = int(candidate["vote_count"])
                item = candidates.setdefault(
                    prediction_hash,
                    {
                        "prediction_hash": prediction_hash,
                        "vote_count": 0,
                        "score_sum": 0.0,
                        "source_count": 0,
                        "sources": [],
                        "is_correct": False,
                    },
                )
                item["vote_count"] += votes
                item["score_sum"] += float(candidate["mean_score"]) * votes
                item["source_count"] += 1
                item["sources"].append(source_name)
                item["is_correct"] = bool(
                    item["is_correct"] or candidate.get("is_correct", False)
                )

        ranked = []
        for item in candidates.values():
            votes = int(item["vote_count"])
            ranked.append(
                {
                    **item,
                    "mean_score": item["score_sum"] / max(votes, 1),
                }
            )
        # Label-blind ARC vote semantics: aggregate equal-view vote counts,
        # then break ties with vote-weighted mean confidence.
        ranked.sort(
            key=lambda item: (
                int(item["vote_count"]),
                float(item["mean_score"]),
                str(item["prediction_hash"]),
            ),
            reverse=True,
        )
        correct_rank = next(
            (
                index
                for index, candidate in enumerate(ranked, start=1)
                if candidate["is_correct"]
            ),
            None,
        )
        if correct_rank is not None:
            fused_solved.add(task_name)
        for k in pass_ks:
            task_hits[task_name][k].append(
                float(correct_rank is not None and correct_rank <= k)
            )
        fused_queries.append(
            {
                "task_name": task_name,
                "query_index": query_index,
                "candidate_count": len(ranked),
                "correct_rank": correct_rank,
                "ranked_candidates": [
                    {
                        "rank": index,
                        "prediction_hash": candidate["prediction_hash"],
                        "vote_count": candidate["vote_count"],
                        "mean_score": candidate["mean_score"],
                        "source_count": candidate["source_count"],
                        "sources": candidate["sources"],
                        "is_correct": candidate["is_correct"],
                    }
                    for index, candidate in enumerate(ranked, start=1)
                ],
            }
        )

    task_scores = {
        task_name: {
            k: sum(query_hits) / len(query_hits)
            for k, query_hits in by_k.items()
        }
        for task_name, by_k in task_hits.items()
    }
    pass_scores = {
        f"pass@{k}": sum(scores[k] for scores in task_scores.values())
        / len(task_scores)
        for k in pass_ks
    }
    unique_by_source = {
        name: sorted(
            solved
            - set().union(
                *(
                    other_solved
                    for other_name, other_solved in source_solved.items()
                    if other_name != name
                )
            )
        )
        for name, solved in source_solved.items()
    }
    payload = {
        "format_version": 1,
        "ranking": "sum vote counts, then vote-weighted mean confidence",
        "inputs": [name for name, _payload in inputs],
        "query_count": len(expected),
        "task_count": len(task_scores),
        "pass_scores": pass_scores,
        "fused_solved_through_max_k": sorted(fused_solved),
        "source_solved_through_max_k": {
            name: sorted(solved) for name, solved in source_solved.items()
        },
        "source_unique_solves_through_max_k": unique_by_source,
        "queries": fused_queries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**pass_scores, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
