#!/usr/bin/env python3
"""Summarize a compute-matched pool of ARC candidate-diagnostic files.

The input files are ordinary evaluator ``candidate_diagnostics.json`` files
from independent stochastic trajectories.  This tool deliberately keeps three
quantities separate:

* vote selection (the deployable historical ARC policy),
* Q selection (a calibration diagnostic, not a promoted policy), and
* oracle availability (whether any generated candidate is correct).

Labels are used only after aggregation to report ranks.  They never take part
in the vote or Q ranking.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Callable


DEFAULT_PASS_KS = (1, 2, 5, 10, 32)


def _parse_inputs(items: list[str]) -> list[tuple[str, dict[str, Any]]]:
    loaded: list[tuple[str, dict[str, Any]]] = []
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


def _query_key(query: dict[str, Any]) -> tuple[str, int]:
    return str(query["task_name"]), int(query["query_index"])


def _rank(
    candidates: dict[str, dict[str, Any]],
    key: Callable[[dict[str, Any]], tuple[float, float, str]],
) -> list[dict[str, Any]]:
    return sorted(candidates.values(), key=key, reverse=True)


def _rank_of_correct(candidates: list[dict[str, Any]]) -> int | None:
    return next(
        (index for index, item in enumerate(candidates, start=1) if item["is_correct"]),
        None,
    )


def _pass_metrics(
    per_task: dict[str, list[dict[str, int | None]]],
    pass_ks: tuple[int, ...],
    task_aggregation: str = "all",
) -> dict[str, dict[str, float]]:
    if task_aggregation not in {"all", "fractional"}:
        raise ValueError(f"unsupported task aggregation: {task_aggregation}")
    result: dict[str, dict[str, float]] = {}
    for policy in ("vote", "q", "oracle"):
        result[policy] = {}
        for k in pass_ks:
            task_hits = []
            for rows in per_task.values():
                if policy == "oracle":
                    query_hits = [row[policy] is not None for row in rows]
                else:
                    query_hits = [
                        row[policy] is not None and int(row[policy]) <= k
                        for row in rows
                    ]
                if task_aggregation == "all":
                    task_hits.append(float(all(query_hits)))
                else:
                    task_hits.append(
                        sum(float(hit) for hit in query_hits) / max(len(query_hits), 1)
                    )
            result[policy][f"pass@{k}"] = sum(task_hits) / max(len(task_hits), 1)
    return result


def summarize(
    inputs: list[tuple[str, dict[str, Any]]],
    pass_ks: tuple[int, ...] = DEFAULT_PASS_KS,
    task_aggregation: str = "all",
) -> dict[str, Any]:
    if not inputs:
        raise ValueError("at least one trajectory input is required")
    indexed = [
        (name, {_query_key(query): query for query in payload["queries"]})
        for name, payload in inputs
    ]
    expected = set(indexed[0][1])
    for name, queries in indexed[1:]:
        if set(queries) != expected:
            raise ValueError(f"query set mismatch for {name}")

    summaries = []
    per_task: dict[str, list[dict[str, int | None]]] = defaultdict(list)
    for task_name, query_index in sorted(expected):
        candidates: dict[str, dict[str, Any]] = {}
        for source_name, queries in indexed:
            for candidate in queries[(task_name, query_index)]["ranked_candidates"]:
                prediction_hash = str(candidate["prediction_hash"])
                votes = int(candidate.get("vote_count", 0))
                mean_score = float(candidate.get("mean_score", 0.0))
                item = candidates.setdefault(
                    prediction_hash,
                    {
                        "prediction_hash": prediction_hash,
                        "vote_count": 0,
                        "score_sum": 0.0,
                        "is_correct": False,
                        "sources": [],
                    },
                )
                item["vote_count"] += votes
                item["score_sum"] += votes * mean_score
                item["is_correct"] = bool(
                    item["is_correct"] or candidate.get("is_correct", False)
                )
                item["sources"].append(source_name)
        for item in candidates.values():
            item["mean_score"] = item["score_sum"] / max(int(item["vote_count"]), 1)
        vote_ranked = _rank(
            candidates,
            lambda item: (
                float(item["vote_count"]),
                float(item["mean_score"]),
                str(item["prediction_hash"]),
            ),
        )
        q_ranked = _rank(
            candidates,
            lambda item: (
                float(item["mean_score"]),
                float(item["vote_count"]),
                str(item["prediction_hash"]),
            ),
        )
        vote_rank = _rank_of_correct(vote_ranked)
        q_rank = _rank_of_correct(q_ranked)
        oracle_rank = 1 if vote_rank is not None else None
        per_task[task_name].append(
            {"vote": vote_rank, "q": q_rank, "oracle": oracle_rank}
        )
        summaries.append(
            {
                "task_name": task_name,
                "query_index": query_index,
                "candidate_count": len(candidates),
                "vote_correct_rank": vote_rank,
                "q_correct_rank": q_rank,
                "oracle_has_correct_candidate": oracle_rank is not None,
                "vote_ranked_candidates": vote_ranked,
                "q_ranked_candidates": q_ranked,
            }
        )

    metrics = _pass_metrics(per_task, pass_ks, task_aggregation)
    return {
        "format_version": 1,
        "task_aggregation": task_aggregation,
        "ranking": {
            "vote": "sum vote_count, then vote-weighted mean Q",
            "q": "mean Q, then vote_count",
            "oracle": "candidate availability; not a deployable ranker",
        },
        "inputs": [name for name, _payload in inputs],
        "trajectory_count": len(inputs),
        "query_count": len(summaries),
        "task_count": len(per_task),
        "pass_metrics": metrics,
        "queries": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pass-k", action="append", type=int, default=None)
    parser.add_argument(
        "--task-aggregation",
        choices=("all", "fractional"),
        default="all",
        help=(
            "How to combine multiple query outputs within one ARC task. "
            "Use fractional to match evaluators/arc.py pass metrics."
        ),
    )
    args = parser.parse_args()
    pass_ks = tuple(sorted(set(args.pass_k or DEFAULT_PASS_KS)))
    if any(value <= 0 for value in pass_ks):
        raise ValueError("pass cutoffs must be positive")
    payload = summarize(
        _parse_inputs(args.input),
        pass_ks,
        task_aggregation=args.task_aggregation,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["pass_metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
