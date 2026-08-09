#!/usr/bin/env python3
"""Analyze label-blind ensembles of heterogeneous ARC candidate pools.

The ARC evaluator stores predictions in ``candidate_diagnostics.json`` using a
canonical prediction hash after inverse augmentation.  That makes exact-grid
agreement comparable across model implementations without loading the models
together.  This script uses correctness labels only after ranking, for metrics
and explicitly named oracle diagnostics.

Input names may include an architecture family::

    --input FAMILY/NAME=/path/to/candidate_diagnostics.json

Sources without a slash are treated as their own family.  Family-balanced
methods give each family equal total mass, preventing several checkpoints or
live/EMA siblings from swamping a genuinely different architecture.

Historical diagnostics contain hashes, not all prediction grids.  The output
therefore evaluates rankings exactly but cannot materialize a submission.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable


DEFAULT_PASS_KS = (1, 2, 5, 10, 32)


@dataclass(frozen=True)
class Source:
    family: str
    name: str
    path: str
    queries: dict[tuple[str, int], dict[str, Any]]


def _query_key(query: dict[str, Any]) -> tuple[str, int]:
    return str(query["task_name"]), int(query["query_index"])


def load_sources(
    items: Iterable[str],
    task_group: str | None = None,
    source_top_k: int | None = None,
) -> list[Source]:
    sources: list[Source] = []
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    for item in items:
        label, separator, path_text = item.partition("=")
        if not separator or not label or not path_text:
            raise ValueError(f"expected [FAMILY/]NAME=PATH, got {item!r}")
        family, slash, name = label.partition("/")
        if not slash:
            name = family
        if not family or not name:
            raise ValueError(f"invalid source label {label!r}")
        if name in seen_names:
            raise ValueError(f"duplicate source name {name!r}")
        seen_names.add(name)

        path = Path(path_text)
        resolved_path = str(path.resolve())
        if resolved_path in seen_paths:
            raise ValueError(f"duplicate source path {resolved_path!r}")
        seen_paths.add(resolved_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_queries = payload.get("queries")
        if not isinstance(raw_queries, list):
            raise ValueError(f"{path} has no query diagnostics")
        if task_group is not None:
            raw_queries = [
                query for query in raw_queries if query.get("task_group") == task_group
            ]
        if not raw_queries:
            raise ValueError(f"{path} has no matching queries")

        queries: dict[tuple[str, int], dict[str, Any]] = {}
        for query in raw_queries:
            if source_top_k is not None:
                query = {
                    **query,
                    "ranked_candidates": query.get("ranked_candidates", [])[:source_top_k],
                }
            key = _query_key(query)
            if key in queries:
                raise ValueError(f"duplicate query {key!r} in {path}")
            candidates = query.get("ranked_candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"query {key!r} in {path} has no candidates")
            hashes = [str(candidate["prediction_hash"]) for candidate in candidates]
            if len(hashes) != len(set(hashes)):
                raise ValueError(f"duplicate prediction hash in query {key!r} from {path}")
            for candidate in candidates:
                votes = int(candidate.get("vote_count", 0))
                if votes < 0:
                    raise ValueError(
                        f"negative vote count in query {key!r} from {path}"
                    )
            candidate_count = int(query.get("candidate_count", len(candidates)))
            if candidate_count < len(candidates):
                raise ValueError(
                    f"candidate_count is smaller than retained candidates in {key!r} from {path}"
                )
            queries[key] = query
        sources.append(Source(family, name, resolved_path, queries))

    if not sources:
        raise ValueError("at least one input is required")
    expected = set(sources[0].queries)
    for source in sources[1:]:
        if set(source.queries) != expected:
            missing = len(expected - set(source.queries))
            extra = len(set(source.queries) - expected)
            raise ValueError(
                f"query set mismatch for {source.name}: missing={missing}, extra={extra}"
            )
    return sources


def _correct_rank(candidates: list[dict[str, Any]]) -> int | None:
    return next(
        (index for index, item in enumerate(candidates, start=1) if item["is_correct"]),
        None,
    )


def _metrics(
    ranks: dict[tuple[str, int], int | None], pass_ks: tuple[int, ...]
) -> dict[str, Any]:
    per_task: dict[str, list[int | None]] = defaultdict(list)
    for (task_name, _query_index), rank in ranks.items():
        per_task[task_name].append(rank)

    result: dict[str, Any] = {
        "task_count": len(per_task),
        "query_count": len(ranks),
        "pass": {},
    }
    for k in pass_ks:
        query_hits = sum(rank is not None and rank <= k for rank in ranks.values())
        strict_tasks = sum(
            all(rank is not None and rank <= k for rank in task_ranks)
            for task_ranks in per_task.values()
        )
        task_fractional_sum = sum(
            sum(rank is not None and rank <= k for rank in task_ranks) / len(task_ranks)
            for task_ranks in per_task.values()
        )
        result["pass"][f"pass@{k}"] = {
            "evaluator_task_macro": task_fractional_sum / max(len(per_task), 1),
            "evaluator_task_macro_numerator": task_fractional_sum,
            "strict_tasks": strict_tasks,
            "strict_task_rate": strict_tasks / max(len(per_task), 1),
            "query_hits": query_hits,
            "query_rate": query_hits / max(len(ranks), 1),
        }
    return result


def _rank_candidates(
    candidates: dict[str, dict[str, Any]],
    key: Callable[[dict[str, Any]], tuple[Any, ...]],
) -> list[dict[str, Any]]:
    # Hash is an explicit deterministic final tie-breaker, never a label signal.
    return sorted(
        candidates.values(),
        key=lambda item: (*key(item), str(item["prediction_hash"])),
        reverse=True,
    )


def _jaccard(left: set[tuple[str, int]], right: set[tuple[str, int]]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def analyze(
    sources: list[Source], pass_ks: tuple[int, ...] = DEFAULT_PASS_KS
) -> dict[str, Any]:
    keys = sorted(sources[0].queries)
    families: dict[str, list[Source]] = defaultdict(list)
    for source in sources:
        families[source.family].append(source)

    single_ranks: dict[str, dict[tuple[str, int], int | None]] = {
        source.name: {} for source in sources
    }
    method_names = (
        "raw_vote",
        "equal_source_vote",
        "family_balanced_vote",
        "equal_source_rrf60",
        "family_balanced_rrf60",
        "family_support",
        "max_source_share",
        "vote2_then_rrf60",
        "family_vote2_then_rrf60",
    )
    method_ranks = {name: {} for name in method_names}
    query_summaries: list[dict[str, Any]] = []
    candidate_overlap_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    unique_candidate_counts: dict[str, list[int]] = defaultdict(list)

    for key in keys:
        pooled: dict[str, dict[str, Any]] = {}
        source_rows: dict[str, list[dict[str, Any]]] = {}
        labels_by_hash: dict[str, bool] = {}

        for source in sources:
            rows = source.queries[key]["ranked_candidates"]
            source_rows[source.name] = rows
            single_ranks[source.name][key] = next(
                (
                    index
                    for index, candidate in enumerate(rows, start=1)
                    if candidate.get("is_correct", False)
                ),
                None,
            )
            total_votes = sum(max(int(row.get("vote_count", 0)), 0) for row in rows)
            total_votes = max(total_votes, 1)
            family_size = len(families[source.family])
            for rank, candidate in enumerate(rows, start=1):
                prediction_hash = str(candidate["prediction_hash"])
                is_correct = bool(candidate.get("is_correct", False))
                if prediction_hash in labels_by_hash and labels_by_hash[prediction_hash] != is_correct:
                    raise ValueError(
                        f"inconsistent label for {key!r} hash {prediction_hash}"
                    )
                labels_by_hash[prediction_hash] = is_correct
                votes = max(int(candidate.get("vote_count", 0)), 0)
                share = votes / total_votes
                mean_score = float(candidate.get("mean_score", 0.0))
                item_out = pooled.setdefault(
                    prediction_hash,
                    {
                        "prediction_hash": prediction_hash,
                        "is_correct": is_correct,
                        "raw_vote": 0.0,
                        "q_weighted_sum": 0.0,
                        "equal_source_vote": 0.0,
                        "family_balanced_vote": 0.0,
                        "equal_source_rrf60": 0.0,
                        "family_balanced_rrf60": 0.0,
                        "max_source_share": 0.0,
                        "sources": set(),
                        "families": set(),
                    },
                )
                item_out["raw_vote"] += votes
                item_out["q_weighted_sum"] += votes * mean_score
                item_out["equal_source_vote"] += share
                item_out["family_balanced_vote"] += share / family_size
                item_out["equal_source_rrf60"] += 1.0 / (60.0 + rank)
                item_out["family_balanced_rrf60"] += (
                    1.0 / (60.0 + rank) / family_size
                )
                item_out["max_source_share"] = max(
                    float(item_out["max_source_share"]), share
                )
                item_out["sources"].add(source.name)
                item_out["families"].add(source.family)

        source_hashes = {
            source.name: {
                str(candidate["prediction_hash"])
                for candidate in source_rows[source.name]
            }
            for source in sources
        }
        source_names = sorted(source_hashes)
        for source_index, left in enumerate(source_names):
            for right in source_names[source_index + 1 :]:
                intersection = source_hashes[left] & source_hashes[right]
                union = source_hashes[left] | source_hashes[right]
                candidate_overlap_rows[f"{left}|{right}"].append(
                    {
                        "intersection": float(len(intersection)),
                        "union": float(len(union)),
                        "jaccard": len(intersection) / len(union) if union else 1.0,
                        "same_top1": float(
                            source_rows[left][0]["prediction_hash"]
                            == source_rows[right][0]["prediction_hash"]
                        ),
                    }
                )
        for source_name, hashes in source_hashes.items():
            other_hashes = set().union(
                *(
                    values
                    for other_name, values in source_hashes.items()
                    if other_name != source_name
                )
            )
            unique_candidate_counts[source_name].append(len(hashes - other_hashes))

        for item_out in pooled.values():
            item_out["source_support"] = len(item_out["sources"])
            item_out["family_support"] = len(item_out["families"])
            item_out["raw_mean_q"] = item_out["q_weighted_sum"] / max(
                float(item_out["raw_vote"]), 1.0
            )

        ranking_keys: dict[str, Callable[[dict[str, Any]], tuple[Any, ...]]] = {
            "raw_vote": lambda item: (
                item["raw_vote"], item["raw_mean_q"], item["family_support"]
            ),
            "equal_source_vote": lambda item: (
                item["equal_source_vote"], item["family_support"], item["raw_mean_q"]
            ),
            "family_balanced_vote": lambda item: (
                item["family_balanced_vote"], item["family_support"], item["raw_mean_q"]
            ),
            "equal_source_rrf60": lambda item: (
                item["equal_source_rrf60"], item["family_support"], item["raw_mean_q"]
            ),
            "family_balanced_rrf60": lambda item: (
                item["family_balanced_rrf60"], item["family_support"], item["raw_mean_q"]
            ),
            "family_support": lambda item: (
                item["family_support"], item["source_support"],
                item["family_balanced_vote"], item["raw_mean_q"]
            ),
            "max_source_share": lambda item: (
                item["max_source_share"], item["family_support"], item["raw_mean_q"]
            ),
        }
        query_result: dict[str, Any] = {
            "task_name": key[0],
            "query_index": key[1],
            "candidate_count": len(pooled),
            "methods": {},
        }
        rankings = {
            method: _rank_candidates(pooled, ranking_key)
            for method, ranking_key in ranking_keys.items()
        }
        for prefix_method, tail_method, composite_name in (
            ("equal_source_vote", "equal_source_rrf60", "vote2_then_rrf60"),
            (
                "family_balanced_vote",
                "family_balanced_rrf60",
                "family_vote2_then_rrf60",
            ),
        ):
            prefix = rankings[prefix_method][:2]
            prefix_hashes = {item["prediction_hash"] for item in prefix}
            rankings[composite_name] = prefix + [
                item
                for item in rankings[tail_method]
                if item["prediction_hash"] not in prefix_hashes
            ]

        for method, ranked in rankings.items():
            rank = _correct_rank(ranked)
            method_ranks[method][key] = rank
            query_result["methods"][method] = {
                "correct_rank": rank,
                "top_hashes": [item["prediction_hash"] for item in ranked[:32]],
            }
        query_summaries.append(query_result)

    single_metrics = {
        name: _metrics(ranks, pass_ks) for name, ranks in single_ranks.items()
    }
    ensemble_metrics = {
        name: _metrics(ranks, pass_ks) for name, ranks in method_ranks.items()
    }

    overlaps: dict[str, Any] = {}
    for k in pass_ks:
        hit_sets = {
            name: {key for key, rank in ranks.items() if rank is not None and rank <= k}
            for name, ranks in single_ranks.items()
        }
        pairs = {}
        names = sorted(hit_sets)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                intersection = hit_sets[left] & hit_sets[right]
                union = hit_sets[left] | hit_sets[right]
                pairs[f"{left}|{right}"] = {
                    "intersection": len(intersection),
                    "union": len(union),
                    "jaccard": _jaccard(hit_sets[left], hit_sets[right]),
                }
        overlaps[f"pass@{k}"] = {
            "pairwise_query_hits": pairs,
            "unique_query_hits": {
                name: len(
                    hits
                    - set().union(*(other for other_name, other in hit_sets.items() if other_name != name))
                )
                for name, hits in hit_sets.items()
            },
        }

    oracle: dict[str, Any] = {"any_source_top_k": {}}
    for k in pass_ks:
        ranks = {
            key: 1
            if any(
                single_ranks[source.name][key] is not None
                and int(single_ranks[source.name][key]) <= k
                for source in sources
            )
            else None
            for key in keys
        }
        oracle["any_source_top_k"][f"pass@{k}"] = _metrics(ranks, (1,))["pass"][
            "pass@1"
        ]
    retained_union = {
        key: 1
        if any(single_ranks[source.name][key] is not None for source in sources)
        else None
        for key in keys
    }
    oracle["retained_candidate_union"] = _metrics(retained_union, (1,))["pass"][
        "pass@1"
    ]

    completeness = {}
    for source in sources:
        observed = [len(query["ranked_candidates"]) for query in source.queries.values()]
        declared = [
            int(query.get("candidate_count", len(query["ranked_candidates"])))
            for query in source.queries.values()
        ]
        truncated = sum(declared_count > observed_count for declared_count, observed_count in zip(declared, observed))
        completeness[source.name] = {
            "truncated_queries": truncated,
            "complete_queries": len(observed) - truncated,
            "observed_candidate_count_min": min(observed),
            "observed_candidate_count_mean": sum(observed) / len(observed),
            "observed_candidate_count_max": max(observed),
            "declared_candidate_count_max": max(declared),
        }

    candidate_overlap = {
        pair: {
            metric: sum(row[metric] for row in rows) / len(rows)
            for metric in ("intersection", "union", "jaccard", "same_top1")
        }
        for pair, rows in candidate_overlap_rows.items()
    }

    return {
        "format_version": 1,
        "label_policy": (
            "ensemble rankings are label-blind; labels are used only for reported "
            "metrics and fields under oracle"
        ),
        "materialization_limit": (
            "historical candidate diagnostics contain hashes, not deep candidate grids; "
            "this analysis cannot emit a submission"
        ),
        "observed_pool_warning": (
            "metrics rank the candidates retained in each diagnostic; queries where "
            "candidate_count exceeds retained length are explicitly marked truncated"
        ),
        "sources": [
            {
                "family": source.family,
                "name": source.name,
                "path": source.path,
            }
            for source in sources
        ],
        "source_count": len(sources),
        "family_count": len(families),
        "task_count": len({key[0] for key in keys}),
        "query_count": len(keys),
        "single_source_metrics": single_metrics,
        "ensemble_metrics": ensemble_metrics,
        "pool_completeness": completeness,
        "candidate_overlap_label_free": candidate_overlap,
        "unique_candidate_count_label_free": {
            name: {
                "mean_per_query": sum(counts) / len(counts),
                "min_per_query": min(counts),
                "max_per_query": max(counts),
            }
            for name, counts in unique_candidate_counts.items()
        },
        "overlap": overlaps,
        "oracle": oracle,
        "queries": query_summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, metavar="[FAMILY/]NAME=PATH")
    parser.add_argument("--task-group")
    parser.add_argument("--pass-k", action="append", type=int, default=None)
    parser.add_argument(
        "--source-top-k",
        type=int,
        help="retain only each source's first K candidates (for example 2 for submission-only replay)",
    )
    parser.add_argument("--expected-task-count", type=int)
    parser.add_argument("--expected-query-count", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pass_ks = tuple(sorted(set(args.pass_k or DEFAULT_PASS_KS)))
    if any(value <= 0 or not math.isfinite(value) for value in pass_ks):
        raise ValueError("pass cutoffs must be positive")
    if args.source_top_k is not None and args.source_top_k <= 0:
        raise ValueError("source-top-k must be positive")
    payload = analyze(
        load_sources(args.input, args.task_group, args.source_top_k), pass_ks
    )
    payload["source_top_k"] = args.source_top_k
    expected_tasks = args.expected_task_count
    expected_queries = args.expected_query_count
    if args.task_group == "arc2_holdout30":
        expected_tasks = 30 if expected_tasks is None else expected_tasks
        expected_queries = 50 if expected_queries is None else expected_queries
    if expected_tasks is not None and payload["task_count"] != expected_tasks:
        raise ValueError(
            f"expected {expected_tasks} tasks, found {payload['task_count']}"
        )
    if expected_queries is not None and payload["query_count"] != expected_queries:
        raise ValueError(
            f"expected {expected_queries} queries, found {payload['query_count']}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    compact = {
        "single_source": {
            name: metrics["pass"] for name, metrics in payload["single_source_metrics"].items()
        },
        "ensemble": {
            name: metrics["pass"] for name, metrics in payload["ensemble_metrics"].items()
        },
        "oracle": payload["oracle"],
        "output": str(args.output),
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
