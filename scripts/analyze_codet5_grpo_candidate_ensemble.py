#!/usr/bin/env python3
"""Evaluate fixed, label-free rerankers over saved CodeT5 AIRV vote pools.

The ranking rules never inspect ARC solutions.  Solutions are loaded only after
the rankings are frozen, to report Top-1/Top-2/oracle and correct-answer rank.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import statistics


VotePool = dict[str, dict[str, int]]


def load_vote_pool(path: Path) -> VotePool:
    with path.open() as handle:
        payload = json.load(handle)
    metadata = payload["scoring_results"]["vote_metadata"]
    pool = {
        task_key: {str(grid): int(count) for grid, count in row["vote_counts"].items()}
        for task_key, row in metadata.items()
    }
    del payload, metadata
    gc.collect()
    return pool


def ranked_candidates(
    pools: dict[str, VotePool],
    labels: tuple[str, ...],
    task_key: str,
    method: str,
) -> list[str]:
    first_seen: dict[str, int] = {}
    counts_by_label: dict[str, dict[str, int]] = {}
    ranks_by_label: dict[str, dict[str, int]] = {}
    for label in labels:
        counts = pools[label][task_key]
        counts_by_label[label] = counts
        ordered = sorted(counts, key=lambda key: -counts[key])
        ranks_by_label[label] = {key: rank for rank, key in enumerate(ordered, 1)}
        for key in counts:
            first_seen.setdefault(key, len(first_seen))

    def score(key: str) -> tuple[float, ...]:
        votes = [counts_by_label[label].get(key, 0) for label in labels]
        ranks = [ranks_by_label[label].get(key) for label in labels]
        present = sum(value > 0 for value in votes)
        if method == "sum_votes":
            return (float(sum(votes)), float(max(votes)), -float(first_seen[key]))
        if method == "max_votes":
            return (float(max(votes)), float(sum(votes)), -float(first_seen[key]))
        if method == "log_votes":
            return (
                sum(math.log1p(value) for value in votes),
                float(sum(votes)),
                -float(first_seen[key]),
            )
        if method == "agreement_then_votes":
            return (float(present), float(sum(votes)), -float(first_seen[key]))
        if method.startswith("rrf_"):
            constant = float(method.split("_", 1)[1])
            rrf = sum(1.0 / (constant + rank) for rank in ranks if rank is not None)
            return (rrf, float(sum(votes)), -float(first_seen[key]))
        raise ValueError(f"unknown method: {method}")

    return sorted(first_seen, key=score, reverse=True)


def evaluate_ranking(
    pools: dict[str, VotePool],
    labels: tuple[str, ...],
    solutions: dict,
    method: str,
) -> dict[str, float | int | list[str]]:
    top1 = top2 = oracle = 0
    correct_ranks: list[int] = []
    top1_ids: list[str] = []
    top2_ids: list[str] = []
    for task_id, answers in solutions.items():
        for item_index, correct in enumerate(answers):
            task_key = f"{task_id}_{item_index}"
            ranked = ranked_candidates(pools, labels, task_key, method)
            correct_key = str(correct)
            if ranked and ranked[0] == correct_key:
                top1 += 1
                top1_ids.append(task_key)
            if correct_key in ranked[:2]:
                top2 += 1
                top2_ids.append(task_key)
            if correct_key in ranked:
                oracle += 1
                correct_ranks.append(ranked.index(correct_key) + 1)
    total = sum(len(answers) for answers in solutions.values())
    return {
        "labels": list(labels),
        "method": method,
        "items": total,
        "top1": top1,
        "top2": top2,
        "oracle": oracle,
        "mean_correct_rank": statistics.mean(correct_ranks) if correct_ranks else None,
        "median_correct_rank": statistics.median(correct_ranks) if correct_ranks else None,
        "top1_ids": top1_ids,
        "top2_ids": top2_ids,
    }


def evaluate_slot_policy(
    pools: dict[str, VotePool],
    first: tuple[str, int],
    second: tuple[str, int],
    solutions: dict,
) -> dict[str, float | int | list[str]]:
    """Evaluate two fixed vote-rank slots, advancing slot two past duplicates."""
    top1 = top2 = oracle = 0
    top1_ids: list[str] = []
    top2_ids: list[str] = []
    all_labels = tuple(dict.fromkeys((first[0], second[0])))
    for task_id, answers in solutions.items():
        for item_index, correct in enumerate(answers):
            task_key = f"{task_id}_{item_index}"
            orders = {}
            for label in all_labels:
                counts = pools[label][task_key]
                orders[label] = sorted(counts, key=lambda key: -counts[key])
            first_order = orders[first[0]]
            second_order = orders[second[0]]
            slot1 = first_order[min(first[1] - 1, len(first_order) - 1)]
            second_index = min(second[1] - 1, len(second_order) - 1)
            slot2 = second_order[second_index]
            while slot2 == slot1 and second_index + 1 < len(second_order):
                second_index += 1
                slot2 = second_order[second_index]
            correct_key = str(correct)
            if slot1 == correct_key:
                top1 += 1
                top1_ids.append(task_key)
            if correct_key in (slot1, slot2):
                top2 += 1
                top2_ids.append(task_key)
            if any(correct_key in pools[label][task_key] for label in all_labels):
                oracle += 1
    total = sum(len(answers) for answers in solutions.values())
    return {
        "method": "fixed_slots",
        "first": {"label": first[0], "rank": first[1]},
        "second": {"label": second[0], "rank": second[1]},
        "items": total,
        "top1": top1,
        "top2": top2,
        "oracle": oracle,
        "top1_ids": top1_ids,
        "top2_ids": top2_ids,
    }


def parse_run(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label or not path:
        raise argparse.ArgumentTypeError("runs must use LABEL=/path/to/run.json")
    return label, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=parse_run)
    parser.add_argument("--solutions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    pools: dict[str, VotePool] = {}
    for label, path in args.run:
        if label in pools:
            raise SystemExit(f"duplicate run label: {label}")
        print(f"loading {label}: {path}", flush=True)
        pools[label] = load_vote_pool(path)
    solutions = json.loads(args.solutions.read_text())

    labels = tuple(pools)
    subsets = [(label,) for label in labels]
    if "control" in pools and "rl_250" in pools:
        subsets.append(("control", "rl_250"))
    if all(label in pools for label in ("control", "rl_250", "rl_500")):
        subsets.append(("control", "rl_250", "rl_500"))
    if len(labels) > 1:
        subsets.append(labels)
    subsets = list(dict.fromkeys(subsets))

    methods = ("sum_votes", "max_votes", "log_votes", "agreement_then_votes", "rrf_10", "rrf_60")
    results = []
    for subset in subsets:
        # All fixed methods reduce to ordinary vote order for a single pool.
        selected_methods = ("sum_votes",) if len(subset) == 1 else methods
        for method in selected_methods:
            row = evaluate_ranking(pools, subset, solutions, method)
            results.append(row)
            print(
                f"{'+'.join(subset):36s} {method:22s} "
                f"top1={row['top1']:3d} top2={row['top2']:3d} "
                f"oracle={row['oracle']:3d} mean_rank={row['mean_correct_rank']:.2f}",
                flush=True,
            )

    slot_results = []
    if "control" in pools:
        for label in labels:
            if label == "control":
                continue
            for first, second in (
                (("control", 1), (label, 2)),
                ((label, 1), ("control", 2)),
            ):
                row = evaluate_slot_policy(pools, first, second, solutions)
                slot_results.append(row)
                print(
                    f"{first[0]}@{first[1]} + {second[0]}@{second[1]:<2d}"
                    f"{'':17s} fixed_slots            "
                    f"top1={row['top1']:3d} top2={row['top2']:3d} oracle={row['oracle']:3d}",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"solutions": str(args.solutions), "results": results, "slot_results": slot_results},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
