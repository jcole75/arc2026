#!/usr/bin/env python3
"""Conservative cross-split study for CodeT5 legacy-metadata candidates.

Select policies on one report/split and evaluate them on disjoint challenge IDs
from another report.  The filtering study always preserves vote top-2, so it
cannot change the submitted baseline grids; oracle retention measures whether
the reduced pool remains useful for later reranking.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

from scripts.analyze_codet5_legacy_metadata import _grid_key, _load, _records


FEATURES = (
    "available",
    "strict",
    "match",
    "size_body",
    "height",
    "width",
    "palette_order",
    "palette_set",
    "rectangular",
    "confidence_alignment",
    "sequence_score",
    "all_avg_logprob",
    "prefix_avg_logprob",
    "prefix_min_logprob",
    "prefix_p10_logprob",
    "body_avg_logprob",
    "body_min_logprob",
    "body_p10_logprob",
    "height_avg_logprob",
    "width_avg_logprob",
    "palette_avg_logprob",
    "prefix_minus_body_logprob",
)


def _compact(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact = []
    for record in records:
        correct_key = _grid_key(record["correct"])
        candidates = []
        for candidate in record["candidates"]:
            candidates.append(
                {
                    "order": int(candidate["order"]),
                    "votes": int(candidate["votes"]),
                    "correct": candidate["key"] == correct_key,
                    "features": candidate["features"],
                }
            )
        compact.append(
            {
                "task_key": record["task_key"],
                "challenge_id": record["challenge_id"],
                "item_weight": float(record["item_weight"]),
                "candidates": candidates,
            }
        )
    return compact


def _load_compact(report: Path, solutions: Path) -> list[dict[str, Any]]:
    return _compact(_records(_load(report), _load(solutions)))


def _vote_rank(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(candidates, key=lambda row: (row["votes"], -row["order"]), reverse=True)


def _policy_rank(candidates: list[dict[str, Any]], policy: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = _vote_rank(candidates)
    mode = policy["mode"]
    feature = policy.get("feature")
    weight = float(policy.get("weight", 0.0))

    if mode == "votes":
        return baseline

    def feature_value(row: dict[str, Any]) -> float:
        return float(row["features"].get(feature, 0.0))

    if mode == "tie":
        return sorted(
            candidates,
            key=lambda row: (row["votes"], weight * feature_value(row), -row["order"]),
            reverse=True,
        )

    def additive(row: dict[str, Any]) -> float:
        return math.log1p(float(row["votes"])) + weight * feature_value(row)

    if mode == "additive":
        return sorted(candidates, key=lambda row: (additive(row), -row["order"]), reverse=True)
    if mode == "slot2_additive":
        first = baseline[0]
        rest = [row for row in candidates if row is not first]
        return [first, *sorted(rest, key=lambda row: (additive(row), -row["order"]), reverse=True)]
    raise ValueError(mode)


def _score(records: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, float]:
    challenges = {row["challenge_id"] for row in records}
    top1 = top2 = topmax = 0.0
    item_top1 = item_top2 = oracle_items = 0
    for record in records:
        ranked = _policy_rank(record["candidates"], policy)
        weight = record["item_weight"]
        hit1 = bool(ranked and ranked[0]["correct"])
        hit2 = any(row["correct"] for row in ranked[:2])
        oracle = any(row["correct"] for row in ranked)
        top1 += weight * hit1
        top2 += weight * hit2
        topmax += weight * oracle
        item_top1 += hit1
        item_top2 += hit2
        oracle_items += oracle
    denom = max(1, len(challenges))
    return {
        "top1": top1 / denom,
        "top2": top2 / denom,
        "topmax": topmax / denom,
        "item_top1": item_top1,
        "item_top2": item_top2,
        "oracle_items": oracle_items,
        "items": len(records),
        "challenges": len(challenges),
    }


def _policies() -> list[dict[str, Any]]:
    values = [{"name": "votes", "mode": "votes"}]
    for feature in FEATURES:
        for sign in (-1.0, 1.0):
            values.append(
                {
                    "name": f"tie_{feature}_{'pos' if sign > 0 else 'neg'}",
                    "mode": "tie",
                    "feature": feature,
                    "weight": sign,
                }
            )
        for weight in (-4.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 4.0):
            suffix = str(weight).replace("-", "neg").replace(".", "p")
            for mode in ("additive", "slot2_additive"):
                values.append(
                    {
                        "name": f"{mode}_{feature}_{suffix}",
                        "mode": mode,
                        "feature": feature,
                        "weight": weight,
                    }
                )
    return values


def _conditions() -> list[tuple[str, Callable[[dict[str, Any]], bool]]]:
    specs: list[tuple[str, Callable[[dict[str, Any]], bool]]] = [("none", lambda row: False)]
    for feature in ("strict", "match", "size_body", "height", "width", "palette_order", "palette_set"):
        for threshold in (0.0, 0.5, 0.999999):
            label = str(threshold).replace(".", "p")
            specs.append(
                (
                    f"{feature}_gt_{label}",
                    lambda row, f=feature, t=threshold: float(row["features"].get(f, 0.0)) > t,
                )
            )
    specs.extend(
        [
            (
                "dimensions_any",
                lambda row: any(float(row["features"].get(f, 0.0)) > 0 for f in ("size_body", "height", "width")),
            ),
            (
                "dimensions_all",
                lambda row: all(float(row["features"].get(f, 0.0)) >= 1 for f in ("size_body", "height", "width")),
            ),
            (
                "metadata_any",
                lambda row: any(float(row["features"].get(f, 0.0)) > 0 for f in ("strict", "match", "palette_set")),
            ),
        ]
    )
    return specs


def _filter_stats(
    records: list[dict[str, Any]],
    top_k: int,
    condition: Callable[[dict[str, Any]], bool],
) -> dict[str, float]:
    retained_total = retained_oracle = oracle = 0
    for record in records:
        baseline = _vote_rank(record["candidates"])
        keep_ids = {id(row) for row in baseline[: max(2, top_k)]}
        keep_ids.update(id(row) for row in record["candidates"] if condition(row))
        retained_total += len(keep_ids)
        correct = [row for row in record["candidates"] if row["correct"]]
        oracle += bool(correct)
        retained_oracle += bool(correct and id(correct[0]) in keep_ids)
    return {
        "mean_candidates": retained_total / max(1, len(records)),
        "oracle_items": oracle,
        "retained_oracle_items": retained_oracle,
        "oracle_retention": retained_oracle / max(1, oracle),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-report", type=Path, required=True)
    parser.add_argument("--train-solutions", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--validation-solutions", type=Path, required=True)
    parser.add_argument("--exclude-ids", type=Path, help="IDs to exclude from validation, normally train split IDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = _load_compact(args.train_report, args.train_solutions)
    validation_all = _load_compact(args.validation_report, args.validation_solutions)
    excluded = set(args.exclude_ids.read_text().split()) if args.exclude_ids else set()
    validation = [row for row in validation_all if row["challenge_id"] not in excluded]

    policies = _policies()
    baseline_train = _score(train, policies[0])
    baseline_validation = _score(validation, policies[0])
    rows = []
    for policy in policies:
        train_score = _score(train, policy)
        validation_score = _score(validation, policy)
        rows.append({"policy": policy, "train": train_score, "validation": validation_score})

    train_nonhurting = [
        row
        for row in rows
        if row["train"]["top1"] >= baseline_train["top1"]
        and row["train"]["top2"] >= baseline_train["top2"]
    ]
    train_nonhurting.sort(
        key=lambda row: (
            row["train"]["top2"],
            row["train"]["top1"],
            row["validation"]["top2"],
            row["validation"]["top1"],
        ),
        reverse=True,
    )

    filters = []
    for name, condition in _conditions():
        for top_k in (2, 4, 8, 16, 32, 64, 128, 256):
            train_stats = _filter_stats(train, top_k, condition)
            validation_stats = _filter_stats(validation, top_k, condition)
            filters.append(
                {
                    "name": f"top{top_k}_or_{name}",
                    "top_k": top_k,
                    "condition": name,
                    "train": train_stats,
                    "validation": validation_stats,
                }
            )
    train_full_retention = [row for row in filters if row["train"]["oracle_retention"] >= 1.0]
    train_full_retention.sort(
        key=lambda row: (row["train"]["mean_candidates"], -row["validation"]["oracle_retention"])
    )

    payload = {
        "train_report": str(args.train_report),
        "validation_report": str(args.validation_report),
        "excluded_validation_ids": sorted(excluded),
        "baseline_train": baseline_train,
        "baseline_validation": baseline_validation,
        "policy_count": len(policies),
        "train_nonhurting_policies": train_nonhurting,
        "filter_count": len(filters),
        "train_full_oracle_retention_filters": train_full_retention,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")

    print("baseline train", baseline_train)
    print("baseline validation", baseline_validation)
    print("top train-nonhurting policies")
    for row in train_nonhurting[:20]:
        print(row["policy"]["name"], "train", row["train"], "validation", row["validation"])
    print("smallest train-full-retention filters")
    for row in train_full_retention[:20]:
        print(row["name"], "train", row["train"], "validation", row["validation"])


if __name__ == "__main__":
    main()
