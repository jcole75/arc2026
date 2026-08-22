#!/usr/bin/env python3
"""Measure whether label-free AIRV consensus predicts exact correctness.

Ground truth is used only to evaluate calibration.  The candidate vote counts,
vote shares, margins, entropy, and model scores are all available at inference
and are the only candidate reward features considered here.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable


TOP1_SHARE_THRESHOLDS = (0.03, 0.05, 0.10, 0.20, 0.30, 0.50)
CANDIDATE_VOTE_THRESHOLDS = (1, 2, 3, 4, 8, 16)


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return fmean(materialized) if materialized else None


def _binary_auc(scores: list[float], labels: list[bool]) -> float | None:
    """Mann-Whitney AUC with average ranks for tied scores."""

    if len(scores) != len(labels) or not scores:
        raise ValueError("scores and labels must be equally sized and nonempty")
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(order):
        end = start + 1
        value = scores[order[start]]
        while end < len(order) and scores[order[end]] == value:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for index in order[start:end]:
            ranks[index] = average_rank
        start = end
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def _threshold_rows(
    scores: list[float],
    labels: list[bool],
    thresholds: Iterable[float],
) -> list[dict[str, Any]]:
    positives = sum(labels)
    rows = []
    for threshold in thresholds:
        selected = [label for score, label in zip(scores, labels) if score >= threshold]
        correct = sum(selected)
        rows.append(
            {
                "threshold": threshold,
                "selected": len(selected),
                "coverage": len(selected) / len(labels),
                "correct": correct,
                "precision": correct / len(selected) if selected else None,
                "recall_of_correct": correct / positives if positives else None,
            }
        )
    return rows


def _validate_query(query: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    candidates = query.get("ranked_candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("every query must contain ranked candidates")
    ranks = [int(candidate["rank"]) for candidate in candidates]
    if ranks != list(range(1, len(candidates) + 1)):
        raise ValueError("candidate ranks must be contiguous and one-indexed")
    for candidate in candidates:
        votes = int(candidate["vote_count"])
        score = float(candidate["mean_score"])
        if votes <= 0 or not math.isfinite(score):
            raise ValueError("candidate votes must be positive and scores finite")
        if not isinstance(candidate.get("is_correct"), bool):
            raise ValueError("candidate correctness must be boolean")
    correct_ranks = [
        int(candidate["rank"]) for candidate in candidates if candidate["is_correct"]
    ]
    reported_rank = query.get("correct_rank")
    expected_rank = correct_ranks[0] if correct_ranks else None
    if len(correct_ranks) > 1 or (
        None if reported_rank is None else int(reported_rank)
    ) != expected_rank:
        raise ValueError("correct_rank disagrees with ranked candidate labels")
    total_votes = sum(int(candidate["vote_count"]) for candidate in candidates)
    return candidates, total_votes


def analyze_arm(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("format_version", -1)) not in (1, 2):
        raise ValueError("candidate diagnostics format must be 1 or 2")
    queries = payload.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("candidate diagnostics must contain queries")

    identities: set[tuple[str, int]] = set()
    top1_shares: list[float] = []
    top1_margins: list[float] = []
    top1_negative_entropies: list[float] = []
    top1_model_scores: list[float] = []
    top1_labels: list[bool] = []
    candidate_shares: list[float] = []
    candidate_votes: list[float] = []
    candidate_scores: list[float] = []
    candidate_labels: list[bool] = []
    total_views: list[float] = []
    oracle_covered = 0

    for query in queries:
        identity = (str(query["task_name"]), int(query["query_index"]))
        if identity in identities:
            raise ValueError(f"duplicate query identity: {identity}")
        identities.add(identity)
        candidates, views = _validate_query(query)
        total_views.append(float(views))
        votes = [int(candidate["vote_count"]) for candidate in candidates]
        shares = [vote / views for vote in votes]
        entropy = -sum(share * math.log(share) for share in shares)
        normalized_entropy = (
            entropy / math.log(len(candidates)) if len(candidates) > 1 else 0.0
        )
        top1 = candidates[0]
        top1_shares.append(shares[0])
        top1_margins.append((votes[0] - (votes[1] if len(votes) > 1 else 0)) / views)
        top1_negative_entropies.append(-normalized_entropy)
        top1_model_scores.append(float(top1["mean_score"]))
        top1_labels.append(bool(top1["is_correct"]))
        oracle_covered += query.get("correct_rank") is not None
        for candidate, share in zip(candidates, shares):
            candidate_shares.append(share)
            candidate_votes.append(float(candidate["vote_count"]))
            candidate_scores.append(float(candidate["mean_score"]))
            candidate_labels.append(bool(candidate["is_correct"]))

    def split_mean(values: list[float], labels: list[bool], positive: bool) -> float | None:
        return _mean(value for value, label in zip(values, labels) if label is positive)

    return {
        "path": str(path),
        "queries": len(queries),
        "candidate_rows": len(candidate_labels),
        "oracle_covered_queries": oracle_covered,
        "top1_correct_queries": sum(top1_labels),
        "views_per_query": {
            "minimum": min(total_views),
            "maximum": max(total_views),
            "mean": fmean(total_views),
        },
        "query_level": {
            "auc": {
                "top1_vote_share": _binary_auc(top1_shares, top1_labels),
                "top1_vote_margin": _binary_auc(top1_margins, top1_labels),
                "negative_vote_entropy": _binary_auc(
                    top1_negative_entropies, top1_labels
                ),
                "top1_model_score": _binary_auc(top1_model_scores, top1_labels),
            },
            "mean_top1_vote_share": {
                "correct": split_mean(top1_shares, top1_labels, True),
                "wrong": split_mean(top1_shares, top1_labels, False),
            },
            "top1_vote_share_thresholds": _threshold_rows(
                top1_shares, top1_labels, TOP1_SHARE_THRESHOLDS
            ),
        },
        "candidate_level": {
            "correct_candidates": sum(candidate_labels),
            "auc": {
                "vote_share": _binary_auc(candidate_shares, candidate_labels),
                "vote_count": _binary_auc(candidate_votes, candidate_labels),
                "model_score": _binary_auc(candidate_scores, candidate_labels),
            },
            "mean_vote_share": {
                "correct": split_mean(candidate_shares, candidate_labels, True),
                "wrong": split_mean(candidate_shares, candidate_labels, False),
            },
            "vote_count_thresholds": _threshold_rows(
                candidate_votes, candidate_labels, CANDIDATE_VOTE_THRESHOLDS
            ),
        },
    }


def analyze_pair(left: Path, right: Path) -> dict[str, Any]:
    """Evaluate a deployable requirement that two AIRV budgets agree."""

    def query_map(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("format_version", -1)) not in (1, 2):
            raise ValueError("candidate diagnostics format must be 1 or 2")
        result = {}
        for query in payload.get("queries", []):
            identity = (str(query["task_name"]), int(query["query_index"]))
            if identity in result:
                raise ValueError(f"duplicate query identity: {identity}")
            candidates, views = _validate_query(query)
            top1 = candidates[0]
            result[identity] = {
                "prediction_hash": str(top1["prediction_hash"]),
                "vote_share": int(top1["vote_count"]) / views,
                "is_correct": bool(top1["is_correct"]),
            }
        if not result:
            raise ValueError("candidate diagnostics must contain queries")
        return result

    left_queries = query_map(left)
    right_queries = query_map(right)
    if left_queries.keys() != right_queries.keys():
        raise ValueError("paired AIRV diagnostics have different query identities")
    scores: list[float] = []
    labels: list[bool] = []
    matches = 0
    correct_matches = 0
    for identity in sorted(left_queries):
        a, b = left_queries[identity], right_queries[identity]
        matches_top1 = a["prediction_hash"] == b["prediction_hash"]
        if matches_top1 and a["is_correct"] != b["is_correct"]:
            raise ValueError("identical top-one prediction has inconsistent correctness")
        correct = bool(matches_top1 and a["is_correct"])
        matches += matches_top1
        correct_matches += correct
        scores.append(
            min(float(a["vote_share"]), float(b["vote_share"]))
            if matches_top1
            else -1.0
        )
        labels.append(correct)
    return {
        "left": str(left),
        "right": str(right),
        "queries": len(scores),
        "matching_top1_queries": matches,
        "matching_top1_fraction": matches / len(scores),
        "correct_matching_top1_queries": correct_matches,
        "precision_without_share_threshold": (
            correct_matches / matches if matches else None
        ),
        "minimum_vote_share_thresholds": _threshold_rows(
            scores, labels, TOP1_SHARE_THRESHOLDS
        ),
    }


def _parse_arm(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--arm must be NAME=PATH")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("--arm must be NAME=PATH")
    return name, Path(raw_path)


def _parse_pair(value: str) -> tuple[str, str, str]:
    if "=" not in value or "," not in value:
        raise argparse.ArgumentTypeError("--pair must be NAME=LEFT_ARM,RIGHT_ARM")
    name, arms = value.split("=", 1)
    left, right = arms.split(",", 1)
    if not name or not left or not right or left == right:
        raise argparse.ArgumentTypeError("--pair must be NAME=LEFT_ARM,RIGHT_ARM")
    return name, left, right


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", type=_parse_arm, required=True)
    parser.add_argument("--pair", action="append", type=_parse_pair, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = [name for name, _ in args.arm]
    if len(names) != len(set(names)):
        raise ValueError("arm names must be unique")
    arm_paths = dict(args.arm)
    pair_names = [name for name, _, _ in args.pair]
    if len(pair_names) != len(set(pair_names)):
        raise ValueError("pair names must be unique")
    for _, left, right in args.pair:
        if left not in arm_paths or right not in arm_paths:
            raise ValueError("paired AIRV arm is not present in --arm inputs")
    result = {
        "format_version": 1,
        "label_informed_diagnostic": True,
        "ground_truth_used_for_training": False,
        "deployable_reward_features": [
            "candidate_vote_count",
            "candidate_vote_share",
            "top1_vote_margin",
            "vote_entropy",
            "candidate_model_score",
        ],
        "arms": {name: analyze_arm(path) for name, path in args.arm},
        "pairs": {
            name: analyze_pair(arm_paths[left], arm_paths[right])
            for name, left, right in args.pair
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
