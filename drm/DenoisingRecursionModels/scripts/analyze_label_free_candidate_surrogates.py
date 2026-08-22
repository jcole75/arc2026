#!/usr/bin/env python3
"""Evaluate fixed label-free ARC candidate-ranking surrogates post hoc.

The policies in this file only consume inference-time candidate statistics.
Ground-truth ``is_correct`` fields are used after ranking, solely to measure how
well each pre-specified policy would have ranked the candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


Candidate = dict[str, Any]
Score = tuple[float | str, ...]


def _finite_score(candidate: Candidate) -> float:
    value = float(candidate.get("mean_score", float("-inf")))
    return value if math.isfinite(value) else float("-inf")


def _vote_count(candidate: Candidate) -> float:
    value = float(candidate.get("vote_count", 0.0))
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _clipped_probability(candidate: Candidate) -> float:
    return min(max(_finite_score(candidate), 1e-6), 1.0 - 1e-6)


def _current_votes(candidate: Candidate) -> Score:
    return (_vote_count(candidate), _finite_score(candidate))


def _mean_score(candidate: Candidate) -> Score:
    return (_finite_score(candidate), _vote_count(candidate))


def _consensus_odds(candidate: Candidate) -> Score:
    """Combine repeated support with candidate confidence as log evidence."""
    probability = _clipped_probability(candidate)
    score = math.log1p(_vote_count(candidate)) + math.log(
        probability / (1.0 - probability)
    )
    return (score, _vote_count(candidate), _finite_score(candidate))


def _confidence_support(candidate: Candidate) -> Score:
    """Confidence weighted by the square root of independent vote support."""
    confidence = _finite_score(candidate)
    score = (
        confidence * math.sqrt(_vote_count(candidate))
        if math.isfinite(confidence)
        else float("-inf")
    )
    return (score, _vote_count(candidate), _finite_score(candidate))


def _halt_confidence_mass(candidate: Candidate) -> Score:
    """Sum the evaluator's per-view halt confidence for an answer cluster.

    ``mean_score`` is the mean sigmoid halt score of the views producing one
    decoded grid, while ``vote_count`` is the number of those views.  Their
    product therefore reconstructs the cluster's total confidence mass.  This
    is the exact aggregation form used by CAPO's inference-time consistency
    rule, but with DRM's halt confidence in place of autoregressive sequence
    likelihood; the name keeps that material adaptation explicit.
    """

    confidence = _finite_score(candidate)
    score = (
        confidence * _vote_count(candidate)
        if math.isfinite(confidence)
        else float("-inf")
    )
    return (score, _vote_count(candidate), confidence)


POLICIES: dict[str, Callable[[Candidate], Score]] = {
    "current_votes": _current_votes,
    "mean_score": _mean_score,
    "consensus_odds": _consensus_odds,
    "confidence_support": _confidence_support,
    "halt_confidence_mass": _halt_confidence_mass,
}


def rank_candidates(
    candidates: list[Candidate], policy: str
) -> list[Candidate]:
    """Rank without consulting labels; hashes make exact ties deterministic."""
    try:
        score_fn = POLICIES[policy]
    except KeyError as exc:
        raise ValueError(f"unknown policy: {policy}") from exc
    return sorted(
        candidates,
        key=lambda candidate: (
            score_fn(candidate),
            str(candidate.get("prediction_hash", "")),
        ),
        reverse=True,
    )


def _task_weighted(values: list[tuple[str, float]]) -> float | None:
    if not values:
        return None
    by_task: dict[str, list[float]] = defaultdict(list)
    for task_name, value in values:
        by_task[task_name].append(value)
    return statistics.fmean(
        statistics.fmean(task_values) for task_values in by_task.values()
    )


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def evaluate_policy(
    diagnostics: dict[str, Any], policy: str, pass_ks: list[int]
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total_candidates = 0
    total_correct_candidates = 0

    for query in diagnostics.get("queries", ()):
        candidates = list(query.get("ranked_candidates", ()))
        ranked = rank_candidates(candidates, policy)
        total_candidates += len(ranked)
        total_correct_candidates += sum(bool(c.get("is_correct")) for c in ranked)
        correct_ranks = [
            rank
            for rank, candidate in enumerate(ranked, start=1)
            if candidate.get("is_correct")
        ]
        correct_rank = min(correct_ranks) if correct_ranks else None

        pairwise: list[float] = []
        score_fn = POLICIES[policy]
        correct = [c for c in candidates if c.get("is_correct")]
        incorrect = [c for c in candidates if not c.get("is_correct")]
        for positive in correct:
            positive_score = score_fn(positive)
            for negative in incorrect:
                negative_score = score_fn(negative)
                pairwise.append(
                    1.0
                    if positive_score > negative_score
                    else 0.5
                    if positive_score == negative_score
                    else 0.0
                )

        rows.append(
            {
                "task_name": str(query.get("task_name", "")),
                "task_group": query.get("task_group"),
                "query_index": int(query.get("query_index", 0)),
                "candidate_count": len(ranked),
                "correct_rank": correct_rank,
                "pairwise_auc": _mean(pairwise),
            }
        )

    result: dict[str, Any] = {
        "query_count": len(rows),
        "candidate_count": total_candidates,
        "correct_candidate_count": total_correct_candidates,
        "candidate_correct_prevalence": (
            total_correct_candidates / total_candidates if total_candidates else None
        ),
        "oracle_covered_queries": sum(row["correct_rank"] is not None for row in rows),
        "oracle_coverage": (
            sum(row["correct_rank"] is not None for row in rows) / len(rows)
            if rows
            else None
        ),
        "mrr": _mean(
            [
                1.0 / row["correct_rank"] if row["correct_rank"] is not None else 0.0
                for row in rows
            ]
        ),
        "mean_correct_rank_covered_only": _mean(
            [float(row["correct_rank"]) for row in rows if row["correct_rank"] is not None]
        ),
        "mean_within_query_pairwise_auc_covered_only": _mean(
            [float(row["pairwise_auc"]) for row in rows if row["pairwise_auc"] is not None]
        ),
        "pass_at_k": {},
        "task_weighted_pass_at_k": {},
    }
    for k in pass_ks:
        outcomes = [
            float(row["correct_rank"] is not None and row["correct_rank"] <= k)
            for row in rows
        ]
        result["pass_at_k"][str(k)] = _mean(outcomes)
        result["task_weighted_pass_at_k"][str(k)] = _task_weighted(
            [(row["task_name"], outcome) for row, outcome in zip(rows, outcomes)]
        )
    return result


def analyze_inputs(inputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    analyses: dict[str, Any] = {}
    for label, diagnostics in inputs.items():
        declared = [int(k) for k in diagnostics.get("pass_Ks", ())]
        pass_ks = sorted(set([1, 2, 5, *declared]))
        analyses[label] = {
            "source_pass_Ks": declared,
            "policies": {
                policy: evaluate_policy(diagnostics, policy, pass_ks)
                for policy in POLICIES
            },
        }
    comparisons: dict[str, Any] = {}
    for policy in POLICIES:
        if policy == "current_votes":
            continue
        comparisons[policy] = {}
        for metric, accessor in {
            "pass_at_1": lambda value: value["pass_at_k"]["1"],
            "pass_at_2": lambda value: value["pass_at_k"]["2"],
            "pass_at_5": lambda value: value["pass_at_k"]["5"],
            "mrr": lambda value: value["mrr"],
            "pairwise_auc": lambda value: value[
                "mean_within_query_pairwise_auc_covered_only"
            ],
        }.items():
            counts = {"wins": 0, "ties": 0, "losses": 0}
            deltas: list[float] = []
            for analysis in analyses.values():
                control = accessor(analysis["policies"]["current_votes"])
                treatment = accessor(analysis["policies"][policy])
                if control is None or treatment is None:
                    continue
                delta = float(treatment) - float(control)
                deltas.append(delta)
                if delta > 1e-12:
                    counts["wins"] += 1
                elif delta < -1e-12:
                    counts["losses"] += 1
                else:
                    counts["ties"] += 1
            comparisons[policy][metric] = {
                **counts,
                "mean_delta": _mean(deltas),
            }

    return {
        "format_version": 1,
        "methodology": {
            "label_free_ranking": True,
            "ground_truth_usage": "post-hoc metrics only",
            "policies": list(POLICIES),
            "policy_selection": "pre-specified; no label-tuned coefficients",
        },
        "inputs": analyses,
        "comparisons_vs_current_votes": comparisons,
    }


def _parse_named_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("input must be LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not label or not raw_path:
        raise argparse.ArgumentTypeError("input must be LABEL=PATH")
    return label, Path(raw_path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        type=_parse_named_input,
        required=True,
        help="Named candidate_diagnostics.json input as LABEL=PATH; repeatable.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    named_paths = dict(args.input)
    if len(named_paths) != len(args.input):
        raise ValueError("input labels must be unique")
    result = analyze_inputs(
        {
            label: json.loads(path.read_text(encoding="utf-8"))
            for label, path in named_paths.items()
        }
    )
    result["input_files"] = {
        label: {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
        }
        for label, path in named_paths.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
