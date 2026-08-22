#!/usr/bin/env python3
"""Compare two ARC candidate-diagnostic files without query-weight bias."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import statistics
from typing import Any


def _query_key(query: dict[str, Any]) -> tuple[str, int]:
    return str(query["task_name"]), int(query["query_index"])


def _correct_candidate(query: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (
            candidate
            for candidate in query.get("ranked_candidates", ())
            if candidate.get("is_correct")
        ),
        None,
    )


def _json_safe(value: Any) -> Any:
    """Replace non-finite diagnostic scores with JSON-safe null values."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _task_weighted_score(
    queries: dict[tuple[str, int], dict[str, Any]],
    *,
    k: int,
    task_group: str | None,
) -> float:
    by_task: dict[str, list[float]] = defaultdict(list)
    for (task_name, _query_index), query in queries.items():
        if task_group is not None and query.get("task_group") != task_group:
            continue
        rank = query.get("correct_rank")
        by_task[task_name].append(float(rank is not None and int(rank) <= k))
    if not by_task:
        return float("nan")
    return statistics.fmean(statistics.fmean(values) for values in by_task.values())


def _percentile(values: list[float], probability: float) -> float:
    """Return a linearly interpolated percentile without a numpy dependency."""
    if not values:
        raise ValueError("cannot take a percentile of an empty sample")
    ordered = sorted(values)
    location = probability * (len(ordered) - 1)
    lower = math.floor(location)
    upper = math.ceil(location)
    if lower == upper:
        return ordered[lower]
    weight = location - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _task_deltas(
    control_queries: dict[tuple[str, int], dict[str, Any]],
    treatment_queries: dict[tuple[str, int], dict[str, Any]],
    *,
    k: int,
) -> dict[str, tuple[str, float]]:
    """Collapse query outcomes to the ARC evaluator's per-task score delta."""
    per_task: dict[str, dict[str, list[float] | str]] = {}
    for key, control_query in control_queries.items():
        treatment_query = treatment_queries[key]
        control_group = str(control_query.get("task_group"))
        treatment_group = str(treatment_query.get("task_group"))
        if control_group != treatment_group:
            raise ValueError(f"task group differs between arms for {key}")
        row = per_task.setdefault(
            key[0], {"group": control_group, "control": [], "treatment": []}
        )
        if row["group"] != control_group:
            raise ValueError(f"task group is inconsistent within task {key[0]}")
        control_rank = control_query.get("correct_rank")
        treatment_rank = treatment_query.get("correct_rank")
        row["control"].append(float(control_rank is not None and int(control_rank) <= k))
        row["treatment"].append(
            float(treatment_rank is not None and int(treatment_rank) <= k)
        )
    return {
        task: (
            str(row["group"]),
            statistics.fmean(row["treatment"]) - statistics.fmean(row["control"]),
        )
        for task, row in per_task.items()
    }


def _paired_task_inference(
    task_deltas: dict[str, tuple[str, float]],
    *,
    samples: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Paired task-cluster bootstrap and sign-flip randomization inference.

    The bootstrap resamples complete ARC tasks, stratified by task group.  The
    sign-flip test also operates at task level.  This preserves dependence
    among multiple query outputs from one ARC task instead of treating query
    outputs as independent observations.
    """
    if samples <= 0:
        raise ValueError("paired inference samples must be positive")
    by_group: dict[str, list[float]] = defaultdict(list)
    for group, delta in task_deltas.values():
        by_group[group].append(delta)
    deltas = [delta for values in by_group.values() for delta in values]
    if not deltas:
        raise ValueError("paired inference requires at least one task")

    observed = statistics.fmean(deltas)
    bootstrapped: list[float] = []
    null_deltas: list[float] = []
    for _ in range(samples):
        resampled = [
            rng.choice(group_values)
            for group_values in by_group.values()
            for _ in range(len(group_values))
        ]
        bootstrapped.append(statistics.fmean(resampled))
        null_deltas.append(
            statistics.fmean(delta if rng.getrandbits(1) else -delta for delta in deltas)
        )

    tolerance = 1e-15
    positive = sum(value > tolerance for value in bootstrapped)
    ties = sum(abs(value) <= tolerance for value in bootstrapped)
    extreme = sum(abs(value) + tolerance >= abs(observed) for value in null_deltas)
    return {
        "task_count": len(deltas),
        "task_group_counts": {
            group: len(values) for group, values in sorted(by_group.items())
        },
        "observed_task_macro_delta": observed,
        "bootstrap_samples": samples,
        "bootstrap_95pct_ci": [
            _percentile(bootstrapped, 0.025),
            _percentile(bootstrapped, 0.975),
        ],
        "bootstrap_probability_positive": (positive + 0.5 * ties) / samples,
        "sign_flip_randomization_samples": samples,
        "sign_flip_two_sided_p": (extreme + 1) / (samples + 1),
    }


def compare_candidate_diagnostics(
    control: dict[str, Any],
    treatment: dict[str, Any],
    *,
    paired_samples: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    control_queries = {
        _query_key(query): query for query in control.get("queries", ())
    }
    treatment_queries = {
        _query_key(query): query for query in treatment.get("queries", ())
    }
    if control_queries.keys() != treatment_queries.keys():
        missing_treatment = sorted(control_queries.keys() - treatment_queries.keys())
        missing_control = sorted(treatment_queries.keys() - control_queries.keys())
        raise ValueError(
            "candidate diagnostics cover different queries; "
            f"missing_treatment={missing_treatment[:5]} "
            f"missing_control={missing_control[:5]}"
        )

    pass_ks = sorted(
        set(int(value) for value in control.get("pass_Ks", ()))
        & set(int(value) for value in treatment.get("pass_Ks", ()))
    )
    if not pass_ks:
        raise ValueError("candidate diagnostics have no shared pass_Ks")
    groups = sorted(
        {
            str(query["task_group"])
            for query in control_queries.values()
            if query.get("task_group") is not None
        }
    )

    transitions: dict[str, Any] = {}
    paired_inference: dict[str, Any] = {}
    rng = random.Random(seed)
    for k in pass_ks:
        gains = []
        losses = []
        for key, control_query in control_queries.items():
            treatment_query = treatment_queries[key]
            control_rank = control_query.get("correct_rank")
            treatment_rank = treatment_query.get("correct_rank")
            control_ok = control_rank is not None and int(control_rank) <= k
            treatment_ok = treatment_rank is not None and int(treatment_rank) <= k
            row = {
                "task_name": key[0],
                "task_group": control_query.get("task_group"),
                "query_index": key[1],
                "control_rank": control_rank,
                "treatment_rank": treatment_rank,
            }
            if treatment_ok and not control_ok:
                gains.append(row)
            elif control_ok and not treatment_ok:
                losses.append(row)
        scores = {}
        for group in [None, *groups]:
            label = "all" if group is None else group
            control_score = _task_weighted_score(
                control_queries, k=k, task_group=group
            )
            treatment_score = _task_weighted_score(
                treatment_queries, k=k, task_group=group
            )
            scores[label] = {
                "control": control_score,
                "treatment": treatment_score,
                "delta": treatment_score - control_score,
            }
        transitions[str(k)] = {
            "gains": gains,
            "losses": losses,
            "task_weighted_scores": scores,
        }
        if paired_samples > 0:
            all_deltas = _task_deltas(
                control_queries, treatment_queries, k=k
            )
            scopes = {"all": all_deltas}
            for group in groups:
                scopes[group] = {
                    task: row for task, row in all_deltas.items() if row[0] == group
                }
            paired_inference[str(k)] = {
                scope: _paired_task_inference(
                    scoped_deltas, samples=paired_samples, rng=rng
                )
                for scope, scoped_deltas in scopes.items()
                if scoped_deltas
            }

    max_k = max(pass_ks)
    arm_stats = {}
    for arm, queries in (
        ("control", control_queries),
        ("treatment", treatment_queries),
    ):
        candidate_counts = [int(query["candidate_count"]) for query in queries.values()]
        ranks = [
            int(query["correct_rank"])
            for query in queries.values()
            if query.get("correct_rank") is not None
        ]
        correct_candidates = [
            candidate
            for query in queries.values()
            if (candidate := _correct_candidate(query)) is not None
        ]
        finite_correct_scores = [
            float(candidate["mean_score"])
            for candidate in correct_candidates
            if math.isfinite(float(candidate["mean_score"]))
        ]
        arm_stats[arm] = {
            "query_count": len(queries),
            "oracle_covered_queries": len(ranks),
            "mean_unique_candidates": statistics.fmean(candidate_counts),
            "median_unique_candidates": statistics.median(candidate_counts),
            "mean_correct_rank_covered_only": (
                statistics.fmean(ranks) if ranks else None
            ),
            "mean_correct_rank_missing_as_max_plus_one": statistics.fmean(
                int(query["correct_rank"])
                if query.get("correct_rank") is not None
                else max_k + 1
                for query in queries.values()
            ),
            "mean_correct_vote_count_covered_only": (
                statistics.fmean(
                    float(candidate["vote_count"])
                    for candidate in correct_candidates
                )
                if correct_candidates
                else None
            ),
            "mean_correct_score_covered_only": (
                statistics.fmean(finite_correct_scores)
                if finite_correct_scores
                else None
            ),
            "finite_correct_score_count": len(finite_correct_scores),
        }

    rank_changes = []
    for key, control_query in control_queries.items():
        treatment_query = treatment_queries[key]
        control_candidate = _correct_candidate(control_query)
        treatment_candidate = _correct_candidate(treatment_query)
        control_rank = control_query.get("correct_rank")
        treatment_rank = treatment_query.get("correct_rank")
        if control_rank == treatment_rank and control_candidate == treatment_candidate:
            continue
        rank_changes.append(
            {
                "task_name": key[0],
                "task_group": control_query.get("task_group"),
                "query_index": key[1],
                "control_rank": control_rank,
                "treatment_rank": treatment_rank,
                "control_correct_candidate": _json_safe(control_candidate),
                "treatment_correct_candidate": _json_safe(treatment_candidate),
            }
        )

    result = {
        "format_version": 2,
        "shared_pass_Ks": pass_ks,
        "arm_statistics": arm_stats,
        "pass_transitions": transitions,
        "correct_candidate_changes": rank_changes,
    }
    if paired_samples > 0:
        result["paired_task_inference"] = {
            "method": (
                "paired task-cluster bootstrap stratified by task_group; "
                "paired task-level sign-flip randomization"
            ),
            "seed": seed,
            "by_pass_k": paired_inference,
        }
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = compare_candidate_diagnostics(
        json.loads(args.control.read_text(encoding="utf-8")),
        json.loads(args.treatment.read_text(encoding="utf-8")),
        paired_samples=args.paired_samples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
