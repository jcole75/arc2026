#!/usr/bin/env python3
"""Analyze the paired interaction between conjoint pretraining and DRM RL."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts.summarize_conjoint_full_eval import _paired_task_bootstrap


GROUPS = ("arc15_hard100", "arc2_full120")
ANALYSIS_GROUPS = ("combined", *GROUPS)
FULL_COVERAGE = {
    "arc15_hard100": {"tasks": 100, "queries": 100},
    "arc2_full120": {"tasks": 120, "queries": 172},
}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"candidate diagnostics is not an object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _query_ranks(
    diagnostics: dict[str, Any],
) -> tuple[int, dict[tuple[str, str, int], int | None]]:
    if int(diagnostics.get("format_version", -1)) != 1:
        raise ValueError("candidate diagnostics format must be 1")
    pass_ks = sorted(set(map(int, diagnostics.get("pass_Ks", []))))
    if not {1, 2, 5, 10}.issubset(pass_ks):
        raise ValueError("candidate diagnostics lacks required pass@K values")
    views = max(pass_ks)
    queries = diagnostics.get("queries")
    if not isinstance(queries, list):
        raise ValueError("candidate diagnostics queries must be a list")
    result: dict[tuple[str, str, int], int | None] = {}
    for query in queries:
        group = query.get("task_group")
        task = str(query.get("task_name", ""))
        query_index = int(query.get("query_index", -1))
        if group not in GROUPS or not task.startswith(f"{group}::"):
            raise ValueError("candidate query has invalid task group or name")
        candidates = query.get("ranked_candidates")
        if query_index < 0 or not isinstance(candidates, list) or not candidates:
            raise ValueError("candidate query has invalid index or candidate list")
        key = (str(group), task, query_index)
        if key in result:
            raise ValueError(f"duplicate candidate query: {key}")
        rank = query.get("correct_rank")
        if rank is not None:
            rank = int(rank)
            if rank <= 0 or rank > len(candidates):
                raise ValueError(f"candidate query has invalid correct rank: {key}")
        result[key] = rank
    return views, result


def _query_details(
    diagnostics: dict[str, Any],
) -> tuple[int, dict[tuple[str, str, int], dict[str, Any]]]:
    """Validate and retain exact-rank, vote, and score diagnostics per query."""

    views, ranks = _query_ranks(diagnostics)
    submission_k = int(diagnostics.get("submission_K", 0))
    if not 1 <= submission_k <= views:
        raise ValueError("candidate diagnostics has invalid submission_K")
    details: dict[tuple[str, str, int], dict[str, Any]] = {}
    for query in diagnostics["queries"]:
        key = (
            str(query["task_group"]),
            str(query["task_name"]),
            int(query["query_index"]),
        )
        candidates = query["ranked_candidates"]
        candidate_count = int(query.get("candidate_count", -1))
        if candidate_count < len(candidates) or len(candidates) != min(
            candidate_count, views
        ):
            raise ValueError(f"candidate count does not match ranked list: {key}")
        candidate_ranks = [int(candidate.get("rank", -1)) for candidate in candidates]
        if candidate_ranks != list(range(1, len(candidates) + 1)):
            raise ValueError(f"candidate ranks are not contiguous: {key}")
        correct = [candidate for candidate in candidates if candidate.get("is_correct")]
        correct_rank = ranks[key]
        if correct_rank is None:
            if correct:
                raise ValueError(f"correct candidate exists without correct_rank: {key}")
            correct_candidate = None
        else:
            if len(correct) != 1 or int(correct[0]["rank"]) != correct_rank:
                raise ValueError(f"correct candidate does not match correct_rank: {key}")
            correct_candidate = correct[0]
            if int(correct_candidate.get("vote_count", -1)) <= 0:
                raise ValueError(f"correct candidate has invalid vote count: {key}")
            if not isinstance(correct_candidate.get("prediction_hash"), str):
                raise ValueError(f"correct candidate lacks prediction hash: {key}")
            score = float(correct_candidate.get("mean_score", float("nan")))
            if not math.isfinite(score):
                raise ValueError(f"correct candidate has invalid mean score: {key}")
        details[key] = {
            "correct_rank": correct_rank,
            "candidate_count": candidate_count,
            "correct_vote_count": (
                None
                if correct_candidate is None
                else int(correct_candidate["vote_count"])
            ),
            "correct_mean_score": (
                None
                if correct_candidate is None
                else float(correct_candidate["mean_score"])
            ),
            "correct_prediction_hash": (
                None
                if correct_candidate is None
                else str(correct_candidate["prediction_hash"])
            ),
        }
    return views, details


def _mean(values: list[float | int]) -> float | None:
    return None if not values else sum(values) / len(values)


def _rank_bucket(rank: int | None, *, views: int) -> str:
    if rank is None:
        return "missing"
    if rank == 1:
        return "1"
    if rank == 2:
        return "2"
    if rank <= 5:
        return "3-5"
    if rank <= 10:
        return "6-10"
    if rank <= views:
        return "11-max"
    raise ValueError("correct rank exceeds AIRV views")


def _rank_movement(
    before: dict[tuple[str, str, int], dict[str, Any]],
    after: dict[tuple[str, str, int], dict[str, Any]],
    *,
    group: str | None,
    views: int,
) -> dict[str, Any]:
    keys = sorted(
        key for key in before if group is None or key[0] == group
    )
    transitions: dict[str, int] = {}
    before_covered = []
    after_covered = []
    common = []
    for key in keys:
        left = before[key]
        right = after[key]
        left_rank = left["correct_rank"]
        right_rank = right["correct_rank"]
        transition = (
            f"{_rank_bucket(left_rank, views=views)}->"
            f"{_rank_bucket(right_rank, views=views)}"
        )
        transitions[transition] = transitions.get(transition, 0) + 1
        if left_rank is not None:
            before_covered.append(left)
        if right_rank is not None:
            after_covered.append(right)
        if left_rank is not None and right_rank is not None:
            if left["correct_prediction_hash"] != right["correct_prediction_hash"]:
                raise ValueError(f"correct prediction hash changed for query: {key}")
            common.append((left, right))
    return {
        "queries": len(keys),
        "oracle_covered_before": len(before_covered),
        "oracle_covered_after": len(after_covered),
        "new_oracle_coverage": sum(
            before[key]["correct_rank"] is None
            and after[key]["correct_rank"] is not None
            for key in keys
        ),
        "lost_oracle_coverage": sum(
            before[key]["correct_rank"] is not None
            and after[key]["correct_rank"] is None
            for key in keys
        ),
        "promoted_existing_into_top2": sum(
            before[key]["correct_rank"] is not None
            and before[key]["correct_rank"] > 2
            and after[key]["correct_rank"] is not None
            and after[key]["correct_rank"] <= 2
            for key in keys
        ),
        "newly_discovered_in_top2": sum(
            before[key]["correct_rank"] is None
            and after[key]["correct_rank"] is not None
            and after[key]["correct_rank"] <= 2
            for key in keys
        ),
        "demoted_existing_out_of_top2": sum(
            before[key]["correct_rank"] is not None
            and before[key]["correct_rank"] <= 2
            and after[key]["correct_rank"] is not None
            and after[key]["correct_rank"] > 2
            for key in keys
        ),
        "lost_from_top2": sum(
            before[key]["correct_rank"] is not None
            and before[key]["correct_rank"] <= 2
            and after[key]["correct_rank"] is None
            for key in keys
        ),
        "common_oracle_coverage": len(common),
        "mean_correct_rank_before_common": _mean(
            [left["correct_rank"] for left, _right in common]
        ),
        "mean_correct_rank_after_common": _mean(
            [right["correct_rank"] for _left, right in common]
        ),
        "mean_correct_rank_delta_common": _mean(
            [
                right["correct_rank"] - left["correct_rank"]
                for left, right in common
            ]
        ),
        "mean_correct_votes_before_common": _mean(
            [left["correct_vote_count"] for left, _right in common]
        ),
        "mean_correct_votes_after_common": _mean(
            [right["correct_vote_count"] for _left, right in common]
        ),
        "mean_correct_vote_delta_common": _mean(
            [
                right["correct_vote_count"] - left["correct_vote_count"]
                for left, right in common
            ]
        ),
        "mean_correct_score_before_common": _mean(
            [left["correct_mean_score"] for left, _right in common]
        ),
        "mean_correct_score_after_common": _mean(
            [right["correct_mean_score"] for _left, right in common]
        ),
        "mean_candidate_count_before": _mean(
            [before[key]["candidate_count"] for key in keys]
        ),
        "mean_candidate_count_after": _mean(
            [after[key]["candidate_count"] for key in keys]
        ),
        "rank_bucket_transitions": dict(sorted(transitions.items())),
        "rank_delta_sign": "negative is promotion",
    }


def _coverage(
    ranks: dict[tuple[str, str, int], int | None]
) -> dict[str, dict[str, int]]:
    result = {}
    for group in GROUPS:
        group_keys = [key for key in ranks if key[0] == group]
        tasks = {key[1] for key in group_keys}
        result[group] = {"tasks": len(tasks), "queries": len(group_keys)}
    return result


def _task_scores(
    ranks: dict[tuple[str, str, int], int | None], *, k: int
) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, dict[int, int | None]]] = {
        group: {} for group in GROUPS
    }
    for (group, task, query_index), rank in ranks.items():
        values = grouped[group].setdefault(task, {})
        values[query_index] = rank
    ordered: dict[str, dict[str, list[int | None]]] = {
        group: {} for group in GROUPS
    }
    for group, tasks in grouped.items():
        for task, indexed_values in tasks.items():
            indices = sorted(indexed_values)
            if indices != list(range(len(indices))):
                raise ValueError(f"query indices are not contiguous for {task}")
            ordered[group][task] = [indexed_values[index] for index in indices]
    scores = {
        group: {
            task: sum(rank is not None and rank <= k for rank in values)
            / len(values)
            for task, values in sorted(tasks.items())
        }
        for group, tasks in ordered.items()
    }
    scores["combined"] = {
        task: score
        for group in GROUPS
        for task, score in scores[group].items()
    }
    return scores


def analyze_interaction(
    diagnostics: dict[str, dict[str, Any]],
    *,
    expected_coverage: dict[str, dict[str, int]] | None = FULL_COVERAGE,
    bootstrap_resamples: int = 10_000,
) -> dict[str, Any]:
    """Return paired within-source RL effects and their interaction."""

    required = {
        "control_no_rl",
        "control_rl",
        "conjoint_no_rl",
        "conjoint_rl",
    }
    if set(diagnostics) != required:
        raise ValueError("interaction analysis requires exactly four factorial cells")
    parsed = {name: _query_details(value) for name, value in diagnostics.items()}
    views = {value[0] for value in parsed.values()}
    if len(views) != 1:
        raise ValueError("factorial candidate diagnostics use different AIRV views")
    query_sets = {name: set(value[1]) for name, value in parsed.items()}
    reference = query_sets["control_no_rl"]
    if any(keys != reference for keys in query_sets.values()):
        raise ValueError("factorial candidate diagnostics have different query identities")
    rank_maps = {
        name: {
            key: detail["correct_rank"] for key, detail in details.items()
        }
        for name, (_views, details) in parsed.items()
    }
    coverage = _coverage(rank_maps["control_no_rl"])
    if expected_coverage is not None and coverage != expected_coverage:
        raise ValueError(
            f"factorial candidate coverage mismatch: {coverage} != {expected_coverage}"
        )

    airv_views = next(iter(views))
    ks = (1, 2, 5, 10, airv_views)
    results: dict[str, Any] = {group: {} for group in ANALYSIS_GROUPS}
    for k in ks:
        scores = {
            name: _task_scores(ranks, k=k) for name, ranks in rank_maps.items()
        }
        for group in ANALYSIS_GROUPS:
            task_names = sorted(scores["control_no_rl"][group])
            if any(
                set(scores[name][group]) != set(task_names)
                for name in required
            ):
                raise ValueError(f"factorial task identities differ for {group}")
            control_base = [
                scores["control_no_rl"][group][task] for task in task_names
            ]
            control_rl = [scores["control_rl"][group][task] for task in task_names]
            conjoint_base = [
                scores["conjoint_no_rl"][group][task] for task in task_names
            ]
            conjoint_rl = [
                scores["conjoint_rl"][group][task] for task in task_names
            ]
            control_effect = _paired_task_bootstrap(
                control_rl,
                control_base,
                seed_label=f"conjoint-rl|{group}|pass@{k}|control-effect",
                resamples=bootstrap_resamples,
            )
            conjoint_effect = _paired_task_bootstrap(
                conjoint_rl,
                conjoint_base,
                seed_label=f"conjoint-rl|{group}|pass@{k}|conjoint-effect",
                resamples=bootstrap_resamples,
            )
            interaction = _paired_task_bootstrap(
                [
                    after - before
                    for after, before in zip(
                        conjoint_rl, conjoint_base, strict=True
                    )
                ],
                [
                    after - before
                    for after, before in zip(
                        control_rl, control_base, strict=True
                    )
                ],
                seed_label=f"conjoint-rl|{group}|pass@{k}|interaction",
                resamples=bootstrap_resamples,
            )
            metric = "pass@max" if k == airv_views else f"pass@{k}"
            results[group][metric] = {
                "factorial_cells": {
                    "control_no_rl": _mean(control_base),
                    "control_rl": _mean(control_rl),
                    "conjoint_no_rl": _mean(conjoint_base),
                    "conjoint_rl": _mean(conjoint_rl),
                },
                "control_rl_minus_no_rl": control_effect,
                "conjoint_rl_minus_no_rl": conjoint_effect,
                "interaction_of_deltas": interaction,
            }
    rank_diagnostics = {
        group: {
            "control_rl_minus_no_rl": _rank_movement(
                parsed["control_no_rl"][1],
                parsed["control_rl"][1],
                group=None if group == "combined" else group,
                views=airv_views,
            ),
            "conjoint_rl_minus_no_rl": _rank_movement(
                parsed["conjoint_no_rl"][1],
                parsed["conjoint_rl"][1],
                group=None if group == "combined" else group,
                views=airv_views,
            ),
        }
        for group in ANALYSIS_GROUPS
    }
    reported_coverage = {
        "combined": {
            "tasks": sum(row["tasks"] for row in coverage.values()),
            "queries": sum(row["queries"] for row in coverage.values()),
        },
        **coverage,
    }
    return {
        "schema_version": 1,
        "design": "paired 2x2 pretraining-arm by RL factorial",
        "airv_views": airv_views,
        "coverage": reported_coverage,
        "results": results,
        "rank_diagnostics": rank_diagnostics,
        "primary_metric": "ARC2 pass@2 interaction_of_deltas",
        "interpretation": (
            "positive interaction means identical RL helps the conjoint source "
            "more than the matched-control source; within-source effects remain "
            "the primary deployable comparisons"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "control-no-rl",
        "control-rl",
        "conjoint-no-rl",
        "conjoint-rl",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args()
    paths = {
        "control_no_rl": args.control_no_rl,
        "control_rl": args.control_rl,
        "conjoint_no_rl": args.conjoint_no_rl,
        "conjoint_rl": args.conjoint_rl,
    }
    payload = analyze_interaction(
        {name: _read(path) for name, path in paths.items()},
        bootstrap_resamples=args.bootstrap_resamples,
    )
    payload["artifacts"] = {
        name: {"path": str(path.resolve()), "sha256": _sha256(path)}
        for name, path in paths.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
