#!/usr/bin/env python3
"""Replay label-free support-calibrated AIRV ranking from raw view records.

The ranking policy never reads query correctness.  Candidate diagnostics are
opened only after ranking to report exact metrics, matching ordinary ARC eval.
One deterministic support example is selected per task/view, so its simulated
cost can be compared with additional ordinary AIRV query views.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


PASS_KS = (1, 2, 5, 10, 32)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _group_records(
    records: Iterable[dict[str, Any]], *keys: str
) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[tuple(str(record[key]) for key in keys)].append(record)
    return dict(grouped)


def _select_probe(
    task_name: str,
    view_name: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    ordered = sorted(
        records,
        key=lambda record: (
            str(record["input_hash"]),
            int(record["puzzle_identifier"]),
        ),
    )
    digest = hashlib.sha256(
        f"{task_name}\0{view_name}".encode("utf-8")
    ).digest()
    return ordered[int.from_bytes(digest[:8], "big") % len(ordered)]


def _support_weights(
    support_records: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, float]], list[dict[str, Any]]]:
    grouped = _group_records(support_records, "task_name", "view_name")
    weights: dict[tuple[str, str], dict[str, float]] = {}
    probes = []
    for (task_name, view_name), records in sorted(grouped.items()):
        probe = _select_probe(task_name, view_name, records)
        outcome = probe.get("support_outcome")
        if not isinstance(outcome, dict):
            raise ValueError("support view record is missing support_outcome")
        cell_shape = (
            float(outcome["cell_accuracy"])
            if bool(outcome["shape_correct"])
            else 0.0
        )
        # A nonzero floor prevents one memorization failure from deleting a
        # query view.  Coefficients are fixed before query labels are opened.
        weights[(task_name, view_name)] = {
            "cell_shape": 0.25 + 0.75 * cell_shape,
            "exact": 0.25 + 0.75 * float(bool(outcome["exact"])),
        }
        probes.append(
            {
                "task_name": task_name,
                "view_name": view_name,
                "input_hash": str(probe["input_hash"]),
                "outcome": outcome,
                "weights": weights[(task_name, view_name)],
            }
        )
    return weights, probes


def _rank_candidates(
    records: list[dict[str, Any]],
    *,
    task_name: str,
    mode: str,
    weights: dict[tuple[str, str], dict[str, float]],
    original_ranks: dict[str, int],
) -> list[str]:
    stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "count": 0.0,
            "q_sum": 0.0,
            "weight": 0.0,
            "weighted_q_sum": 0.0,
        }
    )
    for record in records:
        candidate = str(record["prediction_hash"])
        if mode == "votes":
            weight = 1.0
        else:
            view_key = (task_name, str(record["view_name"]))
            if view_key not in weights:
                raise ValueError(f"missing support probe for query view {view_key!r}")
            weight = float(weights[view_key][mode])
        q = float(record["generator_score"])
        stats[candidate]["count"] += 1.0
        stats[candidate]["q_sum"] += q
        stats[candidate]["weight"] += weight
        stats[candidate]["weighted_q_sum"] += weight * q

    def key(candidate: str) -> tuple[float, float, float, float, int]:
        values = stats[candidate]
        mean_q = values["q_sum"] / values["count"]
        weighted_mean_q = values["weighted_q_sum"] / values["weight"]
        if mode == "votes":
            primary, secondary = values["count"], mean_q
        else:
            primary, secondary = values["weight"], weighted_mean_q
        return (
            -primary,
            -secondary,
            -values["count"],
            -mean_q,
            original_ranks.get(candidate, 10**9),
        )

    return sorted(stats, key=key)


def _task_weighted_metrics(
    per_query: list[dict[str, Any]],
    mode: str,
) -> dict[str, float]:
    per_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query:
        per_task[row["task_name"]].append(row)
    metrics: dict[str, float] = {}
    for cutoff in PASS_KS:
        task_scores = []
        for rows in per_task.values():
            task_scores.append(
                sum(
                    row["ranks"][mode] is not None
                    and row["ranks"][mode] <= cutoff
                    for row in rows
                )
                / len(rows)
            )
        metrics[f"pass@{cutoff}"] = sum(task_scores) / len(task_scores)
    return metrics


def analyze(
    query_views: dict[str, Any],
    support_views: dict[str, Any],
    candidate_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    if query_views.get("contains_query_labels") is not False:
        raise ValueError("query view artifact must explicitly exclude query labels")
    if query_views.get("contains_support_outcomes") is not False:
        raise ValueError("query view artifact unexpectedly contains support outcomes")
    if support_views.get("contains_query_labels") is not False:
        raise ValueError("support view artifact must explicitly exclude query labels")
    if support_views.get("contains_support_outcomes") is not True:
        raise ValueError("support view artifact is missing support outcomes")

    weights, probes = _support_weights(support_views["records"])
    query_groups = _group_records(
        query_views["records"], "task_name", "input_hash"
    )
    diagnostics = {
        (str(row["task_name"]), str(row["input_hash"])): row
        for row in candidate_diagnostics["queries"]
    }
    if set(query_groups) != set(diagnostics):
        raise ValueError("query view groups do not match candidate diagnostics")

    per_query = []
    for (task_name, input_hash), records in sorted(query_groups.items()):
        diagnostic = diagnostics[(task_name, input_hash)]
        if len(diagnostic["ranked_candidates"]) != diagnostic["candidate_count"]:
            raise ValueError(
                "candidate diagnostics were truncated; collect all candidates with "
                "save_view_diagnostics=true"
            )
        original_ranks = {
            str(candidate["prediction_hash"]): int(candidate["rank"])
            for candidate in diagnostic["ranked_candidates"]
        }
        correct = [
            str(candidate["prediction_hash"])
            for candidate in diagnostic["ranked_candidates"]
            if bool(candidate["is_correct"])
        ]
        if len(correct) > 1:
            raise ValueError("candidate diagnostics contain multiple correct hashes")
        correct_hash = correct[0] if correct else None
        ranks = {}
        for mode in ("votes", "cell_shape", "exact"):
            ranked = _rank_candidates(
                records,
                task_name=task_name,
                mode=mode,
                weights=weights,
                original_ranks=original_ranks,
            )
            ranks[mode] = (
                ranked.index(correct_hash) + 1
                if correct_hash is not None and correct_hash in ranked
                else None
            )
        if ranks["votes"] != diagnostic["correct_rank"]:
            raise ValueError(
                "raw-view vote replay does not reproduce candidate diagnostics"
            )
        per_query.append(
            {
                "task_name": task_name,
                "query_index": int(diagnostic["query_index"]),
                "input_hash": input_hash,
                "view_count": len(records),
                "ranks": ranks,
            }
        )

    query_calls = len(query_views["records"])
    support_probe_calls = len(probes)
    return {
        "format_version": 1,
        "method": "one deterministic in-sample support probe per task/view",
        "deployment_status": "screen_only_not_true_leave_one_out",
        "query_labels_used_for_ranking": False,
        "weight_floor": 0.25,
        "policies": {
            mode: _task_weighted_metrics(per_query, mode)
            for mode in ("votes", "cell_shape", "exact")
        },
        "compute_accounting": {
            "query_model_calls": query_calls,
            "support_probe_model_calls": support_probe_calls,
            "total_model_calls": query_calls + support_probe_calls,
            "ordinary_airv_equivalent_multiplier": (
                (query_calls + support_probe_calls) / query_calls
                if query_calls
                else None
            ),
        },
        "selected_support_probes": probes,
        "queries": per_query,
        "interpretation_guard": (
            "Support probes were seen by ordinary TTT. Positive screening results "
            "must be replicated with held-out-support adaptation branches before "
            "being called generalization or promoted."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-views", type=Path, required=True)
    parser.add_argument("--support-views", type=Path, required=True)
    parser.add_argument("--candidate-diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        _load(args.query_views),
        _load(args.support_views),
        _load(args.candidate_diagnostics),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["policies"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
