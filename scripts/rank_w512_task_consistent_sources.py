#!/usr/bin/env python3
"""Freeze label-free task-consistent second-attempt rankings from W512 metrics.

Each ARC task can contain several test queries.  Query-independent ranking can
mix the outputs of different generation runs and thereby destroy a coherent
task-level solution.  This ranker chooses one non-primary source for the whole
task using only masked input-reconstruction metrics, then places that source's
candidate first for every query.  Gold test outputs are never accepted as an
input.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty collection")
    return sum(values) / len(values)


def main() -> int:  # noqa: PLR0912, PLR0915 - explicit fail-closed ranking audit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--details", type=Path, action="append", required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    contract = plan["ranking_input"]
    expected_details = contract["ranking_details_sha256"]
    if [sha256(path) for path in args.details] != expected_details:
        raise ValueError("ranking-details hashes do not match the frozen plan")
    if sha256(args.candidate_bank) != contract["candidate_bank_sha256"]:
        raise ValueError("candidate-bank hash does not match the frozen plan")

    documents = [load(path) for path in args.details]
    bank = load(args.candidate_bank)
    if bank["selection_used_solution_labels"] is not False or bank["solutions_present"] is not False:
        raise ValueError("candidate bank is not label safe")
    task_ids = bank["task_ids"]
    mask_rates = [float(value) for value in contract["mask_rates"]]
    for document, checkpoint_sha in zip(
        documents, contract["checkpoint_sha256"], strict=True
    ):
        if document["selection_used_solution_labels"] is not False:
            raise ValueError("a verifier ranking used solution labels")
        if document["candidate_bank_sha256"] != contract["candidate_bank_sha256"]:
            raise ValueError("candidate-bank mismatch across verifier seeds")
        if document["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError("checkpoint mismatch across verifier seeds")
        if document["task_ids"] != task_ids:
            raise ValueError("task-order mismatch across verifier seeds")
        if [float(value) for value in document["mask_rates"]] != mask_rates:
            raise ValueError("mask-rate mismatch across verifier seeds")

    primary_source = plan["selection"]["primary_source"]
    source_key_mode = plan["selection"].get("source_key_mode", "source")
    if source_key_mode == "source":
        source_names = [row["name"] for row in bank["sources"]]
        alternative_sources = [name for name in source_names if name != primary_source]
    elif source_key_mode == "source_attempt":
        source_names = sorted(
            {
                f"{origin['source']}::{origin['attempt']}"
                for rows in bank["tasks"].values()
                for query in rows
                for candidate in query["candidates"]
                for origin in candidate["origins"]
            }
        )
        alternative_sources = [
            name
            for name in source_names
            if name.partition("::")[0] != primary_source
        ]
    else:
        raise ValueError(f"unknown source_key_mode: {source_key_mode}")
    formula_order = [row["name"] for row in plan["formulas"]]
    formula_by_name = {row["name"]: row for row in plan["formulas"]}
    tasks: dict[str, list[dict[str, Any]]] = {}
    diagnostics: dict[str, Any] = {}

    for task_id in task_ids:
        query_count = len(bank["tasks"][task_id])
        if any(len(document["tasks"][task_id]) != query_count for document in documents):
            raise ValueError(f"query-count mismatch for {task_id}")

        query_candidates: list[dict[str, dict[str, Any]]] = []
        source_candidates: list[dict[str, str]] = []
        seed_metrics: list[dict[str, dict[str, dict[str, float]]]] = []
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = {
                row["candidate_sha256"]: row for row in bank_query["candidates"]
            }
            query_candidates.append(candidates)
            by_source: dict[str, str] = {}
            for candidate_id, candidate in candidates.items():
                for origin in candidate["origins"]:
                    source_key = origin["source"]
                    if source_key_mode == "source_attempt":
                        source_key = f"{source_key}::{origin['attempt']}"
                    previous = by_source.setdefault(source_key, candidate_id)
                    if previous != candidate_id:
                        raise ValueError(
                            f"source channel has multiple candidates: "
                            f"{task_id}/{query_index}/{source_key}"
                        )
            source_candidates.append(by_source)

            per_seed: dict[str, dict[str, dict[str, float]]] = {}
            for seed_index, document in enumerate(documents):
                rows = document["tasks"][task_id][query_index]["ranking"]
                if {row["candidate_sha256"] for row in rows} != set(candidates):
                    raise ValueError(f"candidate mismatch for {task_id}/{query_index}")
                per_seed[str(seed_index)] = {}
                for row in rows:
                    selected = [
                        metric
                        for metric in row["mask_metrics"]
                        if float(metric["rate"]) in mask_rates
                    ]
                    if len(selected) != len(mask_rates):
                        raise ValueError("missing a frozen mask rate")
                    high = [
                        metric
                        for metric in selected
                        if float(metric["rate"]) >= float(plan["high_mask_threshold"])
                    ]
                    per_seed[str(seed_index)][row["candidate_sha256"]] = {
                        "accuracy_all": mean(
                            [float(metric["input_masked_accuracy"]) for metric in selected]
                        ),
                        "accuracy_high": mean(
                            [float(metric["input_masked_accuracy"]) for metric in high]
                        ),
                        "loss_all": mean(
                            [float(metric["input_loss"]) for metric in selected]
                        ),
                        "loss_high": mean(
                            [float(metric["input_loss"]) for metric in high]
                        ),
                    }
            seed_metrics.append(per_seed)

        eligible_sources = [
            source
            for source in alternative_sources
            if all(source in by_source for by_source in source_candidates)
        ]
        task_rows = [
            {"test_index": query_index, "formulas": {}}
            for query_index in range(query_count)
        ]
        task_diagnostics: dict[str, Any] = {}

        for formula_name in formula_order:
            formula = formula_by_name[formula_name]
            metric_name = formula["metric"]
            direction = formula["direction"]

            source_values: dict[str, list[float]] = {}
            for source in eligible_sources:
                values = []
                for query_index in range(query_count):
                    candidate_id = source_candidates[query_index][source]
                    values.append(
                        mean(
                            [
                                seed_metrics[query_index][str(seed_index)][candidate_id][
                                    metric_name
                                ]
                                for seed_index in range(len(documents))
                            ]
                        )
                    )
                source_values[source] = values

            votes: Counter[str] = Counter()
            if formula["aggregation"] == "seed_vote_task_mean":
                for seed_index in range(len(documents)):
                    seed_source_scores = {}
                    for source in eligible_sources:
                        values = [
                            seed_metrics[query_index][str(seed_index)][
                                source_candidates[query_index][source]
                            ][metric_name]
                            for query_index in range(query_count)
                        ]
                        seed_source_scores[source] = mean(values)
                    if seed_source_scores:
                        if direction == "maximize":
                            winner = max(
                                seed_source_scores,
                                key=lambda source: (seed_source_scores[source], source),
                            )
                        else:
                            winner = min(
                                seed_source_scores,
                                key=lambda source: (seed_source_scores[source], source),
                            )
                        votes[winner] += 1

            def aggregate(
                source: str,
                values_by_source: dict[str, list[float]] = source_values,
                kind: str = formula["aggregation"],
                objective: str = direction,
            ) -> float:
                values = values_by_source[source]
                if kind in {"task_mean", "seed_vote_task_mean"}:
                    return mean(values)
                if kind == "task_worst":
                    return min(values) if objective == "maximize" else max(values)
                raise ValueError(f"unknown aggregation: {kind}")

            if eligible_sources:
                if formula["aggregation"] == "seed_vote_task_mean":
                    ordered_sources = sorted(
                        eligible_sources,
                        key=lambda source: (
                            -votes[source],
                            -aggregate(source) if direction == "maximize" else aggregate(source),
                            source,
                        ),
                    )
                elif direction == "maximize":
                    ordered_sources = sorted(
                        eligible_sources,
                        key=lambda source: (-aggregate(source), source),
                    )
                elif direction == "minimize":
                    ordered_sources = sorted(
                        eligible_sources,
                        key=lambda source: (aggregate(source), source),
                    )
                else:
                    raise ValueError(f"unknown direction: {direction}")
                selected_source = ordered_sources[0]
            else:
                ordered_sources = []
                selected_source = None

            for query_index in range(query_count):
                candidates = query_candidates[query_index]
                per_candidate = {}
                for candidate_id in candidates:
                    per_candidate[candidate_id] = mean(
                        [
                            seed_metrics[query_index][str(seed_index)][candidate_id][
                                metric_name
                            ]
                            for seed_index in range(len(documents))
                        ]
                    )
                fallback = sorted(
                    candidates,
                    key=lambda candidate_id: (
                        -per_candidate[candidate_id]
                        if direction == "maximize"
                        else per_candidate[candidate_id],
                        candidate_id,
                    ),
                )
                if selected_source is None:
                    order = fallback
                else:
                    selected_candidate = source_candidates[query_index][selected_source]
                    order = [selected_candidate] + [
                        candidate_id
                        for candidate_id in fallback
                        if candidate_id != selected_candidate
                    ]
                task_rows[query_index]["formulas"][formula_name] = order

            task_diagnostics[formula_name] = {
                "eligible_sources": eligible_sources,
                "ordered_sources": ordered_sources,
                "selected_source": selected_source,
                "source_aggregate": {
                    source: aggregate(source) for source in eligible_sources
                },
                "seed_votes": dict(votes),
            }

        tasks[task_id] = task_rows
        diagnostics[task_id] = task_diagnostics

    payload = {
        "format_version": 1,
        "protocol": "w512-task-consistent-source-rankings-v1",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "details_sha256": expected_details,
        "candidate_bank_sha256": contract["candidate_bank_sha256"],
        "task_ids": task_ids,
        "formula_order": formula_order,
        "primary_source": primary_source,
        "source_key_mode": source_key_mode,
        "tasks": tasks,
        "diagnostics": diagnostics,
    }
    atomic_json(args.output, payload)
    receipt = {
        "format_version": 1,
        "status": "task_consistent_rankings_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "plan_sha256": sha256(args.plan),
        "details_sha256": expected_details,
        "candidate_bank_sha256": contract["candidate_bank_sha256"],
        "rankings_sha256": sha256(args.output),
    }
    atomic_json(args.receipt, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
