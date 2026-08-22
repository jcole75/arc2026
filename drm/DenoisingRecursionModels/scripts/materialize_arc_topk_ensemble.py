#!/usr/bin/env python3
"""Materialize a label-blind equal-source ARC ensemble from retained grids.

Unlike the deep hash-only ensemble analysis, this tool deliberately consumes
only each source submission's retained top-K grids.  It verifies every grid
against the corresponding candidate-diagnostic hash, replays the already
defined equal-source-vote ranking, and emits a materialized two-attempt ARC
benchmark artifact plus a provenance report. Correctness labels are never read
during ranking. Benchmark-scoped task identifiers are preserved verbatim; the
result is not claimed to be a directly uploadable Kaggle submission.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

from dataset.build_arc_dataset import grid_hash
import numpy as np
from scripts.analyze_heterogeneous_arc_ensemble import Source, load_sources


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _submission_path(source: Source) -> Path:
    path = Path(source.path).parent / "submission.json"
    if not path.is_file():
        raise ValueError(f"missing sibling submission for {source.name}: {path}")
    return path


def _grid(value: Any, *, context: str) -> np.ndarray:
    # ARC evaluator cropping can canonically produce a 0x0 invalid candidate,
    # serialized by JSON as ``[]``.  Preserve it for exact historical replay
    # and report it explicitly; do not silently coerce it to a valid grid.
    if isinstance(value, list) and not value:
        return np.empty((0, 0), dtype=np.uint8)
    array = np.asarray(value)
    if array.ndim != 2 or not 1 <= array.shape[0] <= 30 or not 1 <= array.shape[1] <= 30:
        raise ValueError(f"{context} is not a valid 1..30 by 1..30 grid")
    if not np.issubdtype(array.dtype, np.integer) or bool(((array < 0) | (array > 9)).any()):
        raise ValueError(f"{context} contains a non-ARC color")
    return array.astype(np.uint8, copy=False)


def _posthoc_metrics(query_reports: list[dict[str, Any]], *, output_k: int) -> dict[str, Any]:
    groups = sorted({str(row["task_group"]) for row in query_reports})
    result: dict[str, Any] = {}
    for scope in ("combined", *groups):
        rows = [
            row
            for row in query_reports
            if scope == "combined" or row["task_group"] == scope
        ]
        by_task: dict[str, list[int | None]] = defaultdict(list)
        for row in rows:
            by_task[str(row["task_name"])].append(row["posthoc_correct_rank"])
        pass_metrics = {}
        for k in range(1, output_k + 1):
            task_scores = [
                sum(rank is not None and rank <= k for rank in ranks) / len(ranks)
                for ranks in by_task.values()
            ]
            pass_metrics[f"pass@{k}"] = {
                "evaluator_task_macro": sum(task_scores) / len(task_scores),
                "query_hits": sum(
                    row["posthoc_correct_rank"] is not None
                    and row["posthoc_correct_rank"] <= k
                    for row in rows
                ),
            }
        result[scope] = {
            "task_count": len(by_task),
            "query_count": len(rows),
            "pass": pass_metrics,
        }
    return result


def materialize_equal_source_topk(  # noqa: PLR0912
    sources: list[Source],
    *,
    source_top_k: int = 2,
    output_k: int = 2,
    exclude_empty: bool = True,
) -> tuple[dict[str, list[dict[str, list[list[int]]]]], dict[str, Any]]:
    if source_top_k <= 0 or output_k <= 0:
        raise ValueError("source_top_k and output_k must be positive")
    if output_k > source_top_k * len(sources):
        raise ValueError("output_k exceeds the maximum retained candidate pool")

    submissions: dict[str, dict[str, Any]] = {}
    source_provenance = []
    for source in sources:
        path = _submission_path(source)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"submission is not an object: {path}")
        submissions[source.name] = payload
        source_provenance.append(
            {
                "family": source.family,
                "name": source.name,
                "candidate_diagnostics": source.path,
                "candidate_diagnostics_sha256": _sha256(Path(source.path)),
                "submission": str(path.resolve()),
                "submission_sha256": _sha256(path),
            }
        )

    output: dict[str, list[dict[str, list[list[int]]]]] = {}
    query_reports = []
    empty_source_grid_count = 0
    excluded_empty_grid_count = 0
    empty_selected_grid_count = 0
    for task_name, query_index in sorted(sources[0].queries):
        pooled: dict[str, dict[str, Any]] = {}
        grids: dict[str, np.ndarray] = {}
        for source in sources:
            query = source.queries[task_name, query_index]
            candidates = query["ranked_candidates"][:source_top_k]
            ranks = [int(candidate.get("rank", -1)) for candidate in candidates]
            if ranks != list(range(1, len(candidates) + 1)):
                raise ValueError(
                    f"non-contiguous candidate ranks for {source.name} "
                    f"{task_name}[{query_index}]"
                )
            task_rows = submissions[source.name].get(task_name)
            if not isinstance(task_rows, list) or query_index >= len(task_rows):
                raise ValueError(
                    f"submission lacks {source.name} {task_name}[{query_index}]"
                )
            attempts = task_rows[query_index]
            if not isinstance(attempts, dict):
                raise ValueError("submission query row must be an object")

            verified: list[tuple[dict[str, Any], np.ndarray]] = []
            for candidate in candidates:
                rank = int(candidate["rank"])
                attempt_key = f"attempt_{rank}"
                if attempt_key not in attempts:
                    raise ValueError(
                        f"submission lacks {attempt_key} for {source.name} "
                        f"{task_name}[{query_index}]"
                    )
                array = _grid(
                    attempts[attempt_key],
                    context=f"{source.name} {task_name}[{query_index}] {attempt_key}",
                )
                empty_source_grid_count += int(array.size == 0)
                prediction_hash = str(candidate["prediction_hash"])
                actual_hash = grid_hash(array)
                if actual_hash != prediction_hash:
                    raise ValueError(
                        f"submission/candidate hash mismatch for {source.name} "
                        f"{task_name}[{query_index}] rank {rank}: "
                        f"{actual_hash} != {prediction_hash}"
                    )
                if prediction_hash in grids and not np.array_equal(grids[prediction_hash], array):
                    raise ValueError("identical prediction hash mapped to different grids")
                grids[prediction_hash] = array

                verified.append((candidate, array))

            active = [
                (candidate, array)
                for candidate, array in verified
                if not exclude_empty or array.size > 0
            ]
            excluded_empty_grid_count += len(verified) - len(active)
            if not active:
                continue
            total_votes = max(
                sum(max(int(candidate.get("vote_count", 0)), 0) for candidate, _ in active),
                1,
            )
            for candidate, _array in active:
                prediction_hash = str(candidate["prediction_hash"])

                votes = max(int(candidate.get("vote_count", 0)), 0)
                mean_score = float(candidate.get("mean_score", 0.0))
                item = pooled.setdefault(
                    prediction_hash,
                    {
                        "prediction_hash": prediction_hash,
                        "equal_source_vote": 0.0,
                        "raw_vote": 0,
                        "q_weighted_sum": 0.0,
                        "families": set(),
                        "sources": set(),
                    },
                )
                item["equal_source_vote"] += votes / total_votes
                item["raw_vote"] += votes
                item["q_weighted_sum"] += votes * mean_score
                item["families"].add(source.family)
                item["sources"].add(source.name)

        for item in pooled.values():
            item["family_support"] = len(item["families"])
            item["raw_mean_q"] = item["q_weighted_sum"] / max(item["raw_vote"], 1)
        ranked = sorted(
            pooled.values(),
            key=lambda item: (
                item["equal_source_vote"],
                item["family_support"],
                item["raw_mean_q"],
                item["prediction_hash"],
            ),
            reverse=True,
        )
        if not ranked:
            raise ValueError(f"empty pooled candidate set for {task_name}[{query_index}]")
        selected = ranked[:output_k]
        while len(selected) < output_k:
            selected.append(selected[0])
        empty_selected_grid_count += sum(
            grids[item["prediction_hash"]].size == 0 for item in selected
        )
        output.setdefault(task_name, []).append(
            {
                f"attempt_{index}": grids[item["prediction_hash"]].tolist()
                for index, item in enumerate(selected, start=1)
            }
        )
        query_reports.append(
            {
                "task_name": task_name,
                "task_group": sources[0].queries[task_name, query_index].get(
                    "task_group"
                ),
                "query_index": query_index,
                "retained_pool_size": len(pooled),
                "selected_hashes": [item["prediction_hash"] for item in selected],
                "selected_equal_source_votes": [
                    item["equal_source_vote"] for item in selected
                ],
            }
        )

    # Open correctness only after every query's label-blind ranking is fixed.
    for query_report in query_reports:
        task_name = str(query_report["task_name"])
        query_index = int(query_report["query_index"])
        labels_by_hash: dict[str, bool] = {}
        for source in sources:
            for candidate in source.queries[task_name, query_index][
                "ranked_candidates"
            ][:source_top_k]:
                prediction_hash = str(candidate["prediction_hash"])
                label = bool(candidate.get("is_correct", False))
                if prediction_hash in labels_by_hash and labels_by_hash[prediction_hash] != label:
                    raise ValueError("inconsistent correctness label for prediction hash")
                labels_by_hash[prediction_hash] = label
        query_report["posthoc_correct_rank"] = next(
            (
                index
                for index, prediction_hash in enumerate(
                    query_report["selected_hashes"], start=1
                )
                if labels_by_hash.get(prediction_hash)
            ),
            None,
        )

    report = {
        "format_version": 1,
        "status": "complete",
        "method": (
            "equal_source_vote_nonempty" if exclude_empty else "equal_source_vote"
        ),
        "label_policy": (
            "ranking is label-blind; correctness opens only after every ranking is fixed"
        ),
        "source_top_k": source_top_k,
        "output_k": output_k,
        "task_count": len(output),
        "query_count": sum(len(rows) for rows in output.values()),
        "empty_source_grid_count": empty_source_grid_count,
        "excluded_empty_grid_count": excluded_empty_grid_count,
        "empty_selected_grid_count": empty_selected_grid_count,
        "artifact_validity": (
            "contains empty historical predictions; benchmark task identifiers preserved"
            if empty_selected_grid_count
            else "all selected grids are nonempty ARC grids; benchmark task identifiers preserved"
        ),
        "sources": source_provenance,
        "queries": query_reports,
    }
    report["posthoc_label_policy"] = report["label_policy"]
    report["posthoc_metrics"] = _posthoc_metrics(
        query_reports, output_k=output_k
    )
    return output, report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="[FAMILY/]NAME=/path/to/candidate_diagnostics.json",
    )
    parser.add_argument("--source-top-k", type=int, default=2)
    parser.add_argument("--output-k", type=int, default=2)
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="retain canonical 0x0 historical predictions instead of filtering them",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    sources = load_sources(args.input, source_top_k=args.source_top_k)
    submission, report = materialize_equal_source_topk(
        sources,
        source_top_k=args.source_top_k,
        output_k=args.output_k,
        exclude_empty=not args.allow_empty,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(submission, separators=(",", ":")) + "\n")
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "method", "task_count", "query_count", "source_top_k", "output_k"
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
