#!/usr/bin/env python3
"""Aggregate disjoint-view loop-drop folds with ARC vote semantics."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from typing import Any


PASS_KS = (1, 2, 5, 10, 32)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _fraction(value: float, count: int) -> str:
    numerator = round(value * count)
    return f"{numerator}/{count} ({100 * value:.1f}%)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--partition-manifest", type=Path, required=True)
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()

    fold_payloads = []
    fold_diagnostics = []
    for fold in range(args.folds):
        root = args.fold_root / f"fold_{fold}" / f"step_{args.step}"
        fold_payloads.append(_read(root / "metrics.json"))
        fold_diagnostics.append(
            _read(root / "evaluators" / "ARC" / "candidate_diagnostics.json")
        )

    indexed_queries = [
        {(query["task_name"], query["query_index"]): query for query in payload["queries"]}
        for payload in fold_diagnostics
    ]
    query_keys = sorted(indexed_queries[0])
    if any(set(index) != set(query_keys) for index in indexed_queries):
        raise ValueError("fold diagnostics do not contain identical ARC queries")

    task_results: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: {k: [] for k in PASS_KS}
    )
    oracle_task_results: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: {k: [] for k in PASS_KS}
    )
    aggregate_queries = []
    solved_by_fold: dict[int, dict[int, set[str]]] = {
        fold: {k: set() for k in PASS_KS} for fold in range(args.folds)
    }
    for key in query_keys:
        candidates: dict[str, dict[str, Any]] = {}
        for fold, index in enumerate(indexed_queries):
            query = index[key]
            correct_rank = query["correct_rank"]
            for k in PASS_KS:
                if correct_rank is not None and correct_rank <= k:
                    solved_by_fold[fold][k].add(key[0])
            for candidate in query["ranked_candidates"]:
                prediction_hash = candidate["prediction_hash"]
                stats = candidates.setdefault(
                    prediction_hash,
                    {"vote_count": 0, "score_sum": 0.0, "is_correct": False},
                )
                votes = int(candidate["vote_count"])
                stats["vote_count"] += votes
                stats["score_sum"] += float(candidate["mean_score"]) * votes
                stats["is_correct"] = stats["is_correct"] or bool(candidate["is_correct"])
        ranked = []
        for prediction_hash, stats in candidates.items():
            mean_score = stats["score_sum"] / stats["vote_count"]
            ranked.append(
                {
                    "prediction_hash": prediction_hash,
                    "vote_count": stats["vote_count"],
                    "mean_score": mean_score,
                    "is_correct": stats["is_correct"],
                }
            )
        ranked.sort(key=lambda candidate: (candidate["vote_count"], candidate["mean_score"]), reverse=True)
        correct_rank = next(
            (rank for rank, candidate in enumerate(ranked, 1) if candidate["is_correct"]),
            None,
        )
        for rank, candidate in enumerate(ranked, 1):
            candidate["rank"] = rank
        for k in PASS_KS:
            task_results[key[0]][k].append(float(correct_rank is not None and correct_rank <= k))
            oracle_task_results[key[0]][k].append(
                float(any(key[0] in solved_by_fold[fold][k] for fold in range(args.folds)))
            )
        aggregate_queries.append(
            {
                "task_name": key[0],
                "query_index": key[1],
                "candidate_count": len(ranked),
                "correct_rank": correct_rank,
                "ranked_candidates": ranked[: max(PASS_KS)],
            }
        )

    task_count = len(task_results)
    ensemble_pass = {
        k: sum(sum(values[k]) / len(values[k]) for values in task_results.values()) / task_count
        for k in PASS_KS
    }
    oracle_pass = {
        k: sum(
            sum(values[k]) / len(values[k]) for values in oracle_task_results.values()
        )
        / task_count
        for k in PASS_KS
    }
    fold_rows = []
    for fold, payload in enumerate(fold_payloads):
        metrics = payload["metrics"]
        fold_rows.append(
            {
                "fold": fold,
                **{f"pass@{k}": metrics[f"ARC/pass@{k}"] for k in PASS_KS},
                "dense_accuracy": metrics["all"]["accuracy"],
                "lm_loss": metrics["all"]["lm_loss"],
                "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
            }
        )

    unique_pass32 = {}
    for fold in range(args.folds):
        others = set().union(
            *(solved_by_fold[other][32] for other in range(args.folds) if other != fold)
        )
        unique_pass32[str(fold)] = sorted(solved_by_fold[fold][32] - others)

    partition_manifest = _read(args.partition_manifest)
    view_weights = [int(value) for value in partition_manifest["views_per_task_by_fold"]]
    if len(view_weights) != args.folds:
        raise ValueError("partition manifest fold count does not match evaluations")
    total_views_per_task = sum(view_weights)
    total_view_weight = sum(view_weights)
    all_keys = set.intersection(*(set(payload["metrics"]["all"]) for payload in fold_payloads))
    weighted_all = {
        key: sum(
            float(payload["metrics"]["all"][key]) * weight
            for payload, weight in zip(fold_payloads, view_weights, strict=True)
        )
        / total_view_weight
        for key in all_keys
        if isinstance(fold_payloads[0]["metrics"]["all"][key], (int, float))
        and math.isfinite(float(fold_payloads[0]["metrics"]["all"][key]))
    }
    metrics = {
        **{f"ARC/pass@{k}": ensemble_pass[k] for k in PASS_KS},
        **{f"ARC/arc1_easy/pass@{k}": ensemble_pass[k] for k in PASS_KS},
        "all": weighted_all,
    }
    benchmark = {
        "evaluation_seconds": sum(row["evaluation_seconds"] for row in fold_rows),
        "ensemble_members": args.folds,
        "total_views_per_task": total_views_per_task,
    }
    metrics_payload = {
        "checkpoint": args.checkpoint,
        "step": args.step,
        "split": "test",
        "metrics": metrics,
        "benchmark": benchmark,
    }
    diagnostics_payload = {
        "format_version": 1,
        "pass_Ks": list(PASS_KS),
        "submission_K": 2,
        "queries": aggregate_queries,
    }
    baseline = _read(args.baseline_metrics) if args.baseline_metrics else None
    summary = {
        "format_version": 1,
        "protocol": {
            "checkpoint": args.checkpoint,
            "step": args.step,
            "folds": args.folds,
            "views_per_task_by_fold": view_weights,
            "total_views_per_task": total_views_per_task,
            "aggregation": "sum votes, then mean confidence",
        },
        "compute_matched_ensemble": {f"pass@{k}": ensemble_pass[k] for k in PASS_KS},
        "hidden_label_any_fold_oracle": {f"pass@{k}": oracle_pass[k] for k in PASS_KS},
        "folds": fold_rows,
        "unique_pass32_tasks_by_fold": unique_pass32,
        "baseline": baseline,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(args.output_dir / "metrics.json", json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n")
    _atomic_write(
        args.output_dir / "candidate_diagnostics.json",
        json.dumps(diagnostics_payload, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(args.output_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")

    lines = [
        f"# Loop-drop four-fold ensemble at step {args.step}",
        "",
        "The folds use disjoint augmentation views ("
        + "/".join(str(value) for value in view_weights)
        + f"), for {total_views_per_task} total views per task.",
        "",
        "| Route | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| Compute-matched ensemble | "
        + " | ".join(_fraction(ensemble_pass[k], task_count) for k in PASS_KS)
        + f" | {weighted_all.get('accuracy', float('nan')):.4f} |",
    ]
    for row in fold_rows:
        lines.append(
            f"| Omit L{row['fold']} | "
            + " | ".join(_fraction(row[f"pass@{k}"], task_count) for k in PASS_KS)
            + f" | {row['dense_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "| Hidden-label any-fold oracle | "
            + " | ".join(_fraction(oracle_pass[k], task_count) for k in PASS_KS)
            + " | — |",
            "",
            "The oracle is diagnostic only; it uses evaluation labels.",
            "",
            "## Unique pass@32 solves",
            "",
        ]
    )
    for fold in range(args.folds):
        tasks = unique_pass32[str(fold)]
        lines.append(f"- Omit L{fold}: {', '.join(tasks) if tasks else 'none'}")
    lines.append("")
    _atomic_write(args.output_dir / "summary.md", "\n".join(lines))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
