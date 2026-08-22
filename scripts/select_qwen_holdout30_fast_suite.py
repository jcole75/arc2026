#!/usr/bin/env python3
"""Materialize a small, provenance-preserving Qwen ARC-2 holdout suite.

The suite always includes tasks containing exact query hits from a completed
evaluation, then fills the remaining slots with the closest misses.  A task's
query candidates are ranked by exact shape match, same-shape cell accuracy,
overlap accuracy, and shape distance.  This is a selection aid, not a new
benchmark score: the evaluation predictions are used only to choose the
development subset.
"""

from __future__ import annotations

import argparse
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


def valid_grid(grid: Any) -> bool:
    return (
        isinstance(grid, list)
        and bool(grid)
        and all(isinstance(row, list) and bool(row) for row in grid)
        and len({len(row) for row in grid}) == 1
    )


def candidate_metrics(pred: Any, gold: Any) -> dict[str, Any]:
    if not valid_grid(pred) or not valid_grid(gold):
        return {
            "shape_match": False,
            "cell_accuracy": 0.0,
            "overlap_accuracy": 0.0,
            "shape_distance": None,
        }
    ph, pw = len(pred), len(pred[0])
    gh, gw = len(gold), len(gold[0])
    overlap = sum(
        pred[i][j] == gold[i][j]
        for i in range(min(ph, gh))
        for j in range(min(pw, gw))
    ) / (gh * gw)
    shape_match = (ph, pw) == (gh, gw)
    return {
        "shape_match": shape_match,
        "cell_accuracy": overlap if shape_match else 0.0,
        "overlap_accuracy": overlap,
        "shape_distance": abs(ph - gh) + abs(pw - gw),
    }


def best_query_metric(record: dict[str, Any]) -> dict[str, Any]:
    gold = record.get("gold")
    candidates = []
    for name in ("attempt_1", "attempt_2"):
        metrics = candidate_metrics(record.get(name), gold)
        metrics["candidate"] = name
        candidates.append(metrics)
    if not candidates:
        return candidate_metrics(None, gold)
    return max(
        candidates,
        key=lambda m: (
            int(m["shape_match"]),
            m["cell_accuracy"],
            m["overlap_accuracy"],
            -(m["shape_distance"] if m["shape_distance"] is not None else 10**9),
        ),
    )


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    default_data = root / "dist/kaggle-datasets/arc2-holdout30-drm-test"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation",
        required=True,
        type=Path,
        help="Completed evaluator JSON containing records and gold grids.",
    )
    parser.add_argument("--challenges", type=Path, default=default_data / "arc-agi-2_evaluation_holdout30_challenges.json")
    parser.add_argument("--solutions", type=Path, default=default_data / "arc-agi-2_evaluation_holdout30_solutions.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--num-tasks", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_tasks < 1:
        raise SystemExit("--num-tasks must be positive")

    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    evaluation = json.loads(args.evaluation.read_text())
    records = evaluation.get("records")
    if not isinstance(records, list):
        raise SystemExit("evaluation JSON must contain a records list")

    source_order = list(challenges)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_task.setdefault(record["task_id"], []).append(record)

    correct_task_ids = []
    for task_id in source_order:
        if any(bool(record.get("top2_correct", record.get("correct"))) for record in by_task.get(task_id, [])):
            correct_task_ids.append(task_id)
    if len(correct_task_ids) > args.num_tasks:
        raise SystemExit("more correct tasks than --num-tasks; increase the suite size")

    def task_rank(task_id: str) -> tuple[Any, ...]:
        metrics = [best_query_metric(record) for record in by_task.get(task_id, [])]
        if not metrics:
            return (0, 0.0, 0.0, 0.0, 0.0)
        best = max(
            metrics,
            key=lambda m: (
                int(m["shape_match"]),
                m["cell_accuracy"],
                m["overlap_accuracy"],
                -(m["shape_distance"] if m["shape_distance"] is not None else 10**9),
            ),
        )
        return (
            int(best["shape_match"]),
            best["cell_accuracy"],
            best["overlap_accuracy"],
            -(best["shape_distance"] if best["shape_distance"] is not None else 10**9),
            -source_order.index(task_id),
        )

    excluded = set(correct_task_ids)
    close_task_ids = sorted(
        (task_id for task_id in source_order if task_id not in excluded),
        key=task_rank,
        reverse=True,
    )[: args.num_tasks - len(correct_task_ids)]
    selected_task_ids = correct_task_ids + close_task_ids

    selected_challenges = {task_id: challenges[task_id] for task_id in selected_task_ids}
    selected_solutions = {task_id: solutions[task_id] for task_id in selected_task_ids}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    challenges_path = args.output_dir / "challenges.json"
    solutions_path = args.output_dir / "solutions.json"
    challenges_path.write_text(json.dumps(selected_challenges, indent=2) + "\n")
    solutions_path.write_text(json.dumps(selected_solutions, indent=2) + "\n")

    rankings = []
    for task_id in selected_task_ids:
        task_records = []
        for record in by_task.get(task_id, []):
            metric = best_query_metric(record)
            task_records.append(
                {
                    "test_index": record.get("test_index"),
                    "correct": bool(record.get("top2_correct", record.get("correct"))),
                    **metric,
                }
            )
        rankings.append(
            {
                "task_id": task_id,
                "reason": "correct_query_task" if task_id in excluded else "closest_miss",
                "queries": task_records,
                "rank_key": list(task_rank(task_id)),
            }
        )

    manifest = {
        "dataset": "qwen38_27b_arc2_holdout30_fast10",
        "selection_rule": {
            "correct_tasks": "include every task containing a top2-correct query from the completed evaluation",
            "closest_misses": "fill remaining task slots by best candidate: shape_match, same_shape_cell_accuracy, overlap_accuracy, then smallest shape_distance",
            "note": "Selection uses predictions only for development prioritization; solutions remain the official labels.",
        },
        "source": {
            "evaluation": str(args.evaluation),
            "evaluation_sha256": sha256(args.evaluation),
            "challenges": str(args.challenges),
            "challenges_sha256": sha256(args.challenges),
            "solutions": str(args.solutions),
            "solutions_sha256": sha256(args.solutions),
        },
        "task_ids": selected_task_ids,
        "correct_task_ids": correct_task_ids,
        "close_task_ids": close_task_ids,
        "query_count": sum(len(selected_challenges[task_id].get("test", [])) for task_id in selected_task_ids),
        "rankings": rankings,
        "outputs": {
            "challenges": str(challenges_path),
            "solutions": str(solutions_path),
        },
    }
    manifest_path = args.output_dir / "selection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "task_ids": selected_task_ids,
        "correct_task_ids": correct_task_ids,
        "close_task_ids": close_task_ids,
        "query_count": manifest["query_count"],
        "output_dir": str(args.output_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
