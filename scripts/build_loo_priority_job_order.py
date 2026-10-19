#!/usr/bin/env python3
"""Build a label-safe explicit OpenCode order from two LOO screen samples.

The priority feature is the mean held-out-training pixel accuracy.  Tasks are
bucketed by their visible query count.  Inside each bucket, every complete
five-task block contains four highest-scoring tasks and one deterministic
exploration task drawn from the lower half of the remaining bucket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any


SCHEMA = "opencode-label-free-explicit-job-order-v1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(path: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result: dict[str, float] = {}
    for row in rows:
        task_id = str(row["task_id"])
        if task_id in result:
            raise ValueError(f"duplicate task in screen: {task_id}")
        result[task_id] = float(row["score"]["pixel_accuracy"])
    return result


def priority_exploration_order(
    task_ids: list[str], scores: dict[str, float], *, seed: int
) -> tuple[list[str], dict[str, str]]:
    """Return deterministic 4:1 priority/exploration order for one bucket."""
    if set(task_ids) != set(scores):
        raise ValueError("task IDs and scores differ")
    remaining = sorted(task_ids, key=lambda task: (-scores[task], task))
    rng = random.Random(seed)
    ordered: list[str] = []
    roles: dict[str, str] = {}
    while remaining:
        for _ in range(min(4, len(remaining))):
            task = remaining.pop(0)
            ordered.append(task)
            roles[task] = "priority"
        if remaining:
            lower_start = len(remaining) // 2
            index = rng.randrange(lower_start, len(remaining))
            task = remaining.pop(index)
            ordered.append(task)
            roles[task] = "exploration"
    return ordered, roles


def build_manifest(
    challenges_path: Path,
    sample1_path: Path,
    sample2_path: Path,
    *,
    seed: int,
) -> dict[str, Any]:
    challenges = json.loads(challenges_path.read_text())
    sample1 = load_scores(sample1_path)
    sample2 = load_scores(sample2_path)
    task_ids = set(challenges)
    if set(sample1) != task_ids or set(sample2) != task_ids:
        raise ValueError("each screen sample must contain every challenge task exactly once")
    means = {task: (sample1[task] + sample2[task]) / 2.0 for task in task_ids}
    buckets: dict[int, list[str]] = {}
    for task, challenge in challenges.items():
        count = len(challenge.get("test") or [])
        if count < 1:
            raise ValueError(f"task {task} has no visible test inputs")
        buckets.setdefault(count, []).append(task)

    order: list[str] = []
    roles: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for query_count in sorted(buckets, reverse=True):
        bucket = buckets[query_count]
        bucket_scores = {task: means[task] for task in bucket}
        bucket_order, bucket_roles = priority_exploration_order(
            bucket, bucket_scores, seed=seed + query_count
        )
        order.extend(bucket_order)
        roles.update(bucket_roles)
    for position, task in enumerate(order, 1):
        rows.append(
            {
                "position": position,
                "task_id": task,
                "visible_query_count": len(challenges[task]["test"]),
                "sample1_pixel_accuracy": sample1[task],
                "sample2_pixel_accuracy": sample2[task],
                "mean_pixel_accuracy": means[task],
                "admission_role": roles[task],
            }
        )
    return {
        "schema": SCHEMA,
        "challenges_sha256": sha256_file(challenges_path),
        "order_seed": seed,
        "order_role": "multi-test-first_two-sample-loo-mean_with_20pct_exploration",
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
        "selection_rule": (
            "Visible query-count descending; within each bucket, four highest "
            "two-sample LOO mean pixel-accuracy tasks then one deterministic "
            "lower-half exploration task per five admissions."
        ),
        "screen_inputs": {
            "sample1_sha256": sha256_file(sample1_path),
            "sample2_sha256": sha256_file(sample2_path),
            "labels": "held-out official training outputs only",
            "query_labels_read": False,
        },
        "task_ids": order,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--sample1", type=Path, required=True)
    parser.add_argument("--sample2", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(
        args.challenges, args.sample1, args.sample2, seed=args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "tasks": len(manifest["task_ids"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
