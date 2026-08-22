#!/usr/bin/env python3
"""Validate and summarize the matched tau-budget decoder screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PASS_KS = (1, 2, 5, 10, 32)
DECODERS = (
    "random", "confidence", "tau07", "tau08", "tau09", "tau09_floor",
    "bacd06_09", "entropy01",
)
CHECKPOINTS = (("source", 1_600_000), ("input_denoising_lite", 1_650_000))
EXPECTED_TASKS = 30
EXPECTED_QUERIES = 50
EXPECTED_GROUP = "arc2_holdout30"
MAX_VIEW_CANDIDATES = 33


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probability(value: Any, *, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite probability")
    return number


def _validate_diagnostics(
    payload: dict[str, Any], *, metric_values: dict[int, float]
) -> dict[str, Any]:
    if int(payload.get("format_version", -1)) != 2:
        raise ValueError("tau candidate diagnostics must use format version 2")
    supplied_ks = {int(value) for value in payload.get("pass_Ks", [])}
    if not set(PASS_KS).issubset(supplied_ks):
        raise ValueError("tau candidate diagnostics omit a required pass@K")
    queries = payload.get("queries")
    if not isinstance(queries, list):
        raise ValueError("tau candidate diagnostics queries must be a list")

    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    total_sampled_outputs = 0
    unique_candidate_outputs = 0
    stored_ranked_candidates = 0
    top_vote_shares: list[float] = []
    correct_query_counts = {k: 0 for k in PASS_KS}
    for query in queries:
        if query.get("task_group") != EXPECTED_GROUP:
            raise ValueError(f"unexpected task group: {query.get('task_group')!r}")
        task_name = str(query.get("task_name", ""))
        if not task_name.startswith(f"{EXPECTED_GROUP}::"):
            raise ValueError(f"task name/group mismatch: {task_name!r}")
        query_index = int(query.get("query_index", -1))
        identity = (task_name, query_index)
        if query_index < 0 or identity in seen:
            raise ValueError(f"invalid or duplicate query identity: {identity}")
        seen.add(identity)

        candidates = query.get("ranked_candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"query has no ranked candidates: {identity}")
        ranks = [int(candidate.get("rank", -1)) for candidate in candidates]
        if ranks != list(range(1, len(candidates) + 1)):
            raise ValueError(f"candidate ranks are not contiguous: {identity}")
        hashes = [str(candidate.get("prediction_hash", "")) for candidate in candidates]
        if any(not value for value in hashes) or len(set(hashes)) != len(hashes):
            raise ValueError(f"ranked candidates are not unique: {identity}")
        correct_candidates = [
            int(candidate["rank"])
            for candidate in candidates
            if bool(candidate.get("is_correct", False))
        ]
        correct_rank = query.get("correct_rank")
        if correct_rank is None:
            if correct_candidates:
                raise ValueError(f"correct candidate exists without correct_rank: {identity}")
        else:
            correct_rank = int(correct_rank)
            if correct_rank <= 0 or correct_candidates != [correct_rank]:
                raise ValueError(f"correct_rank disagrees with ranked candidates: {identity}")

        # candidate_count is the number of unique outputs among the fixed 33
        # samples (identity plus AIRV-32). ranked_candidates is truncated at
        # the largest requested pass@K and therefore cannot measure diversity.
        candidate_count = int(query.get("candidate_count", -1))
        if not len(candidates) <= candidate_count <= MAX_VIEW_CANDIDATES:
            raise ValueError(f"invalid unique candidate count: {identity}")
        top_vote_count = int(candidates[0].get("vote_count", -1))
        if not 1 <= top_vote_count <= MAX_VIEW_CANDIDATES:
            raise ValueError(f"invalid top vote count: {identity}")
        total_sampled_outputs += MAX_VIEW_CANDIDATES
        unique_candidate_outputs += candidate_count
        stored_ranked_candidates += len(candidates)
        top_vote_shares.append(top_vote_count / MAX_VIEW_CANDIDATES)
        for k in PASS_KS:
            correct_query_counts[k] += int(
                correct_rank is not None and correct_rank <= k
            )
        tasks[task_name].append(query)

    if len(tasks) != EXPECTED_TASKS or len(queries) != EXPECTED_QUERIES:
        raise ValueError(
            f"tau candidate coverage mismatch: tasks={len(tasks)} queries={len(queries)}"
        )
    for task_name, task_queries in tasks.items():
        indices = sorted(int(query["query_index"]) for query in task_queries)
        if indices != list(range(len(indices))):
            raise ValueError(f"non-contiguous query indices for {task_name}")

    reconstructed: dict[int, float] = {}
    solved_tasks: dict[int, int] = {}
    for k in PASS_KS:
        per_task: list[float] = []
        fully_solved = 0
        for task_name in sorted(tasks):
            task_queries = tasks[task_name]
            successes = sum(
                query.get("correct_rank") is not None
                and int(query["correct_rank"]) <= k
                for query in task_queries
            )
            per_task.append(successes / len(task_queries))
            fully_solved += int(successes == len(task_queries))
        reconstructed[k] = sum(per_task) / len(per_task)
        solved_tasks[k] = fully_solved
        if not math.isclose(
            reconstructed[k], metric_values[k], rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError(
                f"pass@{k} reconstruction mismatch: diagnostics={reconstructed[k]} "
                f"metrics={metric_values[k]}"
            )

    return {
        "tasks": len(tasks),
        "queries": len(queries),
        "total_sampled_outputs": total_sampled_outputs,
        "query_local_unique_candidate_outputs": unique_candidate_outputs,
        "mean_unique_candidates_per_query": unique_candidate_outputs / len(queries),
        "stored_ranked_candidates": stored_ranked_candidates,
        "mean_top_vote_share": sum(top_vote_shares) / len(top_vote_shares),
        "correct_query_counts": {f"pass@{k}": correct_query_counts[k] for k in PASS_KS},
        "fully_solved_task_counts": {f"pass@{k}": solved_tasks[k] for k in PASS_KS},
        "reconstructed_task_macro": {f"pass@{k}": reconstructed[k] for k in PASS_KS},
    }


def read_arm(root: Path, checkpoint: str, step: int, decoder: str) -> dict[str, Any]:
    result = root / "evals" / checkpoint / decoder / f"step_{step}"
    metrics_path = result / "metrics.json"
    candidates_path = result / "evaluators" / "ARC" / "candidate_diagnostics.json"
    if not metrics_path.is_file() or not candidates_path.is_file():
        raise FileNotFoundError(f"incomplete tau arm: {checkpoint}/{decoder}")
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    candidate_payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    if int(metrics_payload.get("step", -1)) != step:
        raise ValueError(f"checkpoint step mismatch for {checkpoint}/{decoder}")
    metrics = metrics_payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"missing metrics object for {checkpoint}/{decoder}")
    prefix = f"ARC/{EXPECTED_GROUP}"
    pass_values = {
        k: _probability(metrics[f"{prefix}/pass@{k}"], name=f"pass@{k}")
        for k in PASS_KS
    }
    coverage = _validate_diagnostics(candidate_payload, metric_values=pass_values)
    all_metrics = metrics.get("all")
    if not isinstance(all_metrics, dict):
        raise ValueError(f"missing dense metrics for {checkpoint}/{decoder}")
    lm_loss = float(all_metrics["lm_loss"])
    if not math.isfinite(lm_loss) or lm_loss < 0:
        raise ValueError(f"invalid LM loss for {checkpoint}/{decoder}")
    return {
        "checkpoint": checkpoint,
        "step": step,
        "decoder": decoder,
        **{f"pass@{k}": pass_values[k] for k in PASS_KS},
        "cell_accuracy": _probability(all_metrics["accuracy"], name="cell_accuracy"),
        "exact_accuracy": _probability(all_metrics["exact_accuracy"], name="exact_accuracy"),
        "shape_accuracy": _probability(all_metrics["shape_accuracy"], name="shape_accuracy"),
        "lm_loss": lm_loss,
        "coverage": coverage,
        "metrics_path": str(metrics_path),
        "candidate_diagnostics_path": str(candidates_path),
        "metrics_sha256": _sha256(metrics_path),
        "candidate_diagnostics_sha256": _sha256(candidates_path),
    }


def _rank_key(row: dict[str, Any]) -> tuple[float, ...]:
    return tuple(
        float(row[key])
        for key in (
            "pass@2", "pass@1", "pass@5", "pass@10", "pass@32",
            "cell_accuracy", "shape_accuracy",
        )
    )


def summarize(root: Path) -> dict[str, Any]:
    rows = [
        read_arm(root, checkpoint, step, decoder)
        for checkpoint, step in CHECKPOINTS
        for decoder in DECODERS
    ]
    best = {
        checkpoint: max(
            (row for row in rows if row["checkpoint"] == checkpoint), key=_rank_key
        )["decoder"]
        for checkpoint, _step in CHECKPOINTS
    }
    return {
        "schema_version": 3,
        "status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": (
            "lexicographic pass@2, pass@1, pass@5, pass@10, pass@32, "
            "cell accuracy, shape accuracy"
        ),
        "expected_coverage": {
            "task_group": EXPECTED_GROUP,
            "tasks": EXPECTED_TASKS,
            "queries": EXPECTED_QUERIES,
            "maximum_view_candidates_per_query": MAX_VIEW_CANDIDATES,
        },
        "rows": rows,
        "best_decoder": best,
    }


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    payload = summarize(args.root)
    _atomic_json(args.root / "summary.json", payload)
    (args.root / "TAU_BUDGET_SUMMARY_VALIDATED").touch()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
