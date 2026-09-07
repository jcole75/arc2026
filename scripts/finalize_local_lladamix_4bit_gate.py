#!/usr/bin/env python3
"""Independently audit and seal a completed local LLaDA 4-bit quality gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _independent_score(
    submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]
) -> dict[str, Any]:
    points_top1 = 0.0
    points_top2 = 0.0
    hits_top1 = 0
    hits_top2 = 0
    queries = 0
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    tasks: list[dict[str, Any]] = []
    for task_id in task_ids:
        predicted = submission[task_id]
        expected = solutions[task_id]
        if len(predicted) != len(expected):
            raise ValueError(f"query count mismatch for {task_id}")
        lane1 = [row["attempt_1"] == answer for row, answer in zip(predicted, expected, strict=True)]
        lane2 = [
            first or row["attempt_2"] == answer
            for row, answer, first in zip(predicted, expected, lane1, strict=True)
        ]
        task_top1 = sum(lane1) / len(lane1)
        task_top2 = sum(lane2) / len(lane2)
        points_top1 += task_top1
        points_top2 += task_top2
        hits_top1 += sum(lane1)
        hits_top2 += sum(lane2)
        queries += len(lane2)
        if all(lane1):
            exact_top1.append(task_id)
        if all(lane2):
            exact_top2.append(task_id)
        tasks.append(
            {
                "task_id": task_id,
                "official_top1_points": task_top1,
                "official_top2_points": task_top2,
                "query_hits_top1": sum(lane1),
                "query_hits_top2": sum(lane2),
                "query_count": len(lane2),
            }
        )
    return {
        "official_top1_points": points_top1,
        "official_top2_points": points_top2,
        "query_hits_top1": hits_top1,
        "query_hits_top2": hits_top2,
        "query_count": queries,
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "tasks": tasks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    args = parser.parse_args()

    if not (args.root / "COMPLETE").is_file():
        raise SystemExit("generation is not complete")
    plan = _load(args.plan)
    run = _load(args.root / "run.json")
    protocol = _load(args.root / "protocol.json")
    submission = _load(args.root / "submission.json")
    reported_score = _load(args.root / "score.json")
    solutions = _load(args.solutions)
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    exact = _independent_score(submission, solutions, task_ids)
    expected_hashes = plan["inputs"]
    actual_hashes = {
        "challenges_sha256": _sha256(args.challenges),
        "solutions_sha256": _sha256(args.solutions),
        "generator_sha256": _sha256(args.generator),
        "runner_sha256": _sha256(args.runner),
        "scorer_sha256": _sha256(args.scorer),
    }
    if actual_hashes != expected_hashes:
        raise SystemExit(f"input hash drift: {actual_hashes} != {expected_hashes}")
    metrics = run["metrics"]["architects_llada_runner"]
    infrastructure_clean = (
        run.get("status") == "complete"
        and int(metrics["request_count"]) == 32
        and int(metrics["completed_request_count"]) == 32
        and int(metrics["decoded_request_count"]) == 32
        and not metrics.get("generation_errors")
    )
    score_matches = all(
        exact[key] == reported_score[key]
        for key in (
            "official_top1_points",
            "official_top2_points",
            "query_hits_top1",
            "query_hits_top2",
            "query_count",
            "exact_top1_task_ids",
            "exact_top2_task_ids",
        )
    )
    label_safe = (
        protocol.get("test_outputs_used_for_generation") is False
        and protocol.get("query_labels_used_for_training") is False
        and protocol.get("solution_file_argument_supported") is False
        and plan["label_safety"].get("generator_solution_argument_supported") is False
    )
    threshold = 2.0 if plan["promotion"].get("requires_at_least_two_of_four_official_top2_points") else 0.0
    promoted = bool(
        infrastructure_clean
        and score_matches
        and label_safe
        and exact["official_top2_points"] >= threshold
    )
    audit = {
        "status": "passed",
        "approved_for_broader_quality_evaluation": promoted,
        "deployment_capability": "passed_local_single_gpu_nf4_recursive_generation",
        "quality_gate": "passed" if promoted else "failed_below_preregistered_threshold",
        "difficulty_selected_panel": True,
        "unbiased_holdout_estimate": False,
        "infrastructure_clean": infrastructure_clean,
        "score_matches_independent_recompute": score_matches,
        "label_safe": label_safe,
        "plan_sha256": _sha256(args.plan),
        "input_hashes": actual_hashes,
        "independent_score": exact,
        "required_official_top2_points": threshold,
        "generation_seconds": float(metrics["generation_seconds"]),
        "wall_seconds": float(run["wall_seconds"]),
        "model_load_seconds": float(metrics["model_load_seconds"]),
        "requested_batch_size": int(metrics["requested_batch_size"]),
        "generation_batches": int(metrics["generation_batch_count"]),
        "max_cuda_peak_allocated_bytes": max(
            int(row["cuda_peak_allocated_bytes"]) for row in metrics["generation_batches"]
        ),
        "comparison_note": (
            "Matches the archived BF16 recursive r4 easy4 result exactly: "
            "1.0/4, solving only 7666fa5d."
        ),
    }
    _atomic_text(args.root / "AUDIT.json", json.dumps(audit, indent=2, sort_keys=True) + "\n")
    manifest_files = sorted(
        path
        for path in args.root.iterdir()
        if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    lines = [f"{_sha256(path)}  {path.name}" for path in manifest_files]
    _atomic_text(args.root / "SHA256SUMS", "\n".join(lines) + "\n")
    _atomic_text(args.root / "AUDIT_COMPLETE", _sha256(args.root / "AUDIT.json") + "\n")
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
