#!/usr/bin/env python3
"""Host-only score observer for already frozen early submissions.

Run in a separate process with solution access. This module never selects
candidates, executes solvers, edits submission artifacts or contacts a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.opencode_early_answer_worker import publish_immutable


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def score_checkpoint(*, checkpoint_dir: Path, solutions_path: Path, output_root: Path):
    checkpoint_dir = checkpoint_dir.resolve()
    output_root = output_root.resolve()
    if output_root == checkpoint_dir or checkpoint_dir in output_root.parents:
        raise ValueError("scores must be outside the immutable prediction checkpoint")
    marker = json.loads((checkpoint_dir / "COMPLETE.json").read_bytes())
    if (marker.get("schema_version") != "opencode-early-submission-complete-v1"
            or marker.get("status") != "complete"):
        raise ValueError("invalid submission completion marker")
    artifacts = {}
    for name in ("submission", "manifest", "receipt"):
        data = (checkpoint_dir / f"{name}.json").read_bytes()
        if _sha(data) != marker.get(f"{name}_sha256"):
            raise ValueError("checkpoint hash mismatch")
        artifacts[name] = json.loads(data)
    manifest, submission, receipt = (artifacts[n] for n in ("manifest", "submission", "receipt"))
    if (manifest.get("selection_uses_query_labels") is not False
            or receipt.get("snapshot_id") != marker.get("snapshot_id")
            or manifest.get("submission_sha256") != marker.get("submission_sha256")):
        raise ValueError("checkpoint identity or selection contract mismatch")
    solution_bytes = solutions_path.read_bytes()
    solutions = json.loads(solution_bytes)
    rows = []
    for task_id, selected in manifest["selection"].items():
        indices = selected["expected_test_indices"]
        guesses = submission.get(task_id)
        targets = solutions.get(task_id)
        if (not indices or indices != list(range(len(indices)))
                or not isinstance(guesses, list) or len(guesses) != len(indices)
                or not isinstance(targets, list) or len(targets) != len(indices)):
            raise ValueError(f"incomplete panel/submission/solution mapping for {task_id}")
        top1 = top2 = available = 0
        for index in indices:
            guess = guesses[index]
            first, second = guess.get("attempt_1"), guess.get("attempt_2")
            # Empty slots are zero, including on tasks that have another answer.
            top1 += int(bool(first) and first == targets[index])
            top2 += int((bool(first) and first == targets[index])
                        or (bool(second) and second == targets[index]))
            available += int(bool(first) or bool(second))
        rows.append({"task_id": task_id, "query_count": len(indices),
                     "available_queries": available,
                     "top1_points": top1 / len(indices), "top2_points": top2 / len(indices)})
    if not rows or len(rows) != manifest["expected_tasks"]:
        raise ValueError("full task denominator is required")
    top1_points = sum(row["top1_points"] for row in rows)
    top2_points = sum(row["top2_points"] for row in rows)
    binding = {"checkpoint_id": marker["snapshot_id"], "solutions_sha256": _sha(solution_bytes),
               "scorer_sha256": _sha(Path(__file__).read_bytes())}
    result_id = _sha(_bytes(binding))
    path = output_root / f"{result_id}.json"
    if path.exists():
        existing = json.loads(path.read_bytes())
        if existing.get("binding") != binding:
            raise ValueError("score receipt identity mismatch")
        return existing
    seconds = receipt["startup_inclusive_seconds"]
    result = {"schema_version": "opencode-early-submission-score-v1", "binding": binding,
              "run_id": manifest["run_id"], "score_status": "interim_prediction_checkpoint",
              "external_competition_score": False, "task_terminality": "unknown",
              "expected_tasks": len(rows), "expected_queries": sum(r["query_count"] for r in rows),
              "available_queries": sum(r["available_queries"] for r in rows),
              "official_equivalent_top1": top1_points / len(rows),
              "official_equivalent_top2": top2_points / len(rows),
              "top1_points": top1_points, "top2_points": top2_points,
              "startup_inclusive_seconds": seconds,
              "top2_points_per_hour": top2_points * 3600 / seconds if seconds > 0 else None,
              "submission_durable_unix": receipt["submission_durable_unix"],
              "scored_unix": time.time(), "task_scores": rows,
              "selection_changed_by_scoring": False, "model_feedback_sent": False}
    publish_immutable(path, _bytes(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score_checkpoint(checkpoint_dir=args.checkpoint_dir,
        solutions_path=args.solutions, output_root=args.output_root), sort_keys=True))


if __name__ == "__main__":
    main()
