#!/usr/bin/env python3
"""Build per-task adaptive-compute scores from support-only ARC evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.analyze_arc_submission import analyze


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(
    *,
    candidate_diagnostics_path: Path,
    submission_path: Path,
    support_puzzles_path: Path,
    selection_split: str,
) -> dict[str, Any]:
    if selection_split not in {
        "support_cross_validation",
        "support_reconstruction",
    }:
        raise ValueError("selection_split must be support-only")
    diagnostics = _load(candidate_diagnostics_path)
    submission = _load(submission_path)
    support_puzzles = _load(support_puzzles_path)
    shape_report = analyze(submission, support_puzzles)

    diagnostic_rows: dict[tuple[str, int], dict[str, Any]] = {}
    for query in diagnostics.get("queries", []):
        key = (str(query["task_name"]), int(query["query_index"]))
        if key in diagnostic_rows:
            raise ValueError(f"duplicate candidate diagnostic: {key}")
        diagnostic_rows[key] = query

    shape_rows: dict[tuple[str, int], dict[str, Any]] = {}
    for row in shape_report["rows"]:
        task_name = f'{row["task_group"]}::{row["task_id"]}'
        key = (task_name, int(row["query_index"]))
        shape_rows[key] = row
    if set(diagnostic_rows) != set(shape_rows):
        raise ValueError("support candidate and submission coverage differ")

    task_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for key in sorted(diagnostic_rows):
        diagnostic = diagnostic_rows[key]
        shape = shape_rows[key]
        correct_rank = diagnostic.get("correct_rank")
        pass_at_1 = float(correct_rank is not None and int(correct_rank) <= 1)
        pass_at_2 = float(correct_rank is not None and int(correct_rank) <= 2)
        if bool(shape["any_exact"]) != bool(pass_at_2):
            raise ValueError(
                f"top-two exact disagreement between diagnostics and submission: {key}"
            )
        task_rows[key[0]].append(
            {
                "pass_at_1": pass_at_1,
                "pass_at_2": pass_at_2,
                "cell_accuracy": float(shape["best_aligned_cell_accuracy"]),
                "shape_accuracy": float(shape["any_shape_correct"]),
            }
        )

    task_scores = {
        task_name: {
            metric: sum(row[metric] for row in rows) / len(rows)
            for metric in (
                "pass_at_1",
                "pass_at_2",
                "cell_accuracy",
                "shape_accuracy",
            )
        }
        for task_name, rows in sorted(task_rows.items())
    }
    return {
        "format_version": 1,
        "status": "pass",
        "selection_split": selection_split,
        "contains_query_labels": False,
        "contains_support_labels": True,
        "task_count": len(task_scores),
        "support_output_count": len(diagnostic_rows),
        "task_scores": task_scores,
        "provenance": {
            "candidate_diagnostics": str(candidate_diagnostics_path),
            "candidate_diagnostics_sha256": _sha256(candidate_diagnostics_path),
            "submission": str(submission_path),
            "submission_sha256": _sha256(submission_path),
            "support_puzzles": str(support_puzzles_path),
            "support_puzzles_sha256": _sha256(support_puzzles_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-diagnostics", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--support-puzzles", type=Path, required=True)
    parser.add_argument(
        "--selection-split",
        choices=("support_cross_validation", "support_reconstruction"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build(
        candidate_diagnostics_path=args.candidate_diagnostics,
        submission_path=args.submission,
        support_puzzles_path=args.support_puzzles,
        selection_split=args.selection_split,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
