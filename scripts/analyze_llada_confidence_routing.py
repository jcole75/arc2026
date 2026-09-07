#!/usr/bin/env python3
"""Audit label-free LLaDA confidence signals against held-out query labels.

The generation artifacts must already be terminal. Query labels are loaded only
by this post-hoc scorer and never enter inference, TTT, candidate selection, or
the notebook routing path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def lane(predicate: Any) -> dict[str, Any]:
        selected = [row for row in rows if predicate(row)]
        correct = sum(bool(row["candidate_2_exact"]) for row in selected)
        return {
            "queries": len(selected),
            "candidate_2_exact": correct,
            "candidate_2_accuracy": correct / len(selected) if selected else None,
            "task_ids": sorted({str(row["task_id"]) for row in selected}),
        }

    return {
        "all": lane(lambda _row: True),
        "candidate_agreement": lane(lambda row: row["candidate_agreement"]),
        "candidate_disagreement": lane(lambda row: not row["candidate_agreement"]),
        "candidate_2_stable_from_step_0": lane(
            lambda row: row["candidate_2_stable_from_step_0"]
        ),
        "candidate_2_changed_from_step_0": lane(
            lambda row: not row["candidate_2_stable_from_step_0"]
        ),
        "one_unique_rollout": lane(lambda row: row["unique_candidates"] == 1),
        "multiple_unique_rollouts": lane(lambda row: row["unique_candidates"] > 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--routed-panel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    solutions = load(args.solutions)
    routed_ids: set[str] = set()
    if args.routed_panel:
        panel = load(args.routed_panel)
        routed_ids = {str(value) for value in panel["confirm_task_ids"]}

    rows: list[dict[str, Any]] = []
    source_hashes: dict[str, dict[str, str]] = {}
    for root in args.run_root:
        step0_path = root / "submission_step_0.json"
        step16_path = root / "submission_step_16.json"
        reports_path = root / "task_reports.json"
        step0 = load(step0_path)
        step16 = load(step16_path)
        reports = {str(row["task_id"]): row for row in load(reports_path)}
        if set(step16) != set(reports):
            raise ValueError(f"task coverage mismatch under {root}")
        source_hashes[str(root)] = {
            "submission_step_0_sha256": sha256(step0_path),
            "submission_step_16_sha256": sha256(step16_path),
            "task_reports_sha256": sha256(reports_path),
        }
        for task_id, outputs in step16.items():
            if task_id not in solutions:
                raise ValueError(f"missing solution for {task_id}")
            report = reports[task_id]
            checkpoint = next(
                row for row in report["checkpoints"] if int(row["step"]) == 16
            )
            queries = checkpoint["inference"]["queries"]
            if not (len(outputs) == len(step0[task_id]) == len(queries) == len(solutions[task_id])):
                raise ValueError(f"query coverage mismatch for {task_id}")
            for query_index, (output, initial, query, target) in enumerate(
                zip(outputs, step0[task_id], queries, solutions[task_id], strict=True)
            ):
                votes = list(query.get("votes") or [])
                rows.append(
                    {
                        "task_id": task_id,
                        "query_index": query_index,
                        "candidate_2_exact": output["attempt_2"] == target,
                        "candidate_agreement": output["attempt_1"] == output["attempt_2"],
                        "candidate_2_stable_from_step_0": (
                            output["attempt_2"] == initial["attempt_2"]
                        ),
                        "unique_candidates": int(query["unique_candidates"]),
                        "candidate_2_votes": int(votes[1]) if len(votes) > 1 else 0,
                        "in_routed_panel": task_id in routed_ids,
                    }
                )

    routed_rows = [row for row in rows if row["in_routed_panel"]]
    additive_routed = [
        row
        for row in routed_rows
        if row["candidate_2_exact"] and not row["candidate_agreement"]
    ]
    payload = {
        "format_version": 1,
        "protocol": "llada-label-free-confidence-offline-audit-v1",
        "query_labels_available_to_generation_or_ttt": False,
        "query_labels_used_only_by_posthoc_scorer": True,
        "sources": source_hashes,
        "solutions_sha256": sha256(args.solutions),
        "all_panels": summarize(rows),
        "routed_panel": summarize(routed_rows),
        "decision": {
            "candidate_agreement_is_quality_signal": (
                summarize(rows)["candidate_agreement"]["candidate_2_accuracy"]
                > summarize(rows)["candidate_disagreement"]["candidate_2_accuracy"]
            ),
            "use_agreement_as_hard_gate": not bool(additive_routed),
            "reason": (
                "Agreement correlates with candidate accuracy, but a hard agreement gate "
                "would discard an exact routed candidate. Use it only as a priority signal."
            ),
            "exact_but_disagreeing_routed_queries": [
                f"{row['task_id']}:{row['query_index']}" for row in additive_routed
            ],
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["decision"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
