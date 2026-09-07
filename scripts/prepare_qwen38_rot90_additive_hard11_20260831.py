#!/usr/bin/env python3
"""Prepare a label-safe rot90 OpenCode pass on three-source oracle misses.

The panel is deliberately selected with historical holdout labels.  Those
labels are used only by this controller-side preparation check and are never
copied into the live bundle.  The remote model receives rotated training pairs
and rotated, unlabeled test inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SOURCE_NAMES = {"gh200a_pre32k", "gh200b_pre24k", "gh200b_pre32k"}
TASK_IDS = [
    "3dc255db",
    "4c416de3",
    "581f7754",
    "78332cb0",
    "9bbf930d",
    "abc82100",
    "b6f77b65",
    "c7f57c3e",
    "d35bdbdc",
    "e12f9a14",
    "f560132c",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def rot90(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid[::-1], strict=False)]


def source_names(candidate: dict[str, Any]) -> set[str]:
    return {str(origin["source"]) for origin in candidate.get("origins") or []}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--candidate-bank", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    bank = json.loads(args.candidate_bank.read_text())
    if len(challenges) != 30 or bank.get("selection_used_solution_labels") is not False:
        raise SystemExit("source challenge/bank contract failed")
    if bank.get("solutions_present") is not False:
        raise SystemExit("candidate bank unexpectedly contains solutions")

    derived: list[str] = []
    preexisting_query_hits: dict[str, list[bool]] = {}
    for task_id in bank["task_ids"]:
        query_hits: list[bool] = []
        for test_index, query in enumerate(bank["tasks"][task_id]):
            gold = solutions[task_id][test_index]
            query_hits.append(
                any(
                    candidate["grid"] == gold
                    and bool(source_names(candidate) & SOURCE_NAMES)
                    for candidate in query["candidates"]
                )
            )
        preexisting_query_hits[task_id] = query_hits
        if not all(query_hits):
            derived.append(task_id)
    if derived != TASK_IDS:
        raise SystemExit(f"three-source oracle-miss panel drift: {derived}")

    transformed: dict[str, Any] = {}
    for task_id, task in challenges.items():
        if task_id not in TASK_IDS:
            transformed[task_id] = task
            continue
        transformed[task_id] = {
            "train": [
                {"input": rot90(pair["input"]), "output": rot90(pair["output"])}
                for pair in task["train"]
            ],
            "test": [{"input": rot90(pair["input"])} for pair in task["test"]],
        }

    baseline = {
        task_id: [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in task["test"]
        ]
        for task_id, task in transformed.items()
    }
    query_count = sum(len(challenges[task_id]["test"]) for task_id in TASK_IDS)
    if query_count != 20:
        raise SystemExit("hard11 query-count drift")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    transformed_path = out / "rot90_challenges.json"
    baseline_path = out / "empty_submission.json"
    write_json(transformed_path, transformed)
    write_json(baseline_path, baseline)

    panel = {
        "format_version": 1,
        "protocol": "arc2-label-free-paired-panels-v2",
        "selection_contract": (
            "Difficulty-selected additive diagnostic: every holdout30 task not "
            "fully solved by the candidate oracle over gh200a_pre32k, "
            "gh200b_pre24k, and gh200b_pre32k. Historical labels select the "
            "panel only; live generation receives no test outputs."
        ),
        "source": {
            "path": str(transformed_path),
            "sha256": sha256(transformed_path),
            "task_count": 30,
        },
        "dev_task_ids": TASK_IDS,
        "task_count": len(TASK_IDS),
        "query_count": query_count,
        "selection": "all three-source candidate-oracle misses in holdout30 order",
        "selection_used_historical_solution_scores": True,
        "selection_used_solution_labels": True,
        "selection_used_solution_labels_for_live_generation": False,
        "unbiased_holdout_estimate": False,
        "generation_solution_file_available": False,
        "view": "rot90",
        "inverse_view_after_generation": "rot270",
    }
    panel_path = out / "hard11_panel.json"
    write_json(panel_path, panel)

    manifest = {
        "format_version": 1,
        "protocol": "qwen38-rot90-three-source-oracle-miss-hard11-v1",
        "task_ids": TASK_IDS,
        "task_count": len(TASK_IDS),
        "query_count": query_count,
        "source_names": sorted(SOURCE_NAMES),
        "preexisting_query_hits": {
            task_id: preexisting_query_hits[task_id] for task_id in TASK_IDS
        },
        "selection_used_solution_labels": True,
        "solution_file_read_for_live_generation": False,
        "difficulty_selected": True,
        "unbiased_holdout_estimate": False,
        "view": "rot90",
        "input_sha256": {
            "challenges": sha256(args.challenges),
            "candidate_bank": sha256(args.candidate_bank),
            "panel": sha256(panel_path),
        },
        "output_sha256": {
            "rot90_challenges": sha256(transformed_path),
            "empty_submission": sha256(baseline_path),
        },
    }
    write_json(out / "selection_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
