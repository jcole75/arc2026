#!/usr/bin/env python3
"""Deterministically select compact-SFT checkpoints from host-scored dev results.

The input summaries are produced only after label-blind generation has finished.
This script never accepts challenge or solution paths and cannot execute a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


CANDIDATE = re.compile(r"^generation_(sft_lr(?:1e6|5e6|1e5))_step(4|8|16|32)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def candidate_grid(plan: dict[str, Any]) -> set[tuple[str, int]]:
    arms = [str(row["arm_id"]) for row in plan["candidate_grid"]["arms"]]
    checkpoints = [int(value) for value in plan["candidate_grid"]["checkpoints"]]
    grid = {(arm, checkpoint) for arm in arms for checkpoint in checkpoints}
    if len(grid) != int(plan["candidate_grid"]["candidate_count"]):
        raise ValueError("candidate grid count does not match plan")
    return grid


def parse_candidate(name: str) -> tuple[str, int]:
    match = CANDIDATE.fullmatch(name)
    if match is None:
        raise ValueError(f"invalid candidate directory name: {name}")
    return match.group(1), int(match.group(2))


def score_metrics(summary: dict[str, Any], solve_k: int) -> dict[str, Any]:
    normalized = summary["normalized"]
    one = normalized["solve_at_k"]["1"]
    selected = normalized["solve_at_k"][str(solve_k)]
    generation = summary["generation"]
    attempts = int(normalized["attempts"])
    executable_rate = float(normalized["rates"]["contract_ok"])
    executable_responses = round(attempts * executable_rate)
    if not (0 <= executable_responses <= attempts):
        raise ValueError("normalized executable count is outside attempt bounds")
    return {
        "official_points": float(selected["official_task_macro_points"]),
        "exact_tasks": int(selected["exact_tasks"]),
        "query_hits": int(selected["query_hits"]),
        "official_solve_at_1": float(one["official_task_macro_points"]),
        "normalized_attempts": attempts,
        "normalized_executable_rate": executable_rate,
        "normalized_executable_responses": executable_responses,
        "completion_tokens": int(generation["completion_tokens"]),
        "wall_seconds": float(generation["wall_seconds"]),
        "request_errors": int(generation["request_errors"]),
    }


def rank_key(row: dict[str, Any], stage: str) -> tuple[Any, ...]:
    clean = row["request_errors"] == 0
    common = (
        clean,
        row["official_points"],
        row["exact_tasks"],
        row["query_hits"],
    )
    if stage == "a":
        return (
            *common,
            row["normalized_executable_responses"],
            -row["completion_tokens"],
            -row["checkpoint"],
            -row["learning_rate"],
        )
    return (
        *common,
        row["official_solve_at_1"],
        -row["completion_tokens"],
        -row["checkpoint"],
        -row["learning_rate"],
    )


def expected_candidates(
    plan: dict[str, Any], stage: str, prior_selection: dict[str, Any] | None
) -> set[tuple[str, int]]:
    if stage == "a":
        if prior_selection is not None:
            raise ValueError("stage A does not accept a prior selection")
        return candidate_grid(plan)
    if prior_selection is None:
        raise ValueError("stage B requires the sealed stage-A selection")
    if prior_selection.get("stage") != "a" or prior_selection.get("status") != "complete":
        raise ValueError("invalid stage-A selection receipt")
    selected = {
        (str(row["arm_id"]), int(row["checkpoint"]))
        for row in prior_selection["selected"]
    }
    if not selected or not selected.issubset(candidate_grid(plan)):
        raise ValueError("stage-A selection is empty or outside the frozen grid")
    maximum = int(plan["development_selector"]["stage_a"]["maximum_advanced"])
    if len(selected) > maximum:
        raise ValueError("stage-A selection exceeds the frozen maximum")
    return selected


def select(
    plan_path: Path,
    expected_plan_sha256: str,
    scores_root: Path,
    stage: str,
    prior_selection_path: Path | None,
) -> dict[str, Any]:
    actual_plan_sha = sha256_file(plan_path)
    if actual_plan_sha != expected_plan_sha256:
        raise ValueError("selection plan SHA256 mismatch")
    plan = load_json(plan_path)
    if plan.get("status") != "preregistered_before_sft_training":
        raise ValueError("selection plan was not preregistered before training")
    prior = load_json(prior_selection_path) if prior_selection_path else None
    expected = expected_candidates(plan, stage, prior)
    solve_k = 1 if stage == "a" else 4
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for directory in sorted(scores_root.iterdir()):
        if not directory.is_dir():
            continue
        arm_id, checkpoint = parse_candidate(directory.name)
        key = (arm_id, checkpoint)
        if key not in expected:
            raise ValueError(f"unexpected scored candidate: {directory.name}")
        if key in seen:
            raise ValueError(f"duplicate scored candidate: {directory.name}")
        seen.add(key)
        summary_path = directory / "summary.json"
        if not summary_path.is_file():
            raise ValueError(f"missing score summary: {summary_path}")
        metrics = score_metrics(load_json(summary_path), solve_k)
        learning_rate = next(
            float(row["learning_rate"])
            for row in plan["candidate_grid"]["arms"]
            if row["arm_id"] == arm_id
        )
        rows.append(
            {
                "name": directory.name,
                "arm_id": arm_id,
                "checkpoint": checkpoint,
                "learning_rate": learning_rate,
                "summary_sha256": sha256_file(summary_path),
                **metrics,
            }
        )
    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError(f"missing scored candidates: {missing}")

    ranked = sorted(rows, key=lambda row: rank_key(row, stage), reverse=True)
    maximum_key = "maximum_advanced" if stage == "a" else "maximum_selected"
    maximum = int(plan["development_selector"][f"stage_{stage}"][maximum_key])
    selected = [row for row in ranked if row["request_errors"] == 0][:maximum]
    if not selected:
        raise ValueError("no error-free checkpoint passed the development selector")
    return {
        "schema_version": "qwen38-canonical-sft-checkpoint-selection-result-v1",
        "status": "complete",
        "stage": stage,
        "solve_k": solve_k,
        "selection_plan_sha256": actual_plan_sha,
        "prior_selection_sha256": (
            sha256_file(prior_selection_path) if prior_selection_path else None
        ),
        "scored_candidates": len(rows),
        "selected": selected,
        "ranking": ranked,
        "label_policy": plan["development_selector"]["label_policy"],
        "promotion": False,
        "reason": (
            "Development selection only; independent disjoint generation and matched "
            "harness gates remain required."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--scores-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("a", "b"), required=True)
    parser.add_argument("--prior-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = select(
        args.plan,
        args.expected_plan_sha256,
        args.scores_root,
        args.stage,
        args.prior_selection,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"status": result["status"], "selected": len(result["selected"])}))


if __name__ == "__main__":
    main()
