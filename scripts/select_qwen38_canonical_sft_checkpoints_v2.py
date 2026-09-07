#!/usr/bin/env python3
"""Select compact-SFT checkpoints from replicated host-scored generations.

This selector consumes only completed host-side score artifacts. It cannot run
a model or accept challenge/solution paths. Round A chooses one checkpoint per
learning-rate family. Round B pools two new seeds with the two Round-A seeds
and applies the preregistered base-relative quality and token gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_arc2_direct_code_screen_v1 import score_lane  # noqa: E402


CANDIDATE = re.compile(r"^generation_(sft_lr(?:1e6|5e6|1e5))_step(4|8|16|32)$")
BASE = "generation_base"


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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"expected nonempty JSONL objects: {path}")
    return rows


def candidate_grid(plan: dict[str, Any]) -> set[str]:
    fixed = plan["fixed_training_grid"]
    arms = [str(row["arm_id"]) for row in fixed["arms"]]
    checkpoints = [int(value) for value in fixed["checkpoints"]]
    return {
        f"generation_{arm}_step{checkpoint}"
        for arm in arms
        for checkpoint in checkpoints
    }


def arm_metadata(plan: dict[str, Any], name: str) -> tuple[str, int, float]:
    match = CANDIDATE.fullmatch(name)
    if match is None:
        raise ValueError(f"invalid candidate name: {name}")
    arm_id, checkpoint_text = match.groups()
    rates = {
        str(row["arm_id"]): float(row["learning_rate"])
        for row in plan["fixed_training_grid"]["arms"]
    }
    if arm_id not in rates:
        raise ValueError(f"candidate arm is outside plan: {name}")
    return arm_id, int(checkpoint_text), rates[arm_id]


def planned_task_ids(plan: dict[str, Any]) -> list[str]:
    task_ids = [str(value) for value in plan["development_panel"]["task_ids"]]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("invalid development task IDs")
    return task_ids


def validate_attempts(
    rows: list[dict[str, Any]], task_ids: list[str], samples: int, label: str
) -> None:
    expected = {(task, sample) for task in task_ids for sample in range(samples)}
    observed: set[tuple[str, int]] = set()
    for row in rows:
        key = (str(row.get("task_id")), int(row.get("sample_index", -1)))
        if key in observed:
            raise ValueError(f"{label}: duplicate task/sample row: {key}")
        observed.add(key)
        if "normalized" not in row or "verification" not in row["normalized"]:
            raise ValueError(f"{label}: missing normalized verification")
    if observed != expected:
        raise ValueError(f"{label}: task/sample coverage mismatch")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def metrics_from_rows(
    rows: list[dict[str, Any]], summary: dict[str, Any], samples: int
) -> dict[str, Any]:
    pooled = score_lane(rows, "normalized", samples)
    expected_pooled = summary["normalized"]["solve_at_k"][str(samples)]
    for key in ("official_task_macro_points", "exact_tasks", "query_hits"):
        if pooled["solve_at_k"][str(samples)][key] != expected_pooled[key]:
            raise ValueError(f"summary/scored-attempt mismatch: {key}")
    per_sample = []
    for sample in range(samples):
        sample_rows = [row for row in rows if int(row["sample_index"]) == sample]
        lane = score_lane(sample_rows, "normalized", 1)
        per_sample.append(lane["solve_at_k"]["1"])
    selected = pooled["solve_at_k"][str(samples)]
    attempts = int(pooled["attempts"])
    executable = round(attempts * float(pooled["rates"]["contract_ok"]))
    generation = summary["generation"]
    return {
        "pooled_official_points": float(selected["official_task_macro_points"]),
        "pooled_exact_tasks": int(selected["exact_tasks"]),
        "pooled_query_hits": int(selected["query_hits"]),
        "mean_official_points": mean(
            [float(row["official_task_macro_points"]) for row in per_sample]
        ),
        "mean_exact_tasks": mean([float(row["exact_tasks"]) for row in per_sample]),
        "mean_query_hits": mean([float(row["query_hits"]) for row in per_sample]),
        "normalized_attempts": attempts,
        "normalized_executable_responses": executable,
        "normalized_executable_rate": float(pooled["rates"]["contract_ok"]),
        "completion_tokens": int(generation["completion_tokens"]),
        "wall_seconds": float(generation["wall_seconds"]),
        "request_errors": int(generation["request_errors"]),
    }


def read_generation(
    directory: Path, task_ids: list[str], samples: int
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    summary_path = directory / "summary.json"
    attempts_path = directory / "scored_attempts.jsonl"
    if not summary_path.is_file() or not attempts_path.is_file():
        raise ValueError(f"missing score artifacts: {directory}")
    summary = load_json(summary_path)
    if summary.get("status") != "COMPLETE":
        raise ValueError(f"incomplete score summary: {directory}")
    if summary.get("label_safety", {}).get("test_outputs_sent_to_model") is not False:
        raise ValueError(f"label-safety receipt failed: {directory}")
    rows = load_jsonl(attempts_path)
    validate_attempts(rows, task_ids, samples, directory.name)
    metrics = metrics_from_rows(rows, summary, samples)
    return rows, metrics, {
        "summary_sha256": sha256_file(summary_path),
        "scored_attempts_sha256": sha256_file(attempts_path),
    }


def expected_round_a(plan: dict[str, Any]) -> set[str]:
    return candidate_grid(plan) | {BASE}


def list_generation_directories(root: Path) -> set[str]:
    return {path.name for path in root.iterdir() if path.is_dir()}


def round_a_rank(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["request_errors"] == 0,
        row["mean_official_points"],
        row["pooled_official_points"],
        row["mean_exact_tasks"],
        row["pooled_exact_tasks"],
        row["mean_query_hits"],
        row["pooled_query_hits"],
        row["normalized_executable_responses"],
        -row["completion_tokens"],
        -row["checkpoint"],
    )


def run_round_a(plan: dict[str, Any], scores_root: Path) -> dict[str, Any]:
    expected = expected_round_a(plan)
    observed = list_generation_directories(scores_root)
    if observed != expected:
        raise ValueError(f"Round-A scored directories mismatch: {sorted(observed ^ expected)}")
    task_ids = planned_task_ids(plan)
    samples = int(plan["round_a_within_learning_rate"]["samples_per_task"])
    base_rows, base_metrics, base_hashes = read_generation(
        scores_root / BASE, task_ids, samples
    )
    del base_rows
    base = {"name": BASE, **base_metrics, **base_hashes}
    candidates = []
    for name in sorted(candidate_grid(plan)):
        arm_id, checkpoint, learning_rate = arm_metadata(plan, name)
        _rows, metrics, hashes = read_generation(scores_root / name, task_ids, samples)
        candidates.append(
            {
                "name": name,
                "arm_id": arm_id,
                "checkpoint": checkpoint,
                "learning_rate": learning_rate,
                **metrics,
                **hashes,
            }
        )
    selected = []
    for arm_id in sorted({str(row["arm_id"]) for row in candidates}):
        family = [row for row in candidates if row["arm_id"] == arm_id]
        winner = max(family, key=round_a_rank)
        if winner["request_errors"]:
            raise ValueError(f"Round-A family has no clean winner: {arm_id}")
        selected.append(winner)
    return {
        "schema_version": "qwen38-canonical-sft-checkpoint-selection-result-v2",
        "status": "complete",
        "stage": "a",
        "samples_per_task": samples,
        "base": base,
        "selected": selected,
        "ranking_by_learning_rate": {
            arm_id: sorted(
                (row for row in candidates if row["arm_id"] == arm_id),
                key=round_a_rank,
                reverse=True,
            )
            for arm_id in sorted({str(row["arm_id"]) for row in candidates})
        },
        "promotion": False,
        "reason": "Development selection only; replicated Round B and matched OpenCode gates remain required.",
        "label_policy": plan["label_policy"],
    }


def combine_rounds(
    first: list[dict[str, Any]], second: list[dict[str, Any]], samples_each: int
) -> list[dict[str, Any]]:
    combined = [dict(row) for row in first]
    combined.extend(
        {**row, "sample_index": int(row["sample_index"]) + samples_each}
        for row in second
    )
    return combined


def quality_tuple(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        row["mean_official_points"],
        row["pooled_official_points"],
        row["mean_exact_tasks"],
        float(row["pooled_exact_tasks"]),
        row["mean_query_hits"],
        float(row["pooled_query_hits"]),
        float(row["normalized_executable_responses"]),
    )


def run_round_b(
    plan: dict[str, Any], round_a_root: Path, round_b_root: Path, prior: dict[str, Any]
) -> dict[str, Any]:
    if prior.get("status") != "complete" or prior.get("stage") != "a":
        raise ValueError("invalid Round-A selection receipt")
    selected_names = [str(row["name"]) for row in prior["selected"]]
    if len(selected_names) != 3 or len(selected_names) != len(set(selected_names)):
        raise ValueError("Round A must select exactly three distinct candidates")
    expected = set(selected_names) | {BASE}
    observed = list_generation_directories(round_b_root)
    if observed != expected:
        raise ValueError(f"Round-B scored directories mismatch: {sorted(observed ^ expected)}")
    task_ids = planned_task_ids(plan)
    samples_each = int(plan["round_b_replicated_confirmation"]["new_samples_per_task"])
    pooled_samples = int(
        plan["round_b_replicated_confirmation"]["pooled_samples_per_task_after_rounds_a_and_b"]
    )

    pooled_rows: dict[str, dict[str, Any]] = {}
    for name in sorted(expected):
        first, first_metrics, first_hashes = read_generation(
            round_a_root / name, task_ids, samples_each
        )
        second, second_metrics, second_hashes = read_generation(
            round_b_root / name, task_ids, samples_each
        )
        combined = combine_rounds(first, second, samples_each)
        validate_attempts(combined, task_ids, pooled_samples, f"pooled:{name}")
        pooled_lane = score_lane(combined, "normalized", pooled_samples)
        per_sample = []
        for sample in range(pooled_samples):
            sample_rows = [row for row in combined if int(row["sample_index"]) == sample]
            per_sample.append(score_lane(sample_rows, "normalized", 1)["solve_at_k"]["1"])
        selected = pooled_lane["solve_at_k"][str(pooled_samples)]
        total_attempts = int(pooled_lane["attempts"])
        executable = round(
            total_attempts * float(pooled_lane["rates"]["contract_ok"])
        )
        pooled_rows[name] = {
            "name": name,
            "pooled_official_points": float(selected["official_task_macro_points"]),
            "pooled_exact_tasks": int(selected["exact_tasks"]),
            "pooled_query_hits": int(selected["query_hits"]),
            "mean_official_points": mean(
                [float(row["official_task_macro_points"]) for row in per_sample]
            ),
            "mean_exact_tasks": mean(
                [float(row["exact_tasks"]) for row in per_sample]
            ),
            "mean_query_hits": mean(
                [float(row["query_hits"]) for row in per_sample]
            ),
            "normalized_attempts": total_attempts,
            "normalized_executable_responses": executable,
            "normalized_executable_rate": float(pooled_lane["rates"]["contract_ok"]),
            "completion_tokens": first_metrics["completion_tokens"]
            + second_metrics["completion_tokens"],
            "wall_seconds": first_metrics["wall_seconds"] + second_metrics["wall_seconds"],
            "request_errors": first_metrics["request_errors"]
            + second_metrics["request_errors"],
            "round_a_hashes": first_hashes,
            "round_b_hashes": second_hashes,
        }

    base = pooled_rows.pop(BASE)
    candidates = []
    for name in selected_names:
        row = pooled_rows[name]
        arm_id, checkpoint, learning_rate = arm_metadata(plan, name)
        row.update(
            {
                "arm_id": arm_id,
                "checkpoint": checkpoint,
                "learning_rate": learning_rate,
            }
        )
        quality_nonregression = all(
            row[key] >= base[key]
            for key in (
                "pooled_official_points",
                "mean_official_points",
                "pooled_exact_tasks",
                "mean_exact_tasks",
                "pooled_query_hits",
                "mean_query_hits",
                "normalized_executable_responses",
            )
        )
        token_ratio = (
            row["completion_tokens"] / base["completion_tokens"]
            if base["completion_tokens"]
            else float("inf")
        )
        quality_improvement = quality_tuple(row) > quality_tuple(base)
        row.update(
            {
                "completion_token_ratio": token_ratio,
                "quality_nonregression": quality_nonregression,
                "quality_improvement": quality_improvement,
                "eligibility_pass": bool(
                    quality_nonregression
                    and row["request_errors"] == 0
                    and (token_ratio <= 0.75 or (quality_improvement and token_ratio <= 1.05))
                ),
            }
        )
        candidates.append(row)
    ranked = sorted(
        candidates,
        key=lambda row: (
            row["eligibility_pass"],
            *quality_tuple(row),
            -row["completion_token_ratio"],
            -row["checkpoint"],
        ),
        reverse=True,
    )
    maximum = int(plan["round_b_replicated_confirmation"]["maximum_selected"])
    selected = [row for row in ranked if row["eligibility_pass"]][:maximum]
    return {
        "schema_version": "qwen38-canonical-sft-checkpoint-selection-result-v2",
        "status": "complete",
        "stage": "b",
        "pooled_samples_per_task": pooled_samples,
        "base": base,
        "candidates": candidates,
        "selected": selected,
        "decision": "ADVANCE_TO_MATCHED_OPENCODE" if selected else "REJECT_COMPACT_SFT",
        "promotion": False,
        "reason": "Development selection only; matched OpenCode and untouched confirmation gates remain required.",
        "label_policy": plan["label_policy"],
    }


def select(
    plan_path: Path,
    expected_plan_sha256: str,
    round_a_scores_root: Path,
    stage: str,
    round_b_scores_root: Path | None = None,
    prior_selection_path: Path | None = None,
) -> dict[str, Any]:
    actual_plan_sha = sha256_file(plan_path)
    if actual_plan_sha != expected_plan_sha256:
        raise ValueError("selection plan SHA256 mismatch")
    plan = load_json(plan_path)
    if plan.get("status") != "preregistered_before_executable_checkpoint_selection":
        raise ValueError("selection plan status is not preregistered")
    if stage == "a":
        if round_b_scores_root is not None or prior_selection_path is not None:
            raise ValueError("Round A does not accept Round-B inputs")
        result = run_round_a(plan, round_a_scores_root)
    else:
        if round_b_scores_root is None or prior_selection_path is None:
            raise ValueError("Round B requires new scores and a Round-A receipt")
        prior = load_json(prior_selection_path)
        if prior.get("selection_plan_sha256") != actual_plan_sha:
            raise ValueError("Round-A receipt plan hash mismatch")
        result = run_round_b(plan, round_a_scores_root, round_b_scores_root, prior)
        result["prior_selection_sha256"] = sha256_file(prior_selection_path)
    result["selection_plan_sha256"] = actual_plan_sha
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--round-a-scores-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("a", "b"), required=True)
    parser.add_argument("--round-b-scores-root", type=Path)
    parser.add_argument("--prior-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = select(
        args.plan,
        args.expected_plan_sha256,
        args.round_a_scores_root,
        args.stage,
        args.round_b_scores_root,
        args.prior_selection,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"status": result["status"], "selected": len(result["selected"])}))


if __name__ == "__main__":
    main()
