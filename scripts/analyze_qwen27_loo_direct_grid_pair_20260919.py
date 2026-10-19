#!/usr/bin/env python3
"""Analyze public30/dev16 direct-grid LOO screens against OpenCode outcomes."""

from __future__ import annotations

import json
from pathlib import Path

from analyze_qwen27_loo_code_screen_public30_20260919 import (
    auc,
    fisher_greater,
    permutation_p,
)


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_RUNS = (
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1",
)


def load_rows(name: str) -> list[dict]:
    path = ROOT / "eval_out" / name / "screen" / "scored_attempts.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def metrics(rows: list[dict], outcomes: dict[str, int], cutoff: float) -> dict:
    values = [float(row["score"]["pixel_accuracy"]) for row in rows]
    labels = [int(outcomes[row["task_id"]]) for row in rows]
    selected = [index for index, value in enumerate(values) if value >= cutoff]
    rejected = [index for index, value in enumerate(values) if value < cutoff]
    a = sum(labels[index] for index in selected)
    c = sum(labels[index] for index in rejected)
    return {
        "tasks": len(rows),
        "opencode_solved_tasks": sum(labels),
        "pixel_auc": auc(values, labels),
        "pixel_auc_exact_one_sided_permutation_p": permutation_p(values, labels),
        "cutoff": cutoff,
        "selected_tasks": len(selected),
        "selected_opencode_solves": a,
        "rejected_tasks": len(rejected),
        "rejected_opencode_solves": c,
        "cutoff_fisher_greater_p": fisher_greater(
            a, len(selected) - a, c, len(rejected) - c
        ),
        "loo_exact_tasks": sum(bool(row["score"]["exact"]) for row in rows),
        "loo_exact_and_opencode_solved": sum(
            bool(row["score"]["exact"]) and label for row, label in zip(rows, labels)
        ),
        "rows": [
            {
                "task_id": row["task_id"],
                "pixel_accuracy": row["score"]["pixel_accuracy"],
                "loo_exact": row["score"]["exact"],
                "shape_match": row["score"]["shape_match"],
                "parse_mode": row["parse_mode"],
                "opencode_solved": label,
                "selected_at_cutoff": value >= cutoff,
            }
            for row, label, value in zip(rows, labels, values)
        ],
    }


def main() -> int:
    public_outcomes: dict[str, list[int]] = {}
    for run_id in PUBLIC_RUNS:
        score = json.loads((ROOT / "eval_out" / run_id / "HOST_SCORE.json").read_text())
        for row in score["task_rows"]:
            public_outcomes.setdefault(row["task_id"], []).append(
                int((row.get("top2_hits") or 0) > 0)
            )
    public_binary = {task_id: int(any(values)) for task_id, values in public_outcomes.items()}
    dev_result = json.loads(
        (ROOT / "docs/experiments/opencode_first_candidate_repair_dev16_pair_result_20260919.json").read_text()
    )
    dev_binary = {
        task_id: int((row.get("top2_hits") or 0) > 0)
        for task_id, row in dev_result["repair_on"]["task_rows"].items()
    }
    cutoff = 0.8
    public = metrics(
        load_rows("qwen27_loo_direct_grid_public30_20260919_v1"),
        public_binary,
        cutoff,
    )
    dev = metrics(
        load_rows("qwen27_loo_direct_grid_dev16_20260919_v1"),
        dev_binary,
        cutoff,
    )
    full_rows_by_task = {
        row["task_id"]: row
        for row in load_rows("qwen27_loo_direct_grid_full120_20260919_v1")
    }
    public_rows = load_rows("qwen27_loo_direct_grid_public30_20260919_v1")
    full_public_rows = [full_rows_by_task[row["task_id"]] for row in public_rows]
    full_public = metrics(full_public_rows, public_binary, cutoff)
    mean_rows = []
    for first in public_rows:
        second = full_rows_by_task[first["task_id"]]
        copied = json.loads(json.dumps(first))
        copied["score"]["pixel_accuracy"] = (
            float(first["score"]["pixel_accuracy"])
            + float(second["score"]["pixel_accuracy"])
        ) / 2
        copied["score"]["exact"] = bool(
            first["score"]["exact"] or second["score"]["exact"]
        )
        copied["score"]["shape_match"] = bool(
            first["score"]["shape_match"] or second["score"]["shape_match"]
        )
        copied["parse_mode"] = "two_sample_mean"
        mean_rows.append(copied)
    public_two_sample_mean = metrics(mean_rows, public_binary, cutoff)
    public_summary = json.loads(
        (ROOT / "eval_out/qwen27_loo_direct_grid_public30_20260919_v1/screen/summary.json").read_text()
    )
    dev_summary = json.loads(
        (ROOT / "eval_out/qwen27_loo_direct_grid_dev16_20260919_v1/screen/summary.json").read_text()
    )
    result = {
        "schema": "qwen27-loo-direct-grid-pair-analysis-v1",
        "status": "COMPLETE",
        "decision": "advance_to_prospective_priority_router_pair_not_hard_rejection",
        "cutoff_status": (
            "exploratory: root inspected dev distributions before this durable cutoff record; "
            "continuous AUC is the preregistered task-disjoint statistic"
        ),
        "public30": public,
        "public30_full120_replication": full_public,
        "public30_two_sample_mean": public_two_sample_mean,
        "dev16": dev,
        "generation": {
            "public_seconds": public_summary["generation_seconds"],
            "dev_seconds": dev_summary["generation_seconds"],
            "combined_completion_tokens": public_summary["completion_tokens"]
            + dev_summary["completion_tokens"],
            "combined_startup_to_cleanup_seconds": 191,
            "tasks": 46,
        },
        "limits": [
            "OpenCode outcomes are historical and the screen was not prospectively used for admission.",
            "The dev16 OpenCode solve prevalence is high, limiting precision comparisons.",
            "A router must reserve exploration because both panels contain below-cutoff solves.",
            "The 0.8 cutoff is exploratory; only the direction of continuous AUC was preregistered before dev inspection.",
        ],
    }
    output = ROOT / "docs/experiments/qwen27_loo_direct_grid_pair_result_20260919.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    md = ROOT / "docs/experiments/qwen27_loo_direct_grid_pair_result_20260919.md"
    md.write_text(
        "# Qwen-27B LOO direct-grid routing result\n\n"
        f"The cheap direct-grid proxy is promising enough for a prospective allocation pair. "
        f"Public30 pixel accuracy had AUC **{public['pixel_auc']:.3f}** "
        f"(exact one-sided permutation p={public['pixel_auc_exact_one_sided_permutation_p']:.3f}); "
        f"task-disjoint dev16 had AUC **{dev['pixel_auc']:.3f}** "
        f"(p={dev['pixel_auc_exact_one_sided_permutation_p']:.3f}).\n\n"
        f"A second response for the same public30 tasks was embedded in the full120 screen "
        f"under different per-task seeds. It independently retained AUC **{full_public['pixel_auc']:.3f}** "
        f"(p={full_public['pixel_auc_exact_one_sided_permutation_p']:.3f}); averaging both samples "
        f"gave AUC **{public_two_sample_mean['pixel_auc']:.3f}** "
        f"(p={public_two_sample_mean['pixel_auc_exact_one_sided_permutation_p']:.3f}).\n\n"
        f"After deterministic normalization of single digit JSON strings, the model returned "
        f"{public_summary['parsed_grids']}/30 and {dev_summary['parsed_grids']}/16 parseable grids, "
        f"with {public_summary['exact']}/30 and {dev_summary['exact']}/16 exact held-out training predictions. "
        f"Generation took {public_summary['generation_seconds'] + dev_summary['generation_seconds']:.1f}s and "
        f"{result['generation']['combined_completion_tokens']:,} completion tokens; the combined "
        f"startup-to-cleanup clock was about 191s.\n\n"
        f"An exploratory pixel-accuracy cutoff of 0.8 selected {public['selected_opencode_solves']}/"
        f"{public['selected_tasks']} historical public30 solves versus {public['rejected_opencode_solves']}/"
        f"{public['rejected_tasks']} below it. On dev16 it selected {dev['selected_opencode_solves']}/"
        f"{dev['selected_tasks']} versus {dev['rejected_opencode_solves']}/{dev['rejected_tasks']}. "
        "Because the dev distribution was inspected before the cutoff was durably recorded, this cutoff result "
        "is exploratory; the continuous AUC comparison is the clean preregistered replication.\n\n"
        "**Decision:** do not discard low-score tasks. Test descending pixel score as a priority feature "
        "inside the multi-test-first OpenCode scheduler, charge the screen to the full clock, and reserve "
        "at least 20% of admissions for below-cutoff exploration. Promote only if a prospective matched "
        "pair improves official top-2 outputs/hour.\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
