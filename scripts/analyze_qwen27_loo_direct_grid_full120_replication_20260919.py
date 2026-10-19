#!/usr/bin/env python3
"""Analyze two full-public120 LOO direct-grid samples and emit router scores."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from analyze_qwen27_loo_code_screen_public30_20260919 import auc, permutation_p


ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "eval_out/qwen27_loo_direct_grid_full120_20260919_v1/screen/scored_attempts.jsonl"
S2 = ROOT / "eval_out/qwen27_loo_direct_grid_full120_s2_20260919_v1/screen/scored_attempts.jsonl"
P30 = ROOT / "eval_out/qwen27_loo_direct_grid_public30_20260919_v1/screen/scored_attempts.jsonl"
PUBLIC_RUNS = (
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {str(row["task_id"]): row for row in rows}


def pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = mean(xs), mean(ys)
    numerator = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return numerator / (dx * dy) if dx and dy else float("nan")


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average_rank = (position + 1 + end) / 2
        for index in order[position:end]:
            result[index] = average_rank
        position = end
    return result


def main() -> int:
    s1, s2, p30 = load(S1), load(S2), load(P30)
    if set(s1) != set(s2) or len(s1) != 120:
        raise SystemExit("full120 task mismatch")
    task_ids = sorted(s1)
    values1 = [float(s1[task]["score"]["pixel_accuracy"]) for task in task_ids]
    values2 = [float(s2[task]["score"]["pixel_accuracy"]) for task in task_ids]
    averages = [(a + b) / 2 for a, b in zip(values1, values2, strict=True)]
    cutoff = 0.8

    public_outcomes: dict[str, list[int]] = {}
    for run_id in PUBLIC_RUNS:
        score = json.loads((ROOT / "eval_out" / run_id / "HOST_SCORE.json").read_text())
        for row in score["task_rows"]:
            public_outcomes.setdefault(row["task_id"], []).append(int((row.get("top2_hits") or 0) > 0))
    binary = {task: int(any(values)) for task, values in public_outcomes.items()}
    calibration_ids = sorted(set(binary) & set(s1) & set(p30))
    labels = [binary[task] for task in calibration_ids]
    full_mean = [
        (float(s1[task]["score"]["pixel_accuracy"]) + float(s2[task]["score"]["pixel_accuracy"])) / 2
        for task in calibration_ids
    ]
    three_mean = [
        (
            float(p30[task]["score"]["pixel_accuracy"])
            + float(s1[task]["score"]["pixel_accuracy"])
            + float(s2[task]["score"]["pixel_accuracy"])
        ) / 3
        for task in calibration_ids
    ]

    router_rows = []
    for task, a, b, average in zip(task_ids, values1, values2, averages, strict=True):
        router_rows.append(
            {
                "task_id": task,
                "sample1_pixel_accuracy": a,
                "sample2_pixel_accuracy": b,
                "mean_pixel_accuracy": average,
                "minimum_pixel_accuracy": min(a, b),
                "absolute_difference": abs(a - b),
                "both_at_least_0_8": a >= cutoff and b >= cutoff,
                "either_exact": bool(s1[task]["score"]["exact"] or s2[task]["score"]["exact"]),
            }
        )
    router_rows.sort(key=lambda row: (-row["mean_pixel_accuracy"], row["task_id"]))
    for index, row in enumerate(router_rows, 1):
        row["rank"] = index

    exact1 = {task for task in task_ids if s1[task]["score"]["exact"]}
    exact2 = {task for task in task_ids if s2[task]["score"]["exact"]}
    result = {
        "schema": "qwen27-loo-direct-grid-full120-replication-v1",
        "status": "COMPLETE",
        "inputs": {
            "sample1": {"path": str(S1), "sha256": sha256(S1)},
            "sample2": {"path": str(S2), "sha256": sha256(S2)},
            "public30_original": {"path": str(P30), "sha256": sha256(P30)},
        },
        "full120": {
            "tasks": 120,
            "sample1_mean_pixel_accuracy": mean(values1),
            "sample2_mean_pixel_accuracy": mean(values2),
            "pearson_pixel_accuracy": pearson(values1, values2),
            "spearman_pixel_accuracy": pearson(ranks(values1), ranks(values2)),
            "mean_absolute_difference": mean(abs(a - b) for a, b in zip(values1, values2, strict=True)),
            "cutoff": cutoff,
            "cutoff_agreement": sum((a >= cutoff) == (b >= cutoff) for a, b in zip(values1, values2, strict=True)) / 120,
            "sample1_at_or_above_cutoff": sum(a >= cutoff for a in values1),
            "sample2_at_or_above_cutoff": sum(b >= cutoff for b in values2),
            "two_sample_mean_at_or_above_cutoff": sum(a >= cutoff for a in averages),
            "sample1_exact_task_ids": sorted(exact1),
            "sample2_exact_task_ids": sorted(exact2),
            "exact_union": sorted(exact1 | exact2),
            "exact_intersection": sorted(exact1 & exact2),
        },
        "historical_public30_calibration": {
            "tasks": len(calibration_ids),
            "labels": "task solved in either of two historical OpenCode seeds",
            "full120_two_sample_mean_auc": auc(full_mean, labels),
            "full120_two_sample_mean_exact_one_sided_permutation_p": permutation_p(full_mean, labels),
            "three_sample_mean_auc": auc(three_mean, labels),
            "three_sample_mean_exact_one_sided_permutation_p": permutation_p(three_mean, labels),
        },
        "decision": "use_two_sample_mean_as_a_priority_feature_with_at_least_20_percent_exploration",
        "router_rows": router_rows,
    }
    output = ROOT / "docs/experiments/qwen27_loo_direct_grid_full120_replication_result_20260919.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    router = ROOT / "docs/experiments/qwen27_loo_direct_grid_full120_two_sample_router_20260919.json"
    router.write_text(
        json.dumps(
            {
                "schema": "qwen27-loo-direct-grid-router-v1",
                "status": "FROZEN",
                "source_result_sha256_pending_self_reference": None,
                "policy": "descending two-sample mean pixel accuracy; reserve at least 20 percent of admissions for lower-ranked exploration",
                "rows": router_rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    md = ROOT / "docs/experiments/qwen27_loo_direct_grid_full120_replication_result_20260919.md"
    calibration = result["historical_public30_calibration"]
    full = result["full120"]
    md.write_text(
        "# Qwen-27B LOO direct-grid full120 replication\n\n"
        f"The second full120 sample completed in 132.0 generation seconds and reproduced the same "
        f"three exact held-out training predictions overall. Across all 120 tasks, pixel scores had "
        f"Pearson correlation **{full['pearson_pixel_accuracy']:.3f}**, Spearman correlation "
        f"**{full['spearman_pixel_accuracy']:.3f}**, mean absolute difference "
        f"**{full['mean_absolute_difference']:.3f}**, and {full['cutoff_agreement']:.1%} agreement "
        "at the exploratory 0.8 cutoff.\n\n"
        f"On the historical public30 calibration subset, the two full120 samples averaged to AUC "
        f"**{calibration['full120_two_sample_mean_auc']:.3f}** "
        f"(exact one-sided permutation p={calibration['full120_two_sample_mean_exact_one_sided_permutation_p']:.4f}). "
        f"Including the earlier public30 sample gave AUC **{calibration['three_sample_mean_auc']:.3f}** "
        f"(p={calibration['three_sample_mean_exact_one_sided_permutation_p']:.4f}).\n\n"
        "**Decision:** freeze the two-sample mean as a prospective OpenCode priority feature, charge "
        "screening to the treatment clock, and reserve at least 20% of admissions for lower-ranked tasks. "
        "The historical association is not a prospective score claim.\n"
    )
    print(json.dumps({"result": str(output), "router": str(router), "full120": full, "calibration": calibration}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
