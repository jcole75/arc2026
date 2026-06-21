#!/usr/bin/env python3
"""Analyze solution-free signals for detecting item-level top-2 failures."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_pixel_vote_uncertainty_cv import (  # noqa: E402
    discover_reports,
    load_submission_for_report,
    merge_vote_entries,
    report_id,
    attempt_from_submission,
)


Item = dict[str, Any]


def flatten_grid(grid: Any) -> list[Any]:
    if not isinstance(grid, list):
        return []
    values: list[Any] = []
    for row in grid:
        if isinstance(row, list):
            values.extend(row)
    return values


def grid_shape(grid: Any) -> tuple[int, int, int]:
    if not isinstance(grid, list):
        return 0, 0, 0
    rows = len(grid)
    cols = max((len(row) for row in grid if isinstance(row, list)), default=0)
    cells = sum(len(row) for row in grid if isinstance(row, list))
    return rows, cols, cells


def grids_equal(left: Any, right: Any) -> bool:
    return isinstance(left, list) and isinstance(right, list) and left == right


def attempt_diff_fraction(left: Any, right: Any) -> float:
    if not isinstance(left, list) or not isinstance(right, list):
        return 1.0
    total = 0
    diff = 0
    for row_idx in range(max(len(left), len(right))):
        left_row = left[row_idx] if row_idx < len(left) and isinstance(left[row_idx], list) else []
        right_row = right[row_idx] if row_idx < len(right) and isinstance(right[row_idx], list) else []
        for col_idx in range(max(len(left_row), len(right_row))):
            left_value = left_row[col_idx] if col_idx < len(left_row) else None
            right_value = right_row[col_idx] if col_idx < len(right_row) else None
            total += 1
            diff += left_value != right_value
    return diff / total if total else 1.0


def quantile(values: list[float], q: float) -> float:
    clean = sorted(value for value in values if not math.isnan(value))
    if not clean:
        return 0.0
    index = (len(clean) - 1) * q
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return clean[low]
    return clean[low] * (high - index) + clean[high] * (index - low)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def top_rank_features(vote_summary: dict[str, Any]) -> dict[str, float]:
    total_votes = vote_summary.get("total_votes") or 0
    top_ranks = vote_summary.get("top_ranks") or []
    rank_votes = {
        int(row.get("rank")): int(row.get("votes") or 0)
        for row in top_ranks
        if row.get("rank") is not None
    }
    probs = [votes / total_votes for votes in rank_votes.values() if total_votes and votes > 0]
    entropy = -sum(prob * math.log2(prob) for prob in probs) if probs else 0.0
    top1 = rank_votes.get(1, 0) / total_votes if total_votes else 0.0
    top2 = rank_votes.get(2, 0) / total_votes if total_votes else 0.0
    top3 = rank_votes.get(3, 0) / total_votes if total_votes else 0.0
    return {
        "total_votes": float(total_votes),
        "unique_predictions": float(vote_summary.get("unique_predictions") or 0),
        "unique_pred_ratio": (vote_summary.get("unique_predictions") or 0) / total_votes if total_votes else 0.0,
        "whole_top1_share": top1,
        "whole_top2_share": top2,
        "whole_top3_share": top3,
        "whole_top1_margin": top1 - top2,
        "whole_top2_mass": top1 + top2,
        "whole_top5_mass": sum(rank_votes.get(rank, 0) for rank in range(1, 6)) / total_votes
        if total_votes
        else 0.0,
        "whole_top10_mass": sum(rank_votes.get(rank, 0) for rank in range(1, 11)) / total_votes
        if total_votes
        else 0.0,
        "whole_rank_entropy": entropy,
        "whole_single_vote_rank_frac": (
            sum(1 for votes in rank_votes.values() if votes == 1) / len(rank_votes) if rank_votes else 0.0
        ),
    }


def pixel_vote_features(item: dict[str, Any]) -> dict[str, float]:
    rank1_confs: list[float] = []
    rank2_confs: list[float] = []
    entropies: list[float] = []
    unique_counts: list[float] = []
    gaps: list[float] = []
    rank1_not_majority: list[float] = []
    rank1_missing: list[float] = []
    rank2_missing: list[float] = []
    rank1_rank2_diff: list[float] = []
    majority_confs: list[float] = []
    item_total_votes = (item.get("vote_summary") or {}).get("total_votes") or 0

    for row in item.get("diff_map") or []:
        for cell in row:
            total_votes = cell.get("total_votes") or item_total_votes
            entries = merge_vote_entries(cell)
            if not total_votes or not entries:
                continue
            sorted_entries = sorted(
                entries,
                key=lambda entry: (
                    -(entry.get("votes") or 0),
                    999999 if entry.get("best_rank") is None else entry["best_rank"],
                ),
            )
            majority = sorted_entries[0]
            rank1 = next((entry for entry in entries if entry.get("best_rank") == 1), None)
            rank2 = next((entry for entry in entries if entry.get("best_rank") == 2), None)
            if rank1:
                rank1_conf = (rank1.get("votes") or 0) / total_votes
                majority_conf = (majority.get("votes") or 0) / total_votes
                rank1_confs.append(rank1_conf)
                majority_confs.append(majority_conf)
                gaps.append(majority_conf - rank1_conf)
                rank1_not_majority.append(float(majority.get("color") != rank1.get("color")))
                rank1_missing.append(float(rank1.get("color") is None))
            if rank2:
                rank2_confs.append((rank2.get("votes") or 0) / total_votes)
                rank2_missing.append(float(rank2.get("color") is None))
            if rank1 and rank2:
                rank1_rank2_diff.append(float(rank1.get("color") != rank2.get("color")))
            entropies.append(cell.get("entropy") or 0.0)
            unique_counts.append(float(cell.get("unique_colors_total") or len(entries)))

    return {
        "pix_rank1_conf_mean": mean(rank1_confs),
        "pix_rank1_conf_q10": quantile(rank1_confs, 0.10),
        "pix_rank1_conf_min": min(rank1_confs) if rank1_confs else 0.0,
        "pix_rank1_conf_le_060": mean([float(value <= 0.60) for value in rank1_confs]),
        "pix_rank1_conf_le_080": mean([float(value <= 0.80) for value in rank1_confs]),
        "pix_rank1_not_majority_frac": mean(rank1_not_majority),
        "pix_rank1_missing_frac": mean(rank1_missing),
        "pix_gap_mean": mean(gaps),
        "pix_gap_ge_005": mean([float(value >= 0.05) for value in gaps]),
        "pix_gap_ge_010": mean([float(value >= 0.10) for value in gaps]),
        "pix_majority_conf_mean": mean(majority_confs),
        "pix_entropy_mean": mean(entropies),
        "pix_entropy_q90": quantile(entropies, 0.90),
        "pix_unique_mean": mean(unique_counts),
        "pix_unique_ge3_frac": mean([float(value >= 3) for value in unique_counts]),
        "pix_rank2_conf_mean": mean(rank2_confs),
        "pix_rank2_missing_frac": mean(rank2_missing),
        "pix_rank1_rank2_diff_frac": mean(rank1_rank2_diff),
    }


def extract_items(path: Path) -> list[Item]:
    data = json.loads(path.read_text())
    submission = load_submission_for_report(path)
    rid = report_id(path)
    rows: list[Item] = []

    for item in data:
        vote_summary = item.get("vote_summary") or {}
        if vote_summary.get("source") != "vote metadata":
            continue
        task_id = item.get("task_id")
        item_index = int(item.get("item_index") or 0)
        attempt1 = attempt_from_submission(submission, task_id, item_index, "attempt_1") if task_id else None
        attempt2 = attempt_from_submission(submission, task_id, item_index, "attempt_2") if task_id else None
        a1_rows, a1_cols, a1_cells = grid_shape(attempt1)
        a2_rows, a2_cols, a2_cells = grid_shape(attempt2)

        features: Item = {
            "report": rid,
            "path": str(path),
            "task_key": item.get("task_key"),
            "top1_success": float((item.get("pixel_accuracy_top1") or 0.0) >= 1.0),
            "top2_success": float((item.get("pixel_accuracy_top2") or 0.0) >= 1.0),
            "pixel2": float(item.get("pixel_accuracy_top2") or 0.0),
            "attempts_same_grid": float(grids_equal(attempt1, attempt2)),
            "attempt_shape_same": float((a1_rows, a1_cols) == (a2_rows, a2_cols) and a1_cells > 0 and a2_cells > 0),
            "attempt_diff_frac": attempt_diff_fraction(attempt1, attempt2),
            "attempt1_cells": float(a1_cells),
            "attempt2_cells": float(a2_cells),
            "attempt_cell_ratio": min(a1_cells, a2_cells) / max(a1_cells, a2_cells)
            if max(a1_cells, a2_cells)
            else 0.0,
            "attempt1_color_count": float(len(set(flatten_grid(attempt1)))),
            "attempt2_color_count": float(len(set(flatten_grid(attempt2)))),
        }
        features.update(top_rank_features(vote_summary))
        features.update(pixel_vote_features(item))
        rows.append(features)
    return rows


def numeric_features(items: list[Item]) -> list[str]:
    excluded = {"report", "path", "task_key", "top1_success", "top2_success", "pixel2"}
    keys: list[str] = []
    for key in items[0]:
        if key in excluded:
            continue
        if all(isinstance(item.get(key), (int, float)) for item in items):
            keys.append(key)
    return keys


def threshold_values(items: list[Item], feature: str) -> list[float]:
    values = sorted({float(item[feature]) for item in items if not math.isnan(float(item[feature]))})
    if len(values) > 60:
        return [quantile(values, index / 40) for index in range(41)]
    return values


def evaluate_rule(items: list[Item], feature: str, op: str, threshold: float) -> dict[str, Any]:
    flags = [float(item[feature]) >= threshold if op == ">=" else float(item[feature]) <= threshold for item in items]
    fail_total = sum(not item["top2_success"] for item in items)
    success_total = sum(item["top2_success"] for item in items)
    tp = sum(flag and not item["top2_success"] for flag, item in zip(flags, items))
    fp = sum(flag and item["top2_success"] for flag, item in zip(flags, items))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / fail_total if fail_total else 0.0
    success_drop = fp / success_total if success_total else 0.0
    return {
        "feature": feature,
        "op": op,
        "threshold": threshold,
        "flags": tp + fp,
        "tp": tp,
        "fp": fp,
        "precision": precision,
        "recall": recall,
        "success_drop": success_drop,
    }


def all_rules(items: list[Item], features: list[str]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for feature in features:
        for threshold in threshold_values(items, feature):
            for op in (">=", "<="):
                result = evaluate_rule(items, feature, op, threshold)
                if result["flags"] >= 3:
                    rules.append(result)
    return rules


def print_report_counts(items: list[Item]) -> None:
    print("REPORT_COUNTS")
    by_report: dict[str, list[Item]] = {}
    for item in items:
        by_report.setdefault(item["report"], []).append(item)
    for rid, rows in by_report.items():
        top1 = sum(row["top1_success"] for row in rows)
        top2 = sum(row["top2_success"] for row in rows)
        pixel2 = sum(row["pixel2"] for row in rows) / len(rows)
        print(
            f"{rid}: n={len(rows)} top1={top1:.0f} top2={top2:.0f} "
            f"fail={len(rows) - top2:.0f} mean_pixel2={pixel2:.4f}"
        )


def print_feature_means(items: list[Item], features: list[str]) -> None:
    successes = [item for item in items if item["top2_success"]]
    failures = [item for item in items if not item["top2_success"]]
    print("\nFEATURE_MEANS success_vs_failure")
    for feature in features:
        if not successes or not failures:
            continue
        success_mean = mean([float(item[feature]) for item in successes])
        failure_mean = mean([float(item[feature]) for item in failures])
        if abs(failure_mean - success_mean) >= 0.03:
            print(f"{feature:32s} success={success_mean:.3f} fail={failure_mean:.3f} diff={failure_mean - success_mean:+.3f}")


def print_top_rules(items: list[Item], features: list[str], label: str) -> None:
    rules = all_rules(items, features)
    print(f"\nTOP_RULES {label} zero_success_drop")
    zero_drop = [rule for rule in rules if rule["fp"] == 0]
    for rule in sorted(zero_drop, key=lambda row: (row["recall"], row["flags"]), reverse=True)[:20]:
        print(format_rule(rule))
    print(f"\nTOP_RULES {label} success_drop<=20pct")
    constrained = [rule for rule in rules if rule["success_drop"] <= 0.20 and rule["flags"] >= 5]
    for rule in sorted(
        constrained,
        key=lambda row: (row["precision"], row["recall"], -row["success_drop"]),
        reverse=True,
    )[:20]:
        print(format_rule(rule))


def format_rule(rule: dict[str, Any]) -> str:
    return (
        f"{rule['feature']} {rule['op']} {rule['threshold']:.4g}: flags={rule['flags']} "
        f"failure_precision={rule['precision']:.3f} failure_recall={rule['recall']:.3f} "
        f"success_drop={rule['success_drop']:.3f} tp/fp={rule['tp']}/{rule['fp']}"
    )


def select_rule(train: list[Item], features: list[str], max_success_drop: float, min_flags: int) -> dict[str, Any] | None:
    candidates = [
        rule
        for rule in all_rules(train, features)
        if rule["success_drop"] <= max_success_drop and rule["flags"] >= min_flags
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda row: (row["precision"], row["recall"], -row["success_drop"], row["flags"]))


def print_leave_one_report_out(
    items: list[Item],
    features: list[str],
    label: str,
    max_success_drop: float,
    min_flags: int,
) -> None:
    by_report: dict[str, list[Item]] = {}
    for item in items:
        by_report.setdefault(item["report"], []).append(item)
    print(f"\nLEAVE_ONE_REPORT_OUT {label} max_success_drop={max_success_drop} min_flags={min_flags}")
    total_tp = total_fp = total_flags = total_fail = total_success = 0
    for holdout, test in by_report.items():
        train = [item for rid, rows in by_report.items() if rid != holdout for item in rows]
        rule = select_rule(train, features, max_success_drop=max_success_drop, min_flags=min_flags)
        if rule is None:
            print(f"{holdout}: no rule selected")
            continue
        result = evaluate_rule(test, rule["feature"], rule["op"], rule["threshold"])
        total_tp += result["tp"]
        total_fp += result["fp"]
        total_flags += result["flags"]
        total_fail += sum(not item["top2_success"] for item in test)
        total_success += sum(item["top2_success"] for item in test)
        print(f"{holdout}: selected {format_rule(rule)} -> holdout {format_rule(result)}")

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / total_fail if total_fail else 0.0
    success_drop = total_fp / total_success if total_success else 0.0
    print(
        f"POOLED_HOLDOUT: flags={total_flags} failure_precision={precision:.3f} "
        f"failure_recall={recall:.3f} success_drop={success_drop:.3f} tp/fp={total_tp}/{total_fp}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        action="append",
        type=Path,
        default=[
            Path("/home/jcole75/arc2026"),
            Path("/media/jcole75/8T/arc2026-runs"),
            Path("/media/jcole75/Acer/arc2026-runs"),
        ],
    )
    parser.add_argument(
        "--usable-report",
        action="append",
        default=[
            "arc2026",
            "arc15_hard10_fullsupport8192_es100p3_max2000",
            "eval_arc15_hard10_fullsupport8192",
            "t5gemma2_1b_good10k_fullsupport8192_arc2_holdout30_ttt500_airv50_20260618_094701",
        ],
        help="Report id to include in the usable subset. May be repeated.",
    )
    parser.add_argument("--max-success-drop", type=float, default=0.20)
    parser.add_argument("--min-flags", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = discover_reports(args.root)
    items = [item for path in paths for item in extract_items(path)]
    if not items:
        raise SystemExit("No vote-metadata items found.")
    usable = [item for item in items if item["report"] in set(args.usable_report)]
    features = numeric_features(items)
    deployable_features = [feature for feature in features if not feature.startswith("pix_")]

    print("ALL_ITEMS")
    print_report_counts(items)
    print(f"total={len(items)} top2_success={sum(item['top2_success'] for item in items):.0f}")
    print_feature_means(items, features)
    print_top_rules(items, deployable_features, "all_deployable")
    print_leave_one_report_out(items, deployable_features, "all_deployable", args.max_success_drop, args.min_flags)

    if usable:
        print("\nUSABLE_ITEMS")
        print_report_counts(usable)
        print(f"total={len(usable)} top2_success={sum(item['top2_success'] for item in usable):.0f}")
        print_feature_means(usable, features)
        print_top_rules(usable, deployable_features, "usable_deployable")
        print_top_rules(usable, features, "usable_all_features")
        print_leave_one_report_out(
            usable,
            deployable_features,
            "usable_deployable",
            args.max_success_drop,
            args.min_flags,
        )
        print_leave_one_report_out(usable, features, "usable_all_features", args.max_success_drop, args.min_flags)


if __name__ == "__main__":
    main()
