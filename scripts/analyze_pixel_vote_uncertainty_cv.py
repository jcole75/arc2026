#!/usr/bin/env python3
"""Cross-validate pixel-level vote uncertainty rules from item diff reports."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable


Pixel = dict[str, Any]
Grid = list[list[Any]]


def report_id(path: Path) -> str:
    parts = path.parts
    try:
        return parts[parts.index("scoring_visualizations") - 1]
    except ValueError:
        return str(path.parent.parent)


def discover_reports(roots: list[Path]) -> list[Path]:
    paths: set[Path] = set()
    for root in roots:
        if root.exists():
            paths.update(root.glob("**/scoring_visualizations/item_diff_data.json"))
    return sorted(paths, key=lambda p: str(p))


def merge_vote_entries(cell: dict[str, Any]) -> list[dict[str, Any]]:
    by_color: dict[Any, dict[str, Any]] = {}

    def put(color: Any, votes: Any = None, best_rank: Any = None) -> None:
        entry = by_color.setdefault(color, {"color": color, "votes": 0, "best_rank": None})
        if votes is not None:
            entry["votes"] = max(entry["votes"], int(votes))
        if best_rank is not None:
            try:
                rank = int(best_rank)
            except (TypeError, ValueError):
                rank = None
            if rank is not None:
                entry["best_rank"] = rank if entry["best_rank"] is None else min(entry["best_rank"], rank)

    for variant in cell.get("variants") or []:
        put(variant.get("color"), variant.get("votes") or 0, variant.get("best_rank"))

    correct_color = cell.get("color")
    if correct_color not in by_color and cell.get("correct_votes") is not None:
        put(correct_color, cell.get("correct_votes") or 0, cell.get("correct_best_rank"))
    elif cell.get("correct_best_rank") is not None:
        put(correct_color, None, cell.get("correct_best_rank"))

    return list(by_color.values())


def load_vote_pixels(path: Path) -> tuple[list[Pixel], Counter[str], int]:
    data = json.loads(path.read_text())
    pixels: list[Pixel] = []
    sources: Counter[str] = Counter()
    rid = report_id(path)

    for item in data:
        source = (item.get("vote_summary") or {}).get("source", "")
        sources[source] += 1
        if source != "vote metadata":
            continue

        task_key = item.get("task_key") or f"{item.get('task_id')}:{item.get('item_index')}"
        item_total_votes = (item.get("vote_summary") or {}).get("total_votes") or 0
        for row in item.get("diff_map") or []:
            for cell in row:
                total_votes = cell.get("total_votes") or item_total_votes
                entries = merge_vote_entries(cell)
                rank1_entries = [entry for entry in entries if entry.get("best_rank") == 1]
                if not total_votes or not rank1_entries:
                    continue

                rank1 = max(rank1_entries, key=lambda entry: entry["votes"])
                sorted_votes = sorted(
                    entries,
                    key=lambda entry: (
                        -entry["votes"],
                        999999 if entry.get("best_rank") is None else entry["best_rank"],
                    ),
                )
                majority = sorted_votes[0]
                rank1_vote_rank = next(
                    index + 1 for index, entry in enumerate(sorted_votes) if entry["color"] == rank1["color"]
                )

                probs = [entry["votes"] / total_votes for entry in entries if entry["votes"] > 0]
                entropy = cell.get("entropy")
                if entropy is None:
                    entropy = -sum(prob * math.log2(prob) for prob in probs)

                correct = cell.get("color")
                pixels.append(
                    {
                        "report": rid,
                        "task_key": task_key,
                        "wrong": bool(cell.get("wrong")),
                        "correct": correct,
                        "rank1": rank1["color"],
                        "majority": majority["color"],
                        "rank1_correct": rank1["color"] == correct,
                        "majority_correct": majority["color"] == correct,
                        "rank1_conf": rank1["votes"] / total_votes,
                        "majority_conf": majority["votes"] / total_votes,
                        "gap": (majority["votes"] - rank1["votes"]) / total_votes,
                        "rank1_vote_rank": rank1_vote_rank,
                        "rank1_missing": rank1["color"] is None,
                        "unique": cell.get("unique_colors_total") or len(entries),
                        "entropy": entropy,
                    }
                )

    return pixels, sources, len(data)


def color_from_entries(cell: dict[str, Any], rank: int) -> Any:
    for entry in merge_vote_entries(cell):
        if entry.get("best_rank") == rank:
            return entry.get("color")
    if cell.get("correct_best_rank") == rank:
        return cell.get("color")
    return None


def majority_color_from_cell(cell: dict[str, Any]) -> Any:
    entries = merge_vote_entries(cell)
    if not entries:
        return None
    return max(
        entries,
        key=lambda entry: (
            entry.get("votes") or 0,
            -(999999 if entry.get("best_rank") is None else entry["best_rank"]),
        ),
    ).get("color")


def grid_equal(pred: Any, target: Grid) -> bool:
    if not isinstance(pred, list) or len(pred) != len(target):
        return False
    for pred_row, target_row in zip(pred, target):
        if not isinstance(pred_row, list) or len(pred_row) != len(target_row):
            return False
        if pred_row != target_row:
            return False
    return True


def grid_pixel_acc(pred: Any, target: Grid) -> float:
    total = sum(len(row) for row in target)
    if total == 0:
        return 0.0
    matches = 0
    if not isinstance(pred, list):
        return 0.0
    for row_idx, target_row in enumerate(target):
        pred_row = pred[row_idx] if row_idx < len(pred) and isinstance(pred[row_idx], list) else []
        for col_idx, value in enumerate(target_row):
            if col_idx < len(pred_row) and pred_row[col_idx] == value:
                matches += 1
    return matches / total


def load_submission_for_report(path: Path) -> dict[str, Any] | None:
    submission_path = path.parent.parent / "submission.json"
    if not submission_path.exists():
        return None
    try:
        submission = json.loads(submission_path.read_text())
    except json.JSONDecodeError:
        return None
    if isinstance(submission, dict):
        return submission
    return None


def attempt_from_submission(
    submission: dict[str, Any] | None,
    task_id: str,
    item_index: int,
    attempt_key: str,
) -> Any:
    if submission is None:
        return None
    task_attempts = submission.get(task_id)
    if not isinstance(task_attempts, list) or item_index >= len(task_attempts):
        return None
    item_attempts = task_attempts[item_index]
    if not isinstance(item_attempts, dict):
        return None
    return item_attempts.get(attempt_key)


def top2_replacement_summary(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    submission = load_submission_for_report(path)
    rows = []
    for item in data:
        if (item.get("vote_summary") or {}).get("source") != "vote metadata":
            continue
        task_id = item.get("task_id")
        item_index = int(item.get("item_index") or 0)
        if not task_id:
            continue
        truth: Grid = [[cell.get("color") for cell in row] for row in item.get("diff_map") or []]
        if not truth:
            continue
        majority_grid: Grid = [[majority_color_from_cell(cell) for cell in row] for row in item.get("diff_map") or []]
        rank1_grid: Grid = [[color_from_entries(cell, 1) for cell in row] for row in item.get("diff_map") or []]
        rank2_from_metadata: Grid = [[color_from_entries(cell, 2) for cell in row] for row in item.get("diff_map") or []]

        attempt1 = attempt_from_submission(submission, task_id, item_index, "attempt_1")
        attempt2 = attempt_from_submission(submission, task_id, item_index, "attempt_2")
        if attempt1 is None:
            attempt1 = rank1_grid
        if attempt2 is None:
            attempt2 = rank2_from_metadata

        original_top1_exact = grid_equal(attempt1, truth)
        original_top2_exact = original_top1_exact or grid_equal(attempt2, truth)
        majority_top1_exact = grid_equal(majority_grid, truth)
        attempt2_exact = grid_equal(attempt2, truth)
        majority_slot1_top2_exact = majority_top1_exact or attempt2_exact
        majority_slot2_top2_exact = original_top1_exact or majority_top1_exact
        majority_candidate_top2_exact = original_top2_exact or majority_top1_exact
        majority_acc = grid_pixel_acc(majority_grid, truth)
        original_pixel2 = max(grid_pixel_acc(attempt1, truth), grid_pixel_acc(attempt2, truth))
        majority_slot1_pixel2 = max(majority_acc, grid_pixel_acc(attempt2, truth))
        majority_slot2_pixel2 = max(grid_pixel_acc(attempt1, truth), majority_acc)
        majority_candidate_pixel2 = max(original_pixel2, majority_acc)
        rows.append(
            {
                "task_key": item.get("task_key") or f"{task_id}_{item_index}",
                "original_top1_exact": original_top1_exact,
                "original_top2_exact": original_top2_exact,
                "majority_top1_exact": majority_top1_exact,
                "majority_slot1_top2_exact": majority_slot1_top2_exact,
                "majority_slot2_top2_exact": majority_slot2_top2_exact,
                "majority_candidate_top2_exact": majority_candidate_top2_exact,
                "original_pixel2": original_pixel2,
                "majority_slot1_pixel2": majority_slot1_pixel2,
                "majority_slot2_pixel2": majority_slot2_pixel2,
                "majority_candidate_pixel2": majority_candidate_pixel2,
                "majority_slot1_pixel2_delta": majority_slot1_pixel2 - original_pixel2,
                "majority_slot2_pixel2_delta": majority_slot2_pixel2 - original_pixel2,
                "majority_candidate_pixel2_delta": majority_candidate_pixel2 - original_pixel2,
                "submission_used": submission is not None,
            }
        )

    n = len(rows)
    if not n:
        return {"n": 0, "rows": rows}
    return {
        "n": n,
        "rows": rows,
        "original_top1": sum(row["original_top1_exact"] for row in rows),
        "original_top2": sum(row["original_top2_exact"] for row in rows),
        "majority_top1": sum(row["majority_top1_exact"] for row in rows),
        "majority_slot1_top2": sum(row["majority_slot1_top2_exact"] for row in rows),
        "majority_slot2_top2": sum(row["majority_slot2_top2_exact"] for row in rows),
        "majority_candidate_top2": sum(row["majority_candidate_top2_exact"] for row in rows),
        "slot1_top2_gain_items": [
            row["task_key"] for row in rows if row["majority_slot1_top2_exact"] and not row["original_top2_exact"]
        ],
        "slot1_top2_loss_items": [
            row["task_key"] for row in rows if row["original_top2_exact"] and not row["majority_slot1_top2_exact"]
        ],
        "slot2_top2_gain_items": [
            row["task_key"] for row in rows if row["majority_slot2_top2_exact"] and not row["original_top2_exact"]
        ],
        "slot2_top2_loss_items": [
            row["task_key"] for row in rows if row["original_top2_exact"] and not row["majority_slot2_top2_exact"]
        ],
        "candidate_top2_gain_items": [
            row["task_key"] for row in rows if row["majority_candidate_top2_exact"] and not row["original_top2_exact"]
        ],
        "original_pixel2": sum(row["original_pixel2"] for row in rows) / n,
        "majority_slot1_pixel2": sum(row["majority_slot1_pixel2"] for row in rows) / n,
        "majority_slot2_pixel2": sum(row["majority_slot2_pixel2"] for row in rows) / n,
        "majority_candidate_pixel2": sum(row["majority_candidate_pixel2"] for row in rows) / n,
        "majority_slot1_pixel2_delta": sum(row["majority_slot1_pixel2_delta"] for row in rows) / n,
        "majority_slot2_pixel2_delta": sum(row["majority_slot2_pixel2_delta"] for row in rows) / n,
        "majority_candidate_pixel2_delta": sum(row["majority_candidate_pixel2_delta"] for row in rows) / n,
        "slot1_pixel2_improved": sum(row["majority_slot1_pixel2_delta"] > 1e-12 for row in rows),
        "slot1_pixel2_worse": sum(row["majority_slot1_pixel2_delta"] < -1e-12 for row in rows),
        "slot2_pixel2_improved": sum(row["majority_slot2_pixel2_delta"] > 1e-12 for row in rows),
        "slot2_pixel2_worse": sum(row["majority_slot2_pixel2_delta"] < -1e-12 for row in rows),
        "submission_used": any(row["submission_used"] for row in rows),
    }


def replacement_result(pixels: list[Pixel], choose: Callable[[Pixel], Any]) -> dict[str, float | int]:
    base_correct = sum(pixel["rank1_correct"] for pixel in pixels)
    new_correct = sum(choose(pixel) == pixel["correct"] for pixel in pixels)
    changed = [pixel for pixel in pixels if choose(pixel) != pixel["rank1"]]
    fixes = sum((not pixel["rank1_correct"]) and choose(pixel) == pixel["correct"] for pixel in changed)
    breaks = sum(pixel["rank1_correct"] and choose(pixel) != pixel["correct"] for pixel in changed)
    n = len(pixels)
    return {
        "n": n,
        "base": base_correct / n if n else 0.0,
        "new": new_correct / n if n else 0.0,
        "delta": (new_correct - base_correct) / n if n else 0.0,
        "net": new_correct - base_correct,
        "changed": len(changed),
        "fixes": fixes,
        "breaks": breaks,
    }


def detector_result(pixels: list[Pixel], pred: Callable[[Pixel], bool]) -> dict[str, float | int]:
    tp = fp = fn = tn = 0
    for pixel in pixels:
        flagged = pred(pixel)
        wrong = not pixel["rank1_correct"]
        if flagged and wrong:
            tp += 1
        elif flagged and not wrong:
            fp += 1
        elif not flagged and wrong:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flagged": tp + fp,
    }


def default_strategy_specs() -> list[tuple[str, list[Any], Callable[[Any, Pixel], Any]]]:
    specs: list[tuple[str, list[Any], Callable[[Any, Pixel], Any]]] = [
        (
            "per_pixel_majority",
            [None],
            lambda _threshold, pixel: pixel["majority"]
            if pixel["rank1_vote_rank"] > 1
            else pixel["rank1"],
        ),
        (
            "only_rank1_missing",
            [None],
            lambda _threshold, pixel: pixel["majority"] if pixel["rank1_missing"] else pixel["rank1"],
        ),
    ]

    specs.extend(
        [
            (
                "gap_ge",
                [index / 100 for index in range(0, 101, 5)],
                lambda threshold, pixel: pixel["majority"] if pixel["gap"] >= threshold else pixel["rank1"],
            ),
            (
                "rank1_conf_le",
                [index / 100 for index in range(0, 101, 5)],
                lambda threshold, pixel: pixel["majority"]
                if pixel["rank1_conf"] <= threshold
                else pixel["rank1"],
            ),
            (
                "majority_conf_ge_when_disagree",
                [index / 100 for index in range(0, 101, 5)],
                lambda threshold, pixel: pixel["majority"]
                if pixel["rank1_vote_rank"] > 1 and pixel["majority_conf"] >= threshold
                else pixel["rank1"],
            ),
            (
                "entropy_ge",
                [index / 10 for index in range(0, 31)],
                lambda threshold, pixel: pixel["majority"]
                if pixel["entropy"] >= threshold
                else pixel["rank1"],
            ),
            (
                "unique_ge",
                list(range(1, 11)),
                lambda threshold, pixel: pixel["majority"]
                if pixel["unique"] >= threshold
                else pixel["rank1"],
            ),
        ]
    )

    pairs = [
        (gap, majority_conf)
        for gap in [index / 100 for index in range(0, 101, 5)]
        for majority_conf in [index / 100 for index in range(0, 101, 5)]
    ]
    specs.append(
        (
            "disagree_gap_and_majority_conf",
            pairs,
            lambda threshold, pixel: pixel["majority"]
            if (
                pixel["rank1_vote_rank"] > 1
                and pixel["gap"] >= threshold[0]
                and pixel["majority_conf"] >= threshold[1]
            )
            else pixel["rank1"],
        )
    )
    return specs


def select_usable_reports(
    by_report: dict[str, list[Pixel]],
    min_pixels: int,
    min_base_acc: float,
    min_wrong_rate: float,
) -> list[str]:
    usable: list[str] = []
    for rid, pixels in by_report.items():
        if len(pixels) < min_pixels:
            continue
        base = sum(pixel["rank1_correct"] for pixel in pixels) / len(pixels)
        wrong_rate = sum(not pixel["rank1_correct"] for pixel in pixels) / len(pixels)
        if base >= min_base_acc and wrong_rate >= min_wrong_rate:
            usable.append(rid)
    return usable


def print_report_summary(by_report: dict[str, list[Pixel]], metadata: dict[str, tuple[Counter[str], int, Path]]) -> None:
    print("REPORTS")
    for rid, pixels in by_report.items():
        sources, total_items, path = metadata[rid]
        base = sum(pixel["rank1_correct"] for pixel in pixels) / len(pixels) if pixels else 0.0
        majority = sum(pixel["majority_correct"] for pixel in pixels) / len(pixels) if pixels else 0.0
        wrong_rate = 1.0 - base if pixels else 0.0
        print(
            f"{rid}: items={total_items} sources={dict(sources)} vote_pixels={len(pixels)} "
            f"wrong_rate={wrong_rate:.3f} base={base:.3f} majority={majority:.3f} path={path}"
        )


def print_fixed_majority(by_report: dict[str, list[Pixel]]) -> None:
    print("\nFIXED_MAJORITY_BY_REPORT")
    for rid, pixels in by_report.items():
        if not pixels:
            continue
        result = replacement_result(pixels, lambda pixel: pixel["majority"])
        print(
            f"{rid}: n={result['n']} base={result['base']:.3f} majority={result['new']:.3f} "
            f"delta={result['delta']:+.3f} net={result['net']:+d} changed={result['changed']} "
            f"fixes={result['fixes']} breaks={result['breaks']}"
        )


def print_top2_summary(metadata: dict[str, tuple[Counter[str], int, Path]], usable: list[str]) -> None:
    print("\nDIRECT_TOP2_WITH_MAJORITY_REPLACEMENT")
    pooled = {
        "n": 0,
        "original_top1": 0,
        "original_top2": 0,
        "majority_top1": 0,
        "majority_slot1_top2": 0,
        "majority_slot2_top2": 0,
        "majority_candidate_top2": 0,
        "original_pixel2_sum": 0.0,
        "majority_slot1_pixel2_sum": 0.0,
        "majority_slot2_pixel2_sum": 0.0,
        "majority_candidate_pixel2_sum": 0.0,
        "slot1_pixel2_improved": 0,
        "slot1_pixel2_worse": 0,
        "slot2_pixel2_improved": 0,
        "slot2_pixel2_worse": 0,
        "slot1_top2_gain_items": [],
        "slot1_top2_loss_items": [],
        "slot2_top2_gain_items": [],
        "slot2_top2_loss_items": [],
        "candidate_top2_gain_items": [],
    }

    for rid in usable:
        _sources, _total_items, path = metadata[rid]
        summary = top2_replacement_summary(path)
        if not summary.get("n"):
            continue
        n = int(summary["n"])
        print(
            f"{rid}: n={n} "
            f"top1 {summary['original_top1']}/{n}->{summary['majority_top1']}/{n} "
            f"slot1_top2 {summary['original_top2']}/{n}->{summary['majority_slot1_top2']}/{n} "
            f"slot2_top2 {summary['original_top2']}/{n}->{summary['majority_slot2_top2']}/{n} "
            f"candidate_top2 {summary['original_top2']}/{n}->{summary['majority_candidate_top2']}/{n} "
            f"slot1_pixel@2 {summary['original_pixel2']:.4f}->{summary['majority_slot1_pixel2']:.4f} "
            f"slot2_pixel@2 {summary['original_pixel2']:.4f}->{summary['majority_slot2_pixel2']:.4f} "
            f"slot1_gains/losses={summary['slot1_top2_gain_items']}/{summary['slot1_top2_loss_items']} "
            f"slot2_gains/losses={summary['slot2_top2_gain_items']}/{summary['slot2_top2_loss_items']} "
            f"candidate_gains={summary['candidate_top2_gain_items']}"
        )
        pooled["n"] += n
        for key in (
            "original_top1",
            "original_top2",
            "majority_top1",
            "majority_slot1_top2",
            "majority_slot2_top2",
            "majority_candidate_top2",
        ):
            pooled[key] += int(summary[key])
        pooled["original_pixel2_sum"] += float(summary["original_pixel2"]) * n
        pooled["majority_slot1_pixel2_sum"] += float(summary["majority_slot1_pixel2"]) * n
        pooled["majority_slot2_pixel2_sum"] += float(summary["majority_slot2_pixel2"]) * n
        pooled["majority_candidate_pixel2_sum"] += float(summary["majority_candidate_pixel2"]) * n
        pooled["slot1_pixel2_improved"] += int(summary["slot1_pixel2_improved"])
        pooled["slot1_pixel2_worse"] += int(summary["slot1_pixel2_worse"])
        pooled["slot2_pixel2_improved"] += int(summary["slot2_pixel2_improved"])
        pooled["slot2_pixel2_worse"] += int(summary["slot2_pixel2_worse"])
        pooled["slot1_top2_gain_items"].extend(f"{rid}:{item}" for item in summary["slot1_top2_gain_items"])
        pooled["slot1_top2_loss_items"].extend(f"{rid}:{item}" for item in summary["slot1_top2_loss_items"])
        pooled["slot2_top2_gain_items"].extend(f"{rid}:{item}" for item in summary["slot2_top2_gain_items"])
        pooled["slot2_top2_loss_items"].extend(f"{rid}:{item}" for item in summary["slot2_top2_loss_items"])
        pooled["candidate_top2_gain_items"].extend(
            f"{rid}:{item}" for item in summary["candidate_top2_gain_items"]
        )

    if pooled["n"]:
        n = int(pooled["n"])
        print(
            f"POOLED_USABLE: n={n} "
            f"top1 {pooled['original_top1']}/{n}->{pooled['majority_top1']}/{n} "
            f"slot1_top2 {pooled['original_top2']}/{n}->{pooled['majority_slot1_top2']}/{n} "
            f"slot2_top2 {pooled['original_top2']}/{n}->{pooled['majority_slot2_top2']}/{n} "
            f"candidate_top2 {pooled['original_top2']}/{n}->{pooled['majority_candidate_top2']}/{n} "
            f"slot1_pixel@2 {pooled['original_pixel2_sum'] / n:.4f}->"
            f"{pooled['majority_slot1_pixel2_sum'] / n:.4f} "
            f"slot2_pixel@2 {pooled['original_pixel2_sum'] / n:.4f}->"
            f"{pooled['majority_slot2_pixel2_sum'] / n:.4f} "
            f"candidate_pixel@2 {pooled['original_pixel2_sum'] / n:.4f}->"
            f"{pooled['majority_candidate_pixel2_sum'] / n:.4f} "
            f"slot1_top2_gains/losses={pooled['slot1_top2_gain_items']}/{pooled['slot1_top2_loss_items']} "
            f"slot2_top2_gains/losses={pooled['slot2_top2_gain_items']}/{pooled['slot2_top2_loss_items']} "
            f"candidate_top2_gains={pooled['candidate_top2_gain_items']}"
        )


def print_detector_summary(pixels: list[Pixel]) -> None:
    print("\nPOOLED_DETECTORS")
    detectors = [
        ("rank1_not_majority", lambda pixel: pixel["rank1_vote_rank"] > 1),
        ("rank1_conf<=0.60", lambda pixel: pixel["rank1_conf"] <= 0.60),
        ("rank1_conf<=0.80", lambda pixel: pixel["rank1_conf"] <= 0.80),
        ("gap>=0.05", lambda pixel: pixel["gap"] >= 0.05),
        ("entropy>=1.0", lambda pixel: pixel["entropy"] >= 1.0),
        ("unique>=3", lambda pixel: pixel["unique"] >= 3),
        ("rank1_missing", lambda pixel: pixel["rank1_missing"]),
    ]
    for name, pred in detectors:
        result = detector_result(pixels, pred)
        print(
            f"{name}: P/R/F1={result['precision']:.3f}/{result['recall']:.3f}/{result['f1']:.3f} "
            f"flagged={result['flagged']} tp={result['tp']} fp={result['fp']}"
        )


def print_leave_one_report_out(by_report: dict[str, list[Pixel]], report_ids: list[str]) -> None:
    print(f"\nLEAVE_ONE_REPORT_OUT reports={report_ids}")
    specs = default_strategy_specs()
    for name, thresholds, choose in specs:
        total_n = 0
        total_base = 0.0
        total_new = 0.0
        total_changed = 0
        total_fixes = 0
        total_breaks = 0
        chosen: list[Any] = []
        per_holdout: list[str] = []

        for holdout in report_ids:
            train = [pixel for rid in report_ids if rid != holdout for pixel in by_report[rid]]
            test = by_report[holdout]
            best: tuple[tuple[float, int], Any] | None = None
            for threshold in thresholds:
                result = replacement_result(train, lambda pixel, threshold=threshold: choose(threshold, pixel))
                key = (float(result["new"]), -int(result["changed"]))
                if best is None or key > best[0]:
                    best = (key, threshold)
            assert best is not None
            threshold = best[1]
            chosen.append(threshold)
            result = replacement_result(test, lambda pixel, threshold=threshold: choose(threshold, pixel))
            total_n += int(result["n"])
            total_base += float(result["base"]) * int(result["n"])
            total_new += float(result["new"]) * int(result["n"])
            total_changed += int(result["changed"])
            total_fixes += int(result["fixes"])
            total_breaks += int(result["breaks"])
            per_holdout.append(
                f"{holdout}:t={threshold},d={result['delta']:+.3f},"
                f"net={result['net']:+d},chg={result['changed']}"
            )

        print(
            f"{name}: chosen={chosen} base={total_base / total_n:.4f} "
            f"new={total_new / total_n:.4f} delta={(total_new - total_base) / total_n:+.4f} "
            f"net={int(total_new - total_base):+d} changed={total_changed} "
            f"fixes={total_fixes} breaks={total_breaks}"
        )
        print("  per_holdout: " + "; ".join(per_holdout))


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
        help="Root to scan for scoring_visualizations/item_diff_data.json. May be repeated.",
    )
    parser.add_argument("--min-pixels", type=int, default=1000)
    parser.add_argument("--min-base-acc", type=float, default=0.5)
    parser.add_argument("--min-wrong-rate", type=float, default=0.01)
    parser.add_argument(
        "--include-all-cv",
        action="store_true",
        help="Also run leave-one-report-out over every report with vote metadata.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = discover_reports(args.root)
    by_report: dict[str, list[Pixel]] = {}
    metadata: dict[str, tuple[Counter[str], int, Path]] = {}
    for path in paths:
        pixels, sources, total_items = load_vote_pixels(path)
        rid = report_id(path)
        by_report[rid] = pixels
        metadata[rid] = (sources, total_items, path)

    print_report_summary(by_report, metadata)
    print_fixed_majority(by_report)

    usable = select_usable_reports(by_report, args.min_pixels, args.min_base_acc, args.min_wrong_rate)
    print(f"\nUSABLE_REPORTS selected={usable}")
    usable_pixels = [pixel for rid in usable for pixel in by_report[rid]]
    if usable_pixels:
        print_detector_summary(usable_pixels)
        print_top2_summary(metadata, usable)
    if len(usable) >= 2:
        print_leave_one_report_out(by_report, usable)

    if args.include_all_cv:
        all_reports = [rid for rid, pixels in by_report.items() if pixels]
        if len(all_reports) >= 2:
            print_leave_one_report_out(by_report, all_reports)


if __name__ == "__main__":
    main()
