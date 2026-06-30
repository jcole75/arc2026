#!/usr/bin/env python3
"""Evaluate rerankers over Giotto diagnostic sidecars.

The sidecars already contain a rich candidate pool. This script turns those
sidecars into a reusable reranking benchmark so we can test whether a policy
promotes top-max candidates into the submitted top2 without regenerating model
outputs. It is intentionally solution-free until the final evaluation step.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
import pickle
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if __name__ == "__main__":
    sys.modules.setdefault("scripts.analyze_giotto_sidecar_reranker", sys.modules[__name__])

from src.modules.grid_utils import is_grid
from src.modules.symbolic_filters import symbolic_filter_rejections


Grid = list[list[int]]
FAST_SYMBOLIC_RULES = (
    "color_subset",
    "preserve_area",
    "preserve_shape",
    "train_input_output_shape",
    "shared_board_shape",
)


@dataclass
class CandidateRow:
    grid: Grid
    source: str
    first_seen: int
    raw: dict[str, Any]
    features: dict[str, float] = field(default_factory=dict)
    symbolic_rejections: list[str] = field(default_factory=list)


@dataclass
class TaskRows:
    task_key: str
    correct: Grid
    task: dict[str, Any] | None
    raw_candidates: list[CandidateRow]
    all_candidates: list[CandidateRow]


CandidateRow.__module__ = "scripts.analyze_giotto_sidecar_reranker"
TaskRows.__module__ = "scripts.analyze_giotto_sidecar_reranker"


def _is_grid(value: Any) -> bool:
    return is_grid(value)


def _base_task_key(task_key: str) -> tuple[str, int]:
    head, sep, tail = str(task_key).rpartition("_")
    if sep and tail.isdigit():
        return head, int(tail)
    return str(task_key), 0


def _grid_key(grid: Any) -> str:
    return json.dumps(grid, separators=(",", ":"))


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _area(grid: Grid) -> int:
    height, width = _shape(grid)
    return height * width


def _colors(grid: Grid) -> tuple[int, ...]:
    return tuple(sorted({int(cell) for row in grid for cell in row}))


def _color_set(grid: Grid) -> set[int]:
    return {int(cell) for row in grid for cell in row}


def _safe_log_ratio(num: float, den: float) -> float:
    if num <= 0 or den <= 0:
        return 0.0
    return abs(math.log(num / den))


def _ratio(num: int, den: int) -> Fraction | None:
    return Fraction(num, den) if den else None


def _constant_ratios(values: list[Fraction | None]) -> Fraction | None:
    clean = [value for value in values if value is not None]
    if len(clean) != len(values) or not clean:
        return None
    first = clean[0]
    return first if all(value == first for value in clean) else None


def _fraction_abs_log_delta(actual: Fraction | None, expected: Fraction | None) -> float:
    if actual is None or expected is None or actual <= 0 or expected <= 0:
        return 0.0
    return abs(math.log(float(actual / expected)))


def _train_pairs(task: dict[str, Any] | None) -> list[tuple[Grid, Grid]]:
    if not isinstance(task, dict):
        return []
    pairs: list[tuple[Grid, Grid]] = []
    for example in task.get("train") or []:
        if isinstance(example, dict) and _is_grid(example.get("input")) and _is_grid(example.get("output")):
            pairs.append((example["input"], example["output"]))
    return pairs


def _test_input(task: dict[str, Any] | None) -> Grid | None:
    if not isinstance(task, dict):
        return None
    tests = task.get("test")
    if isinstance(tests, list) and tests and isinstance(tests[0], dict) and _is_grid(tests[0].get("input")):
        return tests[0]["input"]
    return None


def _same_shape_pixel_similarity(a: Grid, b: Grid) -> float:
    if _shape(a) != _shape(b):
        return 0.0
    area = _area(a)
    if area <= 0:
        return 0.0
    matches = 0
    for row_a, row_b in zip(a, b, strict=True):
        matches += sum(1 for cell_a, cell_b in zip(row_a, row_b, strict=True) if int(cell_a) == int(cell_b))
    return matches / float(area)


def _candidate_static_features(task: dict[str, Any] | None, candidate: Grid) -> dict[str, float]:
    cand_h, cand_w = _shape(candidate)
    cand_area = _area(candidate)
    cand_colors = _color_set(candidate)
    cand_color_count = len(cand_colors)
    features: dict[str, float] = {
        "shape_mismatch": 0.0,
        "not_train_output_shape": 0.0,
        "not_train_output_area": 0.0,
        "area_ratio_abs_log": 0.0,
        "color_count_delta_abs": 0.0,
        "new_color_count": 0.0,
        "height_prior_abs_log": 0.0,
        "width_prior_abs_log": 0.0,
        "area_prior_abs_log": 0.0,
        "color_count_prior_abs_log": 0.0,
        "shape_prior": 0.0,
        "color_prior": 0.0,
        "size_prior": 0.0,
    }
    test = _test_input(task)
    if test is None:
        return features
    test_h, test_w = _shape(test)
    test_area = _area(test)
    test_colors = _color_set(test)
    features["shape_mismatch"] = float((cand_h, cand_w) != (test_h, test_w))
    features["area_ratio_abs_log"] = _safe_log_ratio(cand_area, test_area)
    features["color_count_delta_abs"] = float(abs(cand_color_count - len(test_colors)))
    features["new_color_count"] = float(len(cand_colors - test_colors))

    pairs = _train_pairs(task)
    if not pairs:
        return features
    output_shapes = {_shape(out) for _inp, out in pairs}
    output_areas = {_area(out) for _inp, out in pairs}
    features["not_train_output_shape"] = float((cand_h, cand_w) not in output_shapes)
    features["not_train_output_area"] = float(cand_area not in output_areas)

    height_ratio = _constant_ratios([_ratio(_shape(out)[0], _shape(inp)[0]) for inp, out in pairs])
    width_ratio = _constant_ratios([_ratio(_shape(out)[1], _shape(inp)[1]) for inp, out in pairs])
    area_ratio = _constant_ratios([_ratio(_area(out), _area(inp)) for inp, out in pairs])
    color_count_ratio = _constant_ratios([_ratio(len(_color_set(out)), len(_color_set(inp))) for inp, out in pairs])
    features["height_prior_abs_log"] = _fraction_abs_log_delta(_ratio(cand_h, test_h), height_ratio)
    features["width_prior_abs_log"] = _fraction_abs_log_delta(_ratio(cand_w, test_w), width_ratio)
    features["area_prior_abs_log"] = _fraction_abs_log_delta(_ratio(cand_area, test_area), area_ratio)
    features["color_count_prior_abs_log"] = _fraction_abs_log_delta(
        _ratio(cand_color_count, len(test_colors)),
        color_count_ratio,
    )
    features["shape_prior"] = (
        features["height_prior_abs_log"]
        + features["width_prior_abs_log"]
        + 0.25 * features["not_train_output_shape"]
    )
    features["color_prior"] = features["color_count_prior_abs_log"] + 0.10 * features["new_color_count"]
    features["size_prior"] = features["area_prior_abs_log"] if features["area_prior_abs_log"] else features["area_ratio_abs_log"]
    return features


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    return result if math.isfinite(result) else default


def _stats(candidate: dict[str, Any], key: str, name: str, default: float = 0.0) -> float:
    value = candidate.get(key)
    if not isinstance(value, dict):
        return default
    return _finite_float(value.get(name), default)


def _pixel_accuracy(pred: Any, correct: Any) -> float:
    if not _is_grid(pred) or not _is_grid(correct):
        return 0.0
    height = max(len(pred), len(correct))
    width = max(
        max((len(row) for row in pred if isinstance(row, list)), default=0),
        max((len(row) for row in correct if isinstance(row, list)), default=0),
    )
    if height <= 0 or width <= 0:
        return 0.0
    matches = 0
    for row_idx in range(height):
        pred_row = pred[row_idx] if row_idx < len(pred) and isinstance(pred[row_idx], list) else []
        correct_row = correct[row_idx] if row_idx < len(correct) and isinstance(correct[row_idx], list) else []
        for col_idx in range(width):
            pred_cell = pred_row[col_idx] if col_idx < len(pred_row) else None
            correct_cell = correct_row[col_idx] if col_idx < len(correct_row) else None
            matches += int(pred_cell == correct_cell)
    return matches / float(height * width)


def _rank_pct_high(values: list[float]) -> list[float]:
    """Percentile rank where 1.0 is best/highest and 0.0 is worst/lowest."""
    count = len(values)
    if count <= 1:
        return [1.0] * count
    order = sorted(range(count), key=lambda idx: values[idx])
    ranks = [0.0] * count
    idx = 0
    while idx < count:
        end = idx + 1
        while end < count and values[order[end]] == values[order[idx]]:
            end += 1
        high_pct = ((idx + end - 1) / 2.0) / (count - 1)
        for pos in range(idx, end):
            ranks[order[pos]] = high_pct
        idx = end
    return ranks


def _solution_for_task(solutions: dict[str, Any], task_key: str) -> Grid | None:
    base_key, item_idx = _base_task_key(task_key)
    expected = solutions.get(base_key)
    if not isinstance(expected, list) or item_idx >= len(expected):
        return None
    grid = expected[item_idx]
    return grid if _is_grid(grid) else None


def _task_from_payload(payload: dict[str, Any], challenges: dict[str, Any] | None) -> dict[str, Any] | None:
    original = payload.get("original_task")
    if isinstance(original, dict):
        return original
    if not challenges:
        return None
    base_key, item_idx = _base_task_key(str(payload.get("task_key") or ""))
    task = challenges.get(base_key)
    if not isinstance(task, dict):
        return None
    tests = task.get("test")
    if not isinstance(tests, list) or item_idx >= len(tests):
        return task
    return {
        "train": task.get("train", []),
        "test": [tests[item_idx]],
    }


def _raw_candidate_rows(payload: dict[str, Any]) -> list[CandidateRow]:
    candidates = payload.get("ranked_candidates")
    if not isinstance(candidates, list) or not candidates:
        candidates = payload.get("candidate_pool")
    if not isinstance(candidates, list):
        return []
    rows: list[CandidateRow] = []
    seen: set[str] = set()
    for item in candidates:
        if not isinstance(item, dict):
            continue
        grid = item.get("grid")
        if not _is_grid(grid):
            continue
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            CandidateRow(
                grid=[[int(cell) for cell in row] for row in grid],
                source="raw",
                first_seen=len(rows),
                raw=dict(item),
            )
        )
    return rows


def _iter_diagnostic_paths(diagnostics_dir: Path) -> list[Path]:
    return sorted(path for path in diagnostics_dir.rglob("*.json") if path.is_file())


def _merge_raw_candidate_rows(existing: list[CandidateRow], incoming: list[CandidateRow]) -> list[CandidateRow]:
    merged = list(existing)
    by_grid = {_grid_key(candidate.grid): candidate for candidate in merged}
    for candidate in incoming:
        key = _grid_key(candidate.grid)
        prior = by_grid.get(key)
        if prior is None:
            candidate.first_seen = len(merged)
            candidate.raw = dict(candidate.raw)
            candidate.raw["sidecar_seen_count"] = int(candidate.raw.get("sidecar_seen_count", 1) or 1)
            merged.append(candidate)
            by_grid[key] = candidate
            continue

        prior.raw["sidecar_seen_count"] = int(prior.raw.get("sidecar_seen_count", 1) or 1) + 1
        prior.raw["occurrence_count"] = _finite_float(prior.raw.get("occurrence_count"), 1.0) + _finite_float(
            candidate.raw.get("occurrence_count"),
            1.0,
        )
        for metric in ("score", "selection_score", "beam_logprob"):
            new_value = _finite_float(candidate.raw.get(metric), float("-inf"))
            old_value = _finite_float(prior.raw.get(metric), float("-inf"))
            if new_value > old_value:
                prior.raw[metric] = candidate.raw.get(metric)
        if bool(candidate.raw.get("unscored")) is False:
            prior.raw["unscored"] = False
    return merged


def _candidate_weight(candidate: CandidateRow, mode: str, rank: int) -> float:
    if mode == "flat":
        return 1.0
    if mode == "rank":
        return 1.0 / float(max(1, rank))
    return max(1.0, _finite_float(candidate.raw.get("occurrence_count"), 1.0))


def _consensus_rows(
    raw_candidates: list[CandidateRow],
    *,
    top_k_values: tuple[int, ...],
    weight_modes: tuple[str, ...],
    min_group_size: int,
) -> list[CandidateRow]:
    if not raw_candidates:
        return []
    occurrence_order = sorted(
        raw_candidates,
        key=lambda cand: (
            _finite_float(cand.raw.get("occurrence_count")),
            _finite_float(cand.raw.get("score")),
            _finite_float(cand.raw.get("beam_logprob")),
            -cand.first_seen,
        ),
        reverse=True,
    )
    groups: dict[tuple[int, int], list[CandidateRow]] = defaultdict(list)
    for cand in occurrence_order:
        groups[_shape(cand.grid)].append(cand)

    existing_keys = {_grid_key(cand.grid) for cand in raw_candidates}
    emitted: list[CandidateRow] = []
    seen: set[str] = set()
    for top_k in top_k_values:
        for mode in weight_modes:
            for shape, group in groups.items():
                selected = group[:top_k]
                if len(selected) < min_group_size:
                    continue
                height, width = shape
                grid: Grid = []
                agreement_total = 0.0
                weights = [_candidate_weight(cand, mode, rank) for rank, cand in enumerate(selected, start=1)]
                for row_idx in range(height):
                    row: list[int] = []
                    for col_idx in range(width):
                        counts: Counter[int] = Counter()
                        for cand, weight in zip(selected, weights, strict=True):
                            counts[int(cand.grid[row_idx][col_idx])] += weight
                        total = sum(counts.values()) or 1.0
                        color, vote = counts.most_common(1)[0]
                        row.append(int(color))
                        agreement_total += float(vote) / float(total)
                    grid.append(row)
                key = _grid_key(grid)
                if key in seen:
                    continue
                seen.add(key)
                agreement = agreement_total / max(1, height * width)
                emitted.append(
                    CandidateRow(
                        grid=grid,
                        source="consensus_existing" if key in existing_keys else "consensus_new",
                        first_seen=len(raw_candidates) + len(emitted),
                        raw={
                            "occurrence_count": sum(weights),
                            "source_view_count": len(selected),
                            "score": max(_finite_float(cand.raw.get("score")) for cand in selected),
                            "beam_logprob": max(_finite_float(cand.raw.get("beam_logprob")) for cand in selected),
                            "is_consensus": True,
                            "consensus_top_k": top_k,
                            "consensus_weight_mode": mode,
                            "consensus_group_size": len(selected),
                            "consensus_agreement": agreement,
                            "consensus_matches_existing": key in existing_keys,
                        },
                    )
                )
    return emitted


def _score_component_stats(candidate: CandidateRow) -> tuple[float, float, float]:
    values: list[float] = []
    for component in candidate.raw.get("score_components") or []:
        if isinstance(component, dict):
            value = _finite_float(component.get("loglikelihood"), float("nan"))
            if math.isfinite(value):
                values.append(value)
    if not values:
        return 0.0, 0.0, 0.0
    mean = sum(values) / len(values)
    std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    return max(values), mean, std


def _assign_features(task_rows: TaskRows, *, symbolic_rules: str) -> None:
    candidates = task_rows.all_candidates
    if not candidates:
        return
    shape_counts = Counter(_shape(cand.grid) for cand in candidates)
    color_counts = Counter(_colors(cand.grid) for cand in candidates)
    shape_color_counts = Counter((_shape(cand.grid), _colors(cand.grid)) for cand in candidates)
    total_occurrence = sum(max(0.0, _finite_float(cand.raw.get("occurrence_count"))) for cand in candidates) or 1.0
    occurrence_order = sorted(
        candidates,
        key=lambda cand: (
            _finite_float(cand.raw.get("occurrence_count")),
            _finite_float(cand.raw.get("score")),
            _finite_float(cand.raw.get("beam_logprob")),
            -cand.first_seen,
        ),
        reverse=True,
    )
    top_neighbors = occurrence_order[:8]
    top_grid = top_neighbors[0].grid if top_neighbors else None

    raw_names = [
        "occurrence_count",
        "log_occurrence",
        "occurrence_share",
        "score",
        "score_per_cell",
        "score_mean",
        "score_mean_per_cell",
        "score_max",
        "score_max_per_cell",
        "score_std",
        "score_component_max",
        "score_component_max_per_cell",
        "score_component_mean",
        "score_component_std",
        "beam_logprob",
        "beam_mean",
        "beam_max",
        "beam_std",
        "source_view_count",
        "shape_occurrence_fraction",
        "shape_count_share",
        "color_set_count_share",
        "shape_color_count_share",
        "train_output_shape_count",
        "cell_count",
        "color_count",
        "consensus_agreement",
        "consensus_group_size",
        "same_shape_top1_sim",
        "topk_weighted_sim",
        "topk_same_shape_weighted_sim",
        "shape_prior",
        "color_prior",
        "size_prior",
        "area_ratio_abs_log",
        "color_count_delta_abs",
        "new_color_count",
    ]

    for cand in candidates:
        area = max(1, _area(cand.grid))
        occurrence = max(0.0, _finite_float(cand.raw.get("occurrence_count")))
        score = _finite_float(cand.raw.get("score"))
        score_mean = _stats(cand.raw, "score_stats", "mean", score)
        score_max = _stats(cand.raw, "score_stats", "max", score)
        score_std = _stats(cand.raw, "score_stats", "std", 0.0)
        component_max, component_mean, component_std = _score_component_stats(cand)
        beam = _finite_float(cand.raw.get("beam_logprob"))
        shape_key = _shape(cand.grid)
        color_key = _colors(cand.grid)
        rejections: list[str] = []
        if task_rows.task is not None:
            rules: Any = FAST_SYMBOLIC_RULES if symbolic_rules == "fast_zero_violation" else symbolic_rules
            rejections = symbolic_filter_rejections(task_rows.task, cand.grid, rules=rules)
        cand.symbolic_rejections = rejections
        static = _candidate_static_features(task_rows.task, cand.grid)
        sim_top1 = _same_shape_pixel_similarity(cand.grid, top_grid) if top_grid is not None else 0.0
        top_sim_weighted = 0.0
        top_neighbor_weight = 0.0
        same_shape_sim_weighted = 0.0
        same_shape_weight = 0.0
        for neighbor in top_neighbors:
            if neighbor is cand:
                continue
            neighbor_weight = max(1.0, _finite_float(neighbor.raw.get("occurrence_count"), 1.0))
            similarity = _same_shape_pixel_similarity(cand.grid, neighbor.grid)
            top_sim_weighted += neighbor_weight * similarity
            top_neighbor_weight += neighbor_weight
            if _shape(cand.grid) == _shape(neighbor.grid):
                same_shape_sim_weighted += neighbor_weight * similarity
                same_shape_weight += neighbor_weight
        cand.features = {
            "occurrence_count": occurrence,
            "log_occurrence": math.log1p(occurrence),
            "occurrence_share": occurrence / total_occurrence,
            "score": score,
            "score_per_cell": score / area,
            "score_mean": score_mean,
            "score_mean_per_cell": score_mean / area,
            "score_max": score_max,
            "score_max_per_cell": score_max / area,
            "score_std": score_std,
            "score_component_max": component_max,
            "score_component_max_per_cell": component_max / area,
            "score_component_mean": component_mean,
            "score_component_std": component_std,
            "beam_logprob": beam,
            "beam_mean": _stats(cand.raw, "beam_logprob_stats", "mean", beam),
            "beam_max": _stats(cand.raw, "beam_logprob_stats", "max", beam),
            "beam_std": _stats(cand.raw, "beam_logprob_stats", "std", 0.0),
            "source_view_count": _finite_float(cand.raw.get("source_view_count"), occurrence),
            "shape_occurrence_fraction": _finite_float(cand.raw.get("shape_occurrence_fraction")),
            "shape_count_share": shape_counts[shape_key] / len(candidates),
            "color_set_count_share": color_counts[color_key] / len(candidates),
            "shape_color_count_share": shape_color_counts[(shape_key, color_key)] / len(candidates),
            "train_output_shape_count": _finite_float(cand.raw.get("train_output_shape_count")),
            "cell_count": float(area),
            "color_count": float(len(color_key)),
            "matches_test_input_shape": float(bool(cand.raw.get("matches_test_input_shape"))),
            "matches_train_output_shape": float(bool(cand.raw.get("matches_train_output_shape"))),
            "matches_most_common_train_output_shape": float(
                bool(cand.raw.get("matches_most_common_train_output_shape"))
            ),
            "is_consensus": float(bool(cand.raw.get("is_consensus"))),
            "consensus_new": float(cand.source == "consensus_new"),
            "consensus_existing": float(cand.source == "consensus_existing"),
            "consensus_agreement": _finite_float(cand.raw.get("consensus_agreement")),
            "consensus_group_size": _finite_float(cand.raw.get("consensus_group_size")),
            "symbolic_ok": float(not rejections),
            "symbolic_rejected": float(bool(rejections)),
            "symbolic_rejection_count": float(len(rejections)),
            "same_shape_top1_sim": sim_top1,
            "topk_weighted_sim": top_sim_weighted / max(1.0, top_neighbor_weight),
            "topk_same_shape_weighted_sim": same_shape_sim_weighted / max(1.0, same_shape_weight),
            "shape_mismatch": static["shape_mismatch"],
            "not_train_output_shape": static["not_train_output_shape"],
            "not_train_output_area": static["not_train_output_area"],
            "area_ratio_abs_log": static["area_ratio_abs_log"],
            "color_count_delta_abs": static["color_count_delta_abs"],
            "new_color_count": static["new_color_count"],
            "height_prior_abs_log": static["height_prior_abs_log"],
            "width_prior_abs_log": static["width_prior_abs_log"],
            "area_prior_abs_log": static["area_prior_abs_log"],
            "color_count_prior_abs_log": static["color_count_prior_abs_log"],
            "shape_prior": static["shape_prior"],
            "color_prior": static["color_prior"],
            "size_prior": static["size_prior"],
            "neg_shape_prior": -static["shape_prior"],
            "neg_color_prior": -static["color_prior"],
            "neg_size_prior": -static["size_prior"],
            "neg_cell_count": -float(area),
            "neg_color_count": -float(len(color_key)),
            "neg_first_seen": -float(cand.first_seen),
        }

    values_by_name = {name: [cand.features.get(name, 0.0) for cand in candidates] for name in raw_names}
    for name, values in values_by_name.items():
        ranks = _rank_pct_high(values)
        for cand, rank in zip(candidates, ranks, strict=True):
            cand.features[f"{name}_rankpct"] = rank


def _load_task_rows(
    diagnostics_dir: Path,
    *,
    solutions: dict[str, Any],
    challenges: dict[str, Any] | None,
    symbolic_rules: str,
    consensus_top_k: tuple[int, ...],
    consensus_weight_modes: tuple[str, ...],
    consensus_min_group_size: int,
) -> list[TaskRows]:
    grouped: dict[str, dict[str, Any]] = {}
    for path in _iter_diagnostic_paths(diagnostics_dir):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(payload, dict) or not payload.get("task_key"):
            continue
        task_key = str(payload["task_key"])
        correct = _solution_for_task(solutions, task_key)
        if correct is None:
            continue
        raw_candidates = _raw_candidate_rows(payload)
        task = _task_from_payload(payload, challenges)
        group = grouped.setdefault(
            task_key,
            {
                "correct": correct,
                "task": task,
                "raw_candidates": [],
            },
        )
        if group.get("task") is None and task is not None:
            group["task"] = task
        group["raw_candidates"] = _merge_raw_candidate_rows(group["raw_candidates"], raw_candidates)

    rows: list[TaskRows] = []
    for task_key in sorted(grouped):
        group = grouped[task_key]
        raw_candidates = group["raw_candidates"]
        consensus = _consensus_rows(
            raw_candidates,
            top_k_values=consensus_top_k,
            weight_modes=consensus_weight_modes,
            min_group_size=consensus_min_group_size,
        )
        record = TaskRows(
            task_key=task_key,
            correct=group["correct"],
            task=group.get("task"),
            raw_candidates=raw_candidates,
            all_candidates=raw_candidates + consensus,
        )
        _assign_features(record, symbolic_rules=symbolic_rules)
        rows.append(record)
    return rows


def _path_fingerprint(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = path.resolve()
    if resolved.is_dir():
        files = sorted(item for item in resolved.rglob("*.json") if item.is_file())
        return {
            "path": str(resolved),
            "kind": "dir",
            "file_count": len(files),
            "total_size": sum(item.stat().st_size for item in files),
            "latest_mtime_ns": max((item.stat().st_mtime_ns for item in files), default=0),
        }
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "kind": "file",
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _records_cache_meta(
    *,
    diagnostics_dir: Path,
    solutions: Path,
    challenges: Path | None,
    symbolic_rules: str,
    consensus_top_k: tuple[int, ...],
    consensus_weight_modes: tuple[str, ...],
    consensus_min_group_size: int,
) -> dict[str, Any]:
    return {
        "schema_version": 4,
        "diagnostics": _path_fingerprint(diagnostics_dir),
        "solutions": _path_fingerprint(solutions),
        "challenges": _path_fingerprint(challenges),
        "symbolic_rules": symbolic_rules,
        "consensus_top_k": list(consensus_top_k),
        "consensus_weight_modes": list(consensus_weight_modes),
        "consensus_min_group_size": int(consensus_min_group_size),
    }


def _load_records_cache(path: Path, meta: dict[str, Any]) -> list[TaskRows] | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            payload = pickle.load(f)
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("meta") != meta:
        return None
    records = payload.get("records")
    return records if isinstance(records, list) else None


def _write_records_cache(path: Path, meta: dict[str, Any], records: list[TaskRows]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "records": records}
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def _weight_score(candidate: CandidateRow, weights: dict[str, float]) -> float:
    return sum(float(weight) * candidate.features.get(feature, 0.0) for feature, weight in weights.items())


def _allowed(candidate: CandidateRow, policy: dict[str, Any]) -> bool:
    pool = str(policy.get("pool", "raw"))
    if pool == "raw" and candidate.source != "raw":
        return False
    if pool == "consensus_only" and not candidate.raw.get("is_consensus"):
        return False
    if bool(policy.get("hard_symbolic")) and candidate.symbolic_rejections:
        return False
    return True


def _special_score(candidate: CandidateRow, mode: str) -> tuple[float, ...]:
    occurrence = candidate.features.get("occurrence_count", 0.0)
    score = candidate.features.get("score", 0.0)
    beam = candidate.features.get("beam_logprob", 0.0)
    if mode == "score_first":
        return (score, occurrence, beam, -candidate.first_seen)
    if mode == "beam_first":
        return (beam, occurrence, score, -candidate.first_seen)
    return (occurrence, score, beam, -candidate.first_seen)


def _rank_indices(
    candidates: list[CandidateRow],
    policy: dict[str, Any],
    *,
    exclude: set[int] | None = None,
    weights: dict[str, float] | None = None,
    special: str | None = None,
    diversity_grid: Grid | None = None,
) -> list[int]:
    exclude = exclude or set()
    scored: list[tuple[tuple[float, ...], int]] = []
    diversity_penalty = float(policy.get("diversity_penalty", 0.0) or 0.0)
    symbolic_penalty = float(policy.get("symbolic_penalty", 0.0) or 0.0)
    for idx, cand in enumerate(candidates):
        if idx in exclude or not _allowed(cand, policy):
            continue
        if special:
            key = _special_score(cand, special)
        else:
            value = _weight_score(cand, weights or {})
            if diversity_grid is not None and diversity_penalty:
                value -= diversity_penalty * _pixel_accuracy(cand.grid, diversity_grid)
            if cand.symbolic_rejections and symbolic_penalty:
                value -= symbolic_penalty * len(cand.symbolic_rejections)
            key = (
                value,
                cand.features.get("occurrence_count", 0.0),
                cand.features.get("score", 0.0),
                cand.features.get("beam_logprob", 0.0),
                -cand.first_seen,
            )
        scored.append((key, idx))
    scored.sort(reverse=True)
    return [idx for _key, idx in scored]


def _slot1_guard_allows(
    first: CandidateRow,
    candidate: CandidateRow,
    *,
    occurrence_rank: int,
    policy: dict[str, Any],
) -> bool:
    max_occurrence_rank = int(policy.get("slot1_max_occurrence_rank", 10**9) or 10**9)
    if occurrence_rank > max_occurrence_rank:
        return False

    occurrence = candidate.features.get("occurrence_count", 0.0)
    first_occurrence = first.features.get("occurrence_count", 0.0)
    if occurrence < float(policy.get("slot1_min_occurrence", 0.0) or 0.0):
        return False
    if candidate.features.get("occurrence_count_rankpct", 0.0) < float(
        policy.get("slot1_min_occurrence_rankpct", 0.0) or 0.0
    ):
        return False
    if first_occurrence / max(1.0, occurrence) > float(policy.get("slot1_max_occ_ratio", 10**9) or 10**9):
        return False

    score_pct = candidate.features.get("score_per_cell_rankpct", 0.0)
    first_score_pct = first.features.get("score_per_cell_rankpct", 0.0)
    if score_pct < float(policy.get("slot1_min_score_per_cell_rankpct", 0.0) or 0.0):
        return False
    if score_pct - first_score_pct < float(policy.get("slot1_min_score_per_cell_delta", -10**9) or -10**9):
        return False
    if first_score_pct > float(policy.get("slot1_first_max_score_per_cell_rankpct", 1.0) or 1.0):
        return False

    beam_pct = candidate.features.get("beam_logprob_rankpct", 0.0)
    first_beam_pct = first.features.get("beam_logprob_rankpct", 0.0)
    if beam_pct < float(policy.get("slot1_min_beam_rankpct", 0.0) or 0.0):
        return False
    if beam_pct - first_beam_pct < float(policy.get("slot1_min_beam_delta", -10**9) or -10**9):
        return False

    similarity = candidate.features.get("same_shape_top1_sim", 0.0)
    if similarity < float(policy.get("slot1_min_similarity_to_top1", 0.0) or 0.0):
        return False
    if similarity > float(policy.get("slot1_max_similarity_to_top1", 1.0) or 1.0):
        return False
    if bool(policy.get("slot1_require_same_shape")) and _shape(candidate.grid) != _shape(first.grid):
        return False
    return True


def _select_attempts(record: TaskRows, policy: dict[str, Any]) -> tuple[list[int], list[Grid]]:
    candidates = record.all_candidates
    if not candidates:
        return [], []
    kind = str(policy.get("kind", "special"))
    if kind == "special":
        order = _rank_indices(candidates, policy, special=str(policy.get("mode", "occurrence_first")))
    elif kind == "weighted":
        order = _rank_indices(candidates, policy, weights=policy.get("weights") or {})
    elif kind == "guarded_slot1":
        raw_policy = {**policy, "pool": "raw"}
        occurrence_order = _rank_indices(candidates, raw_policy, special="occurrence_first")
        if not occurrence_order:
            return [], []
        first_idx = occurrence_order[0]
        occurrence_rank = {idx: rank for rank, idx in enumerate(occurrence_order, start=1)}
        slot1_order = _rank_indices(
            candidates,
            raw_policy,
            exclude={first_idx},
            weights=policy.get("slot1_weights") or policy.get("weights") or {},
        )
        for idx in slot1_order:
            if _slot1_guard_allows(
                candidates[first_idx],
                candidates[idx],
                occurrence_rank=occurrence_rank.get(idx, 10**9),
                policy=policy,
            ):
                first_idx = idx
                break
        if policy.get("slot2_weights"):
            slot2_order = _rank_indices(
                candidates,
                {**policy, "pool": policy.get("slot2_pool", "raw")},
                exclude={first_idx},
                weights=policy.get("slot2_weights") or {},
                diversity_grid=candidates[first_idx].grid,
            )
        else:
            slot2_order = [idx for idx in occurrence_order if idx != first_idx]
        order = [first_idx] + slot2_order
    elif kind == "fixed_slot2":
        slot1_order = _rank_indices(candidates, {**policy, "pool": "raw"}, special="occurrence_first")
        if not slot1_order:
            return [], []
        first_idx = slot1_order[0]
        slot2_policy = {**policy, "pool": policy.get("slot2_pool", policy.get("pool", "raw"))}
        slot2_order = _rank_indices(
            candidates,
            slot2_policy,
            exclude={first_idx},
            weights=policy.get("slot2_weights") or policy.get("weights") or {},
            diversity_grid=candidates[first_idx].grid,
        )
        order = [first_idx] + slot2_order
    elif kind == "consensus_gate":
        slot1_order = _rank_indices(candidates, {**policy, "pool": "raw"}, special="occurrence_first")
        if not slot1_order:
            return [], []
        first_idx = slot1_order[0]
        min_agreement = float(policy.get("min_agreement", 0.0) or 0.0)
        min_group_size = float(policy.get("min_group_size", 0.0) or 0.0)
        gate_policy = {**policy, "pool": "consensus_only"}
        consensus_order = _rank_indices(
            candidates,
            gate_policy,
            exclude={first_idx},
            weights={
                "consensus_agreement": 2.0,
                "consensus_group_size_rankpct": 0.25,
                "consensus_new": float(policy.get("new_bonus", 0.0) or 0.0),
            },
            diversity_grid=candidates[first_idx].grid,
        )
        gated = [
            idx
            for idx in consensus_order
            if candidates[idx].features.get("consensus_agreement", 0.0) >= min_agreement
            and candidates[idx].features.get("consensus_group_size", 0.0) >= min_group_size
        ]
        fallback = _rank_indices(candidates, {**policy, "pool": "raw"}, exclude={first_idx}, special="occurrence_first")
        order = [first_idx] + gated + fallback
    elif kind == "hybrid_slot2":
        raw_policy = {**policy, "pool": "raw"}
        slot1_order = _rank_indices(candidates, raw_policy, special="occurrence_first")
        if not slot1_order:
            return [], []
        first_idx = slot1_order[0]
        if bool(policy.get("slot1_guard_enabled")):
            occurrence_rank = {idx: rank for rank, idx in enumerate(slot1_order, start=1)}
            slot1_guard_order = _rank_indices(
                candidates,
                raw_policy,
                exclude={first_idx},
                weights=policy.get("slot1_weights") or {},
            )
            for idx in slot1_guard_order:
                if _slot1_guard_allows(
                    candidates[first_idx],
                    candidates[idx],
                    occurrence_rank=occurrence_rank.get(idx, 10**9),
                    policy=policy,
                ):
                    first_idx = idx
                    break
        elif bool(policy.get("slot1_swap_enabled")) and len(slot1_order) > 1:
            second_idx = slot1_order[1]
            c1 = candidates[first_idx]
            c2 = candidates[second_idx]
            occ1 = c1.features.get("occurrence_count", 0.0)
            occ2 = c2.features.get("occurrence_count", 0.0)
            score1 = c1.features.get("score_per_cell", -999.0)
            score2 = c2.features.get("score_per_cell", -999.0)
            pct1 = c1.features.get("score_per_cell_rankpct", 0.0)
            pct2 = c2.features.get("score_per_cell_rankpct", 0.0)
            score_diff = score2 - score1
            pct_diff = pct2 - pct1
            occ_ratio = occ1 / max(1.0, occ2)
            max_ratio = float(policy.get("slot1_swap_max_occ_ratio", 1.5))
            min_score_diff = float(policy.get("slot1_swap_min_score_diff", 10.0))
            min_pct_diff = float(policy.get("slot1_swap_min_pct_diff", 0.30))
            if (
                occ_ratio <= max_ratio
                and score_diff >= min_score_diff
                and pct_diff >= min_pct_diff
            ):
                first_idx = second_idx
        raw_fallback = _rank_indices(candidates, raw_policy, exclude={first_idx}, special="occurrence_first")
        second_occ = candidates[raw_fallback[0]].features.get("occurrence_count", 0.0) if raw_fallback else 0.0
        first_occ = candidates[first_idx].features.get("occurrence_count", 0.0)
        ratio12 = first_occ / max(1.0, second_occ)

        raw_score_order = _rank_indices(
            candidates,
            raw_policy,
            exclude={first_idx},
            weights=policy.get("slot2_weights") or {},
            diversity_grid=candidates[first_idx].grid,
        )
        min_raw_occurrence = float(policy.get("raw_min_occurrence", 0.0) or 0.0)
        min_raw_score_per_cell = float(policy.get("raw_min_score_per_cell_rankpct", 0.0) or 0.0)
        min_raw_score_per_cell_delta = float(policy.get("raw_min_score_per_cell_delta", -10**9) or -10**9)
        if bool(policy.get("raw_prefilter_before_rank")):
            raw_score_order = [
                idx
                for idx in raw_score_order
                if candidates[idx].features.get("occurrence_count", 0.0) >= min_raw_occurrence
                and candidates[idx].features.get("score_per_cell_rankpct", 0.0) >= min_raw_score_per_cell
                and candidates[idx].features.get("score_per_cell_rankpct", 0.0)
                - candidates[first_idx].features.get("score_per_cell_rankpct", 0.0)
                >= min_raw_score_per_cell_delta
            ]
        raw_promoted = raw_score_order[0] if raw_score_order else None
        use_raw = False
        if raw_promoted is not None:
            promoted = candidates[raw_promoted]
            use_raw = (
                ratio12 <= float(policy.get("ratio12_lte", 10**9) or 10**9)
                and promoted.features.get("occurrence_count", 0.0) >= min_raw_occurrence
                and promoted.features.get("score_per_cell_rankpct", 0.0) >= min_raw_score_per_cell
                and promoted.features.get("score_per_cell_rankpct", 0.0)
                - candidates[first_idx].features.get("score_per_cell_rankpct", 0.0)
                >= min_raw_score_per_cell_delta
            )

        if use_raw and raw_promoted is not None:
            order = [first_idx, raw_promoted] + [idx for idx in raw_score_order if idx != raw_promoted] + raw_fallback
        else:
            consensus_policy = {**policy, "pool": "consensus_only"}
            min_agreement = float(policy.get("consensus_min_agreement", 0.0) or 0.0)
            max_agreement = float(policy.get("consensus_max_agreement", 1.0) or 1.0)
            consensus_order = _rank_indices(
                candidates,
                consensus_policy,
                exclude={first_idx},
                weights={
                    "consensus_agreement": 2.0,
                    "consensus_group_size_rankpct": 0.25,
                    "score_per_cell_rankpct": float(policy.get("consensus_score_per_cell_weight", 0.0) or 0.0),
                    "consensus_new": float(policy.get("new_bonus", 0.0) or 0.0),
                },
            )
            gated = [
                idx
                for idx in consensus_order
                if min_agreement <= candidates[idx].features.get("consensus_agreement", 0.0) <= max_agreement
                and candidates[idx].features.get("consensus_group_size", 0.0)
                >= float(policy.get("consensus_min_group_size", 2.0) or 2.0)
            ]
            order = [first_idx] + gated + raw_fallback
        if bool(policy.get("low_occurrence_override_enabled")):
            prelim_selected: list[int] = []
            prelim_seen: set[str] = set()
            for idx in order:
                key = _grid_key(candidates[idx].grid)
                if key in prelim_seen:
                    continue
                prelim_seen.add(key)
                prelim_selected.append(idx)
                if len(prelim_selected) >= 2:
                    break
            if len(prelim_selected) >= 2 and candidates[prelim_selected[1]].source == "raw":
                current_idx = prelim_selected[1]
                current_key = _grid_key(candidates[current_idx].grid)
                current_occurrence = candidates[current_idx].features.get("occurrence_count", 0.0)
                first_score_pct = candidates[first_idx].features.get("score_per_cell_rankpct", 0.0)
                current_score_pct = candidates[current_idx].features.get("score_per_cell_rankpct", 0.0)
                max_occurrence = float(policy.get("low_occurrence_max_occurrence", 2.0) or 2.0)
                max_current_occurrence = float(policy.get("low_occurrence_max_current_occurrence", 20.0) or 20.0)
                min_score_pct = float(policy.get("low_occurrence_min_score_per_cell_rankpct", 0.95) or 0.95)
                min_delta = float(policy.get("low_occurrence_min_score_per_cell_delta", 0.05) or 0.05)
                min_gain = float(policy.get("low_occurrence_min_score_per_cell_gain_vs_current", 0.20) or 0.20)
                min_beam_pct = float(policy.get("low_occurrence_min_beam_rankpct", 0.50) or 0.50)
                if current_occurrence <= max_current_occurrence:
                    low_occurrence_order = _rank_indices(
                        candidates,
                        raw_policy,
                        exclude={first_idx},
                        weights={
                            "occurrence_count_rankpct": 1.0,
                            "score_per_cell_rankpct": 0.10,
                        },
                    )
                    for idx in low_occurrence_order:
                        cand = candidates[idx]
                        score_pct = cand.features.get("score_per_cell_rankpct", 0.0)
                        occurrence = cand.features.get("occurrence_count", 0.0)
                        if _grid_key(cand.grid) == current_key:
                            continue
                        if not (0.0 < occurrence <= max_occurrence):
                            continue
                        if score_pct < min_score_pct:
                            continue
                        if cand.features.get("beam_logprob_rankpct", 0.0) < min_beam_pct:
                            continue
                        if score_pct - first_score_pct < min_delta:
                            continue
                        if score_pct - current_score_pct < min_gain:
                            continue
                        order = [first_idx, idx] + [existing for existing in order if existing != idx]
                        break
        if bool(policy.get("near_top1_override_enabled")):
            prelim_selected = []
            prelim_seen = set()
            for idx in order:
                key = _grid_key(candidates[idx].grid)
                if key in prelim_seen:
                    continue
                prelim_seen.add(key)
                prelim_selected.append(idx)
                if len(prelim_selected) >= 2:
                    break
            if len(prelim_selected) >= 2:
                current_idx = prelim_selected[1]
                current_key = _grid_key(candidates[current_idx].grid)
                current_similarity = candidates[current_idx].features.get("same_shape_top1_sim", 0.0)
                min_similarity = float(policy.get("near_top1_min_similarity", 0.998) or 0.998)
                min_gain = float(policy.get("near_top1_min_similarity_gain_vs_current", 0.02) or 0.02)
                min_occurrence = float(policy.get("near_top1_min_occurrence", 40.0) or 40.0)
                min_beam_pct = float(policy.get("near_top1_min_beam_rankpct", 0.95) or 0.95)
                near_order = _rank_indices(
                    candidates,
                    raw_policy,
                    exclude={first_idx},
                    weights={
                        "same_shape_top1_sim": 1.0,
                        "occurrence_count_rankpct": 0.01,
                    },
                )
                for idx in near_order:
                    cand = candidates[idx]
                    similarity = cand.features.get("same_shape_top1_sim", 0.0)
                    if _grid_key(cand.grid) == current_key:
                        continue
                    if similarity < min_similarity or similarity - current_similarity < min_gain:
                        continue
                    if cand.features.get("occurrence_count", 0.0) < min_occurrence:
                        continue
                    if cand.features.get("beam_logprob_rankpct", 0.0) < min_beam_pct:
                        continue
                    order = [first_idx, idx] + [existing for existing in order if existing != idx]
                    break
        if bool(policy.get("small_consensus_raw_override_enabled")):
            prelim_selected = []
            prelim_seen = set()
            for idx in order:
                key = _grid_key(candidates[idx].grid)
                if key in prelim_seen:
                    continue
                prelim_seen.add(key)
                prelim_selected.append(idx)
                if len(prelim_selected) >= 2:
                    break
            if len(prelim_selected) >= 2 and candidates[prelim_selected[1]].source != "raw":
                current_idx = prelim_selected[1]
                current = candidates[current_idx]
                current_key = _grid_key(current.grid)
                max_group_size = float(policy.get("small_consensus_max_group_size", 4.0) or 4.0)
                min_agreement = float(policy.get("small_consensus_min_agreement", 0.97) or 0.97)
                if (
                    current.features.get("consensus_group_size", 0.0) <= max_group_size
                    and current.features.get("consensus_agreement", 0.0) >= min_agreement
                ):
                    min_occurrence = float(policy.get("small_consensus_raw_min_occurrence", 12.0) or 12.0)
                    min_occurrence_pct = float(
                        policy.get("small_consensus_raw_min_occurrence_rankpct", 0.95) or 0.95
                    )
                    min_beam_pct = float(policy.get("small_consensus_raw_min_beam_rankpct", 0.98) or 0.98)
                    max_similarity = float(
                        policy.get("small_consensus_raw_max_similarity_to_top1", 0.999) or 0.999
                    )
                    small_consensus_order = _rank_indices(
                        candidates,
                        raw_policy,
                        exclude={first_idx},
                        weights={
                            "occurrence_count_rankpct": 1.0,
                            "beam_logprob_rankpct": 0.10,
                        },
                    )
                    for idx in small_consensus_order:
                        cand = candidates[idx]
                        if _grid_key(cand.grid) == current_key:
                            continue
                        if cand.features.get("occurrence_count", 0.0) < min_occurrence:
                            continue
                        if cand.features.get("occurrence_count_rankpct", 0.0) < min_occurrence_pct:
                            continue
                        if cand.features.get("beam_logprob_rankpct", 0.0) < min_beam_pct:
                            continue
                        if cand.features.get("same_shape_top1_sim", 0.0) > max_similarity:
                            continue
                        order = [first_idx, idx] + [existing for existing in order if existing != idx]
                        break
        if bool(policy.get("weak_raw_override_enabled")):
            prelim_selected = []
            prelim_seen = set()
            for idx in order:
                key = _grid_key(candidates[idx].grid)
                if key in prelim_seen:
                    continue
                prelim_seen.add(key)
                prelim_selected.append(idx)
                if len(prelim_selected) >= 2:
                    break
            if len(prelim_selected) >= 2 and candidates[prelim_selected[1]].source == "raw":
                current_idx = prelim_selected[1]
                current_key = _grid_key(candidates[current_idx].grid)
                current_occurrence = candidates[current_idx].features.get("occurrence_count", 0.0)
                max_current_occurrence = float(policy.get("weak_raw_max_current_occurrence", 10.0) or 10.0)
                if current_occurrence <= max_current_occurrence:
                    current_score_pct = candidates[current_idx].features.get("score_per_cell_rankpct", 0.0)
                    current_similarity = candidates[current_idx].features.get("same_shape_top1_sim", 0.0)
                    min_occurrence = float(policy.get("weak_raw_min_occurrence", 6.0) or 6.0)
                    min_occurrence_ratio = float(policy.get("weak_raw_min_occurrence_ratio_vs_current", 0.50) or 0.50)
                    min_score_gain = float(policy.get("weak_raw_min_score_per_cell_gain_vs_current", 0.05) or 0.05)
                    min_similarity_gain = float(policy.get("weak_raw_min_similarity_gain_vs_current", 0.0) or 0.0)
                    weak_raw_order = _rank_indices(
                        candidates,
                        raw_policy,
                        exclude={first_idx},
                        weights={
                            "occurrence_count_rankpct": 1.0,
                            "score_per_cell_rankpct": 0.10,
                        },
                    )
                    for idx in weak_raw_order:
                        cand = candidates[idx]
                        if _grid_key(cand.grid) == current_key:
                            continue
                        occurrence = cand.features.get("occurrence_count", 0.0)
                        if occurrence < min_occurrence:
                            continue
                        if occurrence < min_occurrence_ratio * max(1.0, current_occurrence):
                            continue
                        if cand.features.get("score_per_cell_rankpct", 0.0) - current_score_pct < min_score_gain:
                            continue
                        if cand.features.get("same_shape_top1_sim", 0.0) - current_similarity < min_similarity_gain:
                            continue
                        order = [first_idx, idx] + [existing for existing in order if existing != idx]
                        break
    else:
        raise ValueError(f"Unsupported policy kind: {kind}")

    selected: list[int] = []
    selected_grids: list[Grid] = []
    seen: set[str] = set()
    for idx in order:
        grid = candidates[idx].grid
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        selected.append(idx)
        selected_grids.append(grid)
        if len(selected_grids) >= 2:
            break
    return selected, selected_grids


def _evaluate_policy(records: list[TaskRows], policy: dict[str, Any], *, include_ranks: bool = True) -> dict[str, Any]:
    items = top1 = top2 = topmax = 0
    pixel1 = pixel2 = 0.0
    top1_solved: list[str] = []
    top2_solved: list[str] = []
    topmax_solved: list[str] = []
    correct_ranks: dict[str, int | None] = {}
    selected_sources: Counter[str] = Counter()

    for record in records:
        candidates = [cand for cand in record.all_candidates if _allowed(cand, policy)]
        # Preserve all candidates for actual selection, but top-max uses the same
        # policy pool and hard filters.
        selected_indices, selected_grids = _select_attempts(record, policy)
        selected = [record.all_candidates[idx] for idx in selected_indices]
        while len(selected_grids) < 2:
            selected_grids.append([])
        for slot, cand in enumerate(selected[:2], start=1):
            selected_sources[f"slot{slot}:{cand.source}"] += 1

        items += 1
        attempt1, attempt2 = selected_grids[:2]
        match1 = attempt1 == record.correct
        match2 = match1 or attempt2 == record.correct
        top1 += int(match1)
        top2 += int(match2)
        pixel1 += _pixel_accuracy(attempt1, record.correct)
        pixel2 += max(_pixel_accuracy(attempt1, record.correct), _pixel_accuracy(attempt2, record.correct))
        if match1:
            top1_solved.append(record.task_key)
        if match2:
            top2_solved.append(record.task_key)

        in_pool = any(cand.grid == record.correct for cand in candidates)
        topmax += int(in_pool)
        if in_pool:
            topmax_solved.append(record.task_key)

        if include_ranks:
            rank_order = _rank_for_policy(record, policy)
            rank = None
            for idx, cand_idx in enumerate(rank_order, start=1):
                if record.all_candidates[cand_idx].grid == record.correct:
                    rank = idx
                    break
            correct_ranks[record.task_key] = rank

    return {
        "name": policy["name"],
        "kind": policy.get("kind"),
        "pool": policy.get("pool", "raw"),
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "top1": top1 / items if items else 0.0,
        "top2": top2 / items if items else 0.0,
        "top_max": topmax / items if items else 0.0,
        "pixel_top1": pixel1 / items if items else 0.0,
        "pixel_top2": pixel2 / items if items else 0.0,
        "top1_solved_keys": top1_solved,
        "top2_solved_keys": top2_solved,
        "topmax_solved_keys": topmax_solved,
        "correct_ranks": correct_ranks,
        "selected_sources": dict(selected_sources),
        "policy": {
            key: value
            for key, value in policy.items()
            if key not in {"weights", "slot2_weights"} or isinstance(value, dict)
        },
    }


def _rank_for_policy(record: TaskRows, policy: dict[str, Any]) -> list[int]:
    candidates = record.all_candidates
    kind = str(policy.get("kind", "special"))
    if kind == "special":
        return _rank_indices(candidates, policy, special=str(policy.get("mode", "occurrence_first")))
    if kind == "weighted":
        return _rank_indices(candidates, policy, weights=policy.get("weights") or {})
    selected, _grids = _select_attempts(record, policy)
    if not selected:
        return []
    rest = _rank_indices(candidates, policy, exclude=set(selected), special="occurrence_first")
    return selected + rest


def _top1_policy_grid() -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = []
    for score_weight in (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00):
        policies.append(
            {
                "name": f"top1_weighted_occ_score{score_weight:g}".replace(".", "p"),
                "kind": "weighted",
                "pool": "raw",
                "weights": {
                    "occurrence_count_rankpct": 1.0,
                    "score_per_cell_rankpct": score_weight,
                    "beam_logprob_rankpct": 0.05,
                },
            }
        )
    for max_ratio in (1.05, 1.15, 1.30):
        for min_delta in (0.02, 0.05, 0.20, 0.30):
            policies.append(
                {
                    "name": (
                        f"slot1_guard_rank2_ratio{max_ratio:g}_d{min_delta:g}"
                    ).replace(".", "p"),
                    "kind": "guarded_slot1",
                    "pool": "raw",
                    "slot1_weights": {
                        "score_per_cell_rankpct": 1.0,
                        "occurrence_count_rankpct": 0.25,
                        "beam_logprob_rankpct": 0.05,
                    },
                    "slot1_max_occurrence_rank": 2,
                    "slot1_max_occ_ratio": max_ratio,
                    "slot1_min_score_per_cell_rankpct": 0.85,
                    "slot1_min_score_per_cell_delta": min_delta,
                    "slot1_min_beam_rankpct": 0.70,
                }
            )
    for max_rank in (4, 8, 20):
        for max_ratio in (2.0, 8.0):
            for min_occurrence in (2.0, 8.0, 16.0):
                for min_score in (0.80, 0.90, 0.98):
                    for min_delta in (0.20, 0.40):
                        policies.append(
                            {
                                "name": (
                                    f"slot1_guard_score_rank{max_rank:g}_ratio{max_ratio:g}"
                                    f"_occ{min_occurrence:g}_spc{min_score:g}_d{min_delta:g}"
                                ).replace(".", "p"),
                                "kind": "guarded_slot1",
                                "pool": "raw",
                                "slot1_weights": {
                                    "score_per_cell_rankpct": 1.0,
                                    "occurrence_count_rankpct": 0.25,
                                    "beam_logprob_rankpct": 0.05,
                                },
                                "slot1_max_occurrence_rank": max_rank,
                                "slot1_max_occ_ratio": max_ratio,
                                "slot1_min_occurrence": min_occurrence,
                                "slot1_min_score_per_cell_rankpct": min_score,
                                "slot1_min_score_per_cell_delta": min_delta,
                                "slot1_min_beam_rankpct": 0.70,
                            }
                        )
                        if min_score >= 0.90:
                            policies.append(
                                {
                                    "name": (
                                        f"slot1_guard_distinct_rank{max_rank:g}_ratio{max_ratio:g}"
                                        f"_occ{min_occurrence:g}_spc{min_score:g}_d{min_delta:g}"
                                    ).replace(".", "p"),
                                    "kind": "guarded_slot1",
                                    "pool": "raw",
                                    "slot1_weights": {
                                        "score_per_cell_rankpct": 1.0,
                                        "occurrence_count_rankpct": 0.20,
                                        "beam_logprob_rankpct": 0.05,
                                    },
                                    "slot1_max_occurrence_rank": max_rank,
                                    "slot1_max_occ_ratio": max_ratio,
                                    "slot1_min_occurrence": min_occurrence,
                                    "slot1_min_score_per_cell_rankpct": min_score,
                                    "slot1_min_score_per_cell_delta": min_delta,
                                    "slot1_min_beam_rankpct": 0.70,
                                    "slot1_max_similarity_to_top1": 0.99,
                                }
                            )
    for first_max in (0.25, 0.50):
        for max_rank in (8, 20):
            for min_occurrence in (2.0, 8.0, 16.0):
                for min_score in (0.40, 0.60, 0.80):
                    for min_delta in (0.20, 0.40):
                        policies.append(
                            {
                                "name": (
                                    f"slot1_guard_weakfirst{first_max:g}_rank{max_rank:g}"
                                    f"_occ{min_occurrence:g}_spc{min_score:g}_d{min_delta:g}"
                                ).replace(".", "p"),
                                "kind": "guarded_slot1",
                                "pool": "raw",
                                "slot1_weights": {
                                    "score_per_cell_rankpct": 1.0,
                                    "occurrence_count_rankpct": 0.20,
                                    "beam_logprob_rankpct": 0.05,
                                },
                                "slot1_max_occurrence_rank": max_rank,
                                "slot1_max_occ_ratio": 8.0,
                                "slot1_min_occurrence": min_occurrence,
                                "slot1_min_score_per_cell_rankpct": min_score,
                                "slot1_min_score_per_cell_delta": min_delta,
                                "slot1_first_max_score_per_cell_rankpct": first_max,
                                "slot1_min_beam_rankpct": 0.40,
                            }
                        )
    for max_rank in (4, 8):
        for min_similarity in (0.98, 0.995):
            for min_occurrence in (12.0, 40.0):
                policies.append(
                    {
                        "name": (
                            f"slot1_guard_neartop_rank{max_rank:g}_sim{min_similarity:g}"
                            f"_occ{min_occurrence:g}"
                        ).replace(".", "p"),
                        "kind": "guarded_slot1",
                        "pool": "raw",
                        "slot1_weights": {
                            "same_shape_top1_sim": 1.0,
                            "occurrence_count_rankpct": 0.20,
                            "beam_logprob_rankpct": 0.05,
                        },
                        "slot1_max_occurrence_rank": max_rank,
                        "slot1_max_occ_ratio": 8.0,
                        "slot1_min_occurrence": min_occurrence,
                        "slot1_min_similarity_to_top1": min_similarity,
                        "slot1_min_beam_rankpct": 0.70,
                    }
                )
    return policies


def _policy_grid(
    *,
    include_diversity: bool = False,
    include_low_occurrence: bool = False,
    include_top1: bool = False,
) -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = [
        {"name": "occurrence_first", "kind": "special", "mode": "occurrence_first", "pool": "raw"},
        {"name": "score_first", "kind": "special", "mode": "score_first", "pool": "raw"},
        {"name": "beam_first", "kind": "special", "mode": "beam_first", "pool": "raw"},
        {
            "name": "occurrence_first_symbolic_hard",
            "kind": "special",
            "mode": "occurrence_first",
            "pool": "raw",
            "hard_symbolic": True,
        },
    ]
    weighted = [
        ("occ_score_cell", {"occurrence_count_rankpct": 1.0, "score_per_cell_rankpct": 0.10, "beam_logprob_rankpct": 0.05}),
        ("occ_score", {"occurrence_count_rankpct": 1.0, "score_rankpct": 0.10, "beam_logprob_rankpct": 0.05}),
        ("occ_beam", {"occurrence_count_rankpct": 1.0, "beam_logprob_rankpct": 0.20}),
        ("occ_source", {"occurrence_count_rankpct": 1.0, "source_view_count_rankpct": 0.20}),
        ("occ_shape_color", {"occurrence_count_rankpct": 1.0, "shape_color_count_share": 0.20}),
        ("occ_symbolic_penalty", {"occurrence_count_rankpct": 1.0, "score_per_cell_rankpct": 0.10}),
        ("score_cell_occ", {"score_per_cell_rankpct": 1.0, "occurrence_count_rankpct": 0.50}),
        ("beam_occ", {"beam_logprob_rankpct": 1.0, "occurrence_count_rankpct": 0.50}),
    ]
    for label, weights in weighted:
        policies.append({"name": f"weighted_{label}", "kind": "weighted", "pool": "raw", "weights": weights})
        policies.append(
            {
                "name": f"slot2_{label}",
                "kind": "fixed_slot2",
                "pool": "raw",
                "slot2_pool": "raw",
                "slot2_weights": weights,
            }
        )
    for penalty in (0.25, 0.75, 1.50):
        policies.append(
            {
                "name": f"slot2_occ_symbolic_penalty_{penalty:g}".replace(".", "p"),
                "kind": "fixed_slot2",
                "pool": "raw",
                "slot2_pool": "raw",
                "slot2_weights": {
                    "occurrence_count_rankpct": 1.0,
                    "score_per_cell_rankpct": 0.10,
                },
                "symbolic_penalty": penalty,
            }
        )
    if include_diversity:
        for diversity_penalty in (0.10, 0.25, 0.50, 0.75, 1.00):
            policies.append(
                {
                    "name": f"slot2_occ_score_diversity_{diversity_penalty:g}".replace(".", "p"),
                    "kind": "fixed_slot2",
                    "pool": "raw",
                    "slot2_pool": "raw",
                    "slot2_weights": {
                        "occurrence_count_rankpct": 1.0,
                        "score_per_cell_rankpct": 0.10,
                        "beam_logprob_rankpct": 0.05,
                    },
                    "diversity_penalty": diversity_penalty,
                }
            )
            policies.append(
                {
                    "name": f"slot2_occ_diversity_{diversity_penalty:g}".replace(".", "p"),
                    "kind": "fixed_slot2",
                    "pool": "raw",
                    "slot2_pool": "raw",
                    "slot2_weights": {
                        "occurrence_count_rankpct": 1.0,
                    },
                    "diversity_penalty": diversity_penalty,
                }
            )
    for threshold in (0.90, 0.95, 0.98, 0.995):
        policies.append(
            {
                "name": f"slot2_consensus_gate_{threshold:g}".replace(".", "p"),
                "kind": "consensus_gate",
                "pool": "all",
                "min_agreement": threshold,
                "min_group_size": 2,
            }
        )
    for ratio in (1.55, 1.75, 2.0, 2.5, 3.0):
        for min_occurrence in (12.0, 20.0, 30.0):
            for consensus_spc_weight in (0.0, 0.5):
                suffix = "" if consensus_spc_weight == 0.0 else f"_cspc{consensus_spc_weight:g}"
                policies.append(
                    {
                        "name": (
                            f"hybrid_slot2_ratio{ratio:g}_occ{min_occurrence:g}{suffix}"
                            .replace(".", "p")
                        ),
                        "kind": "hybrid_slot2",
                        "pool": "all",
                        "ratio12_lte": ratio,
                        "raw_min_occurrence": min_occurrence,
                        "raw_min_score_per_cell_rankpct": 0.85,
                        "slot2_weights": {
                            "occurrence_count_rankpct": 1.0,
                            "score_per_cell_rankpct": 0.10,
                        },
                        "consensus_min_agreement": 0.90,
                        "consensus_min_group_size": 2,
                        "consensus_score_per_cell_weight": consensus_spc_weight,
                    }
                )
    policies.append(
        {
            "name": "hybrid_slot2_lowocc_neartop1_weakraw",
            "kind": "hybrid_slot2",
            "pool": "all",
            "ratio12_lte": 2.5,
            "raw_min_occurrence": 20.0,
            "raw_min_score_per_cell_rankpct": 0.85,
            "slot2_weights": {
                "occurrence_count_rankpct": 1.0,
                "score_per_cell_rankpct": 0.10,
            },
            "consensus_min_agreement": 0.90,
            "consensus_min_group_size": 2,
            "consensus_score_per_cell_weight": 0.5,
            "low_occurrence_override_enabled": True,
            "low_occurrence_max_occurrence": 2.0,
            "low_occurrence_max_current_occurrence": 20.0,
            "low_occurrence_min_score_per_cell_rankpct": 0.95,
            "low_occurrence_min_score_per_cell_delta": 0.05,
            "low_occurrence_min_score_per_cell_gain_vs_current": 0.20,
            "low_occurrence_min_beam_rankpct": 0.50,
            "near_top1_override_enabled": True,
            "near_top1_min_similarity": 0.998,
            "near_top1_min_similarity_gain_vs_current": 0.02,
            "near_top1_min_occurrence": 40.0,
            "near_top1_min_beam_rankpct": 0.95,
            "weak_raw_override_enabled": True,
            "weak_raw_max_current_occurrence": 10.0,
            "weak_raw_min_occurrence": 6.0,
            "weak_raw_min_occurrence_ratio_vs_current": 0.50,
            "weak_raw_min_score_per_cell_gain_vs_current": 0.05,
            "weak_raw_min_similarity_gain_vs_current": 0.0,
        }
    )
    policies.append(
        {
            "name": "hybrid_slot2_lowocc_neartop1_weakraw_smallcons",
            "kind": "hybrid_slot2",
            "pool": "all",
            "ratio12_lte": 2.5,
            "raw_min_occurrence": 20.0,
            "raw_min_score_per_cell_rankpct": 0.85,
            "slot2_weights": {
                "occurrence_count_rankpct": 1.0,
                "score_per_cell_rankpct": 0.10,
            },
            "consensus_min_agreement": 0.90,
            "consensus_min_group_size": 2,
            "consensus_score_per_cell_weight": 0.5,
            "low_occurrence_override_enabled": True,
            "low_occurrence_max_occurrence": 2.0,
            "low_occurrence_max_current_occurrence": 20.0,
            "low_occurrence_min_score_per_cell_rankpct": 0.95,
            "low_occurrence_min_score_per_cell_delta": 0.05,
            "low_occurrence_min_score_per_cell_gain_vs_current": 0.20,
            "low_occurrence_min_beam_rankpct": 0.50,
            "near_top1_override_enabled": True,
            "near_top1_min_similarity": 0.998,
            "near_top1_min_similarity_gain_vs_current": 0.02,
            "near_top1_min_occurrence": 40.0,
            "near_top1_min_beam_rankpct": 0.95,
            "weak_raw_override_enabled": True,
            "weak_raw_max_current_occurrence": 10.0,
            "weak_raw_min_occurrence": 6.0,
            "weak_raw_min_occurrence_ratio_vs_current": 0.50,
            "weak_raw_min_score_per_cell_gain_vs_current": 0.05,
            "weak_raw_min_similarity_gain_vs_current": 0.0,
            "small_consensus_raw_override_enabled": True,
            "small_consensus_max_group_size": 4.0,
            "small_consensus_min_agreement": 0.97,
            "small_consensus_raw_min_occurrence": 12.0,
            "small_consensus_raw_min_occurrence_rankpct": 0.95,
            "small_consensus_raw_min_beam_rankpct": 0.98,
            "small_consensus_raw_max_similarity_to_top1": 0.999,
        }
    )
    policies.append(
        {
            "name": "hybrid_slot2_lowocc_neartop1_weakraw_smallcons_slot1swap",
            "kind": "hybrid_slot2",
            "pool": "all",
            "ratio12_lte": 2.5,
            "raw_min_occurrence": 20.0,
            "raw_min_score_per_cell_rankpct": 0.85,
            "slot2_weights": {
                "occurrence_count_rankpct": 1.0,
                "score_per_cell_rankpct": 0.10,
            },
            "consensus_min_agreement": 0.90,
            "consensus_min_group_size": 2,
            "consensus_score_per_cell_weight": 0.5,
            "low_occurrence_override_enabled": True,
            "low_occurrence_max_occurrence": 2.0,
            "low_occurrence_max_current_occurrence": 20.0,
            "low_occurrence_min_score_per_cell_rankpct": 0.95,
            "low_occurrence_min_score_per_cell_delta": 0.05,
            "low_occurrence_min_score_per_cell_gain_vs_current": 0.20,
            "low_occurrence_min_beam_rankpct": 0.50,
            "near_top1_override_enabled": True,
            "near_top1_min_similarity": 0.998,
            "near_top1_min_similarity_gain_vs_current": 0.02,
            "near_top1_min_occurrence": 40.0,
            "near_top1_min_beam_rankpct": 0.95,
            "weak_raw_override_enabled": True,
            "weak_raw_max_current_occurrence": 10.0,
            "weak_raw_min_occurrence": 6.0,
            "weak_raw_min_occurrence_ratio_vs_current": 0.50,
            "weak_raw_min_score_per_cell_gain_vs_current": 0.05,
            "weak_raw_min_similarity_gain_vs_current": 0.0,
            "small_consensus_raw_override_enabled": True,
            "small_consensus_max_group_size": 4.0,
            "small_consensus_min_agreement": 0.97,
            "small_consensus_raw_min_occurrence": 12.0,
            "small_consensus_raw_min_occurrence_rankpct": 0.95,
            "small_consensus_raw_min_beam_rankpct": 0.98,
            "small_consensus_raw_max_similarity_to_top1": 0.999,
            "slot1_swap_enabled": True,
            "slot1_swap_max_occ_ratio": 1.15,
            "slot1_swap_min_score_diff": 10.0,
            "slot1_swap_min_pct_diff": 0.30,
        }
    )
    policies.append(
        {
            "name": "hybrid_slot2_lowocc_neartop1_weakraw_smallcons_slot1guard",
            "kind": "hybrid_slot2",
            "pool": "all",
            "ratio12_lte": 2.5,
            "raw_min_occurrence": 20.0,
            "raw_min_score_per_cell_rankpct": 0.85,
            "slot2_weights": {
                "occurrence_count_rankpct": 1.0,
                "score_per_cell_rankpct": 0.10,
            },
            "consensus_min_agreement": 0.90,
            "consensus_min_group_size": 2,
            "consensus_score_per_cell_weight": 0.5,
            "low_occurrence_override_enabled": True,
            "low_occurrence_max_occurrence": 2.0,
            "low_occurrence_max_current_occurrence": 20.0,
            "low_occurrence_min_score_per_cell_rankpct": 0.95,
            "low_occurrence_min_score_per_cell_delta": 0.05,
            "low_occurrence_min_score_per_cell_gain_vs_current": 0.20,
            "low_occurrence_min_beam_rankpct": 0.50,
            "near_top1_override_enabled": True,
            "near_top1_min_similarity": 0.998,
            "near_top1_min_similarity_gain_vs_current": 0.02,
            "near_top1_min_occurrence": 40.0,
            "near_top1_min_beam_rankpct": 0.95,
            "weak_raw_override_enabled": True,
            "weak_raw_max_current_occurrence": 10.0,
            "weak_raw_min_occurrence": 6.0,
            "weak_raw_min_occurrence_ratio_vs_current": 0.50,
            "weak_raw_min_score_per_cell_gain_vs_current": 0.05,
            "weak_raw_min_similarity_gain_vs_current": 0.0,
            "small_consensus_raw_override_enabled": True,
            "small_consensus_max_group_size": 4.0,
            "small_consensus_min_agreement": 0.97,
            "small_consensus_raw_min_occurrence": 12.0,
            "small_consensus_raw_min_occurrence_rankpct": 0.95,
            "small_consensus_raw_min_beam_rankpct": 0.98,
            "small_consensus_raw_max_similarity_to_top1": 0.999,
            "slot1_guard_enabled": True,
            "slot1_weights": {
                "score_per_cell_rankpct": 1.0,
                "occurrence_count_rankpct": 0.25,
                "beam_logprob_rankpct": 0.05,
            },
            "slot1_max_occurrence_rank": 4,
            "slot1_max_occ_ratio": 2.0,
            "slot1_min_occurrence": 16.0,
            "slot1_min_score_per_cell_rankpct": 0.90,
            "slot1_min_score_per_cell_delta": 0.40,
            "slot1_min_beam_rankpct": 0.70,
        }
    )
    if include_diversity:
        for diversity_penalty in (0.10, 0.25, 0.50, 0.75):
            for min_occurrence in (12.0, 20.0, 30.0):
                policies.append(
                    {
                        "name": (
                            f"hybrid_slot2_diverse_ratio2p5_occ{min_occurrence:g}"
                            f"_div{diversity_penalty:g}"
                        ).replace(".", "p"),
                        "kind": "hybrid_slot2",
                        "pool": "all",
                        "ratio12_lte": 2.5,
                        "raw_min_occurrence": min_occurrence,
                        "raw_min_score_per_cell_rankpct": 0.85,
                        "slot2_weights": {
                            "occurrence_count_rankpct": 1.0,
                            "score_per_cell_rankpct": 0.10,
                        },
                        "diversity_penalty": diversity_penalty,
                        "consensus_min_agreement": 0.90,
                        "consensus_min_group_size": 2,
                        "consensus_score_per_cell_weight": 0.5,
                    }
                )
    for min_occurrence in (2.0, 4.0, 8.0, 12.0, 20.0):
        for min_score_per_cell in (0.85, 0.95, 0.99):
            for score_weight in (0.5, 1.0):
                policies.append(
                    {
                        "name": (
                            f"hybrid_slot2_prefilter_ratio2p5_occ{min_occurrence:g}"
                            f"_spc{min_score_per_cell:g}_w{score_weight:g}"
                        ).replace(".", "p"),
                        "kind": "hybrid_slot2",
                        "pool": "all",
                        "ratio12_lte": 2.5,
                        "raw_min_occurrence": min_occurrence,
                        "raw_min_score_per_cell_rankpct": min_score_per_cell,
                        "raw_prefilter_before_rank": True,
                        "slot2_weights": {
                            "occurrence_count_rankpct": 1.0,
                            "score_per_cell_rankpct": score_weight,
                        },
                        "consensus_min_agreement": 0.90,
                        "consensus_min_group_size": 2,
                        "consensus_score_per_cell_weight": 0.5,
                    }
                )
    if include_low_occurrence:
        low_occ_weight_sets = [
            ("spc_occ025", {"occurrence_count_rankpct": 0.25, "score_per_cell_rankpct": 1.0}),
            ("occ_spc01", {"occurrence_count_rankpct": 1.0, "score_per_cell_rankpct": 0.10}),
        ]
        for ratio in (2.0, 2.5, 3.0):
            for min_occurrence in (1.0, 2.0, 4.0, 8.0):
                for min_score_per_cell in (0.95, 0.98, 0.99):
                    for min_delta in (0.0, 0.05, 0.20):
                        for label, weights in low_occ_weight_sets:
                            policies.append(
                                {
                                    "name": (
                                        f"hybrid_slot2_lowocc_{label}_ratio{ratio:g}"
                                        f"_occ{min_occurrence:g}_spc{min_score_per_cell:g}_d{min_delta:g}"
                                    ).replace(".", "p"),
                                    "kind": "hybrid_slot2",
                                    "pool": "all",
                                    "ratio12_lte": ratio,
                                    "raw_min_occurrence": min_occurrence,
                                    "raw_min_score_per_cell_rankpct": min_score_per_cell,
                                    "raw_min_score_per_cell_delta": min_delta,
                                    "raw_prefilter_before_rank": True,
                                    "slot2_weights": weights,
                                    "consensus_min_agreement": 0.90,
                                    "consensus_min_group_size": 2,
                                    "consensus_score_per_cell_weight": 0.5,
                                }
                            )
    if include_top1:
        policies.extend(_top1_policy_grid())
    return policies


def _flatten_features(records: list[TaskRows]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[tuple[int, int]]]:
    feature_names = sorted(
        {
            name
            for record in records
            for candidate in record.all_candidates
            for name in candidate.features
            if name not in {"symbolic_ok", "symbolic_rejected"}
        }
    )
    rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[int] = []
    refs: list[tuple[int, int]] = []
    for group_idx, record in enumerate(records):
        for cand_idx, candidate in enumerate(record.all_candidates):
            rows.append([candidate.features.get(name, 0.0) for name in feature_names])
            labels.append(int(candidate.grid == record.correct))
            groups.append(group_idx)
            refs.append((group_idx, cand_idx))
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(labels, dtype=np.int8),
        np.asarray(groups, dtype=np.int32),
        feature_names,
        refs,
    )


def _slot1_occurrence_index(record: TaskRows) -> int | None:
    order = _rank_indices(record.all_candidates, {"pool": "raw"}, special="occurrence_first")
    return order[0] if order else None


def _slot2_candidate_matrix(
    records: list[TaskRows],
    *,
    pool: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[tuple[int, int]], dict[int, int]]:
    base_features = sorted(
        {
            name
            for record in records
            for candidate in record.all_candidates
            for name in candidate.features
            if name not in {"symbolic_ok", "symbolic_rejected"}
        }
    )
    relative_features = [
        "slot2_same_shape_as_slot1",
        "slot2_same_colors_as_slot1",
        "slot2_pixel_similarity_to_slot1",
        "slot2_occurrence_ratio_to_slot1",
        "slot2_log_occurrence_delta_to_slot1",
        "slot2_score_per_cell_delta_to_slot1",
        "slot2_score_per_cell_rank_delta_to_slot1",
        "slot2_beam_rank_delta_to_slot1",
        "slot1_occurrence_count",
        "slot1_score_per_cell_rankpct",
        "slot1_beam_logprob_rankpct",
        "slot1_occurrence_to_slot2_occurrence_ratio",
    ]
    feature_names = base_features + relative_features
    rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[int] = []
    refs: list[tuple[int, int]] = []
    slot1_by_task: dict[int, int] = {}
    pool_policy = {"pool": pool}
    for group_idx, record in enumerate(records):
        slot1_idx = _slot1_occurrence_index(record)
        if slot1_idx is None:
            continue
        slot1_by_task[group_idx] = slot1_idx
        slot1 = record.all_candidates[slot1_idx]
        slot1_key = _grid_key(slot1.grid)
        slot1_occ = slot1.features.get("occurrence_count", 0.0)
        slot1_log_occ = slot1.features.get("log_occurrence", 0.0)
        slot1_score_per_cell = slot1.features.get("score_per_cell", 0.0)
        slot1_score_per_cell_rank = slot1.features.get("score_per_cell_rankpct", 0.0)
        slot1_beam_rank = slot1.features.get("beam_logprob_rankpct", 0.0)
        for cand_idx, candidate in enumerate(record.all_candidates):
            if cand_idx == slot1_idx or _grid_key(candidate.grid) == slot1_key:
                continue
            if not _allowed(candidate, pool_policy):
                continue
            occurrence = candidate.features.get("occurrence_count", 0.0)
            rel = [
                float(_shape(candidate.grid) == _shape(slot1.grid)),
                float(_colors(candidate.grid) == _colors(slot1.grid)),
                _same_shape_pixel_similarity(candidate.grid, slot1.grid),
                occurrence / max(1.0, slot1_occ),
                candidate.features.get("log_occurrence", 0.0) - slot1_log_occ,
                candidate.features.get("score_per_cell", 0.0) - slot1_score_per_cell,
                candidate.features.get("score_per_cell_rankpct", 0.0) - slot1_score_per_cell_rank,
                candidate.features.get("beam_logprob_rankpct", 0.0) - slot1_beam_rank,
                slot1_occ,
                slot1_score_per_cell_rank,
                slot1_beam_rank,
                slot1_occ / max(1.0, occurrence),
            ]
            rows.append([candidate.features.get(name, 0.0) for name in base_features] + rel)
            labels.append(int(candidate.grid == record.correct))
            groups.append(group_idx)
            refs.append((group_idx, cand_idx))
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(labels, dtype=np.int8),
        np.asarray(groups, dtype=np.int32),
        feature_names,
        refs,
        slot1_by_task,
    )


def _evaluate_supervised(records: list[TaskRows], *, folds: str) -> list[dict[str, Any]]:
    try:
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"scikit-learn is required for --supervised: {exc}") from exc

    x, y, groups, feature_names, refs = _flatten_features(records)
    unique_groups = np.unique(groups)
    if folds == "loo":
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=min(5, len(unique_groups)))

    models = [
        (
            "supervised_logreg",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000, solver="lbfgs"),
            ),
        ),
        (
            "supervised_extratrees",
            ExtraTreesClassifier(
                n_estimators=240,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=123,
                n_jobs=-1,
            ),
        ),
    ]
    out: list[dict[str, Any]] = []
    for name, model in models:
        scores = np.full(len(y), -np.inf, dtype=np.float32)
        for train_idx, test_idx in splitter.split(x, y, groups):
            if len(np.unique(y[train_idx])) < 2:
                scores[test_idx] = 0.0
                continue
            model.fit(x[train_idx], y[train_idx])
            if hasattr(model, "predict_proba"):
                pred = model.predict_proba(x[test_idx])[:, 1]
            else:
                pred = model.decision_function(x[test_idx])
            scores[test_idx] = np.asarray(pred, dtype=np.float32)
        out.append(_evaluate_score_vector(records, refs, scores, name=f"{name}_{folds}", feature_names=feature_names))
    return out


def _evaluate_score_vector(
    records: list[TaskRows],
    refs: list[tuple[int, int]],
    scores: np.ndarray,
    *,
    name: str,
    feature_names: list[str],
) -> dict[str, Any]:
    by_task: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for row_idx, (task_idx, cand_idx) in enumerate(refs):
        by_task[task_idx].append((float(scores[row_idx]), cand_idx))

    items = top1 = top2 = topmax = 0
    pixel1 = pixel2 = 0.0
    top1_solved: list[str] = []
    top2_solved: list[str] = []
    topmax_solved: list[str] = []
    correct_ranks: dict[str, int | None] = {}
    for task_idx, record in enumerate(records):
        ranked = sorted(
            by_task.get(task_idx, []),
            key=lambda item: (
                item[0],
                record.all_candidates[item[1]].features.get("occurrence_count", 0.0),
                record.all_candidates[item[1]].features.get("score", 0.0),
                -record.all_candidates[item[1]].first_seen,
            ),
            reverse=True,
        )
        selected: list[Grid] = []
        seen: set[str] = set()
        rank = None
        for pos, (_score, cand_idx) in enumerate(ranked, start=1):
            candidate = record.all_candidates[cand_idx]
            if candidate.grid == record.correct and rank is None:
                rank = pos
            key = _grid_key(candidate.grid)
            if key in seen:
                continue
            seen.add(key)
            selected.append(candidate.grid)
            if len(selected) >= 2:
                break
        while len(selected) < 2:
            selected.append([])
        items += 1
        match1 = selected[0] == record.correct
        match2 = match1 or selected[1] == record.correct
        top1 += int(match1)
        top2 += int(match2)
        pixel1 += _pixel_accuracy(selected[0], record.correct)
        pixel2 += max(_pixel_accuracy(selected[0], record.correct), _pixel_accuracy(selected[1], record.correct))
        in_pool = any(candidate.grid == record.correct for candidate in record.all_candidates)
        topmax += int(in_pool)
        if match1:
            top1_solved.append(record.task_key)
        if match2:
            top2_solved.append(record.task_key)
        if in_pool:
            topmax_solved.append(record.task_key)
        correct_ranks[record.task_key] = rank

    return {
        "name": name,
        "kind": "supervised_oof",
        "pool": "all",
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "top1": top1 / items if items else 0.0,
        "top2": top2 / items if items else 0.0,
        "top_max": topmax / items if items else 0.0,
        "pixel_top1": pixel1 / items if items else 0.0,
        "pixel_top2": pixel2 / items if items else 0.0,
        "top1_solved_keys": top1_solved,
        "top2_solved_keys": top2_solved,
        "topmax_solved_keys": topmax_solved,
        "correct_ranks": correct_ranks,
        "feature_count": len(feature_names),
    }


def _evaluate_slot2_supervised(records: list[TaskRows], *, folds: str) -> list[dict[str, Any]]:
    try:
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"scikit-learn is required for --slot2-supervised: {exc}") from exc

    out: list[dict[str, Any]] = []
    for pool in ("raw", "all"):
        x, y, groups, feature_names, refs, slot1_by_task = _slot2_candidate_matrix(records, pool=pool)
        if len(y) == 0:
            continue
        unique_groups = np.unique(groups)
        splitter = LeaveOneGroupOut() if folds == "loo" else GroupKFold(n_splits=min(5, len(unique_groups)))
        models = [
            (
                "slot2_supervised_logreg",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.20, class_weight="balanced", max_iter=2000, solver="lbfgs"),
                ),
            ),
            (
                "slot2_supervised_extratrees",
                ExtraTreesClassifier(
                    n_estimators=240,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=123,
                    n_jobs=-1,
                ),
            ),
        ]
        for name, model in models:
            scores = np.full(len(y), -np.inf, dtype=np.float32)
            for train_idx, test_idx in splitter.split(x, y, groups):
                if len(np.unique(y[train_idx])) < 2:
                    scores[test_idx] = 0.0
                    continue
                model.fit(x[train_idx], y[train_idx])
                if hasattr(model, "predict_proba"):
                    pred = model.predict_proba(x[test_idx])[:, 1]
                else:
                    pred = model.decision_function(x[test_idx])
                scores[test_idx] = np.asarray(pred, dtype=np.float32)
            out.append(
                _evaluate_slot2_score_vector(
                    records,
                    refs,
                    scores,
                    name=f"{name}_{pool}_{folds}",
                    feature_names=feature_names,
                    pool=pool,
                    slot1_by_task=slot1_by_task,
                )
            )
    return out


def _evaluate_slot2_score_vector(
    records: list[TaskRows],
    refs: list[tuple[int, int]],
    scores: np.ndarray,
    *,
    name: str,
    feature_names: list[str],
    pool: str,
    slot1_by_task: dict[int, int],
) -> dict[str, Any]:
    by_task: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for row_idx, (task_idx, cand_idx) in enumerate(refs):
        by_task[task_idx].append((float(scores[row_idx]), cand_idx))

    items = top1 = top2 = topmax = 0
    pixel1 = pixel2 = 0.0
    top1_solved: list[str] = []
    top2_solved: list[str] = []
    topmax_solved: list[str] = []
    correct_ranks: dict[str, int | None] = {}
    selected_sources: Counter[str] = Counter()
    pool_policy = {"pool": pool}
    for task_idx, record in enumerate(records):
        slot1_idx = slot1_by_task.get(task_idx)
        if slot1_idx is None:
            slot1_idx = _slot1_occurrence_index(record)
        selected: list[CandidateRow] = []
        seen: set[str] = set()
        if slot1_idx is not None:
            slot1 = record.all_candidates[slot1_idx]
            selected.append(slot1)
            seen.add(_grid_key(slot1.grid))

        ranked = sorted(
            by_task.get(task_idx, []),
            key=lambda item: (
                item[0],
                record.all_candidates[item[1]].features.get("occurrence_count", 0.0),
                record.all_candidates[item[1]].features.get("score", 0.0),
                record.all_candidates[item[1]].features.get("beam_logprob", 0.0),
                -record.all_candidates[item[1]].first_seen,
            ),
            reverse=True,
        )
        rank = None
        for pos, (_score, cand_idx) in enumerate(ranked, start=1):
            candidate = record.all_candidates[cand_idx]
            if candidate.grid == record.correct and rank is None:
                rank = pos
            key = _grid_key(candidate.grid)
            if key in seen:
                continue
            selected.append(candidate)
            seen.add(key)
            break

        selected_grids = [candidate.grid for candidate in selected[:2]]
        while len(selected_grids) < 2:
            selected_grids.append([])
        for slot, candidate in enumerate(selected[:2], start=1):
            selected_sources[f"slot{slot}:{candidate.source}"] += 1

        items += 1
        match1 = selected_grids[0] == record.correct
        match2 = match1 or selected_grids[1] == record.correct
        top1 += int(match1)
        top2 += int(match2)
        pixel1 += _pixel_accuracy(selected_grids[0], record.correct)
        pixel2 += max(_pixel_accuracy(selected_grids[0], record.correct), _pixel_accuracy(selected_grids[1], record.correct))
        in_pool = any(candidate.grid == record.correct for candidate in record.all_candidates if _allowed(candidate, pool_policy))
        topmax += int(in_pool)
        if match1:
            top1_solved.append(record.task_key)
        if match2:
            top2_solved.append(record.task_key)
        if in_pool:
            topmax_solved.append(record.task_key)
        correct_ranks[record.task_key] = 0 if match1 else rank

    return {
        "name": name,
        "kind": "slot2_supervised_oof",
        "pool": pool,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "top1": top1 / items if items else 0.0,
        "top2": top2 / items if items else 0.0,
        "top_max": topmax / items if items else 0.0,
        "pixel_top1": pixel1 / items if items else 0.0,
        "pixel_top2": pixel2 / items if items else 0.0,
        "top1_solved_keys": top1_solved,
        "top2_solved_keys": top2_solved,
        "topmax_solved_keys": topmax_solved,
        "correct_ranks": correct_ranks,
        "selected_sources": dict(selected_sources),
        "feature_count": len(feature_names),
    }


def _strip_large(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"top1_solved_keys", "top2_solved_keys", "topmax_solved_keys", "correct_ranks"}
    }


def _sort_methods(rows: list[dict[str, Any]], *, sort_by: str = "top2") -> list[dict[str, Any]]:
    if sort_by == "top1":
        key = lambda row: (
            row.get("top1_count", 0),
            row.get("top2_count", 0),
            row.get("top_max_count", 0),
            row.get("pixel_top1", 0.0),
            row.get("pixel_top2", 0.0),
        )
    elif sort_by == "pixel_top1":
        key = lambda row: (
            row.get("pixel_top1", 0.0),
            row.get("top1_count", 0),
            row.get("top2_count", 0),
            row.get("top_max_count", 0),
        )
    else:
        key = lambda row: (
            row.get("top2_count", 0),
            row.get("top1_count", 0),
            row.get("top_max_count", 0),
            row.get("pixel_top2", 0.0),
        )
    return sorted(
        rows,
        key=key,
        reverse=True,
    )


def _task_sort_key(task_key: str) -> tuple[int, str]:
    base, _idx = _base_task_key(task_key)
    head, sep, tail = base.rpartition("_")
    if sep and tail.isdigit():
        return int(tail), base
    return 10**9, base


def _candidate_brief(candidate: CandidateRow, correct: Grid | None = None) -> dict[str, Any]:
    features = candidate.features
    brief = {
        "source": candidate.source,
        "shape": list(_shape(candidate.grid)),
        "colors": list(_colors(candidate.grid)),
        "occurrence_count": features.get("occurrence_count", 0.0),
        "source_view_count": features.get("source_view_count", 0.0),
        "score": features.get("score", 0.0),
        "score_per_cell": features.get("score_per_cell", 0.0),
        "score_per_cell_rankpct": features.get("score_per_cell_rankpct", 0.0),
        "beam_logprob": features.get("beam_logprob", 0.0),
        "shape_color_count_share": features.get("shape_color_count_share", 0.0),
        "same_shape_top1_sim": features.get("same_shape_top1_sim", 0.0),
        "topk_weighted_sim": features.get("topk_weighted_sim", 0.0),
        "shape_prior": features.get("shape_prior", 0.0),
        "color_prior": features.get("color_prior", 0.0),
        "size_prior": features.get("size_prior", 0.0),
        "symbolic_rejections": list(candidate.symbolic_rejections),
        "is_consensus": bool(features.get("is_consensus", 0.0)),
        "consensus_agreement": features.get("consensus_agreement", 0.0),
        "consensus_group_size": features.get("consensus_group_size", 0.0),
    }
    if correct is not None:
        brief["pixel_accuracy"] = _pixel_accuracy(candidate.grid, correct)
        brief["exact"] = candidate.grid == correct
    return brief


def _recoverable_diagnostics(
    records: list[TaskRows],
    *,
    recoverable: list[str],
    occurrence: dict[str, Any],
    best: dict[str, Any],
    best_policy: dict[str, Any],
) -> list[dict[str, Any]]:
    by_key = {record.task_key: record for record in records}
    best_top2 = set(best.get("top2_solved_keys", []))
    out: list[dict[str, Any]] = []
    for task_key in recoverable:
        record = by_key.get(task_key)
        if record is None:
            continue
        selected_indices, _selected_grids = _select_attempts(record, best_policy)
        raw_order = _rank_indices(record.all_candidates, {"kind": "special", "pool": "raw"}, special="occurrence_first")
        correct_candidates = [candidate for candidate in record.all_candidates if candidate.grid == record.correct]
        out.append(
            {
                "task_key": task_key,
                "occurrence_rank": occurrence["correct_ranks"].get(task_key),
                "best_rank": best["correct_ranks"].get(task_key),
                "best_top2": task_key in best_top2,
                "best_selected": [
                    _candidate_brief(record.all_candidates[idx], record.correct) for idx in selected_indices[:2]
                ],
                "occurrence_top2": [
                    _candidate_brief(record.all_candidates[idx], record.correct) for idx in raw_order[:2]
                ],
                "correct_candidates": [_candidate_brief(candidate, record.correct) for candidate in correct_candidates[:5]],
            }
        )
    return out


def _correct_source_summary(records: list[TaskRows], task_keys: list[str]) -> dict[str, int]:
    by_key = {record.task_key: record for record in records}
    counts: Counter[str] = Counter()
    for task_key in task_keys:
        record = by_key.get(task_key)
        if record is None:
            continue
        sources = {
            candidate.source
            for candidate in record.all_candidates
            if candidate.grid == record.correct
        }
        if not sources:
            counts["missing"] += 1
            continue
        for source in sorted(sources):
            counts[source] += 1
    return dict(counts)


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "giotto_sidecar_reranker.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines: list[str] = [
        "# Giotto Sidecar Reranker Analysis",
        "",
        "Posthoc reranking over saved Giotto diagnostics. No candidates were regenerated.",
        "",
        "## Best Methods",
        "",
        "| Method | Kind | Pool | Top1 | Top2 | Top-Max | Pixel@1 | Pixel@2 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["best_methods"]:
        lines.append(
            f"| {row['name']} | {row.get('kind', '')} | {row.get('pool', '')} | "
            f"{row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top1']:.4f} | {row['pixel_top2']:.4f} |"
        )
    lines.extend(["", "## Baselines", ""])
    lines.extend(
        ["| Method | Top1 | Top2 | Top-Max | Pixel@1 | Pixel@2 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    )
    for row in payload["baselines"]:
        lines.append(
            f"| {row['name']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top1']:.4f} | {row['pixel_top2']:.4f} |"
        )
    lines.extend(["", "## Recoverable Gap", ""])
    lines.append(
        f"Baseline occurrence-first top-max-not-top2 count: "
        f"`{len(payload['baseline_recoverable_not_top2'])}`."
    )
    if payload["baseline_recoverable_not_top2"]:
        lines.append("")
        lines.append(", ".join(f"`{task}`" for task in payload["baseline_recoverable_not_top2"]))
    lines.extend(["", "## Best-Method Gap", ""])
    lines.append(
        f"Best method top-max-not-top2 count: "
        f"`{len(payload.get('best_recoverable_not_top2', []))}`."
    )
    if payload.get("best_recoverable_not_top2"):
        lines.append("")
        lines.append(", ".join(f"`{task}`" for task in payload["best_recoverable_not_top2"]))
    if payload.get("best_remaining_correct_source_summary"):
        source_text = ", ".join(
            f"`{source}`={count}"
            for source, count in sorted(payload["best_remaining_correct_source_summary"].items())
        )
        lines.append("")
        lines.append(f"Correct-candidate sources for the remaining best-method gap: {source_text}.")
    if payload.get("best_vs_occurrence"):
        top1_gains = payload["best_vs_occurrence"].get("top1_gains", [])
        top1_losses = payload["best_vs_occurrence"].get("top1_losses", [])
        gains = payload["best_vs_occurrence"].get("top2_gains", [])
        losses = payload["best_vs_occurrence"].get("top2_losses", [])
        lines.append("")
        lines.append(
            "Best method vs occurrence-first top1: "
            f"+{len(top1_gains)} gain(s), -{len(top1_losses)} loss(es)."
        )
        if top1_gains:
            lines.append(f"Top1 gains: {', '.join(f'`{task}`' for task in top1_gains)}.")
        if top1_losses:
            lines.append(f"Top1 losses: {', '.join(f'`{task}`' for task in top1_losses)}.")
        lines.append("")
        lines.append(
            "Best method vs occurrence-first top2: "
            f"+{len(gains)} gain(s), -{len(losses)} loss(es)."
        )
        if gains:
            lines.append(f"Gains: {', '.join(f'`{task}`' for task in gains)}.")
        if losses:
            lines.append(f"Losses: {', '.join(f'`{task}`' for task in losses)}.")
    lines.extend(["", "## Notes", ""])
    lines.append(
        "Consensus rows are synthesized only from candidate grids in each sidecar. "
        "They are marked separately as `consensus_new` or `consensus_existing`."
    )
    lines.append(
        "Supervised rows, if present, are grouped out-of-fold by task and should be treated "
        "as development evidence, not as a deployable hidden-set score by themselves."
    )
    lines.append(
        "Slot2-supervised rows keep occurrence-first fixed as attempt 1, then use grouped "
        "out-of-fold scores only to choose attempt 2."
    )
    if payload.get("recoverable_diagnostics"):
        lines.extend(["", "## Recoverable Diagnostics", ""])
        lines.append("| Task | Occ rank | Best rank | Best top2 | Correct occurrence | Correct score/cell pct |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: |")
        for row in payload["recoverable_diagnostics"]:
            correct = row.get("correct_candidates") or [{}]
            first_correct = correct[0] if correct else {}
            lines.append(
                f"| `{row['task_key']}` | {row.get('occurrence_rank')} | {row.get('best_rank')} | "
                f"{row.get('best_top2')} | {first_correct.get('occurrence_count', 0):.0f} | "
                f"{first_correct.get('score_per_cell_rankpct', 0):.3f} |"
            )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    values: list[int] = []
    for token in str(raw or "").replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    return tuple(values) or (4, 8, 16)


def _parse_str_tuple(raw: str) -> tuple[str, ...]:
    values = tuple(token.strip() for token in str(raw or "").replace(";", ",").split(",") if token.strip())
    return values or ("occurrence", "rank")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics_dir", type=Path)
    parser.add_argument("--solutions", type=Path, default=Path("data/arc-agi-1-5_eval_set_100_hard_solutions.json"))
    parser.add_argument("--challenges", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/giotto_sidecar_reranker"))
    parser.add_argument(
        "--symbolic-rules",
        default="fast_zero_violation",
        help=(
            "Symbolic rules for feature flags. The default skips expensive "
            "subgrid-containment checks; pass zero_violation for the full rule set."
        ),
    )
    parser.add_argument("--consensus-top-k", default="4,8,16")
    parser.add_argument("--consensus-weight-modes", default="occurrence,rank")
    parser.add_argument("--consensus-min-group-size", type=int, default=2)
    parser.add_argument("--supervised", choices=("none", "group5", "loo"), default="none")
    parser.add_argument("--slot2-supervised", choices=("none", "group5", "loo"), default="none")
    parser.add_argument(
        "--sort-by",
        choices=("top2", "top1", "pixel_top1"),
        default="top2",
        help="Primary metric for ordering best_methods and choosing the reported best method.",
    )
    parser.add_argument("--top-methods", type=int, default=20)
    parser.add_argument(
        "--fast-eval",
        action="store_true",
        help="Skip full correct-rank diagnostics while scanning policies.",
    )
    parser.add_argument(
        "--include-diversity-policies",
        action="store_true",
        help="Include slower slot2 diversity policies that compare each candidate to attempt 1.",
    )
    parser.add_argument(
        "--include-low-occurrence-policies",
        action="store_true",
        help="Include low-occurrence/high-score slot2 raw promotion policies.",
    )
    parser.add_argument(
        "--include-top1-policies",
        action="store_true",
        help="Include guarded slot1 promotion and top1-weighted policy probes.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Optional pickle cache for parsed sidecar rows. The cache is invalidated by input fingerprints.",
    )
    args = parser.parse_args()

    diagnostics_dir = args.diagnostics_dir
    if not diagnostics_dir.exists():
        raise SystemExit(f"Diagnostics directory not found: {diagnostics_dir}")
    solutions = json.loads(args.solutions.read_text())
    challenges = json.loads(args.challenges.read_text()) if args.challenges else None
    consensus_top_k = _parse_int_tuple(args.consensus_top_k)
    consensus_weight_modes = _parse_str_tuple(args.consensus_weight_modes)
    consensus_min_group_size = max(2, int(args.consensus_min_group_size))
    cache_meta = _records_cache_meta(
        diagnostics_dir=diagnostics_dir,
        solutions=args.solutions,
        challenges=args.challenges,
        symbolic_rules=args.symbolic_rules,
        consensus_top_k=consensus_top_k,
        consensus_weight_modes=consensus_weight_modes,
        consensus_min_group_size=consensus_min_group_size,
    )
    records = _load_records_cache(args.cache, cache_meta) if args.cache else None
    if records is not None:
        print(f"Loaded parsed sidecar rows from cache: {args.cache}", flush=True)
    else:
        records = _load_task_rows(
            diagnostics_dir,
            solutions=solutions,
            challenges=challenges,
            symbolic_rules=args.symbolic_rules,
            consensus_top_k=consensus_top_k,
            consensus_weight_modes=consensus_weight_modes,
            consensus_min_group_size=consensus_min_group_size,
        )
        if args.cache:
            _write_records_cache(args.cache, cache_meta, records)
            print(f"Wrote parsed sidecar row cache: {args.cache}", flush=True)
    if not records:
        raise SystemExit(f"No evaluable sidecars found in {diagnostics_dir}")

    policies = _policy_grid(
        include_diversity=args.include_diversity_policies,
        include_low_occurrence=args.include_low_occurrence_policies,
        include_top1=args.include_top1_policies,
    )
    include_ranks = not args.fast_eval
    policy_rows = [_evaluate_policy(records, policy, include_ranks=include_ranks) for policy in policies]
    if args.supervised != "none":
        policy_rows.extend(_evaluate_supervised(records, folds=args.supervised))
    if args.slot2_supervised != "none":
        policy_rows.extend(_evaluate_slot2_supervised(records, folds=args.slot2_supervised))
    sorted_rows = _sort_methods(policy_rows, sort_by=args.sort_by)
    baselines = [row for row in policy_rows if row["name"] in {"occurrence_first", "score_first", "beam_first"}]
    occurrence = next(row for row in policy_rows if row["name"] == "occurrence_first")
    recoverable = sorted(
        set(occurrence["topmax_solved_keys"]) - set(occurrence["top2_solved_keys"]),
        key=_task_sort_key,
    )
    best = sorted_rows[0]
    best_policy = next((policy for policy in policies if policy["name"] == best["name"]), {"name": best["name"]})
    best_recoverable = sorted(
        set(best["topmax_solved_keys"]) - set(best["top2_solved_keys"]),
        key=_task_sort_key,
    )
    payload = {
        "diagnostics_dir": str(diagnostics_dir),
        "diagnostic_tasks": len(records),
        "raw_candidate_count": sum(len(record.raw_candidates) for record in records),
        "candidate_count_with_consensus": sum(len(record.all_candidates) for record in records),
        "settings": {
            "solutions": str(args.solutions),
            "challenges": str(args.challenges) if args.challenges else None,
            "symbolic_rules": args.symbolic_rules,
            "consensus_top_k": list(consensus_top_k),
            "consensus_weight_modes": list(consensus_weight_modes),
            "consensus_min_group_size": consensus_min_group_size,
            "supervised": args.supervised,
            "slot2_supervised": args.slot2_supervised,
            "sort_by": args.sort_by,
            "fast_eval": args.fast_eval,
            "include_diversity_policies": args.include_diversity_policies,
            "include_low_occurrence_policies": args.include_low_occurrence_policies,
            "include_top1_policies": args.include_top1_policies,
            "cache": str(args.cache) if args.cache else None,
        },
        "best_methods": [_strip_large(row) for row in sorted_rows[: args.top_methods]],
        "baselines": [_strip_large(row) for row in _sort_methods(baselines, sort_by=args.sort_by)],
        "all_methods": [_strip_large(row) for row in sorted_rows],
        "best_method_top1_solved_keys": best["top1_solved_keys"],
        "best_method_top2_solved_keys": best["top2_solved_keys"],
        "best_method_topmax_solved_keys": best["topmax_solved_keys"],
        "baseline_recoverable_not_top2": recoverable,
        "best_recoverable_not_top2": best_recoverable,
        "best_remaining_correct_source_summary": _correct_source_summary(records, best_recoverable),
        "best_vs_occurrence": {
            "top1_gains": sorted(set(best["top1_solved_keys"]) - set(occurrence["top1_solved_keys"]), key=_task_sort_key),
            "top1_losses": sorted(set(occurrence["top1_solved_keys"]) - set(best["top1_solved_keys"]), key=_task_sort_key),
            "top2_gains": sorted(set(best["top2_solved_keys"]) - set(occurrence["top2_solved_keys"]), key=_task_sort_key),
            "top2_losses": sorted(set(occurrence["top2_solved_keys"]) - set(best["top2_solved_keys"]), key=_task_sort_key),
            "topmax_gains": sorted(
                set(best["topmax_solved_keys"]) - set(occurrence["topmax_solved_keys"]),
                key=_task_sort_key,
            ),
        },
        "recoverable_diagnostics": (
            []
            if args.fast_eval
            else _recoverable_diagnostics(
                records,
                recoverable=recoverable,
                occurrence=occurrence,
                best=best,
                best_policy=best_policy,
            )
        ),
    }
    _write_report(args.output_dir, payload)
    print(json.dumps(_strip_large(best), indent=2))
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
