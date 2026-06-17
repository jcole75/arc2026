#!/usr/bin/env python3
"""Explore slot-2 promotion policies over saved sidecar candidate pools."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import analyze_giotto_sidecar_reranker as rerank
from scripts.cross_validate_sidecar_top1 import _base_task_key, _grid_key


Grid = list[list[int]]


@dataclass
class Record:
    task_key: str
    challenge_id: str
    item_index: int
    weight: float
    correct: Grid
    grids: list[Grid]
    grid_keys: list[str]
    raw: list[dict[str, Any]]
    occurrence_order: np.ndarray
    occurrence_rank: np.ndarray
    is_correct: np.ndarray
    features: dict[str, np.ndarray]
    topmax: bool


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _colors(grid: Grid) -> tuple[int, ...]:
    return tuple(sorted({int(cell) for row in grid for cell in row}))


def _rank_pct_high(values: list[float]) -> list[float]:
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


def _entropy(values: list[Any]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = float(len(values))
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(p)
    max_entropy = math.log(len(counts)) if len(counts) > 1 else 1.0
    return entropy / max_entropy if max_entropy else 0.0


def _source_view_features(raw: dict[str, Any]) -> dict[str, float]:
    views = raw.get("source_views")
    if not isinstance(views, list) or not views:
        return {
            "transform_count": 0.0,
            "transform_entropy": 0.0,
            "demo_count": 0.0,
            "demo_entropy": 0.0,
            "color_perm_count": 0.0,
            "beam_rank0_share": 0.0,
            "beam_rank_mean": 99.0,
            "beam_rank_min": 99.0,
            "view_logprob_mean": 0.0,
            "view_logprob_std": 0.0,
            "view_logprob_max": 0.0,
        }
    transforms: list[str] = []
    demos: list[tuple[int, ...]] = []
    colors: list[str] = []
    ranks: list[float] = []
    logprobs: list[float] = []
    for view in views:
        if not isinstance(view, dict):
            continue
        transforms.append(str(view.get("transform_name") or ""))
        demo = view.get("demo_permutation")
        demos.append(tuple(int(x) for x in demo) if isinstance(demo, list) else ())
        color_inverse = view.get("color_inverse")
        colors.append(json.dumps(color_inverse, sort_keys=True) if isinstance(color_inverse, dict) else "")
        rank = _finite(view.get("beam_rank"), 99.0)
        ranks.append(rank)
        logprobs.append(_finite(view.get("beam_logprob"), 0.0))
    rank_arr = np.asarray(ranks or [99.0], dtype=np.float32)
    logprob_arr = np.asarray(logprobs or [0.0], dtype=np.float32)
    return {
        "transform_count": float(len(set(transforms))),
        "transform_entropy": _entropy(transforms),
        "demo_count": float(len(set(demos))),
        "demo_entropy": _entropy(demos),
        "color_perm_count": float(len(set(colors))),
        "beam_rank0_share": float(np.mean(rank_arr == 0.0)),
        "beam_rank_mean": float(np.mean(rank_arr)),
        "beam_rank_min": float(np.min(rank_arr)),
        "view_logprob_mean": float(np.mean(logprob_arr)),
        "view_logprob_std": float(np.std(logprob_arr)),
        "view_logprob_max": float(np.max(logprob_arr)),
    }


def _score_component_features(raw: dict[str, Any], area: int) -> dict[str, float]:
    values: list[float] = []
    for component in raw.get("score_components") or []:
        if isinstance(component, dict):
            value = _finite(component.get("loglikelihood"), float("nan"))
            if math.isfinite(value):
                values.append(value)
    if not values:
        score = _finite(raw.get("score"))
        values = [score]
    arr = np.asarray(values, dtype=np.float32)
    area = max(1, area)
    return {
        "score_component_min": float(np.min(arr)),
        "score_component_max": float(np.max(arr)),
        "score_component_mean": float(np.mean(arr)),
        "score_component_std": float(np.std(arr)),
        "score_component_range": float(np.max(arr) - np.min(arr)),
        "score_component_min_per_cell": float(np.min(arr) / area),
        "score_component_max_per_cell": float(np.max(arr) / area),
        "score_component_mean_per_cell": float(np.mean(arr) / area),
        "neg_score_component_std": -float(np.std(arr)),
        "neg_score_component_range": -float(np.max(arr) - np.min(arr)),
    }


def _candidate_features(raw: dict[str, Any], grid: Grid, *, first_seen: int) -> dict[str, float]:
    height, width = _shape(grid)
    area = max(1, height * width)
    score_stats = raw.get("score_stats") if isinstance(raw.get("score_stats"), dict) else {}
    beam_stats = raw.get("beam_logprob_stats") if isinstance(raw.get("beam_logprob_stats"), dict) else {}
    features = {
        "occurrence_count": _finite(raw.get("occurrence_count")),
        "log_occurrence": math.log1p(max(0.0, _finite(raw.get("occurrence_count")))),
        "source_view_count": _finite(raw.get("source_view_count"), _finite(raw.get("occurrence_count"))),
        "score": _finite(raw.get("score")),
        "score_per_cell": _finite(raw.get("score_per_cell")),
        "score_mean": _finite(score_stats.get("mean"), _finite(raw.get("score"))),
        "score_max": _finite(score_stats.get("max"), _finite(raw.get("score"))),
        "score_min": _finite(score_stats.get("min"), _finite(raw.get("score"))),
        "score_std": _finite(score_stats.get("std")),
        "score_mean_per_cell": _finite(score_stats.get("mean"), _finite(raw.get("score"))) / area,
        "score_max_per_cell": _finite(score_stats.get("max"), _finite(raw.get("score"))) / area,
        "score_min_per_cell": _finite(score_stats.get("min"), _finite(raw.get("score"))) / area,
        "neg_score_std": -_finite(score_stats.get("std")),
        "beam_logprob": _finite(raw.get("beam_logprob")),
        "beam_mean": _finite(beam_stats.get("mean"), _finite(raw.get("beam_logprob"))),
        "beam_max": _finite(beam_stats.get("max"), _finite(raw.get("beam_logprob"))),
        "beam_min": _finite(beam_stats.get("min"), _finite(raw.get("beam_logprob"))),
        "beam_std": _finite(beam_stats.get("std")),
        "neg_beam_std": -_finite(beam_stats.get("std")),
        "score_per_cell_rankpct": _finite(raw.get("score_per_cell_rankpct")),
        "beam_logprob_rankpct": _finite(raw.get("beam_logprob_rankpct")),
        "occurrence_count_rankpct": _finite(raw.get("occurrence_rankpct")),
        "same_shape_top1_sim": _finite(raw.get("same_shape_top1_similarity")),
        "shape_occurrence_fraction": _finite(raw.get("shape_occurrence_fraction")),
        "matches_test_input_shape": float(bool(raw.get("matches_test_input_shape"))),
        "matches_train_input_shape": float(bool(raw.get("matches_train_input_shape"))),
        "matches_train_output_shape": float(bool(raw.get("matches_train_output_shape"))),
        "matches_most_common_train_output_shape": float(bool(raw.get("matches_most_common_train_output_shape"))),
        "train_output_shape_count": _finite(raw.get("train_output_shape_count")),
        "cell_count": float(area),
        "neg_cell_count": -float(area),
        "color_count": float(len(_colors(grid))),
        "neg_color_count": -float(len(_colors(grid))),
        "neg_first_seen": -float(first_seen),
    }
    features.update(_score_component_features(raw, area))
    return features


def _load_records(
    diagnostics_dir: Path,
    solutions: dict[str, Any],
    *,
    source_view_max_occ_rank: int,
) -> list[Record]:
    records: list[Record] = []
    for path in sorted(diagnostics_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        task_key = str(payload.get("task_key") or path.stem)
        challenge_id, item_index = _base_task_key(task_key)
        outputs = solutions.get(challenge_id)
        if not isinstance(outputs, list) or item_index >= len(outputs):
            continue
        raw_pool = payload.get("candidate_pool") or payload.get("ranked_candidates") or []
        if not isinstance(raw_pool, list):
            continue
        correct = outputs[item_index]
        if not rerank._is_grid(correct):
            continue
        grids: list[Grid] = []
        raw_rows: list[dict[str, Any]] = []
        feature_rows: list[dict[str, float]] = []
        seen: set[str] = set()
        for first_seen, raw in enumerate(raw_pool):
            if not isinstance(raw, dict) or not rerank._is_grid(raw.get("grid")):
                continue
            grid = [[int(cell) for cell in row] for row in raw["grid"]]
            key = _grid_key(grid)
            if key in seen:
                continue
            seen.add(key)
            grids.append(grid)
            raw_rows.append(raw)
            feature_rows.append(_candidate_features(raw, grid, first_seen=first_seen))
        if not grids:
            continue
        occurrence_order = sorted(
            range(len(grids)),
            key=lambda idx: (
                feature_rows[idx]["occurrence_count"],
                feature_rows[idx]["score"],
                feature_rows[idx]["beam_logprob"],
                feature_rows[idx]["neg_first_seen"],
            ),
            reverse=True,
        )
        occurrence_rank = np.empty(len(grids), dtype=np.float32)
        for rank, idx in enumerate(occurrence_order, start=1):
            occurrence_rank[idx] = rank
        if source_view_max_occ_rank > 0:
            for idx in occurrence_order[:source_view_max_occ_rank]:
                feature_rows[idx].update(_source_view_features(raw_rows[idx]))
        shape_counts = Counter(_shape(grid) for grid in grids)
        color_counts = Counter(_colors(grid) for grid in grids)
        shape_color_counts = Counter((_shape(grid), _colors(grid)) for grid in grids)
        total_occ = sum(max(0.0, row["occurrence_count"]) for row in feature_rows) or 1.0
        for idx, row in enumerate(feature_rows):
            row["occurrence_share"] = max(0.0, row["occurrence_count"]) / total_occ
            row["shape_count_share"] = shape_counts[_shape(grids[idx])] / len(grids)
            row["color_set_count_share"] = color_counts[_colors(grids[idx])] / len(grids)
            row["shape_color_count_share"] = shape_color_counts[(_shape(grids[idx]), _colors(grids[idx]))] / len(grids)
        base_names = sorted({name for row in feature_rows for name in row})
        values_by_name: dict[str, list[float]] = {name: [row.get(name, 0.0) for row in feature_rows] for name in base_names}
        for name, values in list(values_by_name.items()):
            ranks = _rank_pct_high(values)
            for row, rank in zip(feature_rows, ranks, strict=True):
                row[f"{name}_rankpct"] = rank
        feature_names = sorted({name for row in feature_rows for name in row})
        features = {
            name: np.asarray([row.get(name, 0.0) for row in feature_rows], dtype=np.float32)
            for name in feature_names
        }
        records.append(
            Record(
                task_key=task_key,
                challenge_id=challenge_id,
                item_index=item_index,
                weight=1.0 / len(outputs),
                correct=correct,
                grids=grids,
                grid_keys=[_grid_key(grid) for grid in grids],
                raw=raw_rows,
                occurrence_order=np.asarray(occurrence_order, dtype=np.int32),
                occurrence_rank=occurrence_rank,
                is_correct=np.asarray([grid == correct for grid in grids], dtype=bool),
                features=features,
                topmax=any(grid == correct for grid in grids),
            )
        )
    return records


def _score(record: Record, weights: dict[str, float]) -> np.ndarray:
    values = np.zeros(len(record.grids), dtype=np.float32)
    for feature, weight in weights.items():
        values += float(weight) * record.features.get(feature, 0.0)
    return values


def _mask(record: Record, policy: dict[str, Any], exclude: set[int]) -> np.ndarray:
    mask = np.ones(len(record.grids), dtype=bool)
    for idx in exclude:
        if 0 <= idx < len(mask):
            mask[idx] = False
    max_rank = policy.get("max_occ_rank")
    if max_rank is not None:
        mask &= record.occurrence_rank <= float(max_rank)
    for feature, threshold in (policy.get("min_features") or {}).items():
        mask &= record.features.get(feature, 0.0) >= float(threshold)
    for feature, threshold in (policy.get("max_features") or {}).items():
        mask &= record.features.get(feature, 0.0) <= float(threshold)
    return mask


def _best_candidate(record: Record, policy: dict[str, Any], exclude: set[int]) -> tuple[int | None, np.ndarray]:
    mask = _mask(record, policy, exclude)
    if not bool(mask.any()):
        return None, np.asarray([], dtype=np.float32)
    scores = _score(record, policy.get("weights") or {}).copy()
    scores[~mask] = -np.inf
    idx = int(np.argmax(scores))
    if not math.isfinite(float(scores[idx])):
        return None, scores
    return idx, scores


def _select(record: Record, policy: dict[str, Any]) -> list[int]:
    occurrence = [int(idx) for idx in record.occurrence_order]
    if not occurrence:
        return []
    if policy["mode"] == "occurrence_first":
        order = occurrence
    elif policy["mode"] == "compound_slot2":
        first = occurrence[0]
        current = occurrence[1] if len(occurrence) > 1 else None
        f = record.features
        occ1 = float(f["occurrence_count"][first])
        occ2 = float(f["occurrence_count"][current]) if current is not None else 0.0
        ratio12 = occ1 / max(1.0, occ2)

        primary_policy = {
            "weights": policy.get("primary_weights") or {},
            "max_occ_rank": policy.get("primary_max_occ_rank"),
            "min_features": policy.get("primary_min_features") or {},
            "max_features": policy.get("primary_max_features") or {},
        }
        primary, _primary_scores = _best_candidate(record, primary_policy, {first})
        if primary is not None and ratio12 >= float(policy.get("primary_min_ratio12", 10**9)):
            current = primary

        if current is not None:
            slot1_share_values = f.get("shape_color_count_share")
            if slot1_share_values is None:
                slot1_share = current_share = 0.0
            else:
                slot1_share = float(slot1_share_values[first])
                current_share = float(slot1_share_values[current])
            can_shape_override = (
                slot1_share > 0.0
                and current_share <= slot1_share * float(policy.get("shape_override_max_current_share_ratio", 0.90))
            )
            if can_shape_override:
                override_policy = {
                    "weights": policy.get("override_weights") or {},
                    "max_occ_rank": policy.get("override_max_occ_rank"),
                    "min_features": policy.get("override_min_features") or {},
                    "max_features": policy.get("override_max_features") or {},
                }
                mask = _mask(record, override_policy, {first})
                shape_share = f.get("shape_color_count_share")
                if shape_share is not None:
                    mask &= shape_share >= slot1_share * float(policy.get("shape_override_min_candidate_share_ratio", 0.95))
                min_gain = float(policy.get("shape_override_min_spc_gain_vs_current", 0.0) or 0.0)
                if min_gain:
                    mask &= f["score_per_cell_rankpct"] - float(f["score_per_cell_rankpct"][current]) >= min_gain
                if not bool(mask.any()):
                    override = None
                else:
                    scores = _score(record, policy.get("override_weights") or {}).copy()
                    scores[~mask] = -np.inf
                    override = int(np.argmax(scores))
                    if not math.isfinite(float(scores[override])):
                        override = None
                if override is not None:
                    current = override
        order = [first]
        if current is not None:
            order.append(current)
        order.extend(occurrence)
    else:
        first = occurrence[0]
        current = occurrence[1] if len(occurrence) > 1 else None
        candidate, scores = _best_candidate(record, policy, {first})
        use_candidate = candidate is not None
        if policy["mode"] == "conditional_slot2" and candidate is not None and current is not None:
            f = record.features
            occ1 = float(f["occurrence_count"][first])
            occ2 = float(f["occurrence_count"][current])
            cand_occ = float(f["occurrence_count"][candidate])
            ratio12 = occ1 / max(1.0, occ2)
            current_score = float(scores[current]) if current < len(scores) and math.isfinite(float(scores[current])) else -np.inf
            candidate_score = float(scores[candidate])
            use_candidate = False
            if ratio12 >= float(policy.get("min_ratio12", 10**9)):
                use_candidate = True
            max_current_occ = policy.get("max_current_occurrence")
            if max_current_occ is not None and occ2 <= float(max_current_occ):
                use_candidate = True
            min_cand_current_ratio = float(policy.get("min_candidate_current_occ_ratio", 0.0) or 0.0)
            if min_cand_current_ratio and cand_occ < min_cand_current_ratio * max(1.0, occ2):
                use_candidate = False
            min_score_margin = float(policy.get("min_score_margin_vs_current", -10**9) or -10**9)
            if candidate_score - current_score < min_score_margin:
                use_candidate = False
        if use_candidate and candidate is not None:
            order = [first, candidate] + [idx for idx in occurrence if idx != candidate and idx != first]
        else:
            order = occurrence
    selected: list[int] = []
    seen: set[str] = set()
    for idx in order:
        key = record.grid_keys[idx]
        if key in seen:
            continue
        seen.add(key)
        selected.append(idx)
        if len(selected) >= 2:
            break
    return selected


def _pixel(pred: Grid | list[Any], correct: Grid) -> float:
    return rerank._pixel_accuracy(pred, correct)


def _evaluate(records: list[Record], policy: dict[str, Any], *, include_selected: bool = False) -> dict[str, Any]:
    top1 = top2 = topmax = 0.0
    top1_items = top2_items = topmax_items = 0
    pixel1 = pixel2 = 0.0
    selected_by_task: dict[str, list[int]] = {}
    for record in records:
        selected = _select(record, policy)
        if include_selected:
            selected_by_task[record.task_key] = selected
        match1 = bool(selected and record.is_correct[selected[0]])
        match2 = bool(match1 or (len(selected) > 1 and record.is_correct[selected[1]]))
        if match1:
            top1 += record.weight
            top1_items += 1
        if match2:
            top2 += record.weight
            top2_items += 1
        if record.topmax:
            topmax += record.weight
            topmax_items += 1
        pred1 = record.grids[selected[0]] if selected else []
        pred2 = record.grids[selected[1]] if len(selected) > 1 else []
        p1 = _pixel(pred1, record.correct)
        pixel1 += p1
        pixel2 += max(p1, _pixel(pred2, record.correct))
    items = len(records) or 1
    return {
        "name": policy["name"],
        "mode": policy["mode"],
        "policy": policy,
        "top1_points": top1,
        "top2_points": top2,
        "topmax_points": topmax,
        "top1_items": top1_items,
        "top2_items": top2_items,
        "topmax_items": topmax_items,
        "items": len(records),
        "pixel_top1": pixel1 / items,
        "pixel_top2": pixel2 / items,
        "selected_by_task": selected_by_task,
    }


def _policy_sort_key(row: dict[str, Any]) -> tuple[float, float, float, float, str]:
    return (
        float(row.get("top2_points", 0.0)),
        float(row.get("top1_points", 0.0)),
        float(row.get("pixel_top2", 0.0)),
        float(row.get("topmax_points", 0.0)),
        str(row.get("name", "")),
    )


def _policy_grid() -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = [{"name": "occurrence_first", "mode": "occurrence_first"}]
    weight_sets = [
        ("occ_spc_beam", {"occurrence_count_rankpct": 1.0, "score_per_cell_rankpct": 0.25, "beam_logprob_rankpct": 0.10}),
        ("occ_view_spc", {"occurrence_count_rankpct": 1.0, "source_view_count_rankpct": 0.20, "score_per_cell_rankpct": 0.10}),
        ("occ_transform_spc", {"occurrence_count_rankpct": 1.0, "transform_count_rankpct": 0.35, "score_per_cell_rankpct": 0.10}),
        ("occ_robust", {"occurrence_count_rankpct": 1.0, "score_component_mean_per_cell_rankpct": 0.20, "neg_score_component_std_rankpct": 0.10}),
        ("spc_occ_beam", {"score_per_cell_rankpct": 1.0, "occurrence_count_rankpct": 0.35, "beam_logprob_rankpct": 0.20}),
        ("beam_occ_spc", {"beam_logprob_rankpct": 1.0, "occurrence_count_rankpct": 0.35, "score_per_cell_rankpct": 0.15}),
        ("view_coverage", {"source_view_count_rankpct": 1.0, "transform_count_rankpct": 0.40, "occurrence_count_rankpct": 0.30}),
        ("transform_entropy", {"transform_count_rankpct": 0.70, "transform_entropy_rankpct": 0.35, "occurrence_count_rankpct": 0.40, "score_per_cell_rankpct": 0.10}),
        ("rank0_share", {"beam_rank0_share_rankpct": 0.80, "occurrence_count_rankpct": 0.45, "score_per_cell_rankpct": 0.10}),
        ("shape_color", {"occurrence_count_rankpct": 1.0, "shape_color_count_share_rankpct": 0.35, "score_per_cell_rankpct": 0.10}),
        ("score_max", {"score_component_max_per_cell_rankpct": 1.0, "occurrence_count_rankpct": 0.30, "beam_logprob_rankpct": 0.10}),
        ("score_mean", {"score_component_mean_per_cell_rankpct": 1.0, "occurrence_count_rankpct": 0.30, "beam_logprob_rankpct": 0.10}),
    ]
    max_ranks = [4, 8, 16, 30, 50, None]
    min_feature_sets = [
        {},
        {"score_per_cell_rankpct": 0.70},
        {"score_per_cell_rankpct": 0.85},
        {"score_per_cell_rankpct": 0.95},
        {"beam_logprob_rankpct": 0.90},
        {"beam_logprob_rankpct": 0.95},
        {"transform_count": 2.0},
        {"transform_count": 4.0},
        {"source_view_count": 8.0},
        {"source_view_count": 16.0},
        {"score_per_cell_rankpct": 0.85, "beam_logprob_rankpct": 0.90},
        {"score_per_cell_rankpct": 0.85, "transform_count": 2.0},
        {"beam_rank0_share": 0.25, "transform_count": 2.0},
    ]
    for label, weights in weight_sets:
        for max_rank in max_ranks:
            for gates in min_feature_sets:
                suffix = "_".join(f"{k}{v:g}" for k, v in gates.items()).replace(".", "p") or "nogate"
                policies.append(
                    {
                        "name": f"slot2_{label}_r{max_rank or 'all'}_{suffix}",
                        "mode": "slot2_weighted",
                        "weights": weights,
                        "max_occ_rank": max_rank,
                        "min_features": gates,
                    }
                )
                for ratio in (1.5, 2.0, 2.5, 3.0, 4.0):
                    policies.append(
                        {
                            "name": f"cond_{label}_r{max_rank or 'all'}_{suffix}_ratio{ratio:g}".replace(".", "p"),
                            "mode": "conditional_slot2",
                            "weights": weights,
                            "max_occ_rank": max_rank,
                            "min_features": gates,
                            "min_ratio12": ratio,
                        }
                    )
                for max_current in (8.0, 12.0, 20.0):
                    policies.append(
                        {
                            "name": f"weakcur_{label}_r{max_rank or 'all'}_{suffix}_cur{max_current:g}".replace(".", "p"),
                            "mode": "conditional_slot2",
                            "weights": weights,
                            "max_occ_rank": max_rank,
                            "min_features": gates,
                            "min_ratio12": 10**9,
                            "max_current_occurrence": max_current,
                            "min_score_margin_vs_current": 0.05,
                        }
                    )
    for primary_ratio in (2.0, 2.5, 3.0):
        for override_rank in (16, 30):
            for current_share_ratio in (0.70, 0.85, 0.95):
                for min_spc_gain in (0.20, 0.40, 0.60):
                    policies.append(
                        {
                            "name": (
                                f"compound_occspc_shapeshare_pr{primary_ratio:g}_or{override_rank:g}"
                                f"_curshare{current_share_ratio:g}_gain{min_spc_gain:g}"
                            ).replace(".", "p"),
                            "mode": "compound_slot2",
                            "primary_weights": {
                                "occurrence_count_rankpct": 1.0,
                                "score_per_cell_rankpct": 0.25,
                                "beam_logprob_rankpct": 0.10,
                            },
                            "primary_max_occ_rank": 30,
                            "primary_min_ratio12": primary_ratio,
                            "override_weights": {
                                "score_per_cell_rankpct": 1.0,
                                "occurrence_count_rankpct": 0.35,
                                "beam_logprob_rankpct": 0.20,
                            },
                            "override_max_occ_rank": override_rank,
                            "override_min_features": {"beam_logprob_rankpct": 0.90},
                            "shape_override_max_current_share_ratio": current_share_ratio,
                            "shape_override_min_candidate_share_ratio": 0.95,
                            "shape_override_min_spc_gain_vs_current": min_spc_gain,
                        }
                    )
    return policies


def _fold_for(task_id: str, folds: int) -> int:
    digest = hashlib.md5(task_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def _subset(records: list[Record], task_ids: set[str]) -> list[Record]:
    return [record for record in records if record.challenge_id in task_ids]


def _cross_validate(records: list[Record], policies: list[dict[str, Any]], *, folds: int) -> dict[str, Any]:
    task_ids = sorted({record.challenge_id for record in records})
    rows: list[dict[str, Any]] = []
    total = {"top1": 0.0, "top2": 0.0, "topmax": 0.0, "items": 0, "top1_items": 0, "top2_items": 0}
    pixel1 = pixel2 = 0.0
    for fold in range(folds):
        heldout = {task_id for task_id in task_ids if _fold_for(task_id, folds) == fold}
        train = set(task_ids) - heldout
        train_records = _subset(records, train)
        test_records = _subset(records, heldout)
        train_rows = [_evaluate(train_records, policy) for policy in policies]
        selected = max(train_rows, key=_policy_sort_key)
        policy = selected["policy"]
        test_row = _evaluate(test_records, policy)
        total["top1"] += test_row["top1_points"]
        total["top2"] += test_row["top2_points"]
        total["topmax"] += test_row["topmax_points"]
        total["items"] += test_row["items"]
        total["top1_items"] += test_row["top1_items"]
        total["top2_items"] += test_row["top2_items"]
        pixel1 += test_row["pixel_top1"] * test_row["items"]
        pixel2 += test_row["pixel_top2"] * test_row["items"]
        rows.append(
            {
                "fold": fold,
                "heldout_challenges": len(heldout),
                "heldout_items": len(test_records),
                "selected_policy": selected["name"],
                "train_top2_points": selected["top2_points"],
                "test_top1_points": test_row["top1_points"],
                "test_top2_points": test_row["top2_points"],
                "test_topmax_points": test_row["topmax_points"],
            }
        )
    items = max(1, int(total["items"]))
    return {
        "folds": rows,
        "aggregate": {
            "top1_points": total["top1"],
            "top2_points": total["top2"],
            "topmax_points": total["topmax"],
            "top1_items": total["top1_items"],
            "top2_items": total["top2_items"],
            "items": total["items"],
            "pixel_top1": pixel1 / items,
            "pixel_top2": pixel2 / items,
        },
    }


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"policy", "selected_by_task"}}


def _gains_losses(candidate: dict[str, Any], baseline: dict[str, Any], records: list[Record]) -> dict[str, list[str]]:
    by_key = {record.task_key: record for record in records}
    out = {"top2_gains": [], "top2_losses": []}
    for task_key, record in by_key.items():
        cand_sel = candidate["selected_by_task"].get(task_key, [])
        base_sel = baseline["selected_by_task"].get(task_key, [])
        cand_hit = any(record.is_correct[idx] for idx in cand_sel[:2])
        base_hit = any(record.is_correct[idx] for idx in base_sel[:2])
        if cand_hit and not base_hit:
            out["top2_gains"].append(task_key)
        elif base_hit and not cand_hit:
            out["top2_losses"].append(task_key)
    return out


def _recoverable_rows(records: list[Record], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    def feature_at(features: dict[str, np.ndarray], name: str, idx: int, default: float = 0.0) -> float:
        values = features.get(name)
        if values is None:
            return default
        return float(values[idx])

    for record in records:
        if not record.topmax:
            continue
        base_sel = baseline["selected_by_task"].get(record.task_key, [])
        if any(record.is_correct[idx] for idx in base_sel[:2]):
            continue
        correct_indices = np.flatnonzero(record.is_correct)
        if len(correct_indices) == 0:
            continue
        correct_idx = int(correct_indices[0])
        current_idx = base_sel[1] if len(base_sel) > 1 else None
        f = record.features
        row = {
            "task_key": record.task_key,
            "weight": record.weight,
            "occurrence_rank": int(record.occurrence_rank[correct_idx]),
            "occurrence_count": float(f["occurrence_count"][correct_idx]),
            "score_per_cell_rankpct": float(f["score_per_cell_rankpct"][correct_idx]),
            "beam_logprob_rankpct": float(f["beam_logprob_rankpct"][correct_idx]),
            "transform_count": feature_at(f, "transform_count", correct_idx),
            "source_view_count": float(f["source_view_count"][correct_idx]),
            "same_shape_top1_sim": float(f["same_shape_top1_sim"][correct_idx]),
        }
        if current_idx is not None:
            row.update(
                {
                    "current_occurrence_count": float(f["occurrence_count"][current_idx]),
                    "current_score_per_cell_rankpct": float(f["score_per_cell_rankpct"][current_idx]),
                    "current_beam_logprob_rankpct": float(f["beam_logprob_rankpct"][current_idx]),
                    "current_transform_count": feature_at(f, "transform_count", current_idx),
                    "current_source_view_count": float(f["source_view_count"][current_idx]),
                    "current_same_shape_top1_sim": float(f["same_shape_top1_sim"][current_idx]),
                }
            )
        rows.append(row)
    return sorted(rows, key=lambda row: (-row["weight"], row["occurrence_rank"], row["task_key"]))


def _write_summary(output_dir: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Sidecar Top2 Promotion Exploration",
        "",
        "Posthoc slot-2 policy search over saved raw sidecar candidates. No candidates regenerated.",
        "",
        "## Best Full-Set Rows",
        "",
        "| Policy | Top1 | Top2 | Top-Max | Items @2 | Pixel@2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["top_rows"]:
        lines.append(
            f"| {row['name']} | {row['top1_points']:.2f}/120 | {row['top2_points']:.2f}/120 | "
            f"{row['topmax_points']:.2f}/120 | {row['top2_items']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    base = payload["baseline"]
    best = payload["top_rows"][0]
    lines.extend(
        [
            "",
            "## Baseline",
            "",
            f"Occurrence-first top2 `{base['top2_points']:.2f}/120`, top-max `{base['topmax_points']:.2f}/120`, pixel@2 `{base['pixel_top2']:.4f}`.",
            f"Best explored full-set row top2 `{best['top2_points']:.2f}/120` (`{best['top2_points'] - base['top2_points']:+.2f}`), pixel@2 `{best['pixel_top2']:.4f}`.",
        ]
    )
    gl = payload["best_vs_baseline"]
    lines.append(f"Best vs occurrence top2 gains/losses: +{len(gl['top2_gains'])}, -{len(gl['top2_losses'])}.")
    if gl["top2_gains"]:
        lines.append(f"Gains: {', '.join(f'`{key}`' for key in gl['top2_gains'])}.")
    if gl["top2_losses"]:
        lines.append(f"Losses: {', '.join(f'`{key}`' for key in gl['top2_losses'])}.")
    if payload.get("cross_validation", {}).get("folds"):
        cv = payload["cross_validation"]["aggregate"]
        lines.extend(
            [
                "",
                "## 5-Fold Policy-Selection CV",
                "",
                f"OOF aggregate: top1 `{cv['top1_points']:.2f}/120`, top2 `{cv['top2_points']:.2f}/120`, top-max `{cv['topmax_points']:.2f}/120`, pixel@2 `{cv['pixel_top2']:.4f}`.",
                "",
                "| Fold | Heldout challenges | Heldout items | Selected policy | Test top2 | Test top-max |",
                "| ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for row in payload["cross_validation"]["folds"]:
            lines.append(
                f"| {row['fold']} | {row['heldout_challenges']} | {row['heldout_items']} | {row['selected_policy']} | "
                f"{row['test_top2_points']:.2f} | {row['test_topmax_points']:.2f} |"
            )
    lines.extend(["", "## Recoverable Misses", ""])
    lines.append(
        "| Task | Weight | Occ rank | Occ | SPC pct | Beam pct | Xforms | Current occ | Current SPC pct | Current xforms |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in payload["recoverable_rows"][:30]:
        lines.append(
            f"| `{row['task_key']}` | {row['weight']:.3f} | {row['occurrence_rank']} | "
            f"{row['occurrence_count']:.0f} | {row['score_per_cell_rankpct']:.3f} | "
            f"{row['beam_logprob_rankpct']:.3f} | {row['transform_count']:.0f} | "
            f"{row.get('current_occurrence_count', 0):.0f} | {row.get('current_score_per_cell_rankpct', 0):.3f} | "
            f"{row.get('current_transform_count', 0):.0f} |"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics_dir", type=Path)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--top-rows", type=int, default=40)
    parser.add_argument("--policy-regex", default=None)
    parser.add_argument(
        "--source-view-max-occ-rank",
        type=int,
        default=0,
        help="Parse expensive source_view summaries only for this many occurrence-ranked candidates per task.",
    )
    args = parser.parse_args()

    solutions = json.loads(args.solutions.read_text())
    records = _load_records(
        args.diagnostics_dir,
        solutions,
        source_view_max_occ_rank=max(0, int(args.source_view_max_occ_rank)),
    )
    policies = _policy_grid()
    if args.policy_regex:
        pattern = re.compile(args.policy_regex)
        policies = [policy for policy in policies if pattern.search(policy["name"])]
    if not policies:
        raise SystemExit("No policies selected")
    rows = [_evaluate(records, policy) for policy in policies]
    rows_sorted = sorted(rows, key=_policy_sort_key, reverse=True)
    top_detailed = [
        _evaluate(records, row["policy"], include_selected=(idx == 0))
        for idx, row in enumerate(rows_sorted[: args.top_rows])
    ]
    baseline_policy = next(policy for policy in policies if policy["name"] == "occurrence_first")
    baseline = _evaluate(records, baseline_policy, include_selected=True)
    cv = (
        _cross_validate(records, policies, folds=max(2, args.folds))
        if args.folds > 0
        else {"folds": [], "aggregate": {}}
    )
    payload = {
        "diagnostics_dir": str(args.diagnostics_dir),
        "solutions": str(args.solutions),
        "items": len(records),
        "policy_count": len(policies),
        "source_view_max_occ_rank": max(0, int(args.source_view_max_occ_rank)),
        "baseline": _strip(baseline),
        "top_rows": [_strip(row) for row in top_detailed],
        "best_vs_baseline": _gains_losses(top_detailed[0], baseline, records),
        "cross_validation": cv,
        "recoverable_rows": _recoverable_rows(records, baseline),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sidecar_top2_promotions.json").write_text(json.dumps(payload, indent=2) + "\n")
    _write_summary(args.output_dir, payload)
    print(f"Loaded {len(records)} items; evaluated {len(policies)} policies.")
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
