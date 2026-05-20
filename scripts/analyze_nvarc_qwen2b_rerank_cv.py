#!/usr/bin/env python3
"""Cross-check symbolic/consensus reranking on saved NVARC Qwen 2B runs."""

from __future__ import annotations

import argparse
import bz2
import json
import math
import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.posthoc_codet5_likelihood_rerank import (  # noqa: E402
    SOFT_SYMBOLIC_WEIGHTS,
    _candidate_static_features,
    _single_item_task,
    _soft_symbolic_flags,
    _solution_for_task_key,
    _split_task_key,
    _strict_symbolic_rejections,
)
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402
from src.modules.symbolic_filters import symbolic_filter_rejections  # noqa: E402


DEFAULT_ROOT = Path("artifacts/arc15_hard_eval_set_100_hard_nvarc_qwen_experiments")
DEFAULT_OUTPUT = Path("reports/nvarc_qwen2b_rerank_cv")


@dataclass
class NvarcCandidate:
    grid: list[list[int]]
    samples: list[dict[str, Any]]
    first_seen: int
    votes: int = 0
    kgmon: float = 0.0
    full_probmul_3: float = 0.0
    beam_score_mean: float = 0.0
    aug_score_mean: float = 0.0
    rejected_by: list[str] = field(default_factory=list)
    strict_rejected_by: list[str] = field(default_factory=list)
    soft_flags: list[str] = field(default_factory=list)
    soft_penalty: float = 0.0
    static_features: dict[str, float] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)


def _load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _area(grid: list[list[int]]) -> int:
    h, w = _shape(grid)
    return h * w


def _colors_key(grid: list[list[int]]) -> tuple[int, ...]:
    return tuple(sorted({int(cell) for row in grid for cell in row}))


def _to_grid(value: Any) -> list[list[int]] | None:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not is_grid(value):
        return None
    return [[int(cell) for cell in row] for row in value]


def _score_kgmon(samples: list[dict[str, Any]]) -> float:
    aug_score = float(np.mean([np.mean(sample.get("score_aug") or [0.0]) for sample in samples]))
    return float(len(samples) - aug_score)


def _score_full_probmul_3(samples: list[dict[str, Any]], baseline: float = 3.0) -> float:
    inf_score = float(np.sum([baseline - float(sample.get("beam_score", 0.0)) for sample in samples]))
    aug_score = float(np.mean([np.sum([baseline - float(score) for score in sample.get("score_aug") or []]) for sample in samples]))
    return inf_score + aug_score


def _same_shape_pixel_similarity(a: list[list[int]], b: list[list[int]]) -> float:
    if _shape(a) != _shape(b):
        return 0.0
    area = _area(a)
    if area <= 0:
        return 0.0
    matches = 0
    for row_a, row_b in zip(a, b, strict=True):
        matches += sum(1 for cell_a, cell_b in zip(row_a, row_b, strict=True) if int(cell_a) == int(cell_b))
    return matches / area


def _task_keys_from_summary(summary: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for task_id in summary.get("task_ids") or []:
        keys.append(f"{task_id}_0")
    return keys


def _load_run_candidates(
    run_dir: Path,
    challenges: dict[str, Any],
    *,
    symbolic_rules: str,
) -> tuple[dict[str, list[NvarcCandidate]], dict[str, Any]]:
    summary = _load_json(run_dir / "summary.json")
    output_dir = run_dir / "inference_outputs"
    per_key_groups: dict[str, dict[tuple[tuple[int, ...], ...], NvarcCandidate]] = {}
    first_seen = 0

    if output_dir.exists():
        # Preserve filesystem order. The original notebook's tie behavior depends on os.listdir order.
        for file_name in os.listdir(output_dir):
            path = output_dir / file_name
            if not path.is_file():
                continue
            task_key = file_name.split(".")[0]
            try:
                with bz2.BZ2File(path, "rb") as f:
                    samples = pickle.load(f)
            except Exception:
                continue
            if not isinstance(samples, list):
                continue
            groups = per_key_groups.setdefault(task_key, {})
            for sample in samples:
                if not isinstance(sample, dict):
                    continue
                grid = _to_grid(sample.get("solution"))
                if grid is None:
                    continue
                key = _grid_key(grid)
                if key not in groups:
                    first_seen += 1
                    groups[key] = NvarcCandidate(grid=grid, samples=[], first_seen=first_seen)
                groups[key].samples.append(sample)

    per_key_candidates: dict[str, list[NvarcCandidate]] = {}
    task_keys = set(_task_keys_from_summary(summary)) | set(per_key_groups)
    for task_key in sorted(task_keys, key=lambda k: (int(k.split("_")[1]) if k.startswith("task_") and k.split("_")[1].isdigit() else 10**9, k)):
        task_id, item_index = _split_task_key(task_key)
        task = _single_item_task(challenges, task_id, item_index)
        candidates = list((per_key_groups.get(task_key) or {}).values())
        for cand in candidates:
            cand.votes = len(cand.samples)
            cand.kgmon = _score_kgmon(cand.samples)
            cand.full_probmul_3 = _score_full_probmul_3(cand.samples)
            cand.beam_score_mean = float(np.mean([float(sample.get("beam_score", 0.0)) for sample in cand.samples]))
            cand.aug_score_mean = float(np.mean([np.mean(sample.get("score_aug") or [0.0]) for sample in cand.samples]))
            cand.rejected_by = symbolic_filter_rejections(task, cand.grid, rules=symbolic_rules) if task is not None else ["missing_task"]
            cand.strict_rejected_by = _strict_symbolic_rejections(task, cand.grid, cand.rejected_by)
            cand.soft_flags = _soft_symbolic_flags(task, cand.grid)
            cand.soft_penalty = sum(SOFT_SYMBOLIC_WEIGHTS.get(flag, 1.0) for flag in cand.soft_flags)
            cand.static_features = _candidate_static_features(task, cand.grid)
        _add_pool_features(candidates)
        per_key_candidates[task_key] = candidates
    return per_key_candidates, summary


def _rank_pct(values: list[tuple[float, int]]) -> dict[int, float]:
    if not values:
        return {}
    ordered = sorted(values, key=lambda item: (item[0], item[1]))
    if len(ordered) == 1:
        return {ordered[0][1]: 0.0}
    out: dict[int, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        pct = ((i + j - 2) / 2.0) / (len(ordered) - 1)
        for _value, idx in ordered[i:j]:
            out[idx] = pct
        i = j
    return out


def _base_order(candidates: list[NvarcCandidate], score_name: str = "kgmon") -> list[NvarcCandidate]:
    if score_name == "full_probmul_3":
        return sorted(candidates, key=lambda cand: (-cand.full_probmul_3, cand.first_seen))
    if score_name == "vote":
        return sorted(candidates, key=lambda cand: (-cand.votes, cand.first_seen))
    return sorted(candidates, key=lambda cand: (-cand.kgmon, cand.first_seen))


def _add_pool_features(candidates: list[NvarcCandidate]) -> None:
    if not candidates:
        return
    total_votes = sum(max(1, cand.votes or len(cand.samples)) for cand in candidates) or 1
    n = len(candidates)
    denom = max(1, n - 1)

    shape_votes: Counter[tuple[int, int]] = Counter()
    area_votes: Counter[int] = Counter()
    color_votes: Counter[tuple[int, ...]] = Counter()
    shape_color_votes: Counter[tuple[tuple[int, int], tuple[int, ...]]] = Counter()
    for cand in candidates:
        votes = max(1, cand.votes or len(cand.samples))
        shape = _shape(cand.grid)
        colors = _colors_key(cand.grid)
        shape_votes[shape] += votes
        area_votes[_area(cand.grid)] += votes
        color_votes[colors] += votes
        shape_color_votes[(shape, colors)] += votes

    kgmon_rank = {id(cand): rank for rank, cand in enumerate(_base_order(candidates, "kgmon"), start=1)}
    full_rank = {id(cand): rank for rank, cand in enumerate(_base_order(candidates, "full_probmul_3"), start=1)}
    vote_rank = {id(cand): rank for rank, cand in enumerate(_base_order(candidates, "vote"), start=1)}
    top_neighbors = _base_order(candidates, "kgmon")[:16]
    top_neighbor_weight = sum(max(1, cand.votes) for cand in top_neighbors) or 1

    raw_rows: list[dict[str, float]] = []
    for cand in candidates:
        shape = _shape(cand.grid)
        colors = _colors_key(cand.grid)
        votes = max(1, cand.votes or len(cand.samples))
        weighted_sim = 0.0
        same_shape_weighted_sim = 0.0
        same_shape_weight = 0
        for neighbor in top_neighbors:
            neighbor_votes = max(1, neighbor.votes)
            sim = _same_shape_pixel_similarity(cand.grid, neighbor.grid)
            weighted_sim += neighbor_votes * sim
            if _shape(neighbor.grid) == shape:
                same_shape_weighted_sim += neighbor_votes * sim
                same_shape_weight += neighbor_votes
        row = {
            "kgmon_rank_pct": (kgmon_rank[id(cand)] - 1) / denom,
            "full_rank_pct": (full_rank[id(cand)] - 1) / denom,
            "vote_rank_pct": (vote_rank[id(cand)] - 1) / denom,
            "log_votes": math.log1p(votes),
            "vote_share": votes / total_votes,
            "shape_vote_share": shape_votes[shape] / total_votes,
            "area_vote_share": area_votes[_area(cand.grid)] / total_votes,
            "color_vote_share": color_votes[colors] / total_votes,
            "shape_color_vote_share": shape_color_votes[(shape, colors)] / total_votes,
            "topk_weighted_sim": weighted_sim / top_neighbor_weight,
            "topk_same_shape_weighted_sim": same_shape_weighted_sim / same_shape_weight if same_shape_weight else 0.0,
            "symbolic_rejected": float(bool(cand.rejected_by)),
            "strict_rejected": float(bool(cand.strict_rejected_by)),
            "soft_penalty": float(cand.soft_penalty),
            "soft_flag_count": float(len(cand.soft_flags)),
        }
        for flag in SOFT_SYMBOLIC_WEIGHTS:
            row[f"soft_flag_{flag}"] = float(flag in cand.soft_flags)
        for feature in (
            "shape_prior",
            "color_prior",
            "size_prior",
            "area_ratio_abs_log",
            "color_count_delta_abs",
            "new_color_count",
        ):
            row[feature] = float(cand.static_features.get(feature, 0.0))
        raw_rows.append(row)

    for feature in ("log_votes", "soft_penalty", "shape_prior", "color_prior", "size_prior"):
        pct = _rank_pct([(row[feature], idx) for idx, row in enumerate(raw_rows)])
        for idx, row in enumerate(raw_rows):
            row[f"{feature}_pct"] = pct[idx]

    for cand, row in zip(candidates, raw_rows, strict=True):
        cand.features = row


def _score(cand: NvarcCandidate, weights: dict[str, float]) -> float:
    return sum(float(weight) * cand.features.get(feature, 0.0) for feature, weight in weights.items())


def _task_vote_confidence(candidates: list[NvarcCandidate]) -> dict[str, float]:
    ranked = _base_order(candidates, "kgmon")
    if len(ranked) < 2:
        return {"ratio12": 999.0, "gap12": 999.0}
    return {
        "ratio12": max(1, ranked[0].votes) / max(1, ranked[1].votes),
        "gap12": float(ranked[0].votes - ranked[1].votes),
    }


def _rank_candidates(candidates: list[NvarcCandidate], method: str) -> list[NvarcCandidate]:
    symbolic = "symbolic" in method
    strict = "strict" in method
    pool = list(candidates)
    if strict:
        pool = [cand for cand in pool if not cand.strict_rejected_by]
    elif symbolic:
        pool = [cand for cand in pool if not cand.rejected_by]

    if "full_probmul_3" in method:
        return _base_order(pool, "full_probmul_3")
    if "vote_count" in method:
        return _base_order(pool, "vote")
    if "softfilter_" in method:
        flag = method.rsplit("softfilter_", 1)[1]
        pool = [cand for cand in pool if flag not in cand.soft_flags]
        return _base_order(pool, "kgmon")
    if "softflag_" in method:
        flag = method.rsplit("softflag_", 1)[1]
        weights = {"kgmon_rank_pct": -1.0, f"soft_flag_{flag}": -0.5}
    elif "soft" in method:
        weights = {"kgmon_rank_pct": -1.0, "soft_penalty_pct": -0.25}
    elif "shape_color_priors" in method:
        weights = {"kgmon_rank_pct": -1.0, "shape_color_vote_share": 1.0, "color_prior_pct": -0.25, "size_prior_pct": -0.25}
    elif "shape_color" in method:
        weights = {"kgmon_rank_pct": -1.0, "shape_color_vote_share": 0.5}
    elif "shape_consensus" in method:
        weights = {"kgmon_rank_pct": -1.0, "shape_vote_share": 0.5}
    elif "topk_similarity" in method:
        weights = {"kgmon_rank_pct": -1.0, "topk_weighted_sim": 0.5}
    else:
        return _base_order(pool, "kgmon")
    return sorted(pool, key=lambda cand: (-_score(cand, weights), cand.first_seen))


def _rank_slot2_diversity(candidates: list[NvarcCandidate], method: str) -> list[NvarcCandidate]:
    base_method = "symbolic_soft_kgmon" if "symbolic_soft" in method else "soft_kgmon"
    base = _rank_candidates(candidates, base_method)
    if len(base) <= 2:
        return base
    attempt_1 = base[0]
    rest = [cand for cand in base[1:] if cand is not attempt_1]
    chosen: NvarcCandidate | None = None
    if "diff_shape_color" in method:
        family = (_shape(attempt_1.grid), _colors_key(attempt_1.grid))
        chosen = next((cand for cand in rest if (_shape(cand.grid), _colors_key(cand.grid)) != family), None)
    elif "diff_shape" in method:
        shape = _shape(attempt_1.grid)
        chosen = next((cand for cand in rest if _shape(cand.grid) != shape), None)
    elif "diff_color" in method:
        colors = _colors_key(attempt_1.grid)
        chosen = next((cand for cand in rest if _colors_key(cand.grid) != colors), None)
    elif "pixel_diverse" in method:
        # Keep quality pressure by considering only the top local alternatives.
        window = rest[: min(12, len(rest))]
        chosen = max(
            window,
            key=lambda cand: (
                cand.features.get("kgmon_rank_pct", 1.0) * -1.0
                - 0.75 * _same_shape_pixel_similarity(attempt_1.grid, cand.grid),
                cand.kgmon,
                -cand.first_seen,
            ),
            default=None,
        )
    if chosen is None:
        chosen = rest[0]
    return [attempt_1, chosen] + [cand for cand in rest if cand is not chosen]


def _rank_conditional(candidates: list[NvarcCandidate], threshold: float) -> list[NvarcCandidate]:
    pool = [cand for cand in candidates if not cand.rejected_by]
    if _task_vote_confidence(candidates)["ratio12"] <= threshold:
        weights = {"kgmon_rank_pct": -1.0, "shape_vote_share": 0.5}
        return sorted(pool, key=lambda cand: (-_score(cand, weights), cand.first_seen))
    return _base_order(pool, "kgmon")


def _evaluate(
    per_key_candidates: dict[str, list[NvarcCandidate]],
    solutions: dict[str, Any],
    method: str,
    *,
    conditional_threshold: float | None = None,
) -> dict[str, Any]:
    items = 0
    top1 = 0
    top2 = 0
    topmax = 0
    pix1_total = 0.0
    pix2_total = 0.0
    top2_keys: list[str] = []
    topmax_keys: list[str] = []

    for task_key, candidates in per_key_candidates.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        if conditional_threshold is not None:
            ranked = _rank_conditional(candidates, conditional_threshold)
            pool = [cand for cand in candidates if not cand.rejected_by]
        elif method.startswith("slot2_"):
            ranked = _rank_slot2_diversity(candidates, method)
            pool = [cand for cand in candidates if not cand.rejected_by] if "symbolic" in method else candidates
        else:
            ranked = _rank_candidates(candidates, method)
            if "strict" in method:
                pool = [cand for cand in candidates if not cand.strict_rejected_by]
            elif "symbolic" in method:
                pool = [cand for cand in candidates if not cand.rejected_by]
            else:
                pool = candidates
        attempt_1 = ranked[0].grid if ranked else []
        attempt_2 = ranked[1].grid if len(ranked) > 1 else []
        is_top1 = attempt_1 == correct
        is_top2 = bool(is_top1) or attempt_2 == correct
        in_pool = any(cand.grid == correct for cand in pool)
        pix1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0)
        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        topmax += int(in_pool)
        pix1_total += pix1
        pix2_total += pix2
        if is_top2:
            top2_keys.append(task_key)
        if in_pool:
            topmax_keys.append(task_key)
    return {
        "method": method if conditional_threshold is None else f"conditional_shape_ratio_lte_{conditional_threshold:g}",
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1": pix1_total / items if items else 0.0,
        "pixel_top2": pix2_total / items if items else 0.0,
        "top2_solved_keys": top2_keys,
        "topmax_solved_keys": topmax_keys,
    }


def _removal_stats(per_key_candidates: dict[str, list[NvarcCandidate]], solutions: dict[str, Any]) -> dict[str, Any]:
    total = 0
    correct = 0
    rows = {
        "symbolic": {"removed": 0, "correct_removed": 0},
        "strict_symbolic": {"removed": 0, "correct_removed": 0},
        "soft_flagged": {"removed": 0, "correct_removed": 0},
    }
    for task_key, candidates in per_key_candidates.items():
        sol = _solution_for_task_key(solutions, task_key)
        for cand in candidates:
            is_correct = bool(sol is not None and cand.grid == sol)
            total += 1
            correct += int(is_correct)
            if cand.rejected_by:
                rows["symbolic"]["removed"] += 1
                rows["symbolic"]["correct_removed"] += int(is_correct)
            if cand.strict_rejected_by:
                rows["strict_symbolic"]["removed"] += 1
                rows["strict_symbolic"]["correct_removed"] += int(is_correct)
            if cand.soft_flags:
                rows["soft_flagged"]["removed"] += 1
                rows["soft_flagged"]["correct_removed"] += int(is_correct)
    wrong = total - correct
    for row in rows.values():
        row["wrong_removed"] = row["removed"] - row["correct_removed"]
        row["wrong_removed_pct"] = (row["wrong_removed"] / wrong) if wrong else 0.0
    return {"total_candidates": total, "correct_candidates": correct, "wrong_candidates": wrong, "selectors": rows}


def _discover_run_dirs(root: Path) -> list[Path]:
    return sorted(
        path / "run"
        for path in root.glob("exp*_cv50_2b*")
        if (path / "run" / "summary.json").exists() and (path / "run" / "inference_outputs").exists()
    )


def _method_names() -> list[str]:
    methods = [
        "kgmon",
        "symbolic_kgmon",
        "strict_symbolic_kgmon",
        "soft_kgmon",
        "symbolic_soft_kgmon",
        "full_probmul_3",
        "symbolic_full_probmul_3",
        "vote_count",
        "symbolic_vote_count",
        "symbolic_shape_consensus",
        "symbolic_shape_color",
        "symbolic_shape_color_priors",
        "symbolic_topk_similarity",
        "slot2_symbolic_soft_diff_shape",
        "slot2_symbolic_soft_diff_color",
        "slot2_symbolic_soft_diff_shape_color",
        "slot2_symbolic_soft_pixel_diverse",
    ]
    for flag in SOFT_SYMBOLIC_WEIGHTS:
        methods.append(f"softflag_{flag}")
        methods.append(f"symbolic_softflag_{flag}")
        methods.append(f"softfilter_{flag}")
        methods.append(f"symbolic_softfilter_{flag}")
    return methods


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    out: dict[str, dict[str, Any]] = {}
    for method, vals in by_method.items():
        items = sum(row["items"] for row in vals)
        out[method] = {
            "runs": len(vals),
            "items": items,
            "top1_count": sum(row["top1_count"] for row in vals),
            "top2_count": sum(row["top2_count"] for row in vals),
            "top_max_count": sum(row["top_max_count"] for row in vals),
            "pixel_top1": sum(row["pixel_top1"] * row["items"] for row in vals) / items if items else 0.0,
            "pixel_top2": sum(row["pixel_top2"] * row["items"] for row in vals) / items if items else 0.0,
        }
    return dict(sorted(out.items(), key=lambda item: (item[1]["top2_count"], item[1]["top1_count"], item[1]["pixel_top2"]), reverse=True))


def _loo_by_run(method_rows: list[dict[str, Any]]) -> dict[str, Any]:
    run_names = sorted({row["run"] for row in method_rows})
    methods = sorted({row["method"] for row in method_rows})
    row_by_pair = {(row["run"], row["method"]): row for row in method_rows}
    selected: Counter[str] = Counter()
    top1 = top2 = topmax = items = 0
    pix1 = pix2 = 0.0
    for holdout in run_names:
        best_method = None
        best_key = None
        for method in methods:
            train = [row_by_pair[(run, method)] for run in run_names if run != holdout and (run, method) in row_by_pair]
            if not train:
                continue
            train_items = sum(row["items"] for row in train)
            key = (
                sum(row["top2_count"] for row in train),
                sum(row["top1_count"] for row in train),
                sum(row["pixel_top2"] * row["items"] for row in train) / train_items if train_items else 0.0,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_method = method
        if best_method is None:
            continue
        row = row_by_pair[(holdout, best_method)]
        selected[best_method] += 1
        items += row["items"]
        top1 += row["top1_count"]
        top2 += row["top2_count"]
        topmax += row["top_max_count"]
        pix1 += row["pixel_top1"] * row["items"]
        pix2 += row["pixel_top2"] * row["items"]
    return {
        "runs": len(run_names),
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1": pix1 / items if items else 0.0,
        "pixel_top2": pix2 / items if items else 0.0,
        "selected_methods": dict(selected.most_common()),
    }


def _union_candidate_pools(
    run_pools: list[dict[str, list[NvarcCandidate]]],
    challenges: dict[str, Any],
    *,
    symbolic_rules: str,
) -> dict[str, list[NvarcCandidate]]:
    grouped: dict[str, dict[tuple[tuple[int, ...], ...], NvarcCandidate]] = {}
    first_seen = 0
    for pool in run_pools:
        for task_key, candidates in pool.items():
            task_group = grouped.setdefault(task_key, {})
            for cand in candidates:
                key = _grid_key(cand.grid)
                if key not in task_group:
                    first_seen += 1
                    task_group[key] = NvarcCandidate(grid=cand.grid, samples=[], first_seen=first_seen)
                task_group[key].samples.extend(cand.samples)

    out: dict[str, list[NvarcCandidate]] = {}
    for task_key, by_grid in grouped.items():
        task_id, item_index = _split_task_key(task_key)
        task = _single_item_task(challenges, task_id, item_index)
        candidates = list(by_grid.values())
        for cand in candidates:
            cand.votes = len(cand.samples)
            cand.kgmon = _score_kgmon(cand.samples)
            cand.full_probmul_3 = _score_full_probmul_3(cand.samples)
            cand.beam_score_mean = float(np.mean([float(sample.get("beam_score", 0.0)) for sample in cand.samples]))
            cand.aug_score_mean = float(np.mean([np.mean(sample.get("score_aug") or [0.0]) for sample in cand.samples]))
            cand.rejected_by = symbolic_filter_rejections(task, cand.grid, rules=symbolic_rules) if task is not None else ["missing_task"]
            cand.strict_rejected_by = _strict_symbolic_rejections(task, cand.grid, cand.rejected_by)
            cand.soft_flags = _soft_symbolic_flags(task, cand.grid)
            cand.soft_penalty = sum(SOFT_SYMBOLIC_WEIGHTS.get(flag, 1.0) for flag in cand.soft_flags)
            cand.static_features = _candidate_static_features(task, cand.grid)
        _add_pool_features(candidates)
        out[task_key] = candidates
    return out


def _evaluate_union(
    union_pool: dict[str, list[NvarcCandidate]],
    solutions: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    method_subset = [
        "kgmon",
        "symbolic_kgmon",
        "soft_kgmon",
        "symbolic_soft_kgmon",
        "full_probmul_3",
        "symbolic_full_probmul_3",
        "vote_count",
        "symbolic_vote_count",
        "symbolic_shape_consensus",
        "symbolic_shape_color",
        "slot2_symbolic_soft_diff_shape",
        "slot2_symbolic_soft_diff_color",
        "slot2_symbolic_soft_diff_shape_color",
        "slot2_symbolic_soft_pixel_diverse",
    ]
    rows = {method: _evaluate(union_pool, solutions, method) for method in method_subset}
    for threshold in (1.04, 1.06, 1.08, 1.10, 1.15, 1.20, 1.30, 1.50):
        row = _evaluate(union_pool, solutions, "conditional", conditional_threshold=threshold)
        rows[row["method"]] = row
    return dict(sorted(rows.items(), key=lambda item: (item[1]["top2_count"], item[1]["top1_count"], item[1]["pixel_top2"]), reverse=True))


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "nvarc_qwen2b_rerank_cv.json").write_text(json.dumps(payload, indent=2))
    lines: list[str] = []
    lines.append("# NVARC Qwen 2B Rerank Cross-Validation")
    lines.append("")
    lines.append("Saved-run candidate-pool analysis. No GPU generation was run.")
    lines.append("")
    lines.append("## Aggregate")
    lines.append("")
    lines.append("| Method | Runs | Top1 | Top2 | Top-max | Pixel top2 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for method, row in list(payload["aggregate"].items())[:30]:
        lines.append(
            f"| {method} | {row['runs']} | {row['top1_count']}/{row['items']} | "
            f"{row['top2_count']}/{row['items']} | {row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    lines.append("")
    loo = payload["leave_one_run_out"]
    lines.append("## Leave-One-Run-Out Selector")
    lines.append("")
    lines.append(
        f"Top1 {loo['top1_count']}/{loo['items']}, top2 {loo['top2_count']}/{loo['items']}, "
        f"top-max {loo['top_max_count']}/{loo['items']}, pixel top2 {loo['pixel_top2']:.4f}."
    )
    lines.append("")
    lines.append(f"Selected methods: `{loo['selected_methods']}`")
    lines.append("")
    if payload.get("union", {}).get("methods"):
        lines.append("## Cross-Run Union")
        lines.append("")
        lines.append("| Method | Top1 | Top2 | Top-max | Pixel top2 |")
        lines.append("|---|---:|---:|---:|---:|")
        for method, row in list(payload["union"]["methods"].items())[:15]:
            lines.append(
                f"| {method} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
                f"{row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} |"
            )
        rem = payload["union"].get("removal", {}).get("selectors", {}).get("symbolic")
        if rem:
            lines.append("")
            lines.append(
                f"Union symbolic filter removed {rem['wrong_removed']} wrong candidates "
                f"({rem['wrong_removed_pct']:.1%}) and {rem['correct_removed']} correct candidates."
            )
        lines.append("")
    lines.append("## Per Run")
    lines.append("")
    lines.append("| Run | Native score | Native kgmon | Best tested | Candidate count | Symbolic wrong removed | Correct removed |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for run in payload["runs"]:
        native = run["methods"]["kgmon"]
        best_name, best = next(iter(run["best_methods"].items()))
        rem = run["removal"]["selectors"]["symbolic"]
        lines.append(
            f"| {run['label']} | {run['summary_score']:.1f} | {native['top2_count']}/{native['items']} | "
            f"{best_name} {best['top2_count']}/{best['items']} | {run['removal']['total_candidates']} | "
            f"{rem['wrong_removed']} ({rem['wrong_removed_pct']:.1%}) | {rem['correct_removed']} |"
        )
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--run-dir", action="append", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    parser.add_argument("--conditional-thresholds", default="1.04,1.06,1.08,1.1,1.15,1.2,1.3,1.5")
    args = parser.parse_args()

    run_dirs = args.run_dir or _discover_run_dirs(args.root)
    if not run_dirs:
        raise SystemExit("No run dirs found.")

    all_method_rows: list[dict[str, Any]] = []
    run_payloads: list[dict[str, Any]] = []
    run_pools: list[dict[str, list[NvarcCandidate]]] = []
    first_challenges: dict[str, Any] | None = None
    first_solutions: dict[str, Any] | None = None
    for run_dir in run_dirs:
        summary = _load_json(run_dir / "summary.json")
        challenges = _load_json(Path(summary["data_path"]))
        solutions = _load_json(Path(summary["solutions_path"]))
        if first_challenges is None:
            first_challenges = challenges
            first_solutions = solutions
        candidates, summary = _load_run_candidates(run_dir, challenges, symbolic_rules=args.symbolic_rules)
        run_pools.append(candidates)
        run_name = run_dir.parent.name
        method_rows: dict[str, dict[str, Any]] = {}
        for method in _method_names():
            row = _evaluate(candidates, solutions, method)
            row["run"] = run_name
            method_rows[method] = row
            all_method_rows.append(row)
        for threshold in [float(item) for item in args.conditional_thresholds.split(",") if item.strip()]:
            row = _evaluate(candidates, solutions, "conditional", conditional_threshold=threshold)
            row["run"] = run_name
            method_rows[row["method"]] = row
            all_method_rows.append(row)
        best_methods = dict(
            sorted(
                method_rows.items(),
                key=lambda item: (item[1]["top2_count"], item[1]["top1_count"], item[1]["pixel_top2"]),
                reverse=True,
            )[:5]
        )
        run_payloads.append(
            {
                "label": run_name,
                "run_dir": str(run_dir),
                "summary_score": float(summary.get("score", 0.0)),
                "model_path": summary.get("model_path"),
                "train_aug_count": summary.get("train_aug_count"),
                "ttt_num_train_epochs": summary.get("ttt_num_train_epochs"),
                "methods": method_rows,
                "best_methods": best_methods,
                "removal": _removal_stats(candidates, solutions),
            }
        )
        best_name, best = next(iter(best_methods.items()))
        native = method_rows["kgmon"]
        print(
            f"{run_name}: native={native['top2_count']}/{native['items']} "
            f"best={best_name} {best['top2_count']}/{best['items']}"
        )

    union_pool: dict[str, list[NvarcCandidate]] = {}
    union_methods: dict[str, dict[str, Any]] = {}
    union_removal: dict[str, Any] = {}
    if first_challenges is not None and first_solutions is not None:
        union_pool = _union_candidate_pools(run_pools, first_challenges, symbolic_rules=args.symbolic_rules)
        union_methods = _evaluate_union(union_pool, first_solutions)
        union_removal = _removal_stats(union_pool, first_solutions)

    payload = {
        "inputs": {
            "root": str(args.root),
            "run_dirs": [str(path) for path in run_dirs],
            "symbolic_rules": args.symbolic_rules,
        },
        "aggregate": _aggregate(all_method_rows),
        "leave_one_run_out": _loo_by_run(all_method_rows),
        "union": {
            "methods": union_methods,
            "removal": union_removal,
        },
        "runs": run_payloads,
    }
    _write_report(args.output_dir, payload)
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
