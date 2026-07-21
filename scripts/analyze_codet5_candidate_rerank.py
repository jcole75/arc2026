#!/usr/bin/env python3
"""Explore post-hoc reranking features for a saved CodeT5 ARC candidate pool."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError:
    ExtraTreesClassifier = None
    ExtraTreesRegressor = None
    HistGradientBoostingRegressor = None
    RandomForestClassifier = None
    RandomForestRegressor = None
    LogisticRegression = None
    GroupKFold = None
    LeaveOneGroupOut = None
    StandardScaler = None
    make_pipeline = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if __name__ == "__main__":
    sys.modules.setdefault("scripts.analyze_codet5_candidate_rerank", sys.modules[__name__])

from scripts.posthoc_codet5_likelihood_rerank import (
    Candidate,
    _candidate_pool,
    _effective_votes,
    _load_json,
    _single_item_task,
    _solution_for_task_key,
    _split_task_key,
    _vote_key,
    _vote_rank_map,
)
from src.modules.grid_utils import is_grid
from src.modules.scoring import rowwise_pixel_accuracy


DEFAULT_POSTHOC_JSON = Path(
    "artifacts/arc15_hard_eval_set_100_hard_nvarc_qwen_experiments/"
    "hard100_codet5_small_saved_ttt_30k_b16_power220_candidate_search_posthoc.json"
)
DEFAULT_OUT_DIR = Path("reports/codet5_rerank_hard100")
DEFAULT_CACHE = DEFAULT_OUT_DIR / "candidate_table_cache.pkl"


@dataclass(frozen=True)
class RowRef:
    task_key: str
    cand_index: int


RowRef.__module__ = "scripts.analyze_codet5_candidate_rerank"


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _area(grid: list[list[int]]) -> int:
    h, w = _shape(grid)
    return h * w


def _colors_key(grid: list[list[int]]) -> tuple[int, ...]:
    return tuple(sorted({int(cell) for row in grid for cell in row}))


def _grid_tuple(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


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


def _rank_pct(values: list[tuple[float, int]]) -> dict[int, float]:
    """Return percentile ranks where 1.0 is highest and 0.0 is lowest."""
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
        pct = ((i + j - 1) / 2.0) / (len(ordered) - 1)
        for _value, idx in ordered[i:j]:
            out[idx] = pct
        i = j
    return out


def _load_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    run_log = args.run_log
    challenges = args.challenges
    solutions = args.solutions
    if args.posthoc_json and str(args.posthoc_json).strip().lower() not in {"", "none", "null"}:
        posthoc = _load_json(args.posthoc_json)
        run_log = run_log or Path(posthoc["run_log"])
        challenges = challenges or Path(posthoc["challenges"])
        solutions = solutions or Path(posthoc["solutions"])
    if run_log is None or challenges is None or solutions is None:
        raise SystemExit("Provide --posthoc-json or all of --run-log, --challenges, and --solutions.")
    return Path(run_log), Path(challenges), Path(solutions)


def _cache_meta(args: argparse.Namespace, run_log: Path, challenges: Path, solutions: Path) -> dict[str, Any]:
    return {
        "run_log": str(run_log.resolve()),
        "run_log_size": run_log.stat().st_size,
        "challenges": str(challenges.resolve()),
        "challenges_size": challenges.stat().st_size,
        "solutions": str(solutions.resolve()),
        "solutions_size": solutions.stat().st_size,
        "symbolic_rules": args.symbolic_rules,
        "top_similarity_k": args.top_similarity_k,
        "schema_version": 2,
    }


def _load_cache(path: Path, meta: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        payload = pickle.load(f)
    if payload.get("meta") != meta:
        return None
    return payload


def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def _reconstruct_candidates(
    run_log_path: Path,
    challenges_path: Path,
    solutions_path: Path,
    *,
    symbolic_rules: str,
) -> tuple[dict[str, list[Candidate]], dict[str, Any], dict[str, Any]]:
    run_log = _load_json(run_log_path)
    challenges = _load_json(challenges_path)
    solutions = _load_json(solutions_path)
    metadata_by_key = run_log["scoring_results"]["vote_metadata"]
    per_key_candidates: dict[str, list[Candidate]] = {}
    for task_key, metadata in metadata_by_key.items():
        task_id, item_index = _split_task_key(task_key)
        task = _single_item_task(challenges, task_id, item_index)
        per_key_candidates[task_key] = _candidate_pool(task, metadata, symbolic_rules)
    return per_key_candidates, challenges, solutions


def _pool_features(candidates: list[Candidate], *, top_similarity_k: int) -> list[dict[str, float]]:
    total_votes = sum(_effective_votes(cand) for cand in candidates) or 1
    top_votes = max((_effective_votes(cand) for cand in candidates), default=1)
    vote_rank = _vote_rank_map(candidates)
    vote_sorted = sorted(candidates, key=_vote_key)
    kgmon_sorted = sorted(candidates, key=lambda cand: (-float(getattr(cand, "kgmon", _effective_votes(cand))), cand.original_rank))
    full_prob_sorted = sorted(
        candidates,
        key=lambda cand: (-float(getattr(cand, "full_probmul_3", _effective_votes(cand))), cand.original_rank),
    )
    kgmon_rank = {id(cand): rank for rank, cand in enumerate(kgmon_sorted, start=1)}
    full_prob_rank = {id(cand): rank for rank, cand in enumerate(full_prob_sorted, start=1)}
    n = len(candidates)
    denom = max(1, n - 1)

    shape_votes: Counter[tuple[int, int]] = Counter()
    area_votes: Counter[int] = Counter()
    color_votes: Counter[tuple[int, ...]] = Counter()
    shape_color_votes: Counter[tuple[tuple[int, int], tuple[int, ...]]] = Counter()
    shape_counts: Counter[tuple[int, int]] = Counter()
    area_counts: Counter[int] = Counter()
    color_counts: Counter[tuple[int, ...]] = Counter()
    shape_color_counts: Counter[tuple[tuple[int, int], tuple[int, ...]]] = Counter()

    shapes: list[tuple[int, int]] = []
    areas: list[int] = []
    color_keys: list[tuple[int, ...]] = []
    for cand in candidates:
        shape = _shape(cand.grid)
        area = _area(cand.grid)
        colors = _colors_key(cand.grid)
        key = (shape, colors)
        votes = _effective_votes(cand)
        shapes.append(shape)
        areas.append(area)
        color_keys.append(colors)
        shape_votes[shape] += votes
        area_votes[area] += votes
        color_votes[colors] += votes
        shape_color_votes[key] += votes
        shape_counts[shape] += 1
        area_counts[area] += 1
        color_counts[colors] += 1
        shape_color_counts[key] += 1

    def group_rank(counter: Counter[Any]) -> dict[Any, int]:
        return {key: idx for idx, (key, _value) in enumerate(counter.most_common(), start=1)}

    shape_rank = group_rank(shape_votes)
    area_rank = group_rank(area_votes)
    color_rank = group_rank(color_votes)
    shape_color_rank = group_rank(shape_color_votes)
    top_shape = _shape(vote_sorted[0].grid) if vote_sorted else (0, 0)
    top_area = _area(vote_sorted[0].grid) if vote_sorted else 0
    top_colors = _colors_key(vote_sorted[0].grid) if vote_sorted else ()

    top_neighbors = vote_sorted[: max(1, top_similarity_k)]
    top_neighbor_weight = sum(_effective_votes(cand) for cand in top_neighbors) or 1
    top_same_shape_weight_by_shape: Counter[tuple[int, int]] = Counter()
    for cand in top_neighbors:
        top_same_shape_weight_by_shape[_shape(cand.grid)] += _effective_votes(cand)

    rows: list[dict[str, float]] = []
    for idx, cand in enumerate(candidates):
        shape = shapes[idx]
        area = areas[idx]
        colors = color_keys[idx]
        shape_color = (shape, colors)
        votes = _effective_votes(cand)
        static = cand.static_features

        sim_top1 = _same_shape_pixel_similarity(cand.grid, vote_sorted[0].grid) if vote_sorted else 0.0
        top_sim_weighted = 0.0
        same_shape_sim_weighted = 0.0
        same_shape_weight = top_same_shape_weight_by_shape.get(shape, 0) or 1
        for neighbor in top_neighbors:
            neighbor_votes = _effective_votes(neighbor)
            sim = _same_shape_pixel_similarity(cand.grid, neighbor.grid)
            top_sim_weighted += neighbor_votes * sim
            if _shape(neighbor.grid) == shape:
                same_shape_sim_weighted += neighbor_votes * sim

        rows.append(
            {
                "vote_rank_pct": (vote_rank[id(cand)] - 1) / denom,
                "kgmon_rank_pct": (kgmon_rank[id(cand)] - 1) / denom,
                "full_probmul_3_rank_pct": (full_prob_rank[id(cand)] - 1) / denom,
                "kgmon_score": float(getattr(cand, "kgmon", votes)),
                "full_probmul_3_score": float(getattr(cand, "full_probmul_3", votes)),
                "sample_count": float(len(getattr(cand, "samples", []) or [])),
                "first_seen_pct": (cand.original_rank - 1) / denom,
                "log_votes": math.log1p(votes),
                "vote_share": votes / total_votes,
                "vote_frac_top": votes / top_votes,
                "symbolic_rejected": float(bool(cand.rejected_by)),
                "strict_rejected": float(bool(cand.strict_rejected_by)),
                "symbolic_ok": float(not cand.rejected_by),
                "strict_symbolic_ok": float(not cand.strict_rejected_by),
                "soft_penalty": float(cand.soft_penalty),
                "soft_flag_count": float(len(cand.soft_flags)),
                "shape_vote_share": shape_votes[shape] / total_votes,
                "area_vote_share": area_votes[area] / total_votes,
                "color_vote_share": color_votes[colors] / total_votes,
                "shape_color_vote_share": shape_color_votes[shape_color] / total_votes,
                "shape_count_share": shape_counts[shape] / max(1, n),
                "area_count_share": area_counts[area] / max(1, n),
                "color_count_share": color_counts[colors] / max(1, n),
                "shape_color_count_share": shape_color_counts[shape_color] / max(1, n),
                "shape_rank_pct": (shape_rank[shape] - 1) / max(1, len(shape_rank) - 1),
                "area_rank_pct": (area_rank[area] - 1) / max(1, len(area_rank) - 1),
                "color_rank_pct": (color_rank[colors] - 1) / max(1, len(color_rank) - 1),
                "shape_color_rank_pct": (shape_color_rank[shape_color] - 1) / max(1, len(shape_color_rank) - 1),
                "is_top_shape": float(shape == top_shape),
                "is_top_area": float(area == top_area),
                "is_top_color_set": float(colors == top_colors),
                "same_shape_top1_sim": sim_top1,
                "topk_weighted_sim": top_sim_weighted / top_neighbor_weight,
                "topk_same_shape_weighted_sim": same_shape_sim_weighted / same_shape_weight,
                "shape_mismatch": float(static.get("shape_mismatch", 0.0)),
                "not_train_output_shape": float(static.get("not_train_output_shape", 0.0)),
                "not_train_output_area": float(static.get("not_train_output_area", 0.0)),
                "area_ratio_abs_log": float(static.get("area_ratio_abs_log", 0.0)),
                "color_count_delta_abs": float(static.get("color_count_delta_abs", 0.0)),
                "new_color_count": float(static.get("new_color_count", 0.0)),
                "height_prior_abs_log": float(static.get("height_prior_abs_log", 0.0)),
                "width_prior_abs_log": float(static.get("width_prior_abs_log", 0.0)),
                "area_prior_abs_log": float(static.get("area_prior_abs_log", 0.0)),
                "color_count_prior_abs_log": float(static.get("color_count_prior_abs_log", 0.0)),
                "shape_prior": float(static.get("shape_prior", 0.0)),
                "color_prior": float(static.get("color_prior", 0.0)),
                "size_prior": float(static.get("size_prior", 0.0)),
            }
        )

    # Percentile-normalized variants of heavy-tailed quantities are easier to combine by hand.
    for feature in (
        "log_votes",
        "kgmon_score",
        "full_probmul_3_score",
        "sample_count",
        "soft_penalty",
        "shape_prior",
        "color_prior",
        "size_prior",
        "area_ratio_abs_log",
        "color_count_delta_abs",
        "new_color_count",
    ):
        pct_by_idx = _rank_pct([(row[feature], idx) for idx, row in enumerate(rows)])
        for idx, row in enumerate(rows):
            row[f"{feature}_pct"] = pct_by_idx[idx]
    return rows


def _build_table(
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    *,
    top_similarity_k: int,
) -> tuple[list[RowRef], list[dict[str, float]], np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, list[int]], dict[str, int]]:
    refs: list[RowRef] = []
    row_dicts: list[dict[str, float]] = []
    labels: list[int] = []
    pixel_labels: list[float] = []
    groups: list[str] = []
    key_to_rows: dict[str, list[int]] = {}
    recoverable_rank: dict[str, int] = {}

    for task_key, candidates in per_key_candidates.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        rows = _pool_features(candidates, top_similarity_k=top_similarity_k)
        key_rows: list[int] = []
        for cand_index, (cand, features) in enumerate(zip(candidates, rows, strict=True)):
            row_idx = len(refs)
            refs.append(RowRef(task_key, cand_index))
            row_dicts.append(features)
            labels.append(int(cand.grid == correct))
            pixel_labels.append(rowwise_pixel_accuracy(cand.grid, correct))
            groups.append(task_key)
            key_rows.append(row_idx)
            if cand.grid == correct:
                recoverable_rank[task_key] = cand.original_rank
        key_to_rows[task_key] = key_rows

    feature_names = sorted(row_dicts[0]) if row_dicts else []
    x = np.asarray([[row.get(name, 0.0) for name in feature_names] for row in row_dicts], dtype=np.float32)
    y = np.asarray(labels, dtype=np.int8)
    y_pixel = np.asarray(pixel_labels, dtype=np.float32)
    return refs, row_dicts, x, y, y_pixel, feature_names, key_to_rows, recoverable_rank


def _candidate_sort_key(cand: Candidate) -> tuple[int, int]:
    return (_effective_votes(cand), -cand.original_rank)


def _evaluate_scores(
    name: str,
    scores: np.ndarray,
    refs: list[RowRef],
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    key_to_rows: dict[str, list[int]],
    *,
    allowed_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    top1 = 0
    top2 = 0
    topmax = 0
    pix1_total = 0.0
    pix2_total = 0.0
    items = 0
    top2_keys: list[str] = []
    topmax_keys: list[str] = []
    ranks: dict[str, int] = {}

    for task_key, row_indices in key_to_rows.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        candidates = per_key_candidates[task_key]
        scored: list[tuple[float, int, int, Candidate]] = []
        correct_best_rank: int | None = None
        for row_idx in row_indices:
            ref = refs[row_idx]
            cand = candidates[ref.cand_index]
            if allowed_mask is not None and not bool(allowed_mask[row_idx]):
                continue
            scored.append((float(scores[row_idx]), _effective_votes(cand), -cand.original_rank, cand))
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        for rank, (_score, _votes, _neg_rank, cand) in enumerate(scored, start=1):
            if cand.grid == correct:
                correct_best_rank = rank
                break
        attempt_1 = scored[0][3].grid if scored else []
        attempt_2 = scored[1][3].grid if len(scored) > 1 else []
        is_top1 = attempt_1 == correct
        is_top2 = bool(is_top1) or attempt_2 == correct
        in_pool = any(cand.grid == correct for _score, _votes, _neg_rank, cand in scored)
        pix1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0)
        top1 += int(is_top1)
        top2 += int(is_top2)
        topmax += int(in_pool)
        pix1_total += pix1
        pix2_total += pix2
        items += 1
        if is_top2:
            top2_keys.append(task_key)
        if in_pool:
            topmax_keys.append(task_key)
        if correct_best_rank is not None:
            ranks[task_key] = correct_best_rank

    return {
        "name": name,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "top1": top1 / items if items else 0.0,
        "top2": top2 / items if items else 0.0,
        "top_max": topmax / items if items else 0.0,
        "pixel_top1": pix1_total / items if items else 0.0,
        "pixel_top2": pix2_total / items if items else 0.0,
        "top2_solved_keys": top2_keys,
        "topmax_solved_keys": topmax_keys,
        "correct_ranks": ranks,
    }


def _score_from_weights(row_dicts: list[dict[str, float]], weights: dict[str, float]) -> np.ndarray:
    scores = np.zeros(len(row_dicts), dtype=np.float32)
    for feature, weight in weights.items():
        if not weight:
            continue
        scores += np.asarray([row.get(feature, 0.0) for row in row_dicts], dtype=np.float32) * float(weight)
    return scores


def _hand_weight_grid() -> list[dict[str, Any]]:
    feature_sets = [
        {},
        {"kgmon_rank_pct": -1.0, "vote_rank_pct": 1.0},
        {"kgmon_rank_pct": -1.0, "vote_rank_pct": 1.0, "soft_penalty_pct": -0.25},
        {"full_probmul_3_rank_pct": -1.0, "vote_rank_pct": 1.0},
        {"shape_vote_share": 0.5},
        {"shape_vote_share": 1.0},
        {"shape_color_vote_share": 0.5},
        {"shape_color_vote_share": 1.0},
        {"shape_vote_share": 0.5, "color_vote_share": 0.5},
        {"shape_vote_share": 0.75, "area_vote_share": 0.5, "color_vote_share": 0.5},
        {"shape_color_vote_share": 0.75, "topk_weighted_sim": 0.5},
        {"shape_color_vote_share": 0.75, "topk_same_shape_weighted_sim": 0.5},
        {"shape_vote_share": 0.5, "shape_color_vote_share": 0.5, "topk_weighted_sim": 0.5},
        {"is_top_shape": 0.25, "is_top_color_set": 0.25, "shape_color_vote_share": 0.75},
        {"shape_vote_share": 1.0, "color_vote_share": 0.5, "soft_penalty_pct": -0.25},
        {"shape_color_vote_share": 1.0, "soft_penalty_pct": -0.25, "shape_prior_pct": -0.25},
        {"shape_color_vote_share": 1.0, "color_prior_pct": -0.25, "size_prior_pct": -0.25},
    ]
    score_specs: list[dict[str, Any]] = []
    for idx, extra in enumerate(feature_sets):
        base = {
            "vote_rank_pct": -1.0,
        }
        base.update(extra)
        label = "hand_vote" if not extra else f"hand_{idx:02d}"
        for filter_name in ("none", "symbolic", "strict"):
            score_specs.append({"label": f"{label}_{filter_name}", "weights": dict(base), "filter": filter_name})
    return score_specs


def _filter_mask(row_dicts: list[dict[str, float]], filter_name: str) -> np.ndarray | None:
    if filter_name == "none":
        return None
    if filter_name == "symbolic":
        return np.asarray([row.get("symbolic_rejected", 0.0) < 0.5 for row in row_dicts], dtype=bool)
    if filter_name == "strict":
        return np.asarray([row.get("strict_rejected", 0.0) < 0.5 for row in row_dicts], dtype=bool)
    raise ValueError(f"Unknown filter: {filter_name}")


def _evaluate_hand_grid(
    refs: list[RowRef],
    row_dicts: list[dict[str, float]],
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    key_to_rows: dict[str, list[int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in _hand_weight_grid():
        scores = _score_from_weights(row_dicts, spec["weights"])
        metrics = _evaluate_scores(
            spec["label"],
            scores,
            refs,
            per_key_candidates,
            solutions,
            key_to_rows,
            allowed_mask=_filter_mask(row_dicts, spec["filter"]),
        )
        rows.append({**metrics, "weights": spec["weights"], "filter": spec["filter"], "kind": "hand"})
    return sorted(rows, key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)


def _task_vote_stats(per_key_candidates: dict[str, list[Candidate]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for task_key, candidates in per_key_candidates.items():
        ranked = sorted(candidates, key=_vote_key)
        votes = [_effective_votes(cand) for cand in ranked[:5]]
        while len(votes) < 5:
            votes.append(1)
        total = sum(_effective_votes(cand) for cand in candidates) or 1
        stats[task_key] = {
            "ratio12": votes[0] / max(1, votes[1]),
            "gap12": float(votes[0] - votes[1]),
            "top1_share": votes[0] / total,
            "top2_share": votes[1] / total,
        }
    return stats


def _evaluate_conditional_grid(
    refs: list[RowRef],
    row_dicts: list[dict[str, float]],
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    key_to_rows: dict[str, list[int]],
) -> list[dict[str, Any]]:
    base_scores = _score_from_weights(row_dicts, {"vote_rank_pct": -1.0})
    stats = _task_vote_stats(per_key_candidates)
    alternatives = [
        ("shape05", {"vote_rank_pct": -1.0, "shape_vote_share": 0.5}),
        ("shape075", {"vote_rank_pct": -1.0, "shape_vote_share": 0.75}),
        ("shape_color05", {"vote_rank_pct": -1.0, "shape_color_vote_share": 0.5}),
        ("shape_area025", {"vote_rank_pct": -1.0, "shape_vote_share": 0.25, "area_vote_share": 0.25}),
    ]
    conditions: list[tuple[str, Any]] = []
    for threshold in (1.04, 1.06, 1.08, 1.10, 1.15, 1.20, 1.30, 1.50):
        conditions.append((f"ratio12_lte_{threshold:g}".replace(".", "p"), lambda row, threshold=threshold: row["ratio12"] <= threshold))
    for threshold in (2, 4, 6, 8, 10, 15, 20):
        conditions.append((f"gap12_lte_{threshold}", lambda row, threshold=threshold: row["gap12"] <= threshold))

    rows: list[dict[str, Any]] = []
    symbolic_mask = _filter_mask(row_dicts, "symbolic")
    for alt_label, alt_weights in alternatives:
        alt_scores = _score_from_weights(row_dicts, alt_weights)
        for condition_label, condition in conditions:
            scores = base_scores.copy()
            chosen_tasks = 0
            for task_key, row_indices in key_to_rows.items():
                if condition(stats[task_key]):
                    scores[row_indices] = alt_scores[row_indices]
                    chosen_tasks += 1
            name = f"conditional_{alt_label}_{condition_label}"
            metrics = _evaluate_scores(
                name,
                scores,
                refs,
                per_key_candidates,
                solutions,
                key_to_rows,
                allowed_mask=symbolic_mask,
            )
            rows.append(
                {
                    **metrics,
                    "weights": alt_weights,
                    "kind": "conditional_hand",
                    "filter": "symbolic",
                    "condition": condition_label,
                    "chosen_tasks": chosen_tasks,
                }
            )
    return sorted(rows, key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)


def _model_specs() -> list[tuple[str, Any]]:
    if make_pipeline is None or StandardScaler is None or LogisticRegression is None:
        raise RuntimeError("scikit-learn is required for supervised candidate reranking")
    return [
        (
            "logreg_c0p2",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.2, class_weight="balanced", max_iter=2000, solver="lbfgs"),
            ),
        ),
        (
            "logreg_c1",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs"),
            ),
        ),
        (
            "extratrees",
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=123,
                n_jobs=-1,
            ),
        ),
        (
            "randomforest",
            RandomForestClassifier(
                n_estimators=240,
                max_depth=8,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=123,
                n_jobs=-1,
            ),
        ),
    ]


def _regressor_specs() -> list[tuple[str, Any]]:
    if HistGradientBoostingRegressor is None or ExtraTreesRegressor is None or RandomForestRegressor is None:
        raise RuntimeError("scikit-learn is required for supervised candidate reranking")
    return [
        (
            "pix_hgb",
            HistGradientBoostingRegressor(
                max_iter=220,
                learning_rate=0.06,
                max_leaf_nodes=31,
                l2_regularization=0.05,
                random_state=123,
            ),
        ),
        (
            "pix_extratrees",
            ExtraTreesRegressor(
                n_estimators=360,
                max_depth=10,
                min_samples_leaf=3,
                random_state=123,
                n_jobs=-1,
            ),
        ),
        (
            "pix_randomforest",
            RandomForestRegressor(
                n_estimators=260,
                max_depth=10,
                min_samples_leaf=3,
                random_state=123,
                n_jobs=-1,
            ),
        ),
    ]


def _supervised_oof_scores(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    model_name: str,
    model: Any,
    folds: str,
) -> np.ndarray:
    unique_groups = np.unique(groups)
    if folds == "loo":
        if LeaveOneGroupOut is None:
            raise RuntimeError("scikit-learn is required for supervised candidate reranking")
        splitter = LeaveOneGroupOut()
    else:
        if GroupKFold is None:
            raise RuntimeError("scikit-learn is required for supervised candidate reranking")
        n_splits = min(5, len(unique_groups))
        splitter = GroupKFold(n_splits=n_splits)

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
        scores[test_idx] = pred.astype(np.float32)
    return scores


def _supervised_oof_regression_scores(
    x: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    *,
    model: Any,
    folds: str,
) -> np.ndarray:
    unique_groups = np.unique(groups)
    if folds == "loo":
        if LeaveOneGroupOut is None:
            raise RuntimeError("scikit-learn is required for supervised candidate reranking")
        splitter = LeaveOneGroupOut()
    else:
        if GroupKFold is None:
            raise RuntimeError("scikit-learn is required for supervised candidate reranking")
        n_splits = min(5, len(unique_groups))
        splitter = GroupKFold(n_splits=n_splits)

    scores = np.full(len(target), -np.inf, dtype=np.float32)
    for train_idx, test_idx in splitter.split(x, target, groups):
        model.fit(x[train_idx], target[train_idx])
        scores[test_idx] = model.predict(x[test_idx]).astype(np.float32)
    return scores


def _evaluate_supervised(
    refs: list[RowRef],
    x: np.ndarray,
    y: np.ndarray,
    y_pixel: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
    row_dicts: list[dict[str, float]],
    per_key_candidates: dict[str, list[Candidate]],
    solutions: dict[str, Any],
    key_to_rows: dict[str, list[int]],
    *,
    folds: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    feature_mask = np.asarray([name not in {"symbolic_ok", "strict_symbolic_ok"} for name in feature_names], dtype=bool)
    x_model = x[:, feature_mask]
    for model_name, model in _model_specs():
        scores = _supervised_oof_scores(x_model, y, groups, model_name=model_name, model=model, folds=folds)
        for filter_name in ("none", "symbolic", "strict"):
            metrics = _evaluate_scores(
                f"{model_name}_{folds}_{filter_name}",
                scores,
                refs,
                per_key_candidates,
                solutions,
                key_to_rows,
                allowed_mask=_filter_mask(row_dicts, filter_name),
            )
            rows.append({**metrics, "kind": "supervised", "filter": filter_name, "folds": folds})
    for model_name, model in _regressor_specs():
        scores = _supervised_oof_regression_scores(x_model, y_pixel, groups, model=model, folds=folds)
        for filter_name in ("none", "symbolic", "strict"):
            metrics = _evaluate_scores(
                f"{model_name}_{folds}_{filter_name}",
                scores,
                refs,
                per_key_candidates,
                solutions,
                key_to_rows,
                allowed_mask=_filter_mask(row_dicts, filter_name),
            )
            rows.append({**metrics, "kind": "pixel_regression", "filter": filter_name, "folds": folds})
    return sorted(rows, key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)


def _targeted_diagnostics(
    baseline: dict[str, Any],
    best_rows: list[dict[str, Any]],
    row_dicts: list[dict[str, float]],
    refs: list[RowRef],
    per_key_candidates: dict[str, list[Candidate]],
    key_to_rows: dict[str, list[int]],
    solutions: dict[str, Any],
) -> list[dict[str, Any]]:
    baseline_top2 = set(baseline.get("top2_solved_keys", []))
    baseline_topmax = set(baseline.get("topmax_solved_keys", []))
    missed_recoverable = sorted(baseline_topmax - baseline_top2)
    best_by_name = {row["name"]: row for row in best_rows}
    diagnostics: list[dict[str, Any]] = []
    for task_key in missed_recoverable:
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        candidates = per_key_candidates[task_key]
        correct_ref: int | None = None
        for row_idx in key_to_rows[task_key]:
            cand = candidates[refs[row_idx].cand_index]
            if cand.grid == correct:
                correct_ref = row_idx
                break
        if correct_ref is None:
            continue
        cand = candidates[refs[correct_ref].cand_index]
        feature_row = row_dicts[correct_ref]
        method_ranks = {
            name: row["correct_ranks"].get(task_key)
            for name, row in best_by_name.items()
            if task_key in row.get("correct_ranks", {})
        }
        diagnostics.append(
            {
                "task_key": task_key,
                "vote_rank": baseline["correct_ranks"].get(task_key),
                "votes": cand.votes,
                "first_seen_rank": cand.original_rank,
                "method_ranks": method_ranks,
                "symbolic_rejected": bool(cand.rejected_by),
                "strict_rejected": bool(cand.strict_rejected_by),
                "soft_flags": cand.soft_flags,
                "selected_features": {
                    key: feature_row[key]
                    for key in (
                        "shape_vote_share",
                        "color_vote_share",
                        "shape_color_vote_share",
                        "topk_weighted_sim",
                        "topk_same_shape_weighted_sim",
                        "shape_prior",
                        "color_prior",
                        "size_prior",
                    )
                },
            }
        )
    return diagnostics


def _strip_large(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"correct_ranks", "top2_solved_keys", "topmax_solved_keys"}}


def _write_report(
    output_dir: Path,
    payload: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "candidate_rerank_analysis.json").write_text(json.dumps(payload, indent=2))

    lines: list[str] = []
    lines.append("# CodeT5 Candidate Rerank Analysis")
    lines.append("")
    lines.append("Saved candidate pool analysis with no new GPU generation.")
    lines.append("")
    lines.append("## Best Methods")
    lines.append("")
    lines.append("| Method | Kind | Filter | Top1 | Top2 | Top-max | Pixel top2 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in payload["best_methods"]:
        lines.append(
            f"| {row['name']} | {row.get('kind', '')} | {row.get('filter', '')} | "
            f"{row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    lines.append("")
    lines.append("## Baselines")
    lines.append("")
    lines.append("| Method | Top1 | Top2 | Top-max | Pixel top2 |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in payload["baselines"]:
        lines.append(
            f"| {row['name']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    lines.append("")
    lines.append("## Recoverable Baseline Misses")
    lines.append("")
    lines.append("| Task | Vote rank | Votes | Best tested ranks | Notable features |")
    lines.append("|---|---:|---:|---|---|")
    for row in payload["targeted_diagnostics"]:
        ranks = ", ".join(f"{name}:{rank}" for name, rank in row["method_ranks"].items() if rank is not None)
        features = row["selected_features"]
        lines.append(
            f"| {row['task_key']} | {row['vote_rank']} | {row['votes']} | {ranks or '-'} | "
            f"shape_color={features['shape_color_vote_share']:.3f}, "
            f"sim={features['topk_weighted_sim']:.3f}, prior={features['shape_prior']:.3f} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    for note in payload["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--posthoc-json", type=Path, default=DEFAULT_POSTHOC_JSON)
    parser.add_argument("--run-log", type=Path)
    parser.add_argument("--challenges", type=Path)
    parser.add_argument("--solutions", type=Path)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--top-similarity-k", type=int, default=16)
    parser.add_argument("--supervised-folds", choices=("5fold", "loo"), default="5fold")
    parser.add_argument("--skip-supervised", action="store_true")
    args = parser.parse_args()

    run_log_path, challenges_path, solutions_path = _load_paths(args)
    cache_meta = _cache_meta(args, run_log_path, challenges_path, solutions_path)
    cache_payload = None if args.refresh_cache else _load_cache(args.cache_path, cache_meta)
    cache_hit = cache_payload is not None
    if cache_payload is None:
        per_key_candidates, _challenges, solutions = _reconstruct_candidates(
            run_log_path,
            challenges_path,
            solutions_path,
            symbolic_rules=args.symbolic_rules,
        )
        refs, row_dicts, x, y, y_pixel, feature_names, key_to_rows, recoverable_rank = _build_table(
            per_key_candidates,
            solutions,
            top_similarity_k=args.top_similarity_k,
        )
        cache_payload = {
            "meta": cache_meta,
            "per_key_candidates": per_key_candidates,
            "solutions": solutions,
            "refs": refs,
            "row_dicts": row_dicts,
            "x": x,
            "y": y,
            "y_pixel": y_pixel,
            "feature_names": feature_names,
            "key_to_rows": key_to_rows,
            "recoverable_rank": recoverable_rank,
        }
        _write_cache(args.cache_path, cache_payload)
    else:
        per_key_candidates = cache_payload["per_key_candidates"]
        solutions = cache_payload["solutions"]
        refs = cache_payload["refs"]
        row_dicts = cache_payload["row_dicts"]
        x = cache_payload["x"]
        y = cache_payload["y"]
        y_pixel = cache_payload["y_pixel"]
        feature_names = cache_payload["feature_names"]
        key_to_rows = cache_payload["key_to_rows"]
        recoverable_rank = cache_payload["recoverable_rank"]
    groups = np.asarray([ref.task_key for ref in refs])

    vote_scores = _score_from_weights(row_dicts, {"vote_rank_pct": -1.0})
    baselines = [
        _evaluate_scores("vote", vote_scores, refs, per_key_candidates, solutions, key_to_rows),
        _evaluate_scores(
            "kgmon",
            _score_from_weights(row_dicts, {"kgmon_rank_pct": -1.0}),
            refs,
            per_key_candidates,
            solutions,
            key_to_rows,
        ),
        _evaluate_scores(
            "full_probmul_3",
            _score_from_weights(row_dicts, {"full_probmul_3_rank_pct": -1.0}),
            refs,
            per_key_candidates,
            solutions,
            key_to_rows,
        ),
        _evaluate_scores(
            "symbolic_vote",
            vote_scores,
            refs,
            per_key_candidates,
            solutions,
            key_to_rows,
            allowed_mask=_filter_mask(row_dicts, "symbolic"),
        ),
        _evaluate_scores(
            "strict_symbolic_vote",
            vote_scores,
            refs,
            per_key_candidates,
            solutions,
            key_to_rows,
            allowed_mask=_filter_mask(row_dicts, "strict"),
        ),
    ]

    hand_rows = _evaluate_hand_grid(refs, row_dicts, per_key_candidates, solutions, key_to_rows)
    conditional_rows = _evaluate_conditional_grid(refs, row_dicts, per_key_candidates, solutions, key_to_rows)
    supervised_rows: list[dict[str, Any]] = []
    if not args.skip_supervised:
        supervised_rows = _evaluate_supervised(
            refs,
            x,
            y,
            y_pixel,
            groups,
            feature_names,
            row_dicts,
            per_key_candidates,
            solutions,
            key_to_rows,
            folds=args.supervised_folds,
        )

    combined = sorted(
        hand_rows + conditional_rows + supervised_rows,
        key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]),
        reverse=True,
    )
    best_methods = combined[:12]
    diagnostics = _targeted_diagnostics(
        baselines[1],
        best_methods[:6],
        row_dicts,
        refs,
        per_key_candidates,
        key_to_rows,
        solutions,
    )

    payload = {
        "inputs": {
            "run_log": str(run_log_path),
            "challenges": str(challenges_path),
            "solutions": str(solutions_path),
            "symbolic_rules": args.symbolic_rules,
            "top_similarity_k": args.top_similarity_k,
            "supervised_folds": args.supervised_folds,
            "cache_path": str(args.cache_path),
            "used_cache": cache_hit,
        },
        "candidate_stats": {
            "tasks": len(key_to_rows),
            "candidates": len(refs),
            "positive_candidates": int(y.sum()),
            "recoverable_tasks": len(recoverable_rank),
        },
        "features": feature_names,
        "baselines": [_strip_large(row) for row in baselines],
        "best_methods": [_strip_large(row) for row in best_methods],
        "hand_top": [_strip_large(row) for row in hand_rows[:20]],
        "conditional_top": [_strip_large(row) for row in conditional_rows[:20]],
        "supervised_top": [_strip_large(row) for row in supervised_rows[:20]],
        "targeted_diagnostics": diagnostics,
        "notes": [
            "Supervised rows are out-of-fold by task group; no candidate from a held-out task is used to train its score.",
            "Conditional hand rows are exploratory global scans. Treat gains from a narrow threshold as hypotheses until validated on another candidate pool.",
            "The feature set intentionally excludes neural NLL so this can be rerun from saved candidate JSON without a GPU.",
            "Top-max is fixed by the candidate pool. Reranking can only move existing correct candidates into the first two slots.",
        ],
    }
    _write_report(args.output_dir, payload)

    for row in payload["best_methods"][:8]:
        print(
            f"{row['name']}: top1={row['top1_count']}/{row['items']} "
            f"top2={row['top2_count']}/{row['items']} pix2={row['pixel_top2']:.4f}"
        )
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
