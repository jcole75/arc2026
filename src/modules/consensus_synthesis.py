"""Consensus candidate synthesis for ARC submission attempts.

This module is intentionally solution-free. It only uses the model candidate
pool, candidate metadata, and per-pixel agreement to synthesize a second
attempt.
"""

from __future__ import annotations

import copy
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

try:
    from .grid_utils import is_grid, is_valid_prediction
except Exception:  # pragma: no cover - script-mode fallback
    from grid_utils import is_grid, is_valid_prediction  # type: ignore

try:
    from .path_utils import clean_model_basename
except Exception:
    from path_utils import clean_model_basename


KNOWN_MODEL_SOURCES = {"qwen", "codet5", "t5gemma", "giotto"}


@dataclass
class ConsensusCandidate:
    grid: list[list[int]]
    first_seen: int
    votes: int = 0
    selection_scores: list[float] = field(default_factory=list)
    qwen_selection_scores: list[float] = field(default_factory=list)
    codet5_selection_scores: list[float] = field(default_factory=list)
    qwen_selection_ranks: list[int] = field(default_factory=list)
    codet5_selection_ranks: list[int] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)
    effective_votes: int = 0
    source_labels: set[str] = field(default_factory=set)
    source_votes: Counter[str] = field(default_factory=Counter)
    metadata: list[dict[str, Any]] = field(default_factory=list)
    symbolic_rejected: bool = False
    q_rank_score: float = 0.0
    c_rank_score: float = 0.0


def _prediction_grid_and_metadata(pred_item: Any) -> tuple[Any, dict[str, Any] | None]:
    if isinstance(pred_item, dict) and "final_decoded_grid" in pred_item:
        metadata = pred_item.get("candidate_metadata")
        return pred_item["final_decoded_grid"], metadata if isinstance(metadata, dict) else None
    return pred_item, None


def _grid_key(grid: Any) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _metadata_grid_key(grid: Any) -> str:
    return json.dumps(grid, sort_keys=True, separators=(",", ":"))


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _same_shape_pixel_similarity(a: list[list[int]], b: list[list[int]]) -> float:
    if _shape(a) != _shape(b):
        return 0.0
    h, w = _shape(a)
    area = h * w
    if area <= 0:
        return 0.0
    matches = 0
    for row_a, row_b in zip(a, b, strict=True):
        matches += sum(1 for cell_a, cell_b in zip(row_a, row_b, strict=True) if int(cell_a) == int(cell_b))
    return matches / area


def _colors_key(grid: list[list[int]]) -> tuple[int, ...]:
    return tuple(sorted({int(cell) for row in grid for cell in row}))


def _coerce_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _infer_source(metadata: dict[str, Any] | None) -> str:
    if not isinstance(metadata, dict):
        return "unknown"

    # Try to get the model path from config using model_idx
    model_path = None
    try:
        model_idx = metadata.get("model_idx")
        if model_idx is not None:
            model_idx = int(model_idx)
            from . import config
            if 0 <= model_idx < len(config.MODEL_PATHS):
                model_path = config.MODEL_PATHS[model_idx]
    except Exception:
        pass

    parts: list[str] = []
    if model_path:
        parts.append(str(model_path).lower())
        parts.append(clean_model_basename(model_path).lower())

    for key in ("model_source", "source_model", "model_basename", "model_name", "source", "prompt"):
        value = metadata.get(key)
        if value is not None:
            parts.append(str(value).lower())

    text = " ".join(parts)
    if "t5gemma" in text or "t5-gemma" in text or "t5_gemma" in text:
        return "t5gemma"
    if "codet5" in text or "code-t5" in text:
        return "codet5"
    if "qwen" in text or "nvarc" in text:
        return "qwen"
    if "giotto" in text or "longt5" in text or "long-t5" in text:
        return "giotto"
    return "unknown"


def _build_candidates(predictions: list[Any]) -> list[ConsensusCandidate]:
    grouped: dict[tuple[tuple[int, ...], ...], ConsensusCandidate] = {}
    first_seen = 0
    for pred_item in predictions:
        grid, metadata = _prediction_grid_and_metadata(pred_item)
        if hasattr(grid, "tolist"):
            grid = grid.tolist()
        if not is_valid_prediction(grid):
            continue
        normalized = [[int(cell) for cell in row] for row in grid]
        key = _grid_key(normalized)
        if key not in grouped:
            first_seen += 1
            grouped[key] = ConsensusCandidate(grid=normalized, first_seen=first_seen)
        cand = grouped[key]
        cand.votes += 1
        source = _infer_source(metadata)
        cand.source_labels.add(source)
        cand.source_votes[source] += 1
        if isinstance(metadata, dict):
            cand.metadata.append(copy.deepcopy(metadata))
            score = _coerce_float(metadata.get("selection_score"))
            if score is not None:
                cand.selection_scores.append(score)
                if source == "qwen":
                    cand.qwen_selection_scores.append(score)
                elif source == "codet5":
                    cand.codet5_selection_scores.append(score)
            raw_rank = metadata.get("selection_rank")
            try:
                rank = int(raw_rank)
            except (TypeError, ValueError):
                rank = 0
            if rank > 0:
                if source == "qwen":
                    cand.qwen_selection_ranks.append(rank)
                elif source == "codet5":
                    cand.codet5_selection_ranks.append(rank)
            if bool(metadata.get("symbolic_rejected")):
                cand.symbolic_rejected = True
            samples = metadata.get("samples")
            if isinstance(samples, list):
                cand.samples.extend(copy.deepcopy([sample for sample in samples if isinstance(sample, dict)]))
            raw_votes = metadata.get("effective_votes")
            try:
                effective_votes = int(raw_votes)
            except (TypeError, ValueError):
                effective_votes = 0
            if effective_votes > 0:
                cand.effective_votes += effective_votes
    candidates = list(grouped.values())
    _assign_rank_scores(candidates)
    return candidates


def _candidate_score(cand: ConsensusCandidate, source: str | None = None) -> float:
    if source == "qwen" and cand.qwen_selection_ranks:
        return -float(min(cand.qwen_selection_ranks))
    if source == "codet5" and cand.codet5_selection_ranks:
        return -float(min(cand.codet5_selection_ranks))
    if source == "qwen" and cand.qwen_selection_scores:
        return max(cand.qwen_selection_scores)
    if source == "codet5" and cand.codet5_selection_scores:
        return max(cand.codet5_selection_scores)
    if cand.selection_scores:
        return max(cand.selection_scores)
    if cand.samples:
        return _kgmon_score(cand.samples)
    return float(cand.votes)


def _effective_votes(cand: ConsensusCandidate) -> int:
    return max(1, int(cand.votes), int(cand.effective_votes), len(cand.samples))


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
        pct = ((i + j - 1) / 2.0) / (len(ordered) - 1)
        for _value, idx in ordered[i:j]:
            out[idx] = pct
        i = j
    return out


def _kgmon_score(samples: list[dict[str, Any]]) -> float:
    if not samples:
        return 0.0
    aug_values: list[float] = []
    for sample in samples:
        scores = sample.get("score_aug") or []
        if scores:
            vals = [_coerce_float(score) for score in scores]
            vals = [score for score in vals if score is not None]
            if vals:
                aug_values.append(sum(vals) / len(vals))
                continue
        score = _coerce_float(sample.get("beam_score"))
        aug_values.append(score if score is not None else 0.0)
    aug_score = sum(aug_values) / len(aug_values) if aug_values else 0.0
    return float(len(samples)) - float(aug_score)


def _source_candidates(candidates: list[ConsensusCandidate], source: str) -> list[ConsensusCandidate]:
    if source in KNOWN_MODEL_SOURCES:
        explicit = [cand for cand in candidates if source in cand.source_labels and not cand.symbolic_rejected]
        if explicit:
            return explicit
        if any(cand.source_labels & KNOWN_MODEL_SOURCES for cand in candidates):
            return []
        return list(candidates)
    return list(candidates)


def _ranked_source_votes(candidates: list[ConsensusCandidate], source: str) -> list[ConsensusCandidate]:
    def source_rank(cand: ConsensusCandidate) -> int:
        ranks: list[int] = []
        for metadata in cand.metadata:
            if _infer_source(metadata) != source:
                continue
            try:
                rank = int(metadata.get("selection_rank", 0) or 0)
            except (TypeError, ValueError):
                rank = 0
            if rank > 0:
                ranks.append(rank)
        return min(ranks) if ranks else 10**9

    return sorted(
        _source_candidates(candidates, source),
        key=lambda cand: (
            source_rank(cand),
            -int(cand.source_votes.get(source, 0)),
            -_candidate_score(cand, source),
            cand.first_seen,
        ),
    )


def _assign_rank_scores(candidates: list[ConsensusCandidate]) -> None:
    for source, attr, rank_attr in (
        ("qwen", "q_rank_score", "qwen_selection_ranks"),
        ("codet5", "c_rank_score", "codet5_selection_ranks"),
    ):
        source_pool = _source_candidates(candidates, source)
        if any(getattr(cand, rank_attr) for cand in source_pool):
            ranked = sorted(
                source_pool,
                key=lambda cand: (
                    min(getattr(cand, rank_attr)) if getattr(cand, rank_attr) else 10**9,
                    cand.first_seen,
                ),
            )
        else:
            ranked = sorted(
                source_pool,
                key=lambda cand: (-_candidate_score(cand, source), cand.first_seen),
            )
        denom = max(1, len(ranked) - 1)
        for idx, cand in enumerate(ranked):
            setattr(cand, attr, 1.0 - idx / denom)


def _ranked_source(candidates: list[ConsensusCandidate], source: str) -> list[ConsensusCandidate]:
    source_pool = _source_candidates(candidates, source)
    attr = "q_rank_score" if source == "qwen" else "c_rank_score"
    return sorted(
        source_pool,
        key=lambda cand: (-float(getattr(cand, attr)), -_candidate_score(cand, source), cand.first_seen),
    )


def _quality_score(cand: ConsensusCandidate) -> float:
    return 2.0 * cand.q_rank_score + cand.c_rank_score


def _fusion_score(cand: ConsensusCandidate, settings: dict[str, Any]) -> float:
    return (
        float(settings.get("fusion_qwen_weight", 1.0)) * cand.q_rank_score
        + float(settings.get("fusion_codet5_weight", 1.0)) * cand.c_rank_score
        + float(settings.get("fusion_both_weight", 0.0)) * float("qwen" in cand.source_labels and "codet5" in cand.source_labels)
    )


def _rank_fusion_diverse(candidates: list[ConsensusCandidate], settings: dict[str, Any]) -> list[ConsensusCandidate]:
    pool = [cand for cand in candidates if not cand.symbolic_rejected]
    if not pool:
        pool = list(candidates)
    ranked = sorted(pool, key=lambda cand: (-_fusion_score(cand, settings), cand.first_seen))
    if len(ranked) <= 2:
        return ranked

    first = ranked[0]
    window_size = int(settings.get("fusion_diverse_window", 16) or 16)
    diversity_penalty = float(settings.get("fusion_diversity_penalty", 0.6))
    window = ranked[1 : min(len(ranked), max(2, window_size))]
    second = max(
        window,
        key=lambda cand: (
            _fusion_score(cand, settings) - diversity_penalty * _same_shape_pixel_similarity(first.grid, cand.grid),
            -cand.first_seen,
        ),
    )
    return [first, second] + [cand for cand in ranked[1:] if cand is not second]


def _weight(cand: ConsensusCandidate, mode: str) -> float:
    if mode == "votes":
        return float(max(1, cand.votes, cand.effective_votes, len(cand.samples)))
    if mode == "score":
        return max(0.01, _quality_score(cand) + 0.01)
    if mode == "flat":
        return 1.0
    return math.exp(3.0 * max(cand.q_rank_score, cand.c_rank_score))


def _consensus_candidates(
    ranked: list[ConsensusCandidate],
    *,
    top_k: int,
    mode: str,
    min_group_size: int,
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[ConsensusCandidate]] = defaultdict(list)
    for cand in ranked:
        if is_grid(cand.grid):
            groups[_shape(cand.grid)].append(cand)

    out: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for shape, group in groups.items():
        group = sorted(group, key=_quality_score, reverse=True)[:top_k]
        if len(group) < min_group_size:
            continue
        h, w = shape
        grid: list[list[int]] = []
        cell_agreement = 0.0
        for row_idx in range(h):
            row: list[int] = []
            for col_idx in range(w):
                counts: Counter[int] = Counter()
                for cand in group:
                    counts[int(cand.grid[row_idx][col_idx])] += _weight(cand, mode)
                total = sum(counts.values()) or 1.0
                color, weight = counts.most_common(1)[0]
                row.append(int(color))
                cell_agreement += float(weight) / float(total)
            grid.append(row)
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        weight_sum = sum(_weight(cand, mode) for cand in group)
        agreement = cell_agreement / max(1, h * w)
        out.append(
            {
                "grid": grid,
                "shape": list(shape),
                "group_size": len(group),
                "score": float(weight_sum * agreement / max(1, h * w)),
                "agreement": float(agreement),
            }
        )
    return sorted(out, key=lambda row: (row["score"], row["agreement"], row["group_size"]), reverse=True)


def _dedupe_grids(grids: list[list[list[int]]]) -> list[list[list[int]]]:
    out: list[list[list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for grid in grids:
        if not is_grid(grid):
            continue
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        out.append(grid)
    return out


def _sidecarrank_feature_rows(
    candidates: list[ConsensusCandidate],
    *,
    top_similarity_k: int,
) -> dict[int, dict[str, float]]:
    if not candidates:
        return {}

    vote_ranked = sorted(
        candidates,
        key=lambda cand: (-_effective_votes(cand), -_candidate_score(cand), cand.first_seen),
    )
    score_ranked = sorted(candidates, key=lambda cand: (-_candidate_score(cand), -_effective_votes(cand), cand.first_seen))
    vote_rank = {id(cand): rank for rank, cand in enumerate(vote_ranked, start=1)}
    score_rank = {id(cand): rank for rank, cand in enumerate(score_ranked, start=1)}
    n = len(candidates)
    denom = max(1, n - 1)
    total_votes = sum(_effective_votes(cand) for cand in candidates) or 1
    top_votes = max((_effective_votes(cand) for cand in candidates), default=1)

    shape_votes: Counter[tuple[int, int]] = Counter()
    area_votes: Counter[int] = Counter()
    color_votes: Counter[tuple[int, ...]] = Counter()
    shape_color_votes: Counter[tuple[tuple[int, int], tuple[int, ...]]] = Counter()
    shape_counts: Counter[tuple[int, int]] = Counter()
    area_counts: Counter[int] = Counter()
    color_counts: Counter[tuple[int, ...]] = Counter()
    shape_color_counts: Counter[tuple[tuple[int, int], tuple[int, ...]]] = Counter()

    for cand in candidates:
        shape = _shape(cand.grid)
        area = shape[0] * shape[1]
        colors = _colors_key(cand.grid)
        shape_color = (shape, colors)
        votes = _effective_votes(cand)
        shape_votes[shape] += votes
        area_votes[area] += votes
        color_votes[colors] += votes
        shape_color_votes[shape_color] += votes
        shape_counts[shape] += 1
        area_counts[area] += 1
        color_counts[colors] += 1
        shape_color_counts[shape_color] += 1

    def group_rank(counter: Counter[Any]) -> dict[Any, int]:
        return {key: idx for idx, (key, _value) in enumerate(counter.most_common(), start=1)}

    shape_rank = group_rank(shape_votes)
    area_rank = group_rank(area_votes)
    color_rank = group_rank(color_votes)
    shape_color_rank = group_rank(shape_color_votes)
    top_grid = vote_ranked[0].grid
    top_shape = _shape(top_grid)
    top_area = top_shape[0] * top_shape[1]
    top_colors = _colors_key(top_grid)

    top_neighbors = vote_ranked[: max(1, top_similarity_k)]
    top_neighbor_weight = sum(_effective_votes(cand) for cand in top_neighbors) or 1
    same_shape_weight_by_shape: Counter[tuple[int, int]] = Counter()
    for neighbor in top_neighbors:
        same_shape_weight_by_shape[_shape(neighbor.grid)] += _effective_votes(neighbor)

    rows: dict[int, dict[str, float]] = {}
    raw_rows: list[tuple[int, dict[str, float]]] = []
    for idx, cand in enumerate(candidates):
        shape = _shape(cand.grid)
        area = shape[0] * shape[1]
        colors = _colors_key(cand.grid)
        shape_color = (shape, colors)
        votes = _effective_votes(cand)
        score = _candidate_score(cand)
        sim_top1 = _same_shape_pixel_similarity(cand.grid, top_grid)
        top_sim_weighted = 0.0
        same_shape_sim_weighted = 0.0
        same_shape_weight = same_shape_weight_by_shape.get(shape, 0) or 1
        for neighbor in top_neighbors:
            neighbor_votes = _effective_votes(neighbor)
            sim = _same_shape_pixel_similarity(cand.grid, neighbor.grid)
            top_sim_weighted += neighbor_votes * sim
            if _shape(neighbor.grid) == shape:
                same_shape_sim_weighted += neighbor_votes * sim

        row = {
            "vote_rank_pct": (vote_rank[id(cand)] - 1) / denom,
            "likelihood_rank_pct": (score_rank[id(cand)] - 1) / denom,
            "first_seen_pct": (cand.first_seen - 1) / denom,
            "log_votes": math.log1p(votes),
            "vote_share": votes / total_votes,
            "vote_frac_top": votes / top_votes,
            "likelihood_score": float(score),
            "sample_count": float(len(cand.samples)),
            "symbolic_rejected": float(bool(cand.symbolic_rejected)),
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
        }
        raw_rows.append((idx, row))

    for feature in ("log_votes", "likelihood_score", "sample_count"):
        pct_by_idx = _rank_pct([(row[feature], idx) for idx, row in raw_rows])
        for idx, row in raw_rows:
            row[f"{feature}_pct"] = pct_by_idx[idx]
            rows[id(candidates[idx])] = row
    return rows


def _sidecarrank_weights(settings: dict[str, Any]) -> dict[str, float]:
    raw = settings.get("sidecarrank_weights")
    if isinstance(raw, dict):
        weights: dict[str, float] = {}
        for key, value in raw.items():
            parsed = _coerce_float(value)
            if parsed is not None and parsed:
                weights[str(key)] = parsed
        if weights:
            return weights

    mode = str(settings.get("sidecarrank_mode", "symbolic_vote") or "symbolic_vote").strip().lower()
    weights = {"vote_rank_pct": -1.0}
    if mode in {"feature_vote", "shape_vote"}:
        weights["shape_vote_share"] = 0.5
    elif mode in {"shape_area", "shape_area_vote"}:
        weights["shape_vote_share"] = 0.25
        weights["area_vote_share"] = 0.25
    elif mode in {"shape_color", "shape_color_vote"}:
        weights["shape_color_vote_share"] = 0.5
    elif mode in {"shape_area_sim", "shape_area_vote_sim"}:
        weights["shape_vote_share"] = 0.25
        weights["area_vote_share"] = 0.25
        weights["topk_same_shape_weighted_sim"] = 0.5
    elif mode in {"shape_color_sim", "feature_vote_sim"}:
        weights["shape_color_vote_share"] = 0.75
        weights["topk_same_shape_weighted_sim"] = 0.5
    return weights


def _sidecarrank_allowed(cand: ConsensusCandidate, settings: dict[str, Any]) -> bool:
    filter_mode = str(
        settings.get("sidecarrank_filter", settings.get("filter", "symbolic"))
        or "symbolic"
    ).strip().lower()
    if filter_mode in {"none", "off", "false", "0"}:
        return True
    if filter_mode in {"symbolic", "zero_violation", "hard"}:
        return not cand.symbolic_rejected
    return not cand.symbolic_rejected


def _synthesize_sidecarrank_attempts(
    candidates: list[ConsensusCandidate],
    settings: dict[str, Any],
    *,
    policy: str,
) -> tuple[list[list[list[int]]], dict[str, Any]]:
    top_similarity_k = int(settings.get("top_similarity_k", settings.get("sidecarrank_top_similarity_k", 16)) or 16)
    features_by_id = _sidecarrank_feature_rows(candidates, top_similarity_k=max(1, top_similarity_k))
    weights = _sidecarrank_weights(settings)
    source_counts: Counter[str] = Counter()
    for cand in candidates:
        labels = cand.source_labels or {"unknown"}
        for label in labels:
            source_counts[str(label)] += 1

    scored: list[tuple[float, int, float, int, ConsensusCandidate, dict[str, float], bool]] = []
    for cand in candidates:
        features = features_by_id.get(id(cand), {})
        score = sum(float(features.get(name, 0.0)) * float(weight) for name, weight in weights.items())
        allowed = _sidecarrank_allowed(cand, settings)
        scored.append((score, _effective_votes(cand), _candidate_score(cand), -cand.first_seen, cand, features, allowed))

    allowed_scored = [row for row in scored if row[6]]
    if not allowed_scored:
        allowed_scored = scored
    allowed_scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    ranked_grids = _dedupe_grids([copy.deepcopy(item[4].grid) for item in allowed_scored])
    if len(ranked_grids) < 2:
        fallback = _default_attempts(candidates)
        ranked_grids = _dedupe_grids(ranked_grids + fallback)

    rank_by_candidate_id = {id(item[4]): rank for rank, item in enumerate(allowed_scored, start=1)}
    max_feature_rows = int(settings.get("sidecarrank_feature_limit", settings.get("candidate_feature_limit", 0)) or 0)
    feature_items: list[dict[str, Any]] = []
    for _score, votes, likelihood, _neg_first_seen, cand, features, allowed in sorted(
        scored,
        key=lambda item: item[4].first_seen,
    ):
        if max_feature_rows > 0 and len(feature_items) >= max_feature_rows:
            break
        feature_items.append(
            {
                "candidate_index": cand.first_seen,
                "sidecarrank_rank": rank_by_candidate_id.get(id(cand)),
                "allowed": bool(allowed),
                "votes": int(cand.votes),
                "effective_votes": int(votes),
                "likelihood_score": float(likelihood),
                "symbolic_rejected": bool(cand.symbolic_rejected),
                "sources": sorted(str(label) for label in cand.source_labels),
                "score": float(_score),
                "features": copy.deepcopy(features),
            }
        )

    selected_source = "fallback"
    if ranked_grids:
        selected_source = "sidecarrank_airv"
    info = {
        "enabled": True,
        "policy": policy,
        "candidate_count": len(candidates),
        "source_counts": dict(source_counts),
        "slot1_source": "sidecarrank_airv",
        "slot2_source": selected_source,
        "sidecarrank_filter": str(settings.get("sidecarrank_filter", settings.get("filter", "symbolic"))),
        "sidecarrank_mode": str(settings.get("sidecarrank_mode", "symbolic_vote")),
        "sidecarrank_weights": dict(weights),
        "sidecarrank_top_similarity_k": top_similarity_k,
        "sidecarrank_feature_count": len(feature_items),
        "sidecarrank_candidate_features": feature_items,
    }
    return ranked_grids, info


def _default_attempts(candidates: list[ConsensusCandidate]) -> list[list[list[int]]]:
    ranked = sorted(candidates, key=lambda cand: (-cand.votes, cand.first_seen))
    return [copy.deepcopy(cand.grid) for cand in ranked]


def synthesize_consensus_attempts(
    predictions: list[Any],
    settings: dict[str, Any] | None = None,
) -> tuple[list[list[list[int]]], dict[str, Any]]:
    """Return ranked attempt grids with optional consensus attempt_2.

    The returned list is intended to be consumed by submission generation; the
    first two grids become attempt_1 and attempt_2.
    """
    settings = settings or {}
    candidates = _build_candidates(predictions)
    default_attempts = _default_attempts(candidates)
    if not candidates:
        return [], {"enabled": False, "reason": "no_candidates"}
    policy = str(settings.get("policy", "agreement_gate") or "agreement_gate").strip().lower()
    if policy in {"sidecarrank_airv", "sidecarrank-airv", "sidecarrank"}:
        return _synthesize_sidecarrank_attempts(candidates, settings, policy=policy)

    if policy in {
        "crossmodel_t5gemma_slot2",
        "crossmodel-t5gemma-slot2",
        "codet5_t5gemma_slot2",
    }:
        primary_source = str(settings.get("primary_source", "codet5") or "codet5").strip().lower()
        if primary_source not in KNOWN_MODEL_SOURCES:
            primary_source = "codet5"
        primary_ranked = _ranked_source_votes(candidates, primary_source)
        t5gemma_ranked = _ranked_source_votes(candidates, "t5gemma")
        slot1_grid = copy.deepcopy(primary_ranked[0].grid if primary_ranked else default_attempts[0])
        slot2_candidate = next((cand for cand in t5gemma_ranked if cand.grid != slot1_grid), None)
        ranked_grids = _dedupe_grids(
            [slot1_grid]
            + ([copy.deepcopy(slot2_candidate.grid)] if slot2_candidate is not None else [])
            + [copy.deepcopy(cand.grid) for cand in primary_ranked[1:]]
            + [copy.deepcopy(cand.grid) for cand in t5gemma_ranked]
            + default_attempts
        )
        return ranked_grids, {
            "enabled": True,
            "policy": policy,
            "candidate_count": len(candidates),
            "primary_source": primary_source,
            "primary_candidate_count": len(primary_ranked),
            "t5gemma_candidate_count": len(t5gemma_ranked),
            "source_counts": dict(
                Counter(label for cand in candidates for label in (cand.source_labels or {"unknown"}))
            ),
            "slot1_source": primary_source if primary_ranked else "fallback",
            "slot2_source": "t5gemma" if slot2_candidate is not None else "fallback",
        }

    if policy in {
        "qwen_giotto_slots",
        "qwen-giotto-slots",
        "source_balanced_qwen_giotto",
        "source-balanced-qwen-giotto",
        "qwen_giotto_agreement",
        "qwen-giotto-agreement",
    }:
        qwen_ranked = _ranked_source_votes(candidates, "qwen")
        giotto_ranked = _ranked_source_votes(candidates, "giotto")
        slot1_grid = copy.deepcopy(qwen_ranked[0].grid if qwen_ranked else default_attempts[0])

        # Qwen is materially stronger than Giotto on the saved hard100 runs, so
        # do not spend attempt_2 on an unrelated Giotto grid by default.  Use
        # Giotto as an independent reranker: promote its best distinct grid
        # only when the same exact grid is also present in Qwen's pool.  If no
        # source agreement exists, preserve Qwen's own second-ranked grid.
        # Giotto remains a useful final fallback when Qwen produced one or zero
        # valid distinct candidates.
        agreement_qwen_top_k = max(2, int(settings.get("qwen_giotto_agreement_qwen_top_k", 8) or 8))
        giotto_min_occurrence = max(
            0,
            int(settings.get("qwen_giotto_min_occurrence_count", 5) or 5),
        )
        qwen_agreement_candidates = {id(cand) for cand in qwen_ranked[:agreement_qwen_top_k]}

        def giotto_occurrence(cand: ConsensusCandidate) -> int:
            values: list[int] = []
            for metadata in cand.metadata:
                if _infer_source(metadata) != "giotto":
                    continue
                try:
                    values.append(int(metadata.get("giotto_occurrence_count", 0) or 0))
                except (TypeError, ValueError):
                    continue
            return max(values, default=0)

        qwen_slot2 = next((cand for cand in qwen_ranked[1:] if cand.grid != slot1_grid), None)
        agreed_slot2 = next(
            (
                cand
                for cand in giotto_ranked
                if cand.grid != slot1_grid
                and id(cand) in qwen_agreement_candidates
                and giotto_occurrence(cand) >= giotto_min_occurrence
            ),
            None,
        )
        giotto_fallback = next((cand for cand in giotto_ranked if cand.grid != slot1_grid), None)
        if agreed_slot2 is not None:
            slot2_candidate = agreed_slot2
            slot2_source = "qwen_giotto_agreement"
        elif qwen_slot2 is not None:
            slot2_candidate = qwen_slot2
            slot2_source = "qwen"
        else:
            slot2_candidate = giotto_fallback
            slot2_source = "giotto_fallback" if giotto_fallback is not None else "fallback"
        ranked_grids = _dedupe_grids(
            [slot1_grid]
            + ([copy.deepcopy(slot2_candidate.grid)] if slot2_candidate is not None else [])
            + [copy.deepcopy(cand.grid) for cand in qwen_ranked[1:]]
            + [copy.deepcopy(cand.grid) for cand in giotto_ranked]
            + default_attempts
        )
        return ranked_grids, {
            "enabled": True,
            "policy": policy,
            "candidate_count": len(candidates),
            "qwen_candidate_count": len(qwen_ranked),
            "giotto_candidate_count": len(giotto_ranked),
            "source_counts": dict(
                Counter(label for cand in candidates for label in (cand.source_labels or {"unknown"}))
            ),
            "slot1_source": "qwen" if qwen_ranked else "fallback",
            "slot2_source": slot2_source,
            "cross_source_agreement": agreed_slot2 is not None,
            "qwen_giotto_agreement_qwen_top_k": agreement_qwen_top_k,
            "qwen_giotto_min_occurrence_count": giotto_min_occurrence,
        }

    qwen_ranked = _ranked_source(candidates, "qwen")
    codet5_ranked = _ranked_source(candidates, "codet5")
    source_counts: Counter[str] = Counter()
    for cand in candidates:
        labels = cand.source_labels or {"unknown"}
        for label in labels:
            source_counts[str(label)] += 1
    slot1 = copy.deepcopy(qwen_ranked[0].grid if qwen_ranked else default_attempts[0])

    qwen_top_k = int(settings.get("qwen_top_k", 4) or 4)
    codet5_top_k = int(settings.get("codet5_top_k", 16) or 16)
    min_group_size = int(settings.get("min_group_size", 2) or 2)
    qwen_min_agreement = float(settings.get("qwen_min_agreement", 0.0))
    codet5_min_agreement = float(settings.get("codet5_min_agreement", 0.90))
    codet5_margin = float(settings.get("codet5_margin", -0.05))

    qwen_consensus = _consensus_candidates(
        qwen_ranked,
        top_k=qwen_top_k,
        mode=str(settings.get("qwen_weight_mode", "rank") or "rank"),
        min_group_size=min_group_size,
    )
    codet5_consensus = _consensus_candidates(
        codet5_ranked,
        top_k=codet5_top_k,
        mode=str(settings.get("codet5_weight_mode", "votes") or "votes"),
        min_group_size=min_group_size,
    )

    qwen_fallback = [copy.deepcopy(cand.grid) for cand in qwen_ranked[1:]]
    options: list[tuple[str, list[list[int]], float]] = []
    fusion_ranked = _rank_fusion_diverse(candidates, settings)

    if policy in {"qcons4v_fusion2div", "qwen_consensus_fusion2div", "qwen_consensus_then_fusion2div"}:
        if qwen_consensus and float(qwen_consensus[0]["agreement"]) >= qwen_min_agreement:
            options.append(("qwen_consensus", qwen_consensus[0]["grid"], float(qwen_consensus[0]["agreement"])))
        if len(fusion_ranked) > 1:
            options.append(("fusion2div", fusion_ranked[1].grid, _fusion_score(fusion_ranked[1], settings)))
        ranked_grids = [slot1] + [grid for _source, grid, _score in options] + qwen_fallback + default_attempts
    else:
        if qwen_consensus:
            options.append(("qwen_consensus", qwen_consensus[0]["grid"], float(qwen_consensus[0]["agreement"])))
        if codet5_consensus and float(codet5_consensus[0]["agreement"]) >= codet5_min_agreement:
            options.append(
                (
                    "codet5_consensus",
                    codet5_consensus[0]["grid"],
                    float(codet5_consensus[0]["agreement"]) + codet5_margin,
                )
            )
        options.sort(key=lambda item: item[2], reverse=True)
        ranked_grids = [slot1] + [grid for _source, grid, _score in options] + qwen_fallback + default_attempts
    ranked_grids = _dedupe_grids(ranked_grids)

    selected_source = "fallback"
    if len(ranked_grids) > 1:
        selected_source = next((source for source, grid, _score in options if grid == ranked_grids[1]), "fallback")
    info = {
        "enabled": True,
        "policy": policy,
        "candidate_count": len(candidates),
        "qwen_candidate_count": len(qwen_ranked),
        "codet5_candidate_count": len(codet5_ranked),
        "source_counts": dict(source_counts),
        "slot2_source": selected_source,
        "slot2_options": [
            {"source": source, "score": float(score)}
            for source, _grid, score in options
        ],
        "qwen_consensus_agreement": qwen_consensus[0]["agreement"] if qwen_consensus else None,
        "codet5_consensus_agreement": codet5_consensus[0]["agreement"] if codet5_consensus else None,
        "qwen_consensus_count": len(qwen_consensus),
        "codet5_consensus_count": len(codet5_consensus),
        "fusion_candidate_count": len(fusion_ranked),
    }
    return ranked_grids, info


def update_vote_metadata_with_consensus(
    vote_metadata: dict[str, Any],
    task_key: str,
    attempts: list[list[list[int]]],
    info: dict[str, Any],
) -> None:
    entry = vote_metadata.setdefault(task_key, {})
    entry["consensus_synthesis"] = copy.deepcopy(info)
    policy = str(info.get("policy") or "").strip().lower()
    if policy in {"sidecarrank_airv", "sidecarrank-airv", "sidecarrank"}:
        entry["sidecarrank"] = copy.deepcopy(info)
    if attempts:
        entry["consensus_attempts"] = attempts[:2]
        if policy in {"sidecarrank_airv", "sidecarrank-airv", "sidecarrank"}:
            entry["sidecarrank_attempts"] = attempts[:2]
        vote_counts = entry.setdefault("vote_counts", {})
        unique_grids = entry.setdefault("all_unique_grids", [])
        for grid in attempts:
            key = str(grid)
            vote_counts.setdefault(key, 1)
            if all(existing != grid for existing in unique_grids):
                unique_grids.append(grid)
        entry["unique_predictions"] = len(unique_grids)
        entry["total_predictions"] = max(int(entry.get("total_predictions", 0) or 0), len(unique_grids))
