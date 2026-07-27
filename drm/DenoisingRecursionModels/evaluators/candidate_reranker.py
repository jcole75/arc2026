"""Feature-likelihood reranking for DRM candidate pools.

Expected prediction values are probabilities for one query, not raw logits.
The neural branch is evaluated once; deterministic candidate features are then
cheap to score on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from models.grid_features.arc_features import GridFeatureTargets, extract_features

_EPS = 1e-8


@dataclass
class Candidate:
    grid: np.ndarray
    generator_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoreConfig:
    hard_dimension_mass: float | None = 0.995
    generator_weight: float = 1.0
    family_weights: dict[str, float] = field(
        default_factory=lambda: {
            "dimensions": 2.0,
            "palette": 1.5,
            "color_mass": 0.6,
            "num_colors": 0.5,
            "same_size": 0.4,
            "change_mask": 1.8,
            "transition": 1.3,
            "projections": 0.8,
            "components_4": 1.0,
            "components_8": 0.5,
            "holes": 1.0,
            "component_areas": 0.6,
            "symmetry": 0.3,
            "repetition": 0.3,
        }
    )
    # Laplace-like scales for continuous errors. Tune on held-out task families.
    scales: dict[str, float] = field(
        default_factory=lambda: {
            "color_mass": 0.08,
            "transition": 0.03,
            "projections": 0.08,
            "component_areas": 0.06,
            "symmetry": 0.10,
        }
    )
    # Optional (mean, std) learned on held-out candidate pools.
    calibration: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass
class CandidateScore:
    total: float
    family_scores: dict[str, float]
    rejected_by_dimension_filter: bool = False


def _log_prob(prob: float) -> float:
    return float(np.log(np.clip(prob, _EPS, 1.0)))


def _bernoulli_mean_log_likelihood(probs: np.ndarray, target: np.ndarray) -> float:
    probs = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0 - _EPS)
    target = np.asarray(target, dtype=np.float64)
    return float(np.mean(target * np.log(probs) + (1.0 - target) * np.log(1.0 - probs)))


def _categorical_mean_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    flat_probs = probs.reshape(-1, probs.shape[-1])
    flat_labels = labels.reshape(-1)
    chosen = flat_probs[np.arange(flat_labels.size), flat_labels]
    return float(np.mean(np.log(np.clip(chosen, _EPS, 1.0))))


def allowed_dimension_pairs(
    height_probs: np.ndarray, width_probs: np.ndarray, cumulative_mass: float
) -> set[tuple[int, int]]:
    """Smallest joint-probability set whose mass reaches `cumulative_mass`."""
    joint = np.outer(height_probs, width_probs)
    order = np.argsort(joint.ravel())[::-1]
    selected: set[tuple[int, int]] = set()
    mass = 0.0
    for index in order:
        r, c = np.unravel_index(index, joint.shape)
        selected.add((int(r + 1), int(c + 1)))
        mass += float(joint[r, c])
        if mass >= cumulative_mass:
            break
    return selected


def _continuous_score(observed: np.ndarray, predicted: np.ndarray, scale: float) -> float:
    return -float(np.mean(np.abs(np.asarray(observed) - np.asarray(predicted)))) / max(
        scale, _EPS
    )


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=axis, keepdims=True)


def _sigmoid(values: np.ndarray | float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    positive = values >= 0
    result = np.empty_like(values)
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    negative_exp = np.exp(values[~positive])
    result[~positive] = negative_exp / (1.0 + negative_exp)
    return result


def basic_structure_prediction_from_logits(
    logits: Mapping[str, np.ndarray | float],
) -> dict[str, np.ndarray | float]:
    """Convert one basic-structure head output into reranker probabilities."""
    return {
        "height_probs": _softmax(np.asarray(logits["output_height_logits"])),
        "width_probs": _softmax(np.asarray(logits["output_width_logits"])),
        "palette_probs": _sigmoid(np.asarray(logits["palette_logits"])),
        "color_mass": _softmax(np.asarray(logits["color_mass_logits"])),
        "num_colors_probs": _softmax(np.asarray(logits["num_colors_logits"])),
        "same_size_prob": float(_sigmoid(logits["same_size_logits"])),
        "change_mask_probs": _sigmoid(np.asarray(logits["change_mask_logits"])),
        "transition_matrix": _softmax(
            np.asarray(logits["transition_logits"]).reshape(-1)
        ).reshape(10, 10),
        "row_color_mass": _softmax(
            np.asarray(logits["row_color_mass_logits"]), axis=-1
        ),
        "column_color_mass": _softmax(
            np.asarray(logits["column_color_mass_logits"]), axis=-1
        ),
    }


def score_basic_structure_candidate(
    logits: Mapping[str, np.ndarray | float],
    input_grid: np.ndarray,
    candidate: Candidate,
    config: ScoreConfig | None = None,
) -> CandidateScore:
    """Score the feature families emitted by TargetIndependentBasicStructure."""
    features = extract_features(input_grid, candidate.grid)
    return score_basic_structure_features(
        logits,
        features,
        generator_score=candidate.generator_score,
        config=config,
    )


def score_basic_structure_features(
    logits: Mapping[str, np.ndarray | float],
    features: GridFeatureTargets,
    *,
    generator_score: float = 0.0,
    config: ScoreConfig | None = None,
) -> CandidateScore:
    """Score cached deterministic features against one structure prediction."""
    cfg = config or ScoreConfig(hard_dimension_mass=None)
    prediction = basic_structure_prediction_from_logits(logits)
    h, w = features.output_height, features.output_width

    scores: dict[str, float] = {}
    scores["dimensions"] = _log_prob(prediction["height_probs"][h - 1]) + _log_prob(  # type: ignore[index]
        prediction["width_probs"][w - 1]  # type: ignore[index]
    )
    scores["palette"] = _bernoulli_mean_log_likelihood(
        np.asarray(prediction["palette_probs"]), features.palette_present
    )
    scores["color_mass"] = _continuous_score(
        features.color_mass,
        np.asarray(prediction["color_mass"]),
        cfg.scales["color_mass"],
    )
    scores["num_colors"] = _log_prob(
        np.asarray(prediction["num_colors_probs"])[features.num_colors - 1]
    )
    same_size_prob = float(prediction["same_size_prob"])
    scores["same_size"] = _log_prob(
        same_size_prob if features.same_size else 1.0 - same_size_prob
    )

    if features.aligned_edits_available:
        valid = features.change_mask_valid
        scores["change_mask"] = _bernoulli_mean_log_likelihood(
            np.asarray(prediction["change_mask_probs"])[valid],
            features.change_mask[valid],
        )
        scores["transition"] = _continuous_score(
            features.transition_matrix,
            np.asarray(prediction["transition_matrix"]),
            cfg.scales["transition"],
        )
    else:
        scores["change_mask"] = 0.0
        scores["transition"] = 0.0

    row_valid = features.valid_rows
    column_valid = features.valid_columns
    row_score = _continuous_score(
        features.row_color_mass[row_valid],
        np.asarray(prediction["row_color_mass"])[row_valid],
        cfg.scales["projections"],
    )
    column_score = _continuous_score(
        features.column_color_mass[column_valid],
        np.asarray(prediction["column_color_mass"])[column_valid],
        cfg.scales["projections"],
    )
    scores["projections"] = 0.5 * (row_score + column_score)

    total = cfg.generator_weight * float(generator_score)
    for name, value in scores.items():
        total += cfg.family_weights.get(name, 0.0) * _calibrate(name, value, cfg)
    return CandidateScore(total=total, family_scores=scores)


def _calibrate(name: str, value: float, config: ScoreConfig) -> float:
    if name not in config.calibration:
        return value
    mean, std = config.calibration[name]
    return (value - mean) / max(std, 1e-6)


def score_candidate(
    prediction: Mapping[str, np.ndarray | float],
    input_grid: np.ndarray,
    candidate: Candidate,
    config: ScoreConfig | None = None,
) -> CandidateScore:
    cfg = config or ScoreConfig()
    features = extract_features(input_grid, candidate.grid)
    h, w = features.output_height, features.output_width

    height_probs = np.asarray(prediction["height_probs"])
    width_probs = np.asarray(prediction["width_probs"])
    if cfg.hard_dimension_mass is not None:
        allowed = allowed_dimension_pairs(
            height_probs, width_probs, cfg.hard_dimension_mass
        )
        if (h, w) not in allowed:
            return CandidateScore(
                total=float("-inf"),
                family_scores={},
                rejected_by_dimension_filter=True,
            )

    scores: dict[str, float] = {}
    scores["dimensions"] = _log_prob(height_probs[h - 1]) + _log_prob(
        width_probs[w - 1]
    )
    scores["palette"] = _bernoulli_mean_log_likelihood(
        np.asarray(prediction["palette_probs"]), features.palette_present
    )
    scores["color_mass"] = _continuous_score(
        features.color_mass,
        np.asarray(prediction["color_mass"]),
        cfg.scales["color_mass"],
    )
    scores["num_colors"] = _log_prob(
        np.asarray(prediction["num_colors_probs"])[features.num_colors - 1]
    )

    same_size_prob = float(prediction["same_size_prob"])
    scores["same_size"] = _log_prob(
        same_size_prob if features.same_size else 1.0 - same_size_prob
    )

    if features.aligned_edits_available:
        valid = features.change_mask_valid
        scores["change_mask"] = _bernoulli_mean_log_likelihood(
            np.asarray(prediction["change_mask_probs"])[valid],
            features.change_mask[valid],
        )
        scores["transition"] = _continuous_score(
            features.transition_matrix,
            np.asarray(prediction["transition_matrix"]),
            cfg.scales["transition"],
        )
    else:
        scores["change_mask"] = 0.0
        scores["transition"] = 0.0

    row_valid = features.valid_rows
    col_valid = features.valid_columns
    row_score = _continuous_score(
        features.row_color_mass[row_valid],
        np.asarray(prediction["row_color_mass"])[row_valid],
        cfg.scales["projections"],
    )
    col_score = _continuous_score(
        features.column_color_mass[col_valid],
        np.asarray(prediction["column_color_mass"])[col_valid],
        cfg.scales["projections"],
    )
    scores["projections"] = 0.5 * (row_score + col_score)

    count4 = np.minimum(features.component_count_4, 16)
    count8 = np.minimum(features.component_count_8, 16)
    holes = np.minimum(features.hole_count, 16)
    scores["components_4"] = _categorical_mean_log_likelihood(
        np.asarray(prediction["component_count_4_probs"]), count4
    )
    scores["components_8"] = _categorical_mean_log_likelihood(
        np.asarray(prediction["component_count_8_probs"]), count8
    )
    scores["holes"] = _categorical_mean_log_likelihood(
        np.asarray(prediction["hole_count_probs"]), holes
    )
    scores["component_areas"] = _continuous_score(
        features.top_component_area_fraction,
        np.asarray(prediction["top_component_area_fraction"]),
        cfg.scales["component_areas"],
    )

    symmetry_available = features.symmetry_available
    scores["symmetry"] = _continuous_score(
        features.symmetry_error[symmetry_available],
        np.asarray(prediction["symmetry_error"])[symmetry_available],
        cfg.scales["symmetry"],
    )

    repetition_terms = [
        _log_prob(
            np.asarray(prediction["num_unique_rows_probs"])[
                features.num_unique_rows - 1
            ]
        ),
        _log_prob(
            np.asarray(prediction["num_unique_columns_probs"])[
                features.num_unique_columns - 1
            ]
        ),
        _log_prob(
            np.asarray(prediction["horizontal_period_probs"])[
                features.horizontal_period - 1
            ]
        ),
        _log_prob(
            np.asarray(prediction["vertical_period_probs"])[
                features.vertical_period - 1
            ]
        ),
    ]
    scores["repetition"] = float(np.mean(repetition_terms))

    total = cfg.generator_weight * float(candidate.generator_score)
    for name, value in scores.items():
        total += cfg.family_weights.get(name, 0.0) * _calibrate(name, value, cfg)
    return CandidateScore(total=total, family_scores=scores)


def _grid_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return 1.0
    return float(np.mean(a != b))


def deduplicate_candidates(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Keep the highest-scoring instance of each exact grid and record vote count."""
    dedup: dict[tuple[tuple[int, ...], bytes], Candidate] = {}
    counts: dict[tuple[tuple[int, ...], bytes], int] = {}
    for candidate in candidates:
        grid = np.asarray(candidate.grid, dtype=np.int8)
        key = (grid.shape, grid.tobytes())
        counts[key] = counts.get(key, 0) + 1
        if key not in dedup or candidate.generator_score > dedup[key].generator_score:
            dedup[key] = Candidate(
                grid=grid.copy(),
                generator_score=float(candidate.generator_score),
                metadata=dict(candidate.metadata),
            )
    result: list[Candidate] = []
    for key, candidate in dedup.items():
        candidate.metadata["vote_count"] = counts[key]
        result.append(candidate)
    return result


def select_top2(
    candidates: Sequence[Candidate],
    scores: Sequence[CandidateScore],
    diversity_weight: float = 0.25,
) -> list[int]:
    """Return indices for a strong first answer and a non-duplicate second answer."""
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have equal length")
    finite = [i for i, score in enumerate(scores) if np.isfinite(score.total)]
    if not finite:
        return []
    first = max(finite, key=lambda i: scores[i].total)
    if len(finite) == 1:
        return [first]
    remaining = [i for i in finite if i != first]
    second = max(
        remaining,
        key=lambda i: scores[i].total
        + diversity_weight * _grid_distance(candidates[first].grid, candidates[i].grid),
    )
    return [first, second]
