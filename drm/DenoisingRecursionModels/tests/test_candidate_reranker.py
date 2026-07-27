import numpy as np

from evaluators.candidate_reranker import (
    Candidate,
    basic_structure_prediction_from_logits,
    score_basic_structure_candidate,
    score_basic_structure_features,
)
from models.grid_features.arc_features import extract_features


def _structure_logits() -> dict[str, np.ndarray | float]:
    logits: dict[str, np.ndarray | float] = {
        "output_height_logits": np.full(30, -8.0),
        "output_width_logits": np.full(30, -8.0),
        "palette_logits": np.full(10, -8.0),
        "color_mass_logits": np.full(10, -8.0),
        "num_colors_logits": np.full(10, -8.0),
        "same_size_logits": 8.0,
        "change_mask_logits": np.full((30, 30), -8.0),
        "transition_logits": np.full((10, 10), -8.0),
        "row_color_mass_logits": np.zeros((30, 10)),
        "column_color_mass_logits": np.zeros((30, 10)),
    }
    logits["output_height_logits"][1] = 8.0  # type: ignore[index]
    logits["output_width_logits"][1] = 8.0  # type: ignore[index]
    logits["palette_logits"][0] = 8.0  # type: ignore[index]
    logits["color_mass_logits"][0] = 8.0  # type: ignore[index]
    logits["num_colors_logits"][0] = 8.0  # type: ignore[index]
    logits["transition_logits"][0, 0] = 8.0  # type: ignore[index]
    return logits


def test_basic_structure_logits_convert_to_probabilities() -> None:
    prediction = basic_structure_prediction_from_logits(_structure_logits())

    assert np.isclose(np.asarray(prediction["height_probs"]).sum(), 1.0)
    assert np.isclose(np.asarray(prediction["transition_matrix"]).sum(), 1.0)
    assert float(prediction["same_size_prob"]) > 0.99


def test_basic_structure_score_prefers_matching_candidate() -> None:
    logits = _structure_logits()
    input_grid = np.zeros((2, 2), dtype=np.uint8)
    matching = Candidate(np.zeros((2, 2), dtype=np.uint8))
    wrong_shape = Candidate(np.zeros((3, 2), dtype=np.uint8))

    matching_score = score_basic_structure_candidate(logits, input_grid, matching)
    wrong_score = score_basic_structure_candidate(logits, input_grid, wrong_shape)

    assert np.isfinite(matching_score.total)
    assert matching_score.total > wrong_score.total


def test_cached_basic_structure_features_preserve_score() -> None:
    logits = _structure_logits()
    input_grid = np.zeros((2, 2), dtype=np.uint8)
    candidate = Candidate(
        np.zeros((2, 2), dtype=np.uint8),
        generator_score=0.75,
    )
    direct = score_basic_structure_candidate(logits, input_grid, candidate)
    cached = score_basic_structure_features(
        logits,
        extract_features(input_grid, candidate.grid),
        generator_score=candidate.generator_score,
    )

    assert direct.total == cached.total
    assert direct.family_scores == cached.family_scores
