from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from drm_engine import (
    View,
    _dihedral,
    _candidate_grids,
    _encode_grid,
    _encode_view_grid,
    _fresh_online_train_batch,
    _inverse_dihedral,
    _make_train_batch,
    _support_records,
    _validate_challenges,
)


def test_d4_is_invertible() -> None:
    source = np.arange(12, dtype=np.int64).reshape(3, 4)
    for transform_id in range(8):
        inverse = _inverse_dihedral(transform_id)
        assert np.array_equal(_dihedral(_dihedral(source, transform_id), inverse), source)


def test_encode_canvas_has_expected_tokens() -> None:
    encoded = _encode_grid([[1, 2], [3, 4]])
    assert encoded.shape == (900,)
    assert encoded[0] == 3
    assert encoded[1] == 4
    assert encoded[30] == 5
    assert encoded[31] == 6
    assert encoded[2] == 1
    assert encoded[60] == 1


def test_challenge_validator_rejects_query_labels() -> None:
    challenges = {
        "task": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[0]], "output": [[1]]}],
        }
    }
    with pytest.raises(ValueError, match="query label"):
        _validate_challenges(challenges)


def test_translated_inverse_keeps_output_shape_and_colors() -> None:
    source = [[0, 1, 2], [3, 4, 5]]
    view = View(1, tuple(range(10)), 7, 11, 3, 2)
    canvas = view.apply(source)
    encoded = _encode_view_grid(canvas, view)
    assert int(encoded.max()) == 7
    # The output is deliberately a different shape from the query/source view;
    # inverse() crops the translated content before undoing D4.
    output = [[5], [6], [7]]
    output_canvas = view.apply(output)
    assert view.inverse(output_canvas) == output


def test_materialized_support_is_leave_one_out() -> None:
    challenges = {
        "task": {
            "train": [
                {"input": [[0]], "output": [[1]]},
                {"input": [[2]], "output": [[3]]},
            ],
            "test": [{"input": [[0]]}],
        }
    }
    records = _support_records(
        challenges,
        ["task"],
        np.random.default_rng(5),
        augmentation_pool=1,
    )
    batch = _make_train_batch(
        records,
        [0, 1],
        challenges,
        {"task": 1},
        support_max_examples=8,
    )
    assert batch["support_mask"].tolist() == [
        [True, False, False, False, False, False, False, False],
        [True, False, False, False, False, False, False, False],
    ]


def test_token_logits_decode_to_translated_raw_canvas() -> None:
    logits = np.full((1, 900, 13), -10.0, dtype=np.float32)
    logits[0, 5 * 30 + 7, 2 + 4] = 10.0
    grids, scores = _candidate_grids({"logits": logits}, 1, translated=True)
    assert scores == [0.0]
    assert grids[0][5][7] == 4
    assert grids[0][0][0] == -1


def test_candidate_scores_accept_tensor_and_q_halt_probability() -> None:
    predictions = torch.full((1, 900), 2, dtype=torch.long)
    _, scores = _candidate_grids(
        {"predictions": predictions, "scores": torch.tensor([0.75], device="cpu")},
        1,
    )
    assert scores == [pytest.approx(0.75)]
    _, halt_scores = _candidate_grids(
        {"predictions": predictions, "q_halt_logits": torch.tensor([0.0])},
        1,
    )
    assert halt_scores == [pytest.approx(0.5)]


def test_online_batch_redraws_frame_and_attaches_support() -> None:
    challenges = {
        "task": {
            "train": [
                {"input": [[0]], "output": [[1]]},
                {"input": [[2]], "output": [[3]]},
            ],
            "test": [{"input": [[0]]}],
        }
    }
    records = _support_records(
        challenges, ["task"], np.random.default_rng(5), augmentation_pool=0
    )
    batch = _fresh_online_train_batch(
        records,
        [0, 1],
        challenges,
        {"task": 1},
        np.random.default_rng(9),
        optimizer_step=1,
        elastic_recurrence_schedule=(4, 2),
    )
    assert batch["support_mask"].tolist()[0][0] is True
    assert batch["elastic_recurrence_depth"].tolist() == [4, 4]
