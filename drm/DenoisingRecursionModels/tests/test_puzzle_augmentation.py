from __future__ import annotations

import numpy as np

from puzzle_dataset import (
    _decode_arc_sequence,
    _encode_arc_grid,
    augment_arc_batch,
)


def test_encode_decode_round_trip_with_translation() -> None:
    grid = np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)
    encoded = _encode_arc_grid(grid, 7, 9)
    np.testing.assert_array_equal(_decode_arc_sequence(encoded), grid)


def test_augmentation_keeps_input_output_alignment() -> None:
    grid = np.asarray([[0, 1], [2, 3]], dtype=np.uint8)
    encoded = _encode_arc_grid(grid, 0, 0)
    inputs = np.stack([encoded, encoded])
    labels = inputs.copy()
    augmented_inputs, augmented_labels = augment_arc_batch(
        inputs,
        labels,
        np.asarray([5, 5], dtype=np.int32),
        np.random.default_rng(123),
    )
    np.testing.assert_array_equal(augmented_inputs, augmented_labels)
    assert not np.array_equal(augmented_inputs, inputs)


def test_augmentation_is_seed_deterministic() -> None:
    grid = np.asarray([[1, 2, 3]], dtype=np.uint8)
    encoded = np.stack([_encode_arc_grid(grid, 0, 0)])
    puzzle_indices = np.asarray([0], dtype=np.int32)
    first = augment_arc_batch(
        encoded,
        encoded,
        puzzle_indices,
        np.random.default_rng(9),
    )
    second = augment_arc_batch(
        encoded,
        encoded,
        puzzle_indices,
        np.random.default_rng(9),
    )
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
