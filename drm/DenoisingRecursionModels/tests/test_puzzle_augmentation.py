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


def test_balanced_full_palette_cycle_equalizes_all_ten_color_tokens() -> None:
    # Deliberately skew one view 9:1. Across a complete ten-permutation block,
    # every source color visits every destination exactly once, so the aggregate
    # destination histogram is exactly uniform.
    grid = np.asarray([[0, 0, 0, 0, 0, 0, 0, 0, 0, 7]], dtype=np.uint8)
    encoded = np.stack([_encode_arc_grid(grid, 0, 0)])
    state: dict[int, dict[str, object]] = {}
    aggregate = np.zeros(10, dtype=np.int64)
    observed = []
    for _ in range(10):
        augmented, _ = augment_arc_batch(
            encoded,
            encoded,
            np.asarray([3], dtype=np.int32),
            np.random.default_rng(123),
            dihedral=False,
            translate=False,
            color_include_black=True,
            balanced_color_state=state,
            color_balance_keys=np.asarray([99], dtype=np.int32),
        )
        decoded = _decode_arc_sequence(augmented[0])
        aggregate += np.bincount(decoded.reshape(-1), minlength=10)
        observed.append(decoded.copy())

    np.testing.assert_array_equal(aggregate, np.full(10, 10, dtype=np.int64))
    assert len({item.tobytes() for item in observed}) == 10


def test_legacy_color_augmentation_keeps_black_fixed() -> None:
    grid = np.zeros((2, 3), dtype=np.uint8)
    encoded = np.stack([_encode_arc_grid(grid, 0, 0)])
    augmented, _ = augment_arc_batch(
        encoded,
        encoded,
        np.asarray([0], dtype=np.int32),
        np.random.default_rng(5),
        dihedral=False,
        translate=False,
    )
    np.testing.assert_array_equal(_decode_arc_sequence(augmented[0]), grid)


class _RecordingRng:
    def __init__(self, seed: int) -> None:
        self.generator = np.random.default_rng(seed)
        self.integer_calls = 0
        self.permutation_calls = 0

    def integers(self, *args, **kwargs):
        self.integer_calls += 1
        return self.generator.integers(*args, **kwargs)

    def permutation(self, *args, **kwargs):
        self.permutation_calls += 1
        return self.generator.permutation(*args, **kwargs)


def test_augmentation_shares_d4_and_color_frame_within_each_task() -> None:
    grid = np.asarray([[1, 2, 0], [0, 3, 0]], dtype=np.uint8)
    encoded = _encode_arc_grid(grid, 0, 0)
    inputs = np.stack([encoded, encoded, encoded])
    puzzle_indices = np.asarray([5, 5, 9], dtype=np.int32)
    rng = _RecordingRng(41)

    augmented_inputs, augmented_labels = augment_arc_batch(
        inputs,
        inputs,
        puzzle_indices,
        rng,
        translate=False,
    )

    # D4 and color are sampled once per task, not independently per row.
    assert rng.integer_calls == 2
    assert rng.permutation_calls == 2
    np.testing.assert_array_equal(augmented_inputs[0], augmented_inputs[1])
    np.testing.assert_array_equal(augmented_inputs, augmented_labels)


def test_augmentation_uses_one_translation_for_each_input_output_pair() -> None:
    input_grid = np.asarray([[1, 0, 2], [0, 3, 0]], dtype=np.uint8)
    label_grid = np.asarray([[4, 5]], dtype=np.uint8)
    inputs = np.stack([_encode_arc_grid(input_grid, 0, 0)] * 4)
    labels = np.stack([_encode_arc_grid(label_grid, 0, 0)] * 4)

    augmented_inputs, augmented_labels = augment_arc_batch(
        inputs,
        labels,
        np.asarray([7, 7, 7, 7], dtype=np.int32),
        np.random.default_rng(1234),
        dihedral=False,
        color=False,
    )

    def top_left(sequence: np.ndarray) -> tuple[int, int]:
        rows, columns = np.where(sequence.reshape(30, 30) >= 2)
        return int(rows.min()), int(columns.min())

    for augmented_input, augmented_label in zip(
        augmented_inputs, augmented_labels, strict=True
    ):
        assert top_left(augmented_input) == top_left(augmented_label)
