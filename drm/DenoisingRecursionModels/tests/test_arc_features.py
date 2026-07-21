import numpy as np

from models.grid_features.arc_features import extract_features


def test_diagonal_connectivity_and_hole():
    x = np.zeros((3, 3), dtype=int)
    y = np.array(
        [
            [1, 1, 1],
            [1, 0, 1],
            [1, 1, 1],
        ]
    )
    f = extract_features(x, y)
    assert f.hole_count[1] == 1
    assert f.component_count_4[1] == 1
    assert f.component_count_8[1] == 1
    assert np.isclose(f.color_mass.sum(), 1.0)


def test_four_vs_eight_connected():
    x = np.zeros((2, 2), dtype=int)
    y = np.array([[2, 0], [0, 2]])
    f = extract_features(x, y)
    assert f.component_count_4[2] == 2
    assert f.component_count_8[2] == 1


def test_aligned_transition_matrix():
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, 2], [2, 0]])
    f = extract_features(x, y)
    assert f.same_size
    assert np.isclose(f.transition_matrix.sum(), 1.0)
    assert np.isclose(f.transition_matrix[0, 0], 0.5)
    assert np.isclose(f.transition_matrix[1, 2], 0.5)
    assert f.change_mask.sum() == 2


def test_different_size_disables_aligned_features():
    x = np.zeros((2, 2), dtype=int)
    y = np.zeros((3, 1), dtype=int)
    f = extract_features(x, y)
    assert not f.same_size
    assert not f.aligned_edits_available
    assert not f.change_mask_valid.any()
    assert np.isclose(f.transition_matrix.sum(), 0.0)


def test_periods_and_symmetry():
    x = np.zeros((4, 4), dtype=int)
    y = np.array(
        [
            [1, 2, 1, 2],
            [3, 4, 3, 4],
            [1, 2, 1, 2],
            [3, 4, 3, 4],
        ]
    )
    f = extract_features(x, y)
    assert f.horizontal_period == 2
    assert f.vertical_period == 2
    assert f.num_unique_rows == 2
    assert f.num_unique_columns == 2
