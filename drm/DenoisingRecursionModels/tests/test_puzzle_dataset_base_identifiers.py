import numpy as np

from puzzle_dataset import build_base_task_identifier_mapping


def test_base_task_identifier_mapping_groups_variants_and_separates_datasets() -> None:
    mapping = build_base_task_identifier_mapping(
        [
            ["<blank>", "arc::a", "arc::a|||view1", "arc::b"],
            ["<blank>", "arc::a", "arc::a|||view2"],
        ],
        [0, 3],
        6,
    )

    assert np.array_equal(mapping, np.array([0, 1, 1, 2, 3, 3]))
