from __future__ import annotations

import json
from pathlib import Path

from dataset.build_arc_dataset import np_grid_to_seq_translational_augment
from dataset.common import dihedral_transform
import numpy as np
from scripts.analyze_pretraining_pair_overlap import (
    analyze,
    canonical_pair_bytes,
    pairs_d4_color_equivalent,
)


def _write_json(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _pool(tmp_path: Path) -> Path:
    pool = tmp_path / "pool"
    train = pool / "train"
    train.mkdir(parents=True)
    official_input = np.asarray([[0, 1], [1, 1]], dtype=np.uint8)
    official_output = np.asarray([[2, 0], [2, 2]], dtype=np.uint8)
    mapping = np.asarray([0, 3, 7, 2, 4, 5, 6, 1, 8, 9], dtype=np.uint8)
    transformed_input = dihedral_transform(mapping[official_input], 1)
    transformed_output = dihedral_transform(mapping[official_output], 1)
    unrelated_input = np.asarray([[0]], dtype=np.uint8)
    unrelated_output = np.asarray([[1]], dtype=np.uint8)

    encoded = [
        np_grid_to_seq_translational_augment(
            transformed_input, transformed_output, do_translation=False
        ),
        np_grid_to_seq_translational_augment(
            unrelated_input, unrelated_output, do_translation=False
        ),
    ]
    np.save(train / "all__inputs.npy", np.stack([row[0] for row in encoded]))
    np.save(train / "all__labels.npy", np.stack([row[1] for row in encoded]))
    np.save(train / "all__puzzle_indices.npy", np.asarray([0, 1, 2]))
    np.save(train / "all__puzzle_identifiers.npy", np.asarray([1, 2]))
    _write_json(pool / "identifiers.json", ["<blank>", "family-task-a", "other"])
    return pool


def test_pair_canonicalization_is_joint_d4_and_color_invariant() -> None:
    input_grid = np.asarray([[0, 1], [1, 2]], dtype=np.uint8)
    output_grid = np.asarray([[2], [1]], dtype=np.uint8)
    mapping = np.asarray([0, 8, 3, 4, 5, 6, 7, 1, 2, 9], dtype=np.uint8)
    assert canonical_pair_bytes(input_grid, output_grid) == canonical_pair_bytes(
        dihedral_transform(mapping[input_grid], 7),
        dihedral_transform(mapping[output_grid], 7),
    )
    assert pairs_d4_color_equivalent(
        dihedral_transform(mapping[input_grid], 7),
        dihedral_transform(mapping[output_grid], 7),
        input_grid,
        output_grid,
    )


def test_pair_equivalence_rejects_inconsistent_color_mapping() -> None:
    assert not pairs_d4_color_equivalent(
        np.asarray([[0, 1], [1, 2]], dtype=np.uint8),
        np.asarray([[2]], dtype=np.uint8),
        np.asarray([[0, 3], [3, 4]], dtype=np.uint8),
        np.asarray([[3]], dtype=np.uint8),
    )


def test_selected_family_scan_finds_transformed_nonliteral_pair(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    test_puzzles = _write_json(
        tmp_path / "test_puzzles.json",
        {
            "group::task-a": {
                "test": [
                    {
                        "input": [[0, 1], [1, 1]],
                        "output": [[2, 0], [2, 2]],
                    }
                ]
            }
        },
    )
    candidate = _write_json(
        tmp_path / "candidate.json",
        {
            "queries": [
                {
                    "task_name": "group::task-a",
                    "query_index": 0,
                    "correct_rank": 2,
                }
            ]
        },
    )
    payload = analyze(
        pools={"tiny": pool},
        test_puzzles_path=test_puzzles,
        candidates={"arm": candidate},
        selector_rows=[("group::task-a", "family-task-a")],
    )

    report = payload["pool_reports"][0]["task_reports"]["group::task-a"]
    assert report["selected_identifier_count"] == 1
    assert report["scanned_example_count"] == 1
    query = report["queries"][0]
    assert query["transformation_equivalent_match_count"] == 1
    assert query["literal_match_count"] == 0


def test_missing_selector_fails_closed(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    puzzles = _write_json(
        tmp_path / "puzzles.json",
        {"group::task-a": {"test": [{"input": [[0]], "output": [[0]]}]}},
    )
    candidate = _write_json(
        tmp_path / "candidate.json",
        {
            "queries": [
                {
                    "task_name": "group::task-a",
                    "query_index": 0,
                    "correct_rank": 1,
                }
            ]
        },
    )
    try:
        analyze(
            pools={"tiny": pool},
            test_puzzles_path=puzzles,
            candidates={"arm": candidate},
            selector_rows=[],
        )
    except ValueError as exc:
        assert "missing family selectors" in str(exc)
    else:
        raise AssertionError("missing family selector should fail")
