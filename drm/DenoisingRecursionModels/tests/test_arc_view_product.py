from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dataset.build_arc_dataset import (
    PuzzleIdSeparator,
    _balanced_full_palette_mappings,
    _dihedral_spatial,
    inverse_aug,
    inverse_aug_content_logits,
    parse_aug_spec,
)
from dataset.common import dihedral_transform
from evaluators.arc import ARC


def _forward_content_logits(
    canonical: np.ndarray,
    transform_id: int,
    mapping: np.ndarray,
) -> np.ndarray:
    augmented = _dihedral_spatial(canonical, transform_id).copy()
    spatial = augmented.copy()
    for canonical_color, augmented_color in enumerate(mapping.tolist()):
        augmented[..., 2 + augmented_color] = spatial[..., 2 + canonical_color]
    return augmented


@pytest.mark.parametrize("transform_id", range(8))
def test_shape_conditioned_logit_deaugmentation_is_exact(transform_id: int) -> None:
    rng = np.random.default_rng(82010 + transform_id)
    canonical = rng.normal(size=(3, 5, 13)).astype(np.float32)
    mapping = np.array([0, 7, 3, 9, 1, 8, 2, 6, 4, 5], dtype=np.uint8)
    augmented = _forward_content_logits(canonical, transform_id, mapping)
    name = f"arc2_full120::example{PuzzleIdSeparator}t{transform_id}{PuzzleIdSeparator}{''.join(map(str, mapping))}"

    original_name, recovered = inverse_aug_content_logits(name, augmented)

    assert original_name == "arc2_full120::example"
    np.testing.assert_array_equal(recovered, canonical)


def test_logit_argmax_matches_hard_grid_inverse() -> None:
    canonical_grid = np.array([[0, 3, 9], [1, 4, 7]], dtype=np.uint8)
    mapping = np.array([0, 4, 8, 2, 9, 1, 7, 5, 6, 3], dtype=np.uint8)
    transform_id = 7
    augmented_grid = dihedral_transform(mapping[canonical_grid], transform_id)
    logits = np.full((*augmented_grid.shape, 13), -20.0, dtype=np.float32)
    rows, columns = np.indices(augmented_grid.shape)
    logits[rows, columns, augmented_grid + 2] = 20.0
    name = f"task{PuzzleIdSeparator}t{transform_id}{PuzzleIdSeparator}{''.join(map(str, mapping))}"

    _, recovered_logits = inverse_aug_content_logits(name, logits)
    _, inverse_grid = inverse_aug(name)

    np.testing.assert_array_equal(
        recovered_logits.argmax(axis=-1).astype(np.uint8) - 2,
        inverse_grid(augmented_grid),
    )


def test_unaugmented_spec_and_noncolor_channels_are_preserved() -> None:
    logits = np.arange(2 * 3 * 13, dtype=np.float32).reshape(2, 3, 13)
    original_name, transform_id, mapping = parse_aug_spec("plain")
    recovered_name, recovered = inverse_aug_content_logits("plain", logits)

    assert (original_name, transform_id) == ("plain", 0)
    np.testing.assert_array_equal(mapping, np.arange(10, dtype=np.uint8))
    assert recovered_name == "plain"
    np.testing.assert_array_equal(recovered, logits)


def test_full_palette_mapping_can_move_black_and_inverts_exactly() -> None:
    mapping = np.asarray([1, 2, 3, 4, 5, 6, 7, 8, 9, 0], dtype=np.uint8)
    canonical_grid = np.asarray([[0, 1, 9], [4, 0, 7]], dtype=np.uint8)
    augmented_grid = mapping[canonical_grid]
    name = (
        f"task{PuzzleIdSeparator}t0{PuzzleIdSeparator}"
        f"{''.join(map(str, mapping))}"
    )
    original, _, parsed = parse_aug_spec(name)
    _, invert = inverse_aug(name)

    assert original == "task"
    np.testing.assert_array_equal(parsed, mapping)
    np.testing.assert_array_equal(invert(augmented_grid), canonical_grid)


def test_offline_identity_plus_nine_views_is_exactly_palette_balanced() -> None:
    mappings = [np.arange(10, dtype=np.uint8)]
    generator = _balanced_full_palette_mappings(np.random.RandomState(7))
    mappings.extend(next(generator) for _ in range(9))

    for source_color in range(10):
        assert sorted(int(mapping[source_color]) for mapping in mappings) == list(
            range(10)
        )


@pytest.mark.parametrize(
    "name",
    (
        f"task{PuzzleIdSeparator}t8{PuzzleIdSeparator}0123456789",
        f"task{PuzzleIdSeparator}t1{PuzzleIdSeparator}012345678",
        f"task{PuzzleIdSeparator}t1{PuzzleIdSeparator}1123456789",
    ),
)
def test_invalid_augmentation_specs_fail_closed(name: str) -> None:
    with pytest.raises(ValueError):
        parse_aug_spec(name)


def test_full_canvas_rotation_is_not_a_valid_shape_conditioned_shortcut() -> None:
    # A 3x5 output is rotated before being padded. Rotating a padded 30x30
    # canvas would move EOS/PAD boundaries and cannot recover this 5x3 content
    # mapping. The helper therefore accepts cropped content logits only.
    canonical = np.zeros((3, 5, 13), dtype=np.float32)
    mapping = np.arange(10, dtype=np.uint8)
    augmented = _forward_content_logits(canonical, 1, mapping)
    assert augmented.shape[:2] == (5, 3)
    _, recovered = inverse_aug_content_logits(
        f"task{PuzzleIdSeparator}t1{PuzzleIdSeparator}0123456789",
        augmented,
    )
    assert recovered.shape[:2] == (3, 5)


def _encoded_grid(grid: list[list[int]]) -> torch.Tensor:
    values = np.asarray(grid, dtype=np.int64)
    canvas = np.zeros((30, 30), dtype=np.int64)
    height, width = values.shape
    canvas[:height, :width] = values + 2
    if height < 30:
        canvas[height, :width] = 1
    if width < 30:
        canvas[:height, width] = 1
    return torch.from_numpy(canvas.reshape(-1))


def _write_evaluator_contract(
    root,
    *,
    identifiers: list[str],
    test_puzzles: dict,
) -> None:
    root.mkdir()
    (root / "identifiers.json").write_text(
        json.dumps(identifiers), encoding="utf-8"
    )
    (root / "test_puzzles.json").write_text(
        json.dumps(test_puzzles), encoding="utf-8"
    )


def test_nonaggregated_begin_eval_clears_view_product_state(tmp_path) -> None:
    puzzles = {
        "task": {
            "train": [],
            "test": [{"input": [[0]], "output": [[0]]}],
        }
    }
    _write_evaluator_contract(
        tmp_path / "data",
        identifiers=["<blank>", "task"],
        test_puzzles=puzzles,
    )
    evaluator = ARC(
        data_path=str(tmp_path / "data"),
        eval_metadata=SimpleNamespace(blank_identifier_id=0),
        aggregated_voting=False,
        candidate_ranking="view_product",
    )
    evaluator._local_view_products = {"stale": {}}

    evaluator.begin_eval()

    assert evaluator._local_view_products == {}


def test_evaluator_allows_training_only_ids_outside_query_contract(tmp_path) -> None:
    root = tmp_path / "data"
    puzzles = {
        "query_task": {
            "train": [],
            "test": [{"input": [[0]], "output": [[0]]}],
        }
    }
    _write_evaluator_contract(
        root,
        identifiers=["<blank>", "training_only", "query_task"],
        test_puzzles=puzzles,
    )
    (root / "test").mkdir()
    np.save(
        root / "test/all__puzzle_identifiers.npy",
        np.asarray([2], dtype=np.int32),
    )

    evaluator = ARC(
        data_path=str(root),
        eval_metadata=SimpleNamespace(
            blank_identifier_id=0,
            num_puzzle_identifiers=3,
            sets=["all"],
        ),
    )

    assert evaluator.identifier_map[2] == "query_task"


def test_evaluator_rebinds_identifier_map_without_losing_ensemble_votes(
    tmp_path,
) -> None:
    puzzles = {
        task: {
            "train": [],
            "test": [{"input": [[index]], "output": [[index]]}],
        }
        for index, task in enumerate(("task_a", "task_b"))
    }
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_evaluator_contract(
        first,
        identifiers=["<blank>", "task_a", "task_b"],
        test_puzzles=puzzles,
    )
    _write_evaluator_contract(
        second,
        identifiers=["<blank>", "task_b", "task_a"],
        test_puzzles=puzzles,
    )
    evaluator = ARC(
        data_path=str(first),
        eval_metadata=SimpleNamespace(blank_identifier_id=0),
    )
    retained_votes = {"task_a": {123: {456: [1, 0.5, 0.0, 0]}}}
    evaluator._local_preds = retained_votes

    evaluator.rebind_data_path(
        str(second), SimpleNamespace(blank_identifier_id=0)
    )

    assert evaluator.identifier_map == ["<blank>", "task_b", "task_a"]
    assert evaluator._local_preds is retained_votes


def test_evaluator_rebind_rejects_a_different_query_contract(tmp_path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_evaluator_contract(
        first,
        identifiers=["<blank>", "task"],
        test_puzzles={
            "task": {
                "train": [],
                "test": [{"input": [[0]], "output": [[0]]}],
            }
        },
    )
    _write_evaluator_contract(
        second,
        identifiers=["<blank>", "task"],
        test_puzzles={
            "task": {
                "train": [],
                "test": [{"input": [[1]], "output": [[0]]}],
            }
        },
    )
    evaluator = ARC(
        data_path=str(first),
        eval_metadata=SimpleNamespace(blank_identifier_id=0),
    )

    with pytest.raises(ValueError, match="query contract"):
        evaluator.rebind_data_path(
            str(second), SimpleNamespace(blank_identifier_id=0)
        )


def test_challenge_only_evaluation_never_scores_dummy_query_labels(
    tmp_path,
) -> None:
    data = tmp_path / "data"
    _write_evaluator_contract(
        data,
        identifiers=["<blank>", "task"],
        test_puzzles={
            "task": {
                "train": [],
                # The challenge-only converter supplies a shape-compatible
                # dummy output. Matching it must never become an ARC score.
                "test": [{"input": [[1]], "output": [[0]]}],
            }
        },
    )
    (data / "submission_dataset_manifest.json").write_text(
        json.dumps({"query_labels_available": False}), encoding="utf-8"
    )
    evaluator = ARC(
        data_path=str(data),
        eval_metadata=SimpleNamespace(blank_identifier_id=0),
        pass_Ks=(1, 2),
    )
    evaluator.update_batch(
        {
            "inputs": torch.stack((_encoded_grid([[1]]),)),
            "puzzle_identifiers": torch.tensor([1]),
        },
        {
            "preds": torch.stack((_encoded_grid([[0]]),)),
            "q_halt_logits": torch.zeros(1),
        },
    )
    output = tmp_path / "result"
    output.mkdir()

    metrics = evaluator.result(
        save_path=str(output),
        rank=0,
        world_size=1,
        trajectory_mode="off",
    )

    diagnostics = json.loads(
        (output / "candidate_diagnostics.json").read_text(encoding="utf-8")
    )
    assert metrics == {}
    assert diagnostics["query_labels_available"] is False
    assert diagnostics["queries"][0]["correct_rank"] is None
    assert diagnostics["queries"][0]["ranked_candidates"][0]["is_correct"] is None
    assert json.loads((output / "submission.json").read_text())["task"] == [
        {"attempt_1": [[0]], "attempt_2": [[0]]}
    ]


def test_view_product_readout_can_recover_cross_view_consensus(tmp_path) -> None:
    identifiers = [
        "<blank>",
        f"task{PuzzleIdSeparator}t0{PuzzleIdSeparator}0123456789",
        f"task{PuzzleIdSeparator}t6{PuzzleIdSeparator}0123456789",
    ]
    (tmp_path / "identifiers.json").write_text(
        json.dumps(identifiers), encoding="utf-8"
    )
    (tmp_path / "test_puzzles.json").write_text(
        json.dumps(
            {
                "task": {
                    "train": [],
                    "test": [{"input": [[0]], "output": [[2]]}],
                }
            }
        ),
        encoding="utf-8",
    )
    evaluator = ARC(
        data_path=str(tmp_path),
        eval_metadata=SimpleNamespace(blank_identifier_id=0),
        submission_K=2,
        pass_Ks=(1, 2, 4),
        candidate_ranking="view_product",
    )

    logits = torch.full((2, 30 * 30, 13), -20.0, dtype=torch.bfloat16)
    # Each individual view prefers a different wrong color.  Both retain color
    # two as their close runner-up, so the geometric product selects it.
    logits[0, 0, 2 + 0] = 3.0
    logits[0, 0, 2 + 2] = 2.9
    logits[1, 0, 2 + 1] = 3.0
    logits[1, 0, 2 + 2] = 2.9
    evaluator.update_batch(
        {
            "inputs": torch.stack((_encoded_grid([[0]]), _encoded_grid([[0]]))),
            "puzzle_identifiers": torch.tensor([1, 2]),
        },
        {
            "preds": torch.stack((_encoded_grid([[0]]), _encoded_grid([[1]]))),
            "q_halt_logits": torch.zeros(2),
            "logits": logits,
        },
    )

    save_path = tmp_path / "result"
    save_path.mkdir()
    metrics = evaluator.result(
        save_path=str(save_path),
        rank=0,
        world_size=1,
        trajectory_mode="off",
    )

    submission = json.loads((save_path / "submission.json").read_text())
    diagnostics = json.loads(
        (save_path / "candidate_diagnostics.json").read_text()
    )
    assert submission["task"][0]["attempt_1"] == [[2]]
    assert diagnostics["queries"][0]["correct_rank"] == 1
    assert diagnostics["candidate_ranking"] == "view_product"
    assert diagnostics["view_product_readout"]["additional_model_forwards"] == 0
    assert (
        diagnostics["queries"][0]["ranked_candidates"][0]["candidate_source"]
        == "view_product"
    )
    assert metrics is not None
    assert metrics["ARC/pass@1"] == 1.0
