from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig
from scripts.build_rma_composition_dataset import (
    apply_rule,
    build_datasets,
    split_pair_rules,
    triple_rules_from_seen_pairs,
)


def _build_small_dataset(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    train = tmp_path / "train_dataset"
    evaluation = tmp_path / "evaluation_dataset"
    source = tmp_path / "source"
    manifest = build_datasets(
        train_output=train,
        eval_output=evaluation,
        source_output=source,
        seed=73,
        train_episodes=24,
        eval_episodes_per_cohort=8,
        support_examples=3,
        canvas_side=10,
        min_grid_side=6,
        max_grid_side=9,
    )
    return train, evaluation, source, manifest


def test_pair_and_triple_splits_isolate_composition() -> None:
    train_pairs, heldout_pairs = split_pair_rules(seed=73)
    train_unordered = {frozenset(pair) for pair in train_pairs}
    heldout_unordered = {frozenset(pair) for pair in heldout_pairs}

    assert train_unordered
    assert heldout_unordered
    assert train_unordered.isdisjoint(heldout_unordered)
    for left, right in train_pairs:
        assert (right, left) in train_pairs
    for left, right in heldout_pairs:
        assert (right, left) in heldout_pairs

    triples = triple_rules_from_seen_pairs(train_pairs)
    assert triples
    for first, second, third in triples:
        assert frozenset((first, second)) in train_unordered
        assert frozenset((second, third)) in train_unordered


def test_generated_rules_match_recorded_outputs(tmp_path: Path) -> None:
    _train, _evaluation, source, manifest = _build_small_dataset(tmp_path)
    challenges = json.loads(
        (source / "evaluation_challenges.json").read_text(encoding="utf-8")
    )
    solutions = json.loads(
        (source / "evaluation_solutions.json").read_text(encoding="utf-8")
    )

    assert manifest["episode_counts"] == {
        "train": 24,
        "id": 8,
        "ood_pair": 8,
        "ood_triple": 8,
    }
    assert manifest["format_version"] == 3
    assert manifest["palette_size"] == 1
    assert manifest["foreground_fraction"]["input_min"] >= 0.35
    assert manifest["foreground_fraction"]["output_min"] >= 0.30
    for task_id, challenge in challenges.items():
        rule = manifest["task_rules"][task_id]
        assert len(challenge["train"]) == 3
        query_input = np.asarray(challenge["test"][0]["input"], dtype=np.uint8)
        expected = apply_rule(query_input, rule)
        assert expected.tolist() == solutions[task_id][0]
        for support in challenge["train"]:
            support_input = np.asarray(support["input"], dtype=np.uint8)
            assert apply_rule(support_input, rule).tolist() == support["output"]


def test_drm_arrays_and_support_loader_are_query_blind(tmp_path: Path) -> None:
    train, evaluation, _source, _manifest = _build_small_dataset(tmp_path)

    train_metadata = json.loads(
        (train / "train" / "dataset.json").read_text(encoding="utf-8")
    )
    eval_metadata = json.loads(
        (evaluation / "test" / "dataset.json").read_text(encoding="utf-8")
    )
    assert train_metadata["seq_len"] == 100
    assert train_metadata["mean_puzzle_examples"] == 4
    assert eval_metadata["mean_puzzle_examples"] == 1

    config = PuzzleDatasetConfig(
        seed=11,
        dataset_paths=[str(evaluation)],
        global_batch_size=8,
        test_set_mode=True,
        epochs_per_iter=1,
        rank=0,
        num_replicas=1,
        augment_train=False,
        support_context=True,
        support_max_examples=3,
    )
    dataset = PuzzleDataset(config, split="test")
    _set_name, batch, effective_size = next(iter(dataset))

    assert effective_size == 8
    assert tuple(batch["inputs"].shape) == (8, 100)
    assert tuple(batch["support_inputs"].shape) == (8, 3, 100)
    assert batch["support_mask"].all()
    assert not np.any(
        np.all(
            batch["support_inputs"].numpy()
            == batch["inputs"].numpy()[:, None, :],
            axis=-1,
        )
    )


def test_dataset_build_is_byte_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    outputs = []
    for root in (first, second):
        build_datasets(
            train_output=root / "train",
            eval_output=root / "eval",
            source_output=root / "source",
            seed=5,
            train_episodes=12,
            eval_episodes_per_cohort=4,
            support_examples=3,
            canvas_side=10,
            min_grid_side=6,
            max_grid_side=9,
        )
        outputs.append(
            (root / "source" / "evaluation_solutions.json").read_bytes()
        )
    assert outputs[0] == outputs[1]
