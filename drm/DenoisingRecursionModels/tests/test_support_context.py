from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dataset.common import PuzzleDatasetMetadata
from models.recursive_reasoning.rm import SupportSetEncoder
from puzzle_dataset import (
    PuzzleDataset,
    PuzzleDatasetConfig,
    _CyclingGroupSampler,
    allocate_weighted_batch_sizes,
)


def _dataset_shell(max_examples: int = 3) -> PuzzleDataset:
    dataset = object.__new__(PuzzleDataset)
    dataset.config = PuzzleDatasetConfig(
        seed=0,
        dataset_paths=["unused"],
        global_batch_size=4,
        test_set_mode=False,
        epochs_per_iter=1,
        rank=0,
        num_replicas=1,
        support_context=True,
        support_max_examples=max_examples,
    )
    return dataset


def test_weighted_batch_allocation_preserves_family_mixture_in_expectation() -> None:
    counts = allocate_weighted_batch_sizes(
        128,
        [0.80, 0.15, 0.05],
        [5.532, 4.846, 4.235],
    )
    assert counts == [106, 17, 5]
    assert sum(counts) == 128


def test_cycling_group_sampler_covers_pool_before_repeating() -> None:
    rng = np.random.Generator(np.random.Philox(seed=7))
    sampler = _CyclingGroupSampler(rng, group_count=4)
    puzzle_indices = np.arange(5, dtype=np.int32)
    group_indices = np.arange(5, dtype=np.int32)

    _examples, puzzles = sampler.sample_examples(
        puzzle_indices, group_indices, count=8
    )

    assert set(puzzles[:4].tolist()) == {0, 1, 2, 3}
    assert set(puzzles[4:].tolist()) == {0, 1, 2, 3}


def _write_weighted_pool(path: Path, value: int) -> None:
    train = path / "train"
    train.mkdir(parents=True)
    inputs = np.full((4, 900), value, dtype=np.uint8)
    labels = np.full((4, 900), value + 1, dtype=np.uint8)
    np.save(train / "all__inputs.npy", inputs)
    np.save(train / "all__labels.npy", labels)
    np.save(train / "all__puzzle_identifiers.npy", np.array([1, 2], np.int32))
    np.save(train / "all__puzzle_indices.npy", np.array([0, 2, 4], np.int32))
    np.save(train / "all__group_indices.npy", np.array([0, 1, 2], np.int32))
    metadata = PuzzleDatasetMetadata(
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        vocab_size=13,
        seq_len=900,
        mask_token_id=12,
        num_puzzle_identifiers=3,
        total_groups=2,
        mean_puzzle_examples=2.0,
        total_puzzles=2,
        sets=["all"],
    )
    (train / "dataset.json").write_text(
        json.dumps(metadata.model_dump()), encoding="utf-8"
    )


def test_weighted_multi_pool_batch_mixes_sources_and_offsets_identifiers(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_weighted_pool(first, 2)
    _write_weighted_pool(second, 4)
    dataset = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=11,
            dataset_paths=[str(first), str(second)],
            data_sampling_weights=[0.5, 0.5],
            global_batch_size=6,
            test_set_mode=False,
            epochs_per_iter=1,
            rank=0,
            num_replicas=1,
        )
    )

    _set_name, batch, effective_batch = next(iter(dataset))

    assert effective_batch == 6
    assert dataset.metadata.num_puzzle_identifiers == 5
    identifiers = batch["puzzle_identifiers"].numpy()
    assert np.count_nonzero(identifiers <= 2) == 3
    assert np.count_nonzero(identifiers >= 3) == 3
    assert set(batch["inputs"][:, 0].tolist()) == {2, 4}


def test_train_support_context_is_leave_one_out_and_task_local() -> None:
    dataset = _dataset_shell()
    inputs = np.repeat(np.arange(4, dtype=np.uint8)[:, None], 9, axis=1)
    labels = inputs + 4
    context = dataset._support_context_from_batch(
        inputs,
        labels,
        np.asarray([7, 7, 7, 8], dtype=np.int32),
    )

    assert context["support_mask"].sum(axis=1).tolist() == [2, 2, 2, 0]
    for row in range(3):
        seen = context["support_inputs"][row, context["support_mask"][row], 0]
        assert row not in seen.tolist()
        assert set(seen.tolist()) == ({0, 1, 2} - {row})


def test_support_encoder_uses_demonstration_outputs_and_backpropagates() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(vocab_size=13, hidden_size=32, channels=16)
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[True, True, False], [True, False, False]])

    first = encoder(support_inputs, support_labels, support_mask)
    changed_labels = support_labels.clone()
    changed_labels[0, 0] = (changed_labels[0, 0] + 1) % 12
    second = encoder(support_inputs, changed_labels, support_mask)
    assert not torch.allclose(first[0], second[0])

    first.sum().backward()
    assert encoder.project[-1].weight.grad is not None


def test_support_diffmap_changes_when_transition_changes() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        diffmap=True,
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = support_inputs.clone()
    support_mask = torch.tensor([[True, True, False], [True, False, False]])
    unchanged = encoder(support_inputs, support_labels, support_mask)
    changed_labels = support_labels.clone()
    changed_labels[0, 0, 0] = (changed_labels[0, 0, 0] + 1) % 12
    changed = encoder(support_inputs, changed_labels, support_mask)
    assert not torch.allclose(unchanged[0], changed[0])
    assert encoder.transition_embedding is not None


def test_mean_max_support_pooling_is_permutation_invariant() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        pooling="mean_max",
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[True, True, False], [True, True, True]])
    original = encoder(support_inputs, support_labels, support_mask)
    permutation = torch.tensor([1, 0, 2])
    permuted = encoder(
        support_inputs[:, permutation],
        support_labels[:, permutation],
        support_mask[:, permutation],
    )
    torch.testing.assert_close(original, permuted)


def test_query_attention_depends_on_query_but_not_query_labels() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        pooling="query_attention",
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[True, True, False], [True, True, True]])
    query_inputs = torch.randint(0, 12, (2, 16))
    first = encoder(
        support_inputs,
        support_labels,
        support_mask,
        query_inputs=query_inputs,
    )
    changed_query = query_inputs.clone()
    changed_query[0] = (changed_query[0] + 1) % 12
    second = encoder(
        support_inputs,
        support_labels,
        support_mask,
        query_inputs=changed_query,
    )
    assert not torch.allclose(first[0], second[0])


def test_query_attention_accepts_dataset_integer_support_mask() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        pooling="query_attention",
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.int32)
    query_inputs = torch.randint(0, 12, (2, 16))

    encoded = encoder(
        support_inputs,
        support_labels,
        support_mask,
        query_inputs=query_inputs,
    )

    assert encoded.shape == (2, 32)
    assert torch.isfinite(encoded).all()


def test_auxiliary_support_views_remain_leave_one_out_and_task_local() -> None:
    dataset = _dataset_shell(max_examples=2)
    inputs = np.repeat(np.arange(6, dtype=np.uint8)[:, None], 9, axis=1)
    labels = inputs + 4
    context = dataset._support_context_from_batch(
        inputs,
        labels,
        np.asarray([7, 7, 7, 8, 8, 8], dtype=np.int32),
        max_examples=2,
        rng=np.random.Generator(np.random.Philox(seed=123)),
        prefix="support_aux_a_",
    )

    assert context["support_aux_a_mask"].sum(axis=1).tolist() == [2] * 6
    for row in range(6):
        seen = context["support_aux_a_inputs"][
            row, context["support_aux_a_mask"][row], 0
        ]
        assert row not in seen.tolist()
        expected_family = {0, 1, 2} if row < 3 else {3, 4, 5}
        assert set(seen.tolist()).issubset(expected_family - {row})
