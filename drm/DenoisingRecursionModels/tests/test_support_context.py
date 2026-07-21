from __future__ import annotations

import numpy as np
import torch

from models.recursive_reasoning.rm import SupportSetEncoder
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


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
