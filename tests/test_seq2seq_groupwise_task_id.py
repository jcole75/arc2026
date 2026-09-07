from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from seq2seq_groupwise_task_id import (  # noqa: E402
    GroupwiseTaskResidual,
    add_first_attended_residual,
    conditioned_encoder_embeddings,
)


def test_zero_initialized_conditioning_is_exactly_identity() -> None:
    embeddings = torch.randn(3, 5, 7)
    mask = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 1, 1, 1, 1]])
    residuals = GroupwiseTaskResidual(tasks=3, views=4, hidden_size=7, mode="factorized")
    selected = residuals(torch.tensor([0, 5, 11]))
    actual = add_first_attended_residual(embeddings, mask, selected)
    assert torch.equal(actual, embeddings)


def test_adds_only_to_first_attended_token_for_mixed_padding() -> None:
    embeddings = torch.zeros(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
    residual = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    actual = add_first_attended_residual(embeddings, mask, residual)
    expected = torch.zeros_like(embeddings)
    expected[0, 0] = residual[0]
    expected[1, 2] = residual[1]
    assert torch.equal(actual, expected)


def test_factorized_rows_share_task_but_separate_views() -> None:
    residuals = GroupwiseTaskResidual(tasks=2, views=3, hidden_size=2, mode="factorized")
    with torch.no_grad():
        residuals.task.copy_(torch.tensor([[1.0, 10.0], [2.0, 20.0]]))
        residuals.augmentation.copy_(
            torch.tensor(
                [
                    [[0.1, 1.0], [0.2, 2.0], [0.3, 3.0]],
                    [[0.4, 4.0], [0.5, 5.0], [0.6, 6.0]],
                ]
            )
        )
    actual = residuals(torch.tensor([0, 2, 4]))
    expected = torch.tensor([[1.1, 11.0], [1.3, 13.0], [2.5, 25.0]])
    assert torch.allclose(actual, expected)


def test_shared_and_flat_modes_train_only_the_intended_tables() -> None:
    shared = GroupwiseTaskResidual(tasks=1, views=2, hidden_size=2, mode="shared")
    flat = GroupwiseTaskResidual(tasks=1, views=2, hidden_size=2, mode="flat")
    assert shared.task.requires_grad
    assert not shared.augmentation.requires_grad
    assert not flat.task.requires_grad
    assert flat.augmentation.requires_grad
    with torch.no_grad():
        shared.task.fill_(3)
        shared.augmentation.fill_(100)
        flat.task.fill_(100)
        flat.augmentation[0, 1].fill_(4)
    # Frozen tables are structurally omitted in these modes, even if modified.
    assert torch.equal(shared(torch.tensor([1])), torch.full((1, 2), 103.0))
    assert torch.equal(flat(torch.tensor([1])), torch.full((1, 2), 4.0))


def test_gradients_reach_only_selected_factorized_rows() -> None:
    residuals = GroupwiseTaskResidual(tasks=2, views=3, hidden_size=2, mode="factorized")
    residuals(torch.tensor([1, 5])).sum().backward()
    assert torch.equal(residuals.task.grad[:, 0], torch.tensor([1.0, 1.0]))
    assert torch.equal(
        residuals.augmentation.grad[:, :, 0],
        torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )


@pytest.mark.parametrize(
    ("composite_ids", "exception"),
    [
        (torch.tensor([-1]), IndexError),
        (torch.tensor([6]), IndexError),
        (torch.tensor([[0]]), ValueError),
        (torch.tensor([0.0]), TypeError),
    ],
)
def test_rejects_invalid_composite_ids(
    composite_ids: torch.Tensor, exception: type[Exception]
) -> None:
    residuals = GroupwiseTaskResidual(tasks=2, views=3, hidden_size=2, mode="factorized")
    with pytest.raises(exception):
        residuals(composite_ids)


def test_rejects_empty_attention_row_and_shape_mismatches() -> None:
    embeddings = torch.zeros(2, 3, 4)
    with pytest.raises(ValueError, match="at least one"):
        add_first_attended_residual(
            embeddings, torch.tensor([[1, 0, 0], [0, 0, 0]]), torch.zeros(2, 4)
        )
    with pytest.raises(ValueError, match="mask shape"):
        add_first_attended_residual(embeddings, torch.ones(2, 2), torch.zeros(2, 4))
    with pytest.raises(ValueError, match="residual shape"):
        add_first_attended_residual(embeddings, torch.ones(2, 3), torch.zeros(2, 5))


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(8, 3)

    def get_input_embeddings(self) -> nn.Module:
        return self.embedding


def test_model_helper_preserves_embedding_gradients() -> None:
    model = _TinyModel()
    residuals = GroupwiseTaskResidual(tasks=1, views=2, hidden_size=3, mode="shared")
    actual = conditioned_encoder_embeddings(
        model,
        torch.tensor([[2, 3]]),
        torch.tensor([[1, 1]]),
        residuals,
        torch.tensor([0]),
    )
    actual.sum().backward()
    assert model.embedding.weight.grad is not None
    assert residuals.task.grad is not None
