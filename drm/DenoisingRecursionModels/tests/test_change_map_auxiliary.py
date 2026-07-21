from __future__ import annotations

import torch

from models.grid_features.change_map_auxiliary import (
    TargetIndependentChangeMap,
    aligned_change_targets,
    change_map_loss,
)


def _encoded_grid(height: int, width: int, color: int) -> torch.Tensor:
    canvas = torch.zeros(30, 30, dtype=torch.long)
    canvas[:height, :width] = color + 2
    if height < 30:
        canvas[height, :width] = 1
    if width < 30:
        canvas[:height, width] = 1
    return canvas.flatten()


def test_aligned_change_targets_exclude_different_shapes() -> None:
    first = _encoded_grid(3, 4, 1)
    changed = first.clone()
    changed[1] = 5
    resized = _encoded_grid(4, 3, 1)
    inputs = torch.stack((first, first))
    labels = torch.stack((changed, resized))

    targets = aligned_change_targets(inputs, labels)

    assert targets.aligned.tolist() == [True, False]
    assert targets.changed[0].sum().item() == 1
    assert targets.valid[0].sum().item() == 12
    assert not targets.valid[1].any()


def test_change_map_predictor_has_no_label_input() -> None:
    torch.manual_seed(0)
    predictor = TargetIndependentChangeMap(
        vocab_size=13,
        task_dim=32,
        channels=16,
        num_blocks=1,
    )
    query_inputs = torch.stack(
        (_encoded_grid(3, 3, 1), _encoded_grid(4, 2, 2))
    )
    task_vector = torch.randn(2, 32)

    first = predictor(query_inputs, task_vector)
    second = predictor(query_inputs, task_vector)

    torch.testing.assert_close(first, second)
    assert first.shape == (2, 900)


def test_change_map_loss_backpropagates_only_on_aligned_cells() -> None:
    inputs = torch.stack(
        (_encoded_grid(3, 3, 1), _encoded_grid(3, 3, 1))
    )
    labels = inputs.clone()
    labels[0, 1] = 7
    labels[1] = _encoded_grid(2, 4, 1)
    logits = torch.zeros_like(inputs, dtype=torch.float32, requires_grad=True)

    loss, diagnostics = change_map_loss(logits, inputs, labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert diagnostics["change_map_aligned_fraction"].item() == 0.5
    assert logits.grad is not None
    assert logits.grad[0].abs().sum().item() > 0
    assert logits.grad[1].abs().sum().item() == 0
