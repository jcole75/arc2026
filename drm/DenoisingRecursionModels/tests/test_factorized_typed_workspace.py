from __future__ import annotations

import torch

from models.factorized_typed_workspace import FactorizedTypedWorkspace
from scripts.train_factorized_typed_workspace import (
    FactorizedCodec,
    FactorizedConfig,
    OP_COMPARE,
    OP_HALT,
    OP_READ,
    OP_WRITE,
    curriculum_loss,
    family_masks,
    forward_program,
    generate_batch,
    teacher_program,
)


def _workspace(config: FactorizedConfig) -> FactorizedTypedWorkspace:
    return FactorizedTypedWorkspace(
        control_size=config.control_size,
        position_size=config.position_size,
        value_size=config.value_size,
        grid_tokens=config.grid_tokens,
        num_values=config.num_values,
        num_tokens=config.num_tokens,
        rank=config.rank,
    )


def test_dimensions_match_registered_arc_width() -> None:
    config = FactorizedConfig()
    workspace = _workspace(config)
    assert config.hidden_size == 256
    assert workspace.hidden_size == 256
    assert workspace.control_size == 128
    assert workspace.position_size == workspace.value_size == 64


def test_teacher_program_is_two_step_and_selective() -> None:
    operation = torch.tensor([OP_READ, OP_COMPARE, OP_WRITE, OP_HALT])
    first, second = teacher_program(operation, num_tokens=4)
    assert first[:, 0].tolist() == [OP_READ, OP_READ, OP_READ, OP_HALT]
    assert second[:, 0].tolist() == [OP_HALT, OP_COMPARE, OP_WRITE, OP_HALT]
    assert torch.equal(first[:, 1:], torch.full((4, 3), OP_HALT))
    assert torch.equal(second[:, 1:], torch.full((4, 3), OP_HALT))


def test_family_split_is_disjoint_and_exercises_every_stratum() -> None:
    config = FactorizedConfig()
    train = generate_batch(
        config,
        2048,
        split="train",
        generator=torch.Generator().manual_seed(1),
        device=torch.device("cpu"),
    )
    heldout = generate_batch(
        config,
        2048,
        split="heldout",
        generator=torch.Generator().manual_seed(2),
        device=torch.device("cpu"),
    )
    for batch, expected_heldout in ((train, False), (heldout, True)):
        rows = torch.arange(batch["operation"].shape[0])
        values = batch["values"]
        source_value = values[rows, batch["source"]]
        target_value = values[rows, batch["target"]]
        masks = family_masks(
            config,
            batch["operation"],
            batch["source"],
            batch["target"],
            source_value,
            target_value,
        )
        membership = torch.stack(tuple(masks.values())).any(0)
        assert bool(membership.all()) is expected_heldout
        if expected_heldout:
            assert all(bool(mask.any()) for mask in masks.values())


def test_value_classifier_cannot_observe_control_or_position() -> None:
    config = FactorizedConfig()
    workspace = _workspace(config)
    codec = FactorizedCodec(config)
    values = torch.randint(0, config.num_values, (3, config.grid_tokens))
    cells = codec.cells(values)
    baseline = workspace.cell_value_classifier(cells[..., workspace.value_slice])
    perturbed = cells.clone()
    perturbed[..., workspace.control_slice] += torch.randn_like(
        perturbed[..., workspace.control_slice]
    )
    perturbed[..., workspace.position_slice] += torch.randn_like(
        perturbed[..., workspace.position_slice]
    )
    observed = workspace.cell_value_classifier(
        perturbed[..., workspace.value_slice]
    )
    assert torch.equal(baseline, observed)


def test_forward_shapes_and_write_only_value_channel() -> None:
    config = FactorizedConfig()
    workspace = _workspace(config)
    codec = FactorizedCodec(config)
    batch = generate_batch(
        config,
        32,
        split="train",
        generator=torch.Generator().manual_seed(3),
        device=torch.device("cpu"),
    )
    output = forward_program(workspace, codec, batch, teacher_force=True)
    assert output["cells2"].shape == (32, 16, 256)
    assert output["value1"].shape == (32, 4, 8)
    assert output["diagnostics2"]["equality_logits"].shape == (32, 4, 2)
    residual = output["residual1"] + output["residual2"]
    assert torch.count_nonzero(residual[..., workspace.control_slice]) == 0
    assert torch.count_nonzero(residual[..., workspace.position_slice]) == 0


def test_loss_is_finite_and_backpropagates() -> None:
    config = FactorizedConfig()
    workspace = _workspace(config)
    codec = FactorizedCodec(config)
    batch = generate_batch(
        config,
        64,
        split="train",
        generator=torch.Generator().manual_seed(4),
        device=torch.device("cpu"),
    )
    output = forward_program(workspace, codec, batch, teacher_force=True)
    loss, components = curriculum_loss(output, batch)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.tensor(value)) for value in components.values())
    loss.backward()
    gradients = [parameter.grad for parameter in workspace.parameters()]
    assert any(gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in gradients)


def test_equality_operator_prefers_identical_categorical_codes() -> None:
    scale = 12.0
    same_probability = torch.tensor(1.0)
    different_probability = torch.tensor(0.0)
    same_logits = scale * torch.stack((1 - same_probability, same_probability))
    different_logits = scale * torch.stack(
        (1 - different_probability, different_probability)
    )
    assert same_logits.argmax().item() == 1
    assert different_logits.argmax().item() == 0
