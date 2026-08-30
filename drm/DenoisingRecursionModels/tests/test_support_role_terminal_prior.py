from __future__ import annotations

from pathlib import Path

import torch

from models.factorized_typed_workspace import FactorizedTypedWorkspace
from models.support_role_binder import SupportRoleBinder
from models.support_role_terminal_prior import SupportRoleTerminalPrior


def _artifacts(tmp_path: Path) -> tuple[Path, Path]:
    core = FactorizedTypedWorkspace(
        control_size=128,
        position_size=64,
        value_size=64,
        grid_tokens=16,
        num_values=8,
        num_tokens=4,
        rank=32,
    )
    synthetic = tmp_path / "workspace.pt"
    torch.save(
        {
            "config": {
                "control_size": 128,
                "position_size": 64,
                "value_size": 64,
                "grid_side": 4,
                "num_values": 8,
                "num_tokens": 4,
                "rank": 32,
            },
            "workspace": core.state_dict(),
        },
        synthetic,
    )
    binder = SupportRoleBinder(synthetic)
    binder_path = tmp_path / "binder.pt"
    torch.save(
        {
            "binder_state": {
                name: tensor
                for name, tensor in binder.state_dict().items()
                if not name.startswith("factorized_core.")
            }
        },
        binder_path,
    )
    return synthetic, binder_path


def _batch() -> tuple[torch.Tensor, ...]:
    query = torch.tensor(
        [[2, 3, 2, 3, 3, 2, 3, 2, 2, 3, 2, 3, 3, 2, 3, 2]],
        dtype=torch.long,
    )
    support_inputs = torch.stack((query, query.flip(1)), dim=1)
    support_labels = support_inputs.clone()
    support_labels[support_inputs == 3] = 4
    support_mask = torch.ones(1, 2, dtype=torch.bool)
    hidden = torch.randn(1, 16, 256)
    return hidden, query, support_inputs, support_labels, support_mask


def test_terminal_prior_is_zero_start_and_only_gain_trains(tmp_path: Path) -> None:
    synthetic, binder = _artifacts(tmp_path)
    module = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=14,
        mask_token_id=12,
        synthetic_checkpoint=synthetic,
        binder_checkpoint=binder,
    )
    delta, diagnostics = module.logit_delta(*_batch())
    assert torch.equal(delta, torch.zeros_like(delta))
    assert diagnostics["effective_gain"] == 0
    module.support_role_terminal_gain.data.fill_(0.25)
    delta, diagnostics = module.logit_delta(*_batch())
    assert diagnostics["effective_gain"].abs() > 0
    assert delta.abs().max() > 0
    delta.square().mean().backward()
    assert module.support_role_terminal_gain.grad is not None
    assert all(parameter.grad is None for parameter in module.binder.parameters())


def test_force_zero_disables_trained_gain(tmp_path: Path) -> None:
    synthetic, binder = _artifacts(tmp_path)
    module = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=14,
        mask_token_id=12,
        synthetic_checkpoint=synthetic,
        binder_checkpoint=binder,
        force_zero=True,
    )
    module.support_role_terminal_gain.data.fill_(1.0)
    delta, diagnostics = module.logit_delta(*_batch())
    assert torch.equal(delta, torch.zeros_like(delta))
    assert diagnostics["effective_gain"] == 0


def test_blank_padding_example_has_exactly_zero_prior(tmp_path: Path) -> None:
    synthetic, binder = _artifacts(tmp_path)
    module = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=14,
        mask_token_id=12,
        synthetic_checkpoint=synthetic,
        binder_checkpoint=binder,
    )
    module.support_role_terminal_gain.data.fill_(0.5)
    hidden = torch.randn(2, 16, 256)
    query = torch.zeros(2, 16, dtype=torch.long)
    support_inputs = torch.zeros(2, 2, 16, dtype=torch.long)
    support_labels = torch.zeros_like(support_inputs)
    support_mask = torch.zeros(2, 2, dtype=torch.bool)
    delta, _ = module.logit_delta(
        hidden, query, support_inputs, support_labels, support_mask
    )
    assert torch.equal(delta, torch.zeros_like(delta))


def test_compiled_and_scrambled_masks_are_deterministic(tmp_path: Path) -> None:
    synthetic, binder = _artifacts(tmp_path)
    query = torch.tensor(
        [[3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4]],
        dtype=torch.long,
    )
    support_inputs = query.unsqueeze(1).repeat(1, 2, 1)
    support_labels = support_inputs.clone()
    support_labels[support_inputs == 3] = 5
    support_mask = torch.ones(1, 2, dtype=torch.bool)
    candidate = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=14,
        mask_token_id=12,
        synthetic_checkpoint=synthetic,
        binder_checkpoint=binder,
        mask_mode="compiled",
    )
    support_scrambled = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=14,
        mask_token_id=12,
        synthetic_checkpoint=synthetic,
        binder_checkpoint=binder,
        mask_mode="support_scrambled",
    )
    position_scrambled = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=14,
        mask_token_id=12,
        synthetic_checkpoint=synthetic,
        binder_checkpoint=binder,
        mask_mode="position_scrambled",
    )
    candidate_mask, density = candidate._compiled_mask(
        query, support_inputs, support_labels, support_mask
    )
    support_mask_value, _ = support_scrambled._compiled_mask(
        query, support_inputs, support_labels, support_mask
    )
    position_mask, _ = position_scrambled._compiled_mask(
        query, support_inputs, support_labels, support_mask
    )
    assert density == 0.5
    assert candidate_mask[0, 0, 0] == 1
    assert candidate_mask.sum() == 1
    assert support_mask_value[0, 15, 0] == 1
    assert support_mask_value.sum() == 1
    assert position_mask[0, 5, 0] == 1
    assert position_mask.sum() == 1
