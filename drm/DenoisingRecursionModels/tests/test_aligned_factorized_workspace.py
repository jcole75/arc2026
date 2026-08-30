from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from models.aligned_factorized_workspace import AlignedFactorizedWorkspace
from models.factorized_typed_workspace import FactorizedTypedWorkspace
from pretrain import _upgrade_checkpoint_to_factorized_workspace


def _checkpoint(path: Path) -> Path:
    core = FactorizedTypedWorkspace(
        control_size=128,
        position_size=64,
        value_size=64,
        grid_tokens=16,
        num_values=8,
        num_tokens=4,
        rank=32,
    )
    torch.save(
        {
            "workspace": core.state_dict(),
            "config": {
                "control_size": 128,
                "position_size": 64,
                "value_size": 64,
                "num_values": 8,
                "num_tokens": 4,
                "rank": 32,
            },
        },
        path,
    )
    return path


def _wrapper(tmp_path: Path) -> AlignedFactorizedWorkspace:
    return AlignedFactorizedWorkspace(
        hidden_size=256,
        grid_tokens=16,
        num_tokens=4,
        rank=32,
        pretrained_checkpoint=str(_checkpoint(tmp_path / "synthetic.pt")),
    )


def test_only_alignment_parameters_are_trainable(tmp_path: Path) -> None:
    wrapper = _wrapper(tmp_path)
    for name, parameter in wrapper.named_parameters():
        if name.startswith("factorized_core."):
            assert not parameter.requires_grad
        else:
            assert "alignment_" in name
            assert parameter.requires_grad


def test_zero_start_and_forced_halt_are_exact(tmp_path: Path) -> None:
    wrapper = _wrapper(tmp_path)
    cells = torch.randn(3, 16, 256)
    task = torch.randn(3, 256)
    tokens = wrapper.initialize(cells, task)
    assert tokens.shape == (3, 4, 256)
    next_tokens, residual, diagnostics = wrapper.step(
        cells,
        tokens,
        task,
        microstep=0,
        forced_opcode=wrapper.HALT_OPCODE,
    )
    assert torch.count_nonzero(residual) == 0
    assert diagnostics["halt_rate"].item() == 1.0
    assert next_tokens.shape == tokens.shape


def test_bfloat16_inputs_execute_with_float_core(tmp_path: Path) -> None:
    wrapper = _wrapper(tmp_path)
    cells = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    task = torch.randn(2, 256, dtype=torch.bfloat16)
    tokens = wrapper.initialize(cells, task)
    _, residual, diagnostics = wrapper.step(
        cells, tokens, task, microstep=0
    )
    assert residual.dtype == torch.bfloat16
    assert diagnostics["opcode_logits"].dtype == torch.float32


def test_checkpoint_upgrade_replaces_only_workspace(tmp_path: Path) -> None:
    class Container(nn.Module):
        def __init__(self, wrapper: nn.Module) -> None:
            super().__init__()
            self.base = nn.Linear(2, 2)
            self.routed_loop_controller = nn.Module()
            self.routed_loop_controller.active_token_workspace = wrapper

    model = Container(_wrapper(tmp_path))
    source = {
        "base.weight": model.base.weight.detach().clone(),
        "base.bias": model.base.bias.detach().clone(),
        "routed_loop_controller.active_token_workspace.old.weight": torch.ones(1),
    }
    upgraded = _upgrade_checkpoint_to_factorized_workspace(source, model)
    assert torch.equal(upgraded["base.weight"], source["base.weight"])
    assert not any("old.weight" in key for key in upgraded)
    target_workspace = {
        key for key in model.state_dict() if ".active_token_workspace." in key
    }
    assert target_workspace <= set(upgraded)
