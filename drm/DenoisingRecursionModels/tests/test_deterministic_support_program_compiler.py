from __future__ import annotations

from pathlib import Path

import torch

from models.deterministic_support_program_compiler import (
    DeterministicSupportProgramCompiler,
)
from models.factorized_typed_workspace import FactorizedTypedWorkspace
from support_program_compiler_data import family_split, locked_task_ids
from scripts.run_deterministic_support_program_compiler import permutation_gate


def _checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(12)
    core = FactorizedTypedWorkspace(
        control_size=128,
        position_size=64,
        value_size=64,
        grid_tokens=16,
        num_values=8,
        num_tokens=4,
        rank=32,
    )
    path = tmp_path / "workspace.pt"
    torch.save(
        {
            "workspace": core.state_dict(),
            "config": {
                "grid_side": 4,
                "control_size": 128,
                "position_size": 64,
                "value_size": 64,
                "num_values": 8,
                "num_tokens": 4,
                "rank": 32,
            },
            "codec": {
                "position": torch.randn(16, 64),
                "value": torch.randn(8, 64),
            },
        },
        path,
    )
    return path


def test_compiler_has_no_trainable_parameters(tmp_path: Path) -> None:
    compiler = DeterministicSupportProgramCompiler(_checkpoint(tmp_path))
    assert not any(parameter.requires_grad for parameter in compiler.parameters())


def test_compiler_preserves_exact_symbolic_choices(tmp_path: Path) -> None:
    compiler = DeterministicSupportProgramCompiler(_checkpoint(tmp_path))
    features = torch.zeros(4, 21)
    features[:, 0] = torch.tensor([0, 1, 1, 0])
    positions = torch.tensor([0, 5, 10, 15])
    colors = torch.tensor([0, 2, 4, 7])
    output = compiler.compile(features, positions, colors)
    torch.testing.assert_close(
        output["selection"], torch.tensor([False, True, True, False])
    )
    torch.testing.assert_close(output["direct_position_roles"], positions)
    torch.testing.assert_close(output["direct_color_roles"], colors)


def test_split_is_deterministic() -> None:
    signature = "rare|manycomp|lowshape|uniform"
    assert family_split(signature) == family_split(signature)


def test_locked_task_union(tmp_path: Path) -> None:
    role = tmp_path / "role.json"
    spatial = tmp_path / "spatial.json"
    role.write_text(
        '{"excluded_task_ids":["a"],"eligible_tasks":[{"task_id":"b"}]}'
    )
    spatial.write_text('{"eligible_tasks":[{"task_id":"c"}]}')
    assert locked_task_ids(role, spatial) == {"a", "b", "c"}


def test_zero_permutation_error_is_a_pass_not_a_false_boolean() -> None:
    audit = {
        "record_keys_equal": True,
        "component_feature_error": 0.0,
        "component_labels_equal": True,
        "position_roles_equal": True,
        "color_task_order_equal": True,
        "color_roles_equal": True,
        "compiled_outputs_equal": True,
    }
    assert permutation_gate(audit)
    audit["component_feature_error"] = 1e-4
    assert not permutation_gate(audit)
