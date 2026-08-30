from __future__ import annotations

from pathlib import Path

import torch

from models.factorized_typed_workspace import FactorizedTypedWorkspace
from models.support_role_binder import SupportRoleBinder
from support_role_data import (
    TaskEligibility,
    build_role_records,
    family_split,
    permute_tasks,
    record_keys,
)


def _checkpoint(path: Path) -> Path:
    workspace = FactorizedTypedWorkspace(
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
            "config": {
                "control_size": 128,
                "position_size": 64,
                "value_size": 64,
                "grid_side": 4,
                "num_values": 8,
                "num_tokens": 4,
                "rank": 32,
            },
            "workspace": workspace.state_dict(),
        },
        path,
    )
    return path


def test_binder_round_trips_through_frozen_core(tmp_path: Path) -> None:
    model = SupportRoleBinder(_checkpoint(tmp_path / "workspace.pt"))
    candidate = torch.randn(5, 8, 10)
    change = torch.randn(5, 9)
    active = torch.ones(5, 8, dtype=torch.bool)
    output = model(candidate, change, active)
    assert output["direct_logits"].shape == (5, 8)
    assert output["value_vectors"].shape == (5, 64)
    assert output["bottleneck_logits"].shape == (5, 8)
    loss = output["bottleneck_logits"].sum() + output["change_logits"].sum()
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.candidate_scorer.parameters())
    assert all(
        parameter.grad is None for parameter in model.factorized_core.parameters()
    )
    assert all(
        not name.startswith("factorized_core.")
        for name in model.trainable_parameter_names()
    )


def test_support_features_are_exactly_color_permutation_equivariant() -> None:
    tasks = {
        "abcdef12": {
            "train": [
                {
                    "input": [[0, 1], [1, 0]],
                    "output": [[0, 2], [2, 0]],
                },
                {
                    "input": [[1, 0], [0, 1]],
                    "output": [[2, 0], [0, 2]],
                },
            ],
            "test": [],
        }
    }
    item = TaskEligibility(
        task_id="abcdef12",
        family="medium|fewcomp|fewcolor",
        split="validation",
        demonstrations=2,
        active_colors=3,
        observed_cells=8,
        change_labels=8,
        correspondence_labels=8,
    )
    original = build_role_records(tasks, [item], "validation")
    permuted = build_role_records(permute_tasks(tasks), [item], "validation")
    assert record_keys(original) == record_keys(permuted)
    assert torch.equal(original.candidate_features, permuted.candidate_features)
    assert torch.equal(original.change_features, permuted.change_features)
    assert torch.equal(original.active_roles, permuted.active_roles)
    assert torch.equal(original.target_roles, permuted.target_roles)
    assert torch.equal(
        torch.tensor([3, 7, 1])[original.role_colors.clamp_min(0)[:, :3]],
        permuted.role_colors[:, :3],
    )


def test_family_hash_split_is_stable() -> None:
    assert family_split("medium|fewcomp|fewcolor") == "validation"
    assert family_split("sparse|fewcomp|fewcolor") == "train"
