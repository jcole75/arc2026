from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from models.support_spatial_binder import SupportSpatialBinder
from support_spatial_data import (
    connected_components,
    family_split,
    permute_tasks,
    position_role,
    record_keys,
    task_records,
)


def _checkpoint(tmp_path: Path) -> Path:
    from models.factorized_typed_workspace import FactorizedTypedWorkspace

    torch.manual_seed(1)
    model = FactorizedTypedWorkspace(
        control_size=128,
        position_size=64,
        value_size=64,
        grid_tokens=16,
        num_values=8,
        num_tokens=2,
        rank=32,
    )
    path = tmp_path / "workspace.pt"
    torch.save(
        {
            "workspace": model.state_dict(),
            "config": {
                "control_size": 128,
                "position_size": 64,
                "value_size": 64,
                "grid_tokens": 16,
                "num_values": 8,
                "num_tokens": 2,
                "rank": 32,
                "temperature": 1.0,
            },
            "codec": {"position": torch.randn(16, 64)},
        },
        path,
    )
    return path


def _task() -> dict:
    return {
        "train": [
            {
                "input": [[0, 1, 0, 2], [0, 1, 0, 2], [0, 0, 0, 0], [3, 0, 4, 4]],
                "output": [[0, 9, 0, 2], [0, 9, 0, 2], [0, 0, 0, 0], [3, 0, 4, 4]],
            },
            {
                "input": [[0, 1, 0, 2], [0, 1, 0, 2], [0, 0, 0, 0], [3, 0, 4, 4]],
                "output": [[0, 9, 0, 2], [0, 9, 0, 2], [0, 0, 0, 0], [3, 0, 4, 4]],
            },
        ]
    }


def test_components_and_position_roles_are_deterministic() -> None:
    components = connected_components(_task()["train"][0]["input"])
    assert [component.size for component in components] == [2, 2, 1, 2]
    assert all(0 <= position_role(component, 4, 4) < 16 for component in components)


def test_record_inclusion_uses_support_consensus() -> None:
    records = task_records(_task(), "toy", "family")
    assert len(records) == 8
    assert records.features.shape == (8, 21)
    assert records.selected_labels.sum().item() == 2


def test_color_permutation_preserves_features_labels_and_keys() -> None:
    task = _task()
    permutation = (0, 4, 7, 2, 9, 1, 8, 3, 6, 5)
    permuted = permute_tasks({"toy": deepcopy(task)}, permutation)["toy"]
    left = task_records(task, "toy", "family")
    right = task_records(permuted, "toy", "family")
    assert record_keys(left) == record_keys(right)
    torch.testing.assert_close(left.features, right.features, rtol=0, atol=0)
    torch.testing.assert_close(left.selected_labels, right.selected_labels)
    torch.testing.assert_close(left.source_position_roles, right.source_position_roles)


def test_family_split_is_deterministic() -> None:
    signature = "rare|manycomp|highshape|varied"
    assert family_split(signature) == family_split(signature)


def test_binder_freezes_synthetic_core_and_shapes(tmp_path: Path) -> None:
    binder = SupportSpatialBinder(_checkpoint(tmp_path))
    output = binder(torch.randn(7, 21))
    assert output["selection_logits"].shape == (7,)
    assert output["direct_position_logits"].shape == (7, 16)
    assert output["source_bottleneck_logits"].shape == (7, 16)
    assert output["target_bottleneck_logits"].shape == (7, 16)
    assert not any(
        parameter.requires_grad
        for parameter in binder.factorized_core.parameters()
    )
