from __future__ import annotations

from pathlib import Path

import initialize_codet5_residual_from_checkpoint as converter
from initialize_codet5_residual_from_checkpoint import (
    _appended_module_kind,
    _target_config_overrides,
    remap_optimizer_state_by_name,
)
import torch
from torch import nn


class _Source(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(2, 2)
        self.last = nn.Linear(2, 1)


class _Target(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(2, 2)
        self.inserted = nn.Linear(2, 2)
        self.last = nn.Linear(2, 1)


def _step(optimizer: torch.optim.Optimizer, model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()


def test_optimizer_state_is_remapped_by_name_across_middle_insertion() -> None:
    source = _Source()
    source_optimizer = torch.optim.AdamW(source.parameters(), lr=3.0e-4)
    _step(source_optimizer, source)
    saved = source_optimizer.state_dict()
    source_names = [[name for name, _parameter in source.named_parameters()]]

    target = _Target()
    target_optimizer = torch.optim.AdamW(target.parameters(), lr=1.0e-4)
    target_names = [[name for name, _parameter in target.named_parameters()]]
    remapped, report = remap_optimizer_state_by_name(
        saved, source_names, target_optimizer, target_names
    )

    target_optimizer.load_state_dict(remapped)
    state_by_name = {
        name: target_optimizer.state[parameter]
        for name, parameter in target.named_parameters()
    }
    assert report["inherited_optimizer_parameter_count"] == 4
    assert report["inherited_optimizer_state_count"] == 4
    assert report["new_optimizer_parameters_with_empty_state"] == [
        "inserted.bias",
        "inserted.weight",
    ]
    assert not state_by_name["inserted.weight"]
    assert not state_by_name["inserted.bias"]
    for name in ("first.weight", "first.bias", "last.weight", "last.bias"):
        assert torch.equal(
            state_by_name[name]["exp_avg"],
            source_optimizer.state[dict(source.named_parameters())[name]]["exp_avg"],
        )


def test_only_audited_zero_start_modules_may_be_appended() -> None:
    assert (
        _appended_module_kind("core.support_codet5_encoder.project.3.weight")
        == "support_encoder"
    )
    assert (
        _appended_module_kind("core.support_edit_logit_prior.gate_weight")
        == "edit_prior"
    )
    assert _appended_module_kind("core.layers.0.weight") is None


def test_source_conversion_clears_stale_mixture_weights(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "all_config.yaml"
    config_path.write_text(
        "data_paths: [one, two, three]\n"
        "data_paths_test: [old-test]\n"
        "data_sampling_weights: [0.8, 0.15, 0.05]\n"
        "global_batch_size: 128\n"
        "load_checkpoint: old\n"
        "checkpoint_path: old\n"
        "run_name: old\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        converter,
        "load_synced_config",
        lambda raw, *, rank, world_size: raw,
    )
    result = converter._source_config_for_conversion(
        config_path, data_path=tmp_path / "pool"
    )
    assert list(result.data_paths) == [str(tmp_path / "pool")]
    assert list(result.data_paths_test) == []
    assert result.data_sampling_weights is None


def test_target_conversion_clears_stale_mixture_weights() -> None:
    overrides = _target_config_overrides(
        data_path=Path("/pool"), codet5_path=Path("/model"), seed=42
    )
    assert "data_paths=[/pool]" in overrides
    assert "++data_sampling_weights=null" in overrides


def test_target_conversion_selects_explicit_encoder_layers() -> None:
    overrides = _target_config_overrides(
        data_path=Path("/pool"),
        codet5_path=Path("/model"),
        seed=42,
        encoder_layer_indices=(0, 7, 15, 23),
    )
    assert "arch.support_codet5_encoder_layer_limit=0" in overrides
    assert "arch.support_codet5_encoder_layer_indices=[0,7,15,23]" in overrides
