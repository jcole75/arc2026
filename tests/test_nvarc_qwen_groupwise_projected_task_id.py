from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split import (  # noqa: E402
    ProjectedGroupwisePromptEmbedding,
    add_projection_receipt,
    extract_run_dir,
    load_projection,
)


def make_module(mode: str = "factorized") -> ProjectedGroupwisePromptEmbedding:
    ProjectedGroupwisePromptEmbedding.projection_weight = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    return ProjectedGroupwisePromptEmbedding(tasks=2, views=4, virtual_tokens=2, token_dim=4, mode=mode)


def test_projected_rows_start_at_zero_and_projection_is_frozen() -> None:
    module = make_module()
    output = module(torch.empty(2, 0), torch.tensor([0, 7]))
    assert output.shape == (2, 2, 4)
    assert torch.count_nonzero(output) == 0
    assert module.task.requires_grad
    assert module.augmentation.requires_grad
    assert not module.projection.weight.requires_grad


def test_task_and_task_view_rows_are_indexed_independently() -> None:
    module = make_module()
    with torch.no_grad():
        module.task[1].fill_(1)
        module.augmentation[1, 3].fill_(2)
    output = module(torch.empty(2, 0), torch.tensor([4, 7]))
    expected_task_only = module.projection(torch.ones(3)).reshape(2, 4)
    expected_combined = module.projection(torch.full((3,), 3.0)).reshape(2, 4)
    assert torch.equal(output[0], expected_task_only)
    assert torch.equal(output[1], expected_combined)


def test_mode_freezes_only_the_unused_component() -> None:
    assert not make_module("shared").augmentation.requires_grad
    assert not make_module("flat").task.requires_grad


def test_projection_checkpoint_validation(tmp_path: Path) -> None:
    valid = tmp_path / "valid.pt"
    torch.save({"projection.weight": torch.ones(8, 3)}, valid)
    assert load_projection(valid).shape == (8, 3)
    invalid = tmp_path / "invalid.pt"
    torch.save({"other": torch.ones(1)}, invalid)
    with pytest.raises(ValueError, match="lacks projection"):
        load_projection(invalid)


def test_run_dir_parser_preserves_underlying_arguments(tmp_path: Path) -> None:
    assert extract_run_dir(["--model", "m", "--run-dir", str(tmp_path)]) == tmp_path


def test_projection_receipt_binds_checkpoint_and_code(tmp_path: Path) -> None:
    checkpoint = tmp_path / "projection.pt"
    torch.save({"projection.weight": torch.ones(8, 3)}, checkpoint)
    base = tmp_path / "base.py"
    wrapper = tmp_path / "wrapper.py"
    base.write_text("base\n", encoding="utf-8")
    wrapper.write_text("wrapper\n", encoding="utf-8")
    for name in ("config.json", "result.json"):
        (tmp_path / name).write_text("{}\n", encoding="utf-8")
    add_projection_receipt(tmp_path, checkpoint, base, wrapper)
    for name in ("config.json", "result.json"):
        payload = json.loads((tmp_path / name).read_text())
        assert payload["conditioning_checkpoint_sha256"]
        assert payload["conditioning_projection_trainable"] is False
        assert "fresh zero low-rank" in payload["conditioning_reuse_contract"]
