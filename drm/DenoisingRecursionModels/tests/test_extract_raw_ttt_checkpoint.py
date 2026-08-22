from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.extract_raw_ttt_checkpoint import build_raw_checkpoint, extract


def _payloads() -> tuple[dict, dict]:
    raw = {"weight": torch.tensor([2.0]), "buffer": torch.tensor([3])}
    ema = {"weight": torch.tensor([1.0]), "buffer": torch.tensor([3])}
    training = {
        "stage": "full_weight_ttt_training_state",
        "step": 800,
        "source_checkpoint": "/model/step_1600000",
        "model_state_dict": raw,
    }
    checkpoint = {
        "format_version": 2,
        "stage": "full_weight_ttt",
        "step": 800,
        "source_checkpoint": "/model/step_1600000",
        "model_state_dict": ema,
        "ema": True,
        "ema_rate": 0.999,
        "is_final": True,
        "config": {"lr": 1e-5},
    }
    return training, checkpoint


def test_build_raw_checkpoint_preserves_lineage_and_replaces_weights() -> None:
    training, checkpoint = _payloads()
    result = build_raw_checkpoint(training, checkpoint)
    assert result["model_state_dict"]["weight"].item() == 2.0
    assert result["config"] == {"lr": 1e-5}
    assert result["ema"] is False
    assert result["ema_rate"] is None
    assert result["is_final"] is False
    assert result["diagnostic_variant"] == "raw_ttt_learner"
    assert result["diagnostic_source_training_state_step"] == 800


@pytest.mark.parametrize("field", ["step", "source_checkpoint"])
def test_build_raw_checkpoint_rejects_lineage_mismatch(field: str) -> None:
    training, checkpoint = _payloads()
    checkpoint[field] = "different" if field == "source_checkpoint" else 400
    with pytest.raises(ValueError, match="do not match"):
        build_raw_checkpoint(training, checkpoint)


def test_build_raw_checkpoint_rejects_key_mismatch() -> None:
    training, checkpoint = _payloads()
    del training["model_state_dict"]["buffer"]
    with pytest.raises(ValueError, match="parameter keys differ"):
        build_raw_checkpoint(training, checkpoint)


def test_extract_writes_loadable_checkpoint_atomically(tmp_path: Path) -> None:
    training, checkpoint = _payloads()
    training_path = tmp_path / "training.pt"
    ema_path = tmp_path / "ema.pt"
    output = tmp_path / "raw.pt"
    torch.save(training, training_path)
    torch.save(checkpoint, ema_path)

    extract(training_path, ema_path, output)

    result = torch.load(output, map_location="cpu", weights_only=False)
    assert result["model_state_dict"]["weight"].item() == 2.0
    assert not list(tmp_path.glob(".raw.pt.tmp-*"))
