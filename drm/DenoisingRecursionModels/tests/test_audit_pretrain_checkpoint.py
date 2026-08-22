from pathlib import Path

import pytest
import torch

from scripts.audit_pretrain_checkpoint import audit_checkpoint


def _write_checkpoint(path: Path, *, step: int = 15) -> None:
    torch.save(
        {
            "format_version": 2,
            "step": step,
            "total_steps": 20,
            "model_state_dict": {
                "model.core.weight": torch.ones(2),
                "model.core.input_denoiser.weight": torch.zeros(3),
            },
            "optimizer_state_dicts": [
                {"state": {0: {"step": torch.tensor(15)}}, "param_groups": []}
            ],
        },
        path,
    )


def test_audit_checkpoint_records_recovery_state(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step_15"
    _write_checkpoint(checkpoint)

    report = audit_checkpoint(
        checkpoint,
        expected_step=15,
        expected_total_steps=20,
        required_model_key_fragment="input_denoiser",
        expected_required_key_count=1,
        require_optimizer_state=True,
    )

    assert report["status"] == "pass"
    assert report["model_tensor_count"] == 2
    assert report["required_model_key_count"] == 1
    assert report["populated_optimizer_state_counts"] == [1]
    assert len(report["checkpoint_sha256"]) == 64


def test_audit_checkpoint_rejects_wrong_step(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step_15"
    _write_checkpoint(checkpoint)

    with pytest.raises(ValueError, match="unexpected step"):
        audit_checkpoint(
            checkpoint,
            expected_step=16,
            expected_total_steps=20,
        )


def test_audit_checkpoint_rejects_missing_required_tensors(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step_15"
    _write_checkpoint(checkpoint)

    with pytest.raises(ValueError, match="no model key"):
        audit_checkpoint(
            checkpoint,
            expected_step=15,
            expected_total_steps=20,
            required_model_key_fragment="not_present",
        )


def test_audit_checkpoint_rejects_wrong_required_tensor_count(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step_15"
    _write_checkpoint(checkpoint)

    with pytest.raises(ValueError, match="found 1 keys.*expected 2"):
        audit_checkpoint(
            checkpoint,
            expected_step=15,
            expected_total_steps=20,
            required_model_key_fragment="input_denoiser",
            expected_required_key_count=2,
        )


def test_audit_checkpoint_rejects_forbidden_tensors(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step_15"
    _write_checkpoint(checkpoint)

    with pytest.raises(ValueError, match="forbidden model keys"):
        audit_checkpoint(
            checkpoint,
            expected_step=15,
            expected_total_steps=20,
            forbidden_model_key_fragment="input_denoiser",
        )


def test_audit_checkpoint_can_skip_full_file_hash(tmp_path: Path) -> None:
    checkpoint = tmp_path / "step_15"
    _write_checkpoint(checkpoint)

    report = audit_checkpoint(
        checkpoint,
        expected_step=15,
        expected_total_steps=20,
        compute_sha256=False,
    )

    assert report["checkpoint_sha256"] is None
