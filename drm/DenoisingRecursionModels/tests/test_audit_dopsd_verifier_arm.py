import json
from pathlib import Path

import pytest
import torch

from scripts.audit_dopsd_verifier_arm import audit_dopsd_verifier_arm


def _write_checkpoint(path: Path, *, value: float, step: int, total: int = 2) -> None:
    torch.save(
        {
            "step": step,
            "total_steps": total,
            "model_state_dict": {
                "model.weight": torch.tensor([value]),
                "model.input_denoiser.weight": torch.tensor([3.0]),
            },
        },
        path,
    )


def _write_case(tmp_path: Path, *, verifier: str, active: bool, changed: bool):
    source, checkpoint = tmp_path / "source.pt", tmp_path / "checkpoint.pt"
    _write_checkpoint(source, value=1.0, step=6250)
    _write_checkpoint(checkpoint, value=2.0 if changed else 1.0, step=2)
    semantics = {
        "exact": "exact_support_output",
        "cell_validity": "squared_cell_accuracy_times_spatial_validity",
        "none": "none_all_eligible_support_rows",
    }[verifier]
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "token_objective": "dopsd",
                "exact_reward_mode": "decoded",
                "dopsd_verifier": semantics,
            }
        )
    )
    metrics = tmp_path / "metrics.jsonl"
    rows = []
    for step in (1, 2):
        rows.append(
            {
                "step": step,
                "train/optimizer_updates": step,
                "train/grad_norm": 0.5 if active else 0.0,
                "rl/dopsd_verified_row_fraction": 0.25 if active else 0.0,
                "rl/dopsd_active_row_fraction": 0.25 if active else 0.0,
                "rl/dopsd_eligible_cell_fraction": 0.1 if active else 0.0,
            }
        )
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source, checkpoint, metadata, metrics


def _audit(tmp_path: Path, *, verifier: str, active: bool, changed: bool):
    source, checkpoint, metadata, metrics = _write_case(
        tmp_path, verifier=verifier, active=active, changed=changed
    )
    return audit_dopsd_verifier_arm(
        source_path=source,
        checkpoint_path=checkpoint,
        metadata_path=metadata,
        metrics_path=metrics,
        verifier=verifier,
        expected_checkpoint_step=2,
        expected_total_steps=2,
        frozen_key_fragment="input_denoiser",
    )


def test_accepts_active_dense_arm(tmp_path: Path) -> None:
    result = _audit(tmp_path, verifier="cell_validity", active=True, changed=True)
    assert result["status"] == "pass"
    assert result["changed_non_frozen_tensor_count"] == 1


def test_records_honestly_inactive_decoded_arm(tmp_path: Path) -> None:
    result = _audit(tmp_path, verifier="exact", active=False, changed=False)
    assert result["status"] == "inactive_no_decoded_exact_rows"
    assert result["changed_non_frozen_tensor_count"] == 0


def test_rejects_inactive_dense_arm(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dense dOPSD arm has no active rows"):
        _audit(tmp_path, verifier="none", active=False, changed=False)


def test_rejects_inactive_decoded_arm_that_changes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unexpectedly changed"):
        _audit(tmp_path, verifier="exact", active=False, changed=True)


def test_rejects_content_only_metadata(tmp_path: Path) -> None:
    source, checkpoint, metadata, metrics = _write_case(
        tmp_path, verifier="exact", active=False, changed=False
    )
    payload = json.loads(metadata.read_text())
    payload["exact_reward_mode"] = "content_only"
    metadata.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="decoded-exact"):
        audit_dopsd_verifier_arm(
            source_path=source,
            checkpoint_path=checkpoint,
            metadata_path=metadata,
            metrics_path=metrics,
            verifier="exact",
            expected_checkpoint_step=2,
            expected_total_steps=2,
            frozen_key_fragment="input_denoiser",
        )
