from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.validate_online_ttt_source import validate_online_ttt_source


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "step_123"
    implementation = tmp_path / "puzzle_dataset.py"
    separation = tmp_path / "separation.json"
    checkpoint.write_bytes(b"checkpoint")
    implementation.write_text("implementation\n", encoding="utf-8")
    separation.write_text(json.dumps({
        "status": "pass",
        "adaptation_split": "train",
        "adaptation_test_set_mode": False,
        "train_rows": 174,
        "test_query_rows": 70,
        "query_labels_loaded_by_adaptation": False,
    }), encoding="utf-8")
    record = tmp_path / "source.json"
    record.write_text(json.dumps({
        "status": "complete",
        "protocol": "dynamic_online_complete_group_leave_one_out",
        "effective_examples": 100_001,
        "ema": True,
        "ema_rate": 0.999,
        "held_target_excluded_from_support_context": True,
        "complete_task_groups_are_atomic": True,
        "stored_augmented_replay": False,
        "query_labels_loaded_by_ttt": False,
        "task_shared_augmentation_components": ["dihedral", "color_permutation"],
        "pair_shared_augmentation_components": ["input_output_translation"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "augmentation_implementation": str(implementation),
        "augmentation_implementation_sha256": _sha256(implementation),
        "ttt_data_separation_audit": str(separation),
        "ttt_data_separation_audit_sha256": _sha256(separation),
    }), encoding="utf-8")
    return record


def test_validator_accepts_complete_hash_bound_source(tmp_path: Path) -> None:
    record = validate_online_ttt_source(_record(tmp_path), minimum_examples=100_000)
    assert record["effective_examples"] == 100_001


def test_validator_rejects_tampered_augmentation_implementation(tmp_path: Path) -> None:
    record = _record(tmp_path)
    (tmp_path / "puzzle_dataset.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_online_ttt_source(record, minimum_examples=100_000)


def test_validator_rejects_missing_transform_contract(tmp_path: Path) -> None:
    record = _record(tmp_path)
    payload = json.loads(record.read_text(encoding="utf-8"))
    payload.pop("task_shared_augmentation_components")
    record.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="task-shared"):
        validate_online_ttt_source(record, minimum_examples=100_000)


def test_validator_rejects_missing_ema_contract(tmp_path: Path) -> None:
    record = _record(tmp_path)
    payload = json.loads(record.read_text(encoding="utf-8"))
    payload["ema"] = False
    record.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="EMA"):
        validate_online_ttt_source(record, minimum_examples=100_000)
