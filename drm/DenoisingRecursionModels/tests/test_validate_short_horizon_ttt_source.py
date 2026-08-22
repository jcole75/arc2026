from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.validate_short_horizon_ttt_source import validate_short_horizon_ttt_source


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(tmp_path: Path, variant: str = "ema996") -> Path:
    checkpoint = tmp_path / "step_400"; checkpoint.write_bytes(b"weights")
    augmentation = tmp_path / "puzzle_dataset.py"; augmentation.write_text("implementation\n")
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status":"pass","adaptation_split":"train",
      "adaptation_test_set_mode":False,"train_rows":174,"test_query_rows":70,
      "query_labels_loaded_by_adaptation":False}))
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"status":"complete","selection_uses_query_labels":True,
      "winner":{"tag":variant,"checkpoint":str(checkpoint),"checkpoint_sha256":_sha(checkpoint)}}))
    record = tmp_path / "source.json"
    record.write_text(json.dumps({"status":"complete",
      "protocol":"dynamic_online_complete_group_leave_one_out",
      "effective_examples":25078,"optimizer_steps":400,
      "checkpoint":str(checkpoint),"checkpoint_sha256":_sha(checkpoint),
      "weight_variant":variant,"ema":variant=="ema996",
      "ema_rate":0.996 if variant=="ema996" else None,
      "held_target_excluded_from_support_context":True,"complete_task_groups_are_atomic":True,
      "stored_augmented_replay":False,"query_labels_loaded_by_ttt":False,
      "task_shared_augmentation_components":["dihedral","color_permutation"],
      "pair_shared_augmentation_components":["input_output_translation"],
      "augmentation_implementation":str(augmentation),"augmentation_implementation_sha256":_sha(augmentation),
      "ttt_data_separation_audit":str(audit),"ttt_data_separation_audit_sha256":_sha(audit),
      "selection_uses_query_labels":True,"selection_summary":str(summary)}))
    return record


@pytest.mark.parametrize("variant", ["ema996", "raw"])
def test_accepts_both_prespecified_weight_variants(tmp_path: Path, variant: str) -> None:
    assert validate_short_horizon_ttt_source(_record(tmp_path, variant))["weight_variant"] == variant


def test_rejects_excessive_exposure(tmp_path: Path) -> None:
    path=_record(tmp_path); payload=json.loads(path.read_text()); payload["effective_examples"]=100_000
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="exposure"): validate_short_horizon_ttt_source(path)


def test_rejects_mismatched_winner(tmp_path: Path) -> None:
    path=_record(tmp_path); payload=json.loads(path.read_text()); payload.update(weight_variant="raw",ema=False,ema_rate=None)
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="selection summary"): validate_short_horizon_ttt_source(path)
