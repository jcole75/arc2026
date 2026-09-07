from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from nvarc_qwen_task_aug_embedding_ttt import sha256  # noqa: E402
import summarize_nvarc_prediction_only_frontier as progress  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def make_arm(root: Path, arm: str, first: int, second: int) -> None:
    arm_root = root / arm
    config = {"arm": arm}
    submission = {"task": [{"attempt_1": [[first]], "attempt_2": [[second]]}]}
    write_json(arm_root / "config.json", config)
    write_json(arm_root / "submission.json", submission)
    result = {
        "prompt_enabled": False,
        "mode": "factorized",
        "score": None,
        "score_receipt": None,
        "elapsed_seconds": 3.0,
        "group_reports": [
            {
                "optimizer_steps": 2,
                "prompt_optimizer_steps": 0,
                "training_examples": 4,
                "ttt_seconds": 2.0,
                "decode_seconds": 1.0,
                "ttt_peak_allocated_bytes": 10,
                "decode_peak_allocated_bytes": 5,
            }
        ],
    }
    write_json(arm_root / "result.json", result)
    audit = {
        "status": "verified_prediction_only",
        "score_state": None,
        "config_sha256": sha256(arm_root / "config.json"),
        "result_sha256": sha256(arm_root / "result.json"),
        "submission_sha256": sha256(arm_root / "submission.json"),
        "requested_decode_views": 8,
        "valid_decode_views": 6,
    }
    write_json(arm_root / "prediction_audit.json", audit)
    (arm_root / "COMPLETE").touch()


def test_prediction_only_summary_and_pairwise_agreement(tmp_path: Path) -> None:
    write_json(tmp_path / "frontier_config.json", {"recipes": {"a": {}, "b": {}, "c": {}}})
    make_arm(tmp_path, "a", 1, 2)
    make_arm(tmp_path, "b", 1, 3)
    result = progress.summarize(tmp_path)
    assert result["status"] == "prediction_only_in_progress"
    assert result["audited_arm_count"] == 2
    assert result["pending_arms"] == ["c"]
    assert result["solutions_opened"] is False
    comparison = result["pairwise_prediction_agreement"][0]
    assert comparison["attempt_1_identical"] == 1
    assert comparison["two_attempt_record_identical"] == 0
    assert comparison["any_candidate_overlap"] == 1


def test_summary_rejects_scored_arm(tmp_path: Path) -> None:
    write_json(tmp_path / "frontier_config.json", {"recipes": {"a": {}}})
    make_arm(tmp_path, "a", 1, 2)
    result_path = tmp_path / "a" / "result.json"
    result = json.loads(result_path.read_text())
    result["score"] = {"exact": 1}
    write_json(result_path, result)
    with pytest.raises(ValueError, match="scored arm"):
        progress.summarize(tmp_path)


def test_parser_has_no_solutions_argument() -> None:
    destinations = {action.dest for action in progress.build_parser()._actions}
    assert "root" in destinations
    assert "solutions" not in destinations
