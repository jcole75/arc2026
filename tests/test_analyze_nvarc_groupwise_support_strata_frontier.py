from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_nvarc_groupwise_support_strata_frontier as analyzer  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def make_arm(root: Path, arm: str, exact: bool) -> None:
    arm_root = root / arm
    predictions = {
        task: [
            {
                "attempt_1": [[1 if exact else 0]],
                "attempt_2": [[0]],
            }
        ]
        for task in ("a", "b")
    }
    write_json(arm_root / "submission.json", predictions)
    result = {
        "schema": "nvarc-groupwise-support-strata-merged-v1",
        "status": "complete",
        "task_ids": ["a", "b"],
        "score": None,
        "score_receipt": None,
        "submission_sha256": analyzer.sha256(arm_root / "submission.json"),
        "matched_recipe": {
            "model": "/model",
            "prompt_enabled": arm == "id",
            "mode": "factorized",
            "conditioning_checkpoint_sha256": "a" * 64 if arm == "id" else None,
            "steps_per_group": 256,
            "prompt_steps": 128 if arm == "id" else 0,
        },
        "stratum_learning_rates": {"2": {"prompt_learning_rate": 0.002, "lora_learning_rate": 0.0001}},
        "global_optimizer_updates": 256,
        "task_update_contributions": 512,
        "training_examples": 512,
        "ttt_seconds": 20.0 if arm == "id" else 10.0,
        "decode_seconds": 30.0,
        "peak_ttt_allocated_bytes": 100,
        "peak_decode_allocated_bytes": 200,
    }
    write_json(arm_root / "result.json", result)
    write_json(
        arm_root / "prediction_audit.json",
        {
            "status": "verified_prediction_only",
            "score_state": None,
            "result_sha256": analyzer.sha256(arm_root / "result.json"),
            "submission_sha256": analyzer.sha256(arm_root / "submission.json"),
        },
    )
    (arm_root / "COMPLETE").touch()


def fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "frontier"
    write_json(root / "frontier_config.json", {"recipes": {"id": {}, "no_id": {}}})
    make_arm(root, "id", True)
    make_arm(root, "no_id", False)
    solutions = tmp_path / "solutions.json"
    write_json(solutions, {"a": [[[1]]], "b": [[[1]]]})
    return root, solutions


def test_scores_only_after_frontier_complete(tmp_path: Path) -> None:
    root, solutions = fixture(tmp_path)
    with pytest.raises(ValueError, match="refusing to open solutions"):
        analyzer.analyze(root, solutions)
    (root / "FRONTIER_COMPLETE").touch()
    result = analyzer.analyze(root, solutions)
    assert result["selected_arm"] == "id"
    by_arm = {row["arm"]: row for row in result["records"]}
    assert by_arm["id"]["score"]["exact_task_count"] == 2
    assert by_arm["no_id"]["score"]["exact_task_count"] == 0
    assert result["solutions_opened_after_frontier_complete"] is True


def test_rejects_prediction_hash_drift(tmp_path: Path) -> None:
    root, solutions = fixture(tmp_path)
    (root / "FRONTIER_COMPLETE").touch()
    write_json(root / "id/submission.json", {"a": [], "b": []})
    with pytest.raises(ValueError, match="submission hash drift"):
        analyzer.analyze(root, solutions)


def test_rejects_incomplete_expected_arm(tmp_path: Path) -> None:
    root, solutions = fixture(tmp_path)
    (root / "FRONTIER_COMPLETE").touch()
    (root / "no_id/COMPLETE").unlink()
    with pytest.raises(ValueError, match="incomplete arm"):
        analyzer.analyze(root, solutions)
