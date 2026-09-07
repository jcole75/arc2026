from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_nvarc_task_id_batch_frontier as analyzer  # noqa: E402


def write_prediction_only_arm(root: Path, *, inline_score: bool = False) -> None:
    arm = root / "zero_support"
    arm.mkdir(parents=True)
    submission = {"task_0": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    analyzer.atomic_json(arm / "submission.json", submission)
    config = {"task_ids": ["task_0"], "prompt_contract": "input only"}
    analyzer.atomic_json(arm / "config.json", config)
    result = {
        **config,
        "status": "complete",
        "mode": "factorized",
        "prompt_enabled": False,
        "model": "/model",
        "train_batch_size": 1,
        "decode_batch_size": 32,
        "prompt_learning_rate": 1e-4,
        "prompt_steps": None,
        "lora_learning_rate": 5e-5,
        "conditioning_checkpoint": None,
        "conditioning_checkpoint_sha256": None,
        "submission_sha256": analyzer.sha256(arm / "submission.json"),
        "score": {"task_hits": 1} if inline_score else None,
        "score_receipt": {"solutions": "/labels"} if inline_score else None,
        "task_reports": [
            {
                "initial_loss": None,
                "final_loss": None,
                "training_examples": 0,
                "optimizer_steps": 0,
                "prompt_optimizer_steps": 0,
                "ttt_seconds": 0.0,
                "decode_seconds": 1.0,
                "ttt_peak_allocated_bytes": 10,
                "decode_peak_allocated_bytes": 20,
            }
        ],
    }
    analyzer.atomic_json(arm / "result.json", result)
    (arm / "COMPLETE").touch()


def test_prediction_only_analysis_handles_zero_support_after_frontier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_prediction_only_arm(tmp_path)
    (tmp_path / "FRONTIER_COMPLETE").touch()
    solutions = tmp_path / "solutions.json"
    solutions.write_text('{"task_0": [[[1]]]}\n', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze",
            "--run-root",
            str(tmp_path),
            "--solutions",
            str(solutions),
            "--require-prediction-only",
        ],
    )

    assert analyzer.main() == 0

    result = json.loads((tmp_path / "analysis.json").read_text())
    assert result["solutions_opened_after_frontier_complete"] is True
    assert result["prediction_only_required"] is True
    assert result["arms"][0]["exact_task_count"] == 1
    assert result["arms"][0]["mean_initial_loss"] is None
    assert result["arms"][0]["mean_final_loss"] is None
    assert result["arms"][0]["ttt_examples_per_second"] is None
    assert len(result["prediction_receipts"]) == 1


def test_prediction_only_violation_is_rejected_before_solutions_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_prediction_only_arm(tmp_path, inline_score=True)
    (tmp_path / "FRONTIER_COMPLETE").touch()
    malformed_solutions = tmp_path / "malformed-solutions.json"
    malformed_solutions.write_text("not json", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze",
            "--run-root",
            str(tmp_path),
            "--solutions",
            str(malformed_solutions),
            "--require-prediction-only",
        ],
    )

    with pytest.raises(ValueError, match="prediction-only arm contains inline scoring"):
        analyzer.main()


def test_solutions_are_not_read_before_frontier_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    malformed_solutions = tmp_path / "malformed-solutions.json"
    malformed_solutions.write_text("not json", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze", "--run-root", str(tmp_path), "--solutions", str(malformed_solutions)],
    )

    with pytest.raises(FileNotFoundError, match="before FRONTIER_COMPLETE"):
        analyzer.main()
