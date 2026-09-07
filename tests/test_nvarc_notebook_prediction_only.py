from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
from scripts import audit_nvarc_notebook_prediction_only as audit
from scripts import score_nvarc_notebook_prediction as score


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture_run(tmp_path: Path) -> tuple[Path, Path, Path]:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    challenges = tmp_path / "challenges.json"
    solutions = tmp_path / "solutions.json"
    write_json(
        challenges,
        {"task_a": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}},
    )
    write_json(solutions, {"task_a": [[[4]]]})
    write_json(run_dir / "submission.json", {"task_a": [{"attempt_1": [[4]], "attempt_2": [[0]]}]})
    write_json(
        run_dir / "summary.json",
        {
            "task_ids": ["task_a"],
            "run_valid": True,
            "prediction_only": True,
            "solutions_path": None,
            "score": None,
            "label_safety": {
                "scored_in_prediction_process": False,
                "solutions_file_opened": False,
                "solutions_opened_after_worker_returned": False,
                "test_outputs_available_to_worker": False,
            },
            "expected_result_keys": ["task_a_0"],
            "decoded_result_keys": ["task_a_0"],
            "result_keys": ["task_a_0"],
            "elapsed_seconds": 12.5,
        },
    )
    (run_dir / "PREDICTION_COMPLETE").touch()
    return run_dir, challenges, solutions


def test_prediction_audit_then_host_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir, challenges, solutions = fixture_run(tmp_path)
    audit_path = tmp_path / "prediction_audit.json"
    score_path = tmp_path / "score.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--run-dir", str(run_dir), "--challenges", str(challenges), "--output", str(audit_path)],
    )
    assert audit.main() == 0
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--run-dir",
            str(run_dir),
            "--prediction-audit",
            str(audit_path),
            "--solutions",
            str(solutions),
            "--output",
            str(score_path),
        ],
    )
    assert score.main() == 0
    receipt = json.loads(score_path.read_text(encoding="utf-8"))
    assert receipt["score"]["exact_task_count"] == 1
    assert receipt["score"]["macro_best_attempt_cell_accuracy"] == 1.0


def test_prediction_audit_rejects_inline_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir, challenges, _solutions = fixture_run(tmp_path)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["score"] = 1.0
    write_json(summary_path, summary)
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--run-dir", str(run_dir), "--challenges", str(challenges), "--output", str(tmp_path / "audit.json")],
    )
    with pytest.raises(SystemExit, match="contains a score"):
        audit.main()


def test_prediction_audit_accepts_explicit_drained_worker_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, challenges, _solutions = fixture_run(tmp_path)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["decoded_result_keys"] = []
    summary["result_keys"] = []
    summary["fallback_result_keys"] = ["task_a_0"]
    summary["worker_queue_drained"] = True
    write_json(summary_path, summary)
    output = tmp_path / "audit.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--run-dir", str(run_dir), "--challenges", str(challenges), "--output", str(output)],
    )
    assert audit.main() == 0
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt["fallback_result_keys"] == ["task_a_0"]
    assert receipt["fallback_result_count"] == 1


def test_prediction_audit_rejects_unproven_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir, challenges, _solutions = fixture_run(tmp_path)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["decoded_result_keys"] = []
    summary["result_keys"] = []
    summary["fallback_result_keys"] = ["task_a_0"]
    write_json(summary_path, summary)
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--run-dir", str(run_dir), "--challenges", str(challenges), "--output", str(tmp_path / "audit.json")],
    )
    with pytest.raises(SystemExit, match="drained-worker"):
        audit.main()
