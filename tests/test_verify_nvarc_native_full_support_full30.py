from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from scripts import verify_nvarc_native_full_support_full30 as verify


def test_independent_score_counts_shape_and_best_attempt() -> None:
    submission = {
        "task_1": [{"attempt_1": [[1, 2]], "attempt_2": [[1, 0]]}],
        "task_2": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
    }
    solutions = {"task_1": [[[1, 2]]], "task_2": [[[5]]]}
    score = verify.independent_score(submission, solutions, ["task_1", "task_2"])

    assert score["exact_tasks"] == ["task_1"]
    assert score["exact_task_count"] == 1
    assert score["valid_shape_attempts"] == 4
    assert score["attempt_count"] == 4
    assert score["macro_best_attempt_cell_accuracy"] == 0.5


def test_independent_score_invalid_shape_scores_zero() -> None:
    score = verify.independent_score(
        {"task_1": [{"attempt_1": [[1]], "attempt_2": [[1, 0]]}]},
        {"task_1": [[[1, 2]]]},
        ["task_1"],
    )
    assert score["valid_shape_attempts"] == 1
    assert score["macro_best_attempt_cell_accuracy"] == 0.5


def test_verify_manifest_detects_drift(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps({"ok": True}) + "\n", encoding="utf-8")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  artifact.json\n", encoding="utf-8")

    assert verify.verify_manifest(tmp_path) == {"artifact.json": digest}
    artifact.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        verify.verify_manifest(tmp_path)
