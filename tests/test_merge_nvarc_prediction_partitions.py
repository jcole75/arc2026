from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest
from scripts import merge_nvarc_prediction_partitions as merge


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def make_partition(root: Path, task_id: str, *, fallback: bool = False) -> None:
    root.mkdir()
    summary = {
        "task_ids": [task_id],
        "prediction_only": True,
        "solutions_path": None,
        "score": None,
        "label_safety": merge.LABEL_SAFETY,
        "model_path": "/model",
        "executed_settings": {"train_aug_count": 8},
        "elapsed_seconds": 2.0,
        "result_keys": [] if fallback else [f"{task_id}_0"],
        "decoded_result_keys": [] if fallback else [f"{task_id}_0"],
        "fallback_result_keys": [f"{task_id}_0"] if fallback else [],
        "worker_queue_drained": fallback,
        "expected_result_keys": [f"{task_id}_0"],
    }
    submission = {task_id: [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    write_json(root / "summary.json", summary)
    write_json(root / "submission.json", submission)
    write_json(
        root / "prediction_audit.json",
        {
            "status": "verified_prediction_only",
            "run_dir": str(root.resolve()),
            "summary_sha256": digest(root / "summary.json"),
            "submission_sha256": digest(root / "submission.json"),
        },
    )
    (root / "COMPLETE").touch()
    (root / "PREDICTION_VERIFIED").touch()


def test_merges_disjoint_prediction_only_partitions(tmp_path: Path, monkeypatch) -> None:
    first, second, output = tmp_path / "first", tmp_path / "second", tmp_path / "output"
    make_partition(first, "task_1")
    make_partition(second, "task_2")
    challenges = tmp_path / "challenges.json"
    write_json(challenges, {"task_1": {"test": [{"input": [[0]]}]}, "task_2": {"test": [{"input": [[0]]}]}})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge",
            "--run-dir",
            str(first),
            "--run-dir",
            str(second),
            "--output-dir",
            str(output),
            "--challenges",
            str(challenges),
            "--expected-task-ids",
            "task_1,task_2",
        ],
    )
    assert merge.main() == 0
    assert list(json.loads((output / "submission.json").read_text())) == ["task_1", "task_2"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["prediction_only"] is True
    assert summary["elapsed_seconds"] == 4.0
    assert json.loads((output / "merge_receipt.json").read_text())["status"] == "merged_prediction_only"


def test_rejects_overlapping_partitions(tmp_path: Path, monkeypatch) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    make_partition(first, "task_1")
    make_partition(second, "task_1")
    challenges = tmp_path / "challenges.json"
    write_json(challenges, {"task_1": {"test": [{"input": [[0]]}]}})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge",
            "--run-dir",
            str(first),
            "--run-dir",
            str(second),
            "--output-dir",
            str(tmp_path / "output"),
            "--challenges",
            str(challenges),
            "--expected-task-ids",
            "task_1",
        ],
    )
    with pytest.raises(ValueError, match="overlapping"):
        merge.main()


def test_merges_explicit_fallback_partition(tmp_path: Path, monkeypatch) -> None:
    first, second, output = tmp_path / "first", tmp_path / "second", tmp_path / "output"
    make_partition(first, "task_1", fallback=True)
    make_partition(second, "task_2")
    challenges = tmp_path / "challenges.json"
    write_json(challenges, {"task_1": {"test": [{"input": [[0]]}]}, "task_2": {"test": [{"input": [[0]]}]}})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge",
            "--run-dir",
            str(first),
            "--run-dir",
            str(second),
            "--output-dir",
            str(output),
            "--challenges",
            str(challenges),
            "--expected-task-ids",
            "task_1,task_2",
        ],
    )
    assert merge.main() == 0
    receipt = json.loads((output / "merge_receipt.json").read_text())
    assert receipt["partitions"][0]["fallback_result_keys"] == ["task_1_0"]
