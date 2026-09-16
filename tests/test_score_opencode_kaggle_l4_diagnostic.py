from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile

import pytest
from scripts.score_opencode_kaggle_l4_diagnostic import (
    EXPECTED_RUN_ID,
    ArtifactReader,
    score_paths,
)


def _write_case(
    root: Path,
    panel: dict,
    solutions: dict,
    submission: dict | None,
    records: dict | None,
    *,
    elapsed: float = 600.0,
) -> tuple[Path, Path, Path, Path | None, Path | None]:
    panel_path = root / "panel.json"
    solutions_path = root / "solutions.json"
    receipt_path = root / "FINAL_RECEIPT.json"
    panel_bytes = json.dumps(panel, separators=(",", ":")).encode()
    panel_path.write_bytes(panel_bytes)
    solutions_path.write_text(json.dumps(solutions), encoding="utf-8")
    receipt_path.write_text(
        json.dumps(
            {
                "run_id": EXPECTED_RUN_ID,
                "status": "public_predictions_banked",
                "elapsed_seconds": elapsed,
                "public_task_ids": list(panel),
                "query_labels_read": False,
                "embedded_payload_contains_query_labels": False,
                "solver_query_labels_available": False,
                "host_scoring_performed": False,
                "official_score_available": False,
                "panels": {"public": {"sha256": hashlib.sha256(panel_bytes).hexdigest()}},
                "phases": {"training": {"outcome_class": "runner_completed"}},
            }
        ),
        encoding="utf-8",
    )
    submission_path = None
    if submission is not None:
        submission_path = root / "submission.json"
        submission_path.write_text(json.dumps(submission), encoding="utf-8")
    records_path = None
    if records is not None:
        records_path = root / "records.json"
        records_path.write_text(json.dumps(records), encoding="utf-8")
    return receipt_path, panel_path, solutions_path, submission_path, records_path


def test_multiquery_fractional_top2_uses_full_task_macro_and_outer_clock(tmp_path: Path) -> None:
    panel = {
        "a": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}, {"input": [[3]]}],
        },
        "b": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[4]]}],
        },
    }
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    submission = {
        "a": [
            {"attempt_1": [[1]], "attempt_2": [[9]]},
            {"attempt_1": [[0]], "attempt_2": [[2]]},
        ]
    }
    records = {"records": [{"task_id": "a", "test_index": 0}, {"task_id": "a", "test_index": 1}]}
    receipt, panel_path, solutions_path, submission_path, records_path = _write_case(
        tmp_path, panel, solutions, submission, records
    )

    result = score_paths(
        receipt_path=receipt,
        panel_path=panel_path,
        solutions_path=solutions_path,
        submission_path=submission_path,
        records_path=records_path,
    )

    assert result["panel"]["task_count"] == 2
    assert result["panel"]["query_count"] == 3
    assert result["scores"]["official_top1_points"] == pytest.approx(0.5)
    assert result["scores"]["official_top2_points"] == pytest.approx(1.0)
    assert result["scores"]["official_equivalent_top1"] == pytest.approx(0.25)
    assert result["scores"]["official_equivalent_top2"] == pytest.approx(0.5)
    assert result["scores"]["query_top2_hits"] == 2
    assert result["coverage"]["available_queries"] == 2
    assert result["coverage"]["missing_task_ids"] == ["b"]
    assert result["timing"]["startup_inclusive_elapsed_seconds"] == 600.0
    assert result["timing"]["official_top2_points_per_startup_inclusive_hour"] == pytest.approx(6.0)
    assert result["run_outcome"]["infrastructure_failure"] is False
    assert result["run_outcome"]["budget_censored"] is False


def test_missing_tasks_and_queries_score_zero_with_panel_denominator(tmp_path: Path) -> None:
    panel = {
        "a": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}, {"input": [[3]]}],
        },
        "b": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[4]]}],
        },
        "c": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[5]]}, {"input": [[6]]}],
        },
    }
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]], "c": [[[4]], [[5]]]}
    submission = {"a": [{"attempt_1": [[1]], "attempt_2": None}]}
    records = {"records": [{"task_id": "a", "test_index": 0}]}
    receipt, panel_path, solutions_path, submission_path, records_path = _write_case(
        tmp_path, panel, solutions, submission, records, elapsed=900.0
    )

    result = score_paths(
        receipt_path=receipt,
        panel_path=panel_path,
        solutions_path=solutions_path,
        submission_path=submission_path,
        records_path=records_path,
    )

    assert result["panel"]["task_count"] == 3
    assert result["panel"]["query_count"] == 5
    assert result["scores"]["official_top1_points"] == pytest.approx(0.5)
    assert result["scores"]["official_top2_points"] == pytest.approx(0.5)
    assert result["scores"]["official_equivalent_top1"] == pytest.approx(1 / 6)
    assert result["coverage"]["status"] == "partial"
    assert result["coverage"]["missing_task_ids"] == ["b", "c"]
    assert result["coverage"]["missing_queries"] == ["a:1", "b:0", "c:0", "c:1"]
    assert result["records"]["record_count"] == 1
    assert result["tasks"][1]["status"] == "missing"
    assert result["tasks"][0]["missing_record_indices"] == [1]


def test_valid_one_cell_black_grid_is_scored_as_a_prediction(tmp_path: Path) -> None:
    panel = {
        "a": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
    }
    receipt, panel_path, solutions_path, submission_path, records_path = _write_case(
        tmp_path,
        panel,
        {"a": [[[0]]]},
        {"a": [{"attempt_1": [[0]], "attempt_2": None}]},
        None,
    )

    result = score_paths(
        receipt_path=receipt,
        panel_path=panel_path,
        solutions_path=solutions_path,
        submission_path=submission_path,
        records_path=records_path,
    )

    assert result["coverage"]["available_queries"] == 1
    assert result["scores"]["official_top1_points"] == pytest.approx(1.0)
    assert result["scores"]["official_top2_points"] == pytest.approx(1.0)


def test_training_timeout_is_censored_without_infrastructure_failure(tmp_path: Path) -> None:
    panel = {
        "a": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
    }
    receipt, panel_path, solutions_path, submission_path, records_path = _write_case(
        tmp_path, panel, {"a": [[[1]]]}, None, None
    )
    receipt_data = json.loads(receipt.read_text())
    receipt_data["status"] = "training_canary_failed_public_suppressed"
    receipt_data["phases"]["training"] = {
        "timed_out": True,
        "outcome_class": "budget_censored",
    }
    receipt.write_text(json.dumps(receipt_data), encoding="utf-8")

    result = score_paths(
        receipt_path=receipt,
        panel_path=panel_path,
        solutions_path=solutions_path,
        submission_path=submission_path,
        records_path=records_path,
    )

    assert result["run_outcome"]["budget_censored"] is True
    assert result["run_outcome"]["infrastructure_failure"] is False


def test_artifact_reader_accepts_tarball_path(tmp_path: Path) -> None:
    source = tmp_path / "FINAL_RECEIPT.json"
    source.write_text("{}\n", encoding="utf-8")
    archive_path = tmp_path / "diagnostic_artifacts.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(source, arcname="FINAL_RECEIPT.json")

    blob = ArtifactReader(archive_path).read(["FINAL_RECEIPT.json"], required=True)

    assert blob is not None
    assert blob.raw == b"{}\n"


def test_receipt_panel_hash_and_run_id_are_required(tmp_path: Path) -> None:
    panel = {
        "a": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
    }
    receipt, panel_path, solutions_path, submission_path, records_path = _write_case(
        tmp_path, panel, {"a": [[[1]]]}, {"a": [{"attempt_1": [[1]], "attempt_2": None}]}, None
    )
    receipt_data = json.loads(receipt.read_text())
    receipt_data["run_id"] = "wrong-run"
    receipt.write_text(json.dumps(receipt_data), encoding="utf-8")
    with pytest.raises(ValueError, match="run id mismatch"):
        score_paths(
            receipt_path=receipt,
            panel_path=panel_path,
            solutions_path=solutions_path,
            submission_path=submission_path,
            records_path=records_path,
        )
