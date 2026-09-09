from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_opencode_solve_time.py"
SPEC = importlib.util.spec_from_file_location("opencode_solve_time", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write_result(path: Path, *, status: str = "frozen_complete") -> None:
    path.write_text(
        json.dumps(
            {
                "status": status,
                "panel": "synthetic-eval",
                "tasks": 3,
                "queries": 3,
                "official_top1_points": 1.5,
                "official_top2_points": 2.0,
                "startup_inclusive_candidate_seconds": 100.0,
                "startup_inclusive_service_seconds": 110.0,
                "concurrency": 2,
                "task_scores": [
                    {"task_id": "a", "top1": 1.0, "top2": 1.0},
                    {"task_id": "b", "top1": 0.5, "top2": 1.0},
                    {"task_id": "c", "top1": 0.0, "top2": 0.0},
                ],
            }
        )
    )


def test_result_uses_total_scheduled_tasks_and_startup_inclusive_time(tmp_path: Path) -> None:
    result_path = tmp_path / "RESULT.json"
    records_path = tmp_path / "records.json"
    _write_result(result_path)
    records_path.write_text(
        json.dumps(
            {
                "records": [
                    {"task_id": "a", "seconds": 40.0},
                    {"task_id": "b", "seconds": 30.0},
                    {"task_id": "b", "seconds": 30.0},
                    {"task_id": "c", "seconds": 20.0},
                ]
            }
        )
    )

    row = MODULE.analyze_result("synthetic", result_path, records_path=records_path)

    assert row["scheduled_tasks"] == 3
    assert row["scored_tasks"] == 3
    assert row["official_top1_rate"] == pytest.approx(0.5)
    assert row["official_top2_rate"] == pytest.approx(2.0 / 3.0)
    assert row["fully_solved_tasks_top2"] == 2
    assert row["official_top2_points_per_hour"] == pytest.approx(72.0)
    assert row["wall"]["service_seconds"] == 110.0
    assert row["records"]["record_count"] == 4
    assert row["records"]["realized_utilization_proxy"] == pytest.approx(0.45)


def test_unfrozen_result_is_rejected(tmp_path: Path) -> None:
    result_path = tmp_path / "RESULT.json"
    _write_result(result_path, status="running")
    with pytest.raises(ValueError, match="not frozen"):
        MODULE.analyze_result("synthetic", result_path)


def test_receipt_only_publication_does_not_backdate_final_score(tmp_path: Path) -> None:
    result_path = tmp_path / "RESULT.json"
    _write_result(result_path)
    publication = tmp_path / "publication_observations"
    publication.mkdir()
    (publication / "checkpoint_000001.receipt.json").write_text(
        json.dumps(
            {
                "checkpoint_sequence": 1,
                "observed_elapsed_seconds": 25.0,
                "source_checkpoint_unix": 10.0,
                "observed_unix": 11.0,
                "record_count": 1,
            }
        )
    )

    row = MODULE.analyze_result("synthetic", result_path, publication_path=publication)

    assert row["publication"]["receipt_count"] == 1
    assert row["publication"]["latest_observed_elapsed_seconds"] == 25.0
    assert row["publication"]["publication_score_status"] == "unavailable_without_host_scored_checkpoints"
    assert row["publication"]["first_correct_publication"] is None
    assert row["publication"]["final_result_not_backdated"] is True


def test_host_scored_publication_reports_first_positive_checkpoint(tmp_path: Path) -> None:
    result_path = tmp_path / "RESULT.json"
    _write_result(result_path)
    publication = tmp_path / "publication_observations"
    publication.mkdir()
    (publication / "checkpoint_000001.receipt.json").write_text(
        json.dumps({"checkpoint_sequence": 1, "observed_elapsed_seconds": 25.0})
    )
    score_path = tmp_path / "publication_scores.json"
    score_path.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "checkpoint_sequence": 1,
                        "observed_elapsed_seconds": 25.0,
                        "scheduled_tasks": 3,
                        "official_top1_points": 0.0,
                        "official_top2_points": 0.0,
                        "fully_solved_tasks_top2": 0,
                        "host_scored": True,
                    },
                    {
                        "checkpoint_sequence": 2,
                        "observed_elapsed_seconds": 45.0,
                        "scheduled_tasks": 3,
                        "official_top1_points": 1.0,
                        "official_top2_points": 1.0,
                        "fully_solved_tasks_top2": 1,
                        "host_scored": True,
                    },
                ]
            }
        )
    )

    row = MODULE.analyze_result(
        "synthetic", result_path, publication_path=publication, publication_score_path=score_path
    )

    first = row["publication"]["first_correct_publication"]
    assert first["first_nonzero_official_top2"]["observed_elapsed_seconds"] == 45.0
    assert first["first_exact_task_top2"]["checkpoint_sequence"] == 2
    assert row["publication"]["final_result_not_backdated"] is True


def test_partial_records_are_censored_and_do_not_claim_utilization(tmp_path: Path) -> None:
    result_path = tmp_path / "RESULT.json"
    records_path = tmp_path / "records.json"
    _write_result(result_path)
    records_path.write_text(
        json.dumps(
            {
                "records": [
                    {"task_id": "a", "seconds": 40.0, "model_result": {"timed_out": True}},
                    {"task_id": "b", "seconds": 30.0},
                ]
            }
        )
    )

    row = MODULE.analyze_result("synthetic", result_path, records_path=records_path)

    assert row["records"]["missing_task_ids"] == ["c"]
    assert row["records"]["timed_out_task_ids"] == ["a"]
    assert row["records"]["censored_or_missing"] is True
    assert row["records"]["realized_utilization_proxy"] is None


def test_timeout_marker_suppresses_utilization_even_with_all_durations(tmp_path: Path) -> None:
    result_path = tmp_path / "RESULT.json"
    records_path = tmp_path / "records.json"
    _write_result(result_path)
    records_path.write_text(
        json.dumps(
            {
                "records": [
                    {"task_id": "a", "seconds": 40.0},
                    {"task_id": "b", "seconds": 30.0},
                    {"task_id": "c", "seconds": 20.0, "timed_out": True},
                ]
            }
        )
    )

    row = MODULE.analyze_result("synthetic", result_path, records_path=records_path)

    assert row["records"]["duration_task_count"] == 3
    assert row["records"]["censored_or_missing"] is True
    assert row["records"]["realized_utilization_proxy"] is None


def test_frozen_publication_snapshots_are_scored_host_side(tmp_path: Path) -> None:
    publication = tmp_path / "publication_observations"
    publication.mkdir()
    (tmp_path / "GLOBAL_STARTED_UNIX").write_text("1000.0")
    panel_path = tmp_path / "panel.json"
    solutions_path = tmp_path / "solutions.json"
    panel_path.write_text(
        json.dumps(
            {
                "protocol": "arc-label-free-fixed-panels-v1",
                "panel_role": "confirmation",
                "confirm_task_ids": ["a", "b"],
                "dev_task_ids": [],
            }
        )
    )
    solutions_path.write_text(json.dumps({"a": [[[1]]], "b": [[[2]]]}))

    submission = {
        "a": [{"attempt_1": [[1]], "attempt_2": [[0]]}],
        "b": [{"attempt_1": [[0]], "attempt_2": [[2]]}],
    }
    raw_submission = json.dumps(submission).encode()
    (publication / "checkpoint_000007.submission.json").write_bytes(raw_submission)
    (publication / "checkpoint_000007.receipt.json").write_text(
        json.dumps(
            {
                "checkpoint_sequence": 7,
                "observed_elapsed_seconds": 42.5,
                "observed_unix": 1100.0,
                "submission_sha256": hashlib.sha256(raw_submission).hexdigest(),
            }
        )
    )
    (publication / "OBSERVER_COMPLETE").write_text("done")

    scores = MODULE.score_publication_snapshots(publication, panel_path, solutions_path)

    assert len(scores) == 1
    assert scores[0]["host_scored"] is True
    assert scores[0]["official_top1_points"] == pytest.approx(1.0)
    assert scores[0]["official_top2_points"] == pytest.approx(2.0)
    assert scores[0]["fully_solved_tasks_top2"] == 2
    assert scores[0]["observed_elapsed_seconds"] == pytest.approx(42.5)
    assert scores[0]["startup_inclusive_elapsed_seconds"] == pytest.approx(100.0)
    assert scores[0]["startup_inclusive_timing"] is True
    assert scores[0]["official_top2_points_per_hour"] == pytest.approx(72.0)
