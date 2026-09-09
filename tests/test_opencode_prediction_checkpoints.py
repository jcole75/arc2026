import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import opencode_prediction_checkpoints as checkpoints  # noqa: E402

from opencode_prediction_checkpoints import (  # noqa: E402
    _durable_write,
    checkpoint_curve,
    coherent_candidate,
    publish_checkpoint,
    score_candidate,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_coherent_candidate_binds_records_metadata_to_canonical_submission(tmp_path):
    submission = {"task": [{"attempt_1": [[1]]}]}
    sub_path = tmp_path / "pilot/submission.json"
    records_path = tmp_path / "pilot/records.json"
    write_json(sub_path, submission)
    canonical = json.dumps(submission, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode()
    write_json(records_path, {
        "metadata": {"last_checkpoint_submission_sha256": hashlib.sha256(canonical).hexdigest()},
        "records": [],
    })

    candidate = coherent_candidate(sub_path, records_path)

    assert candidate is not None
    assert candidate["submission_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert candidate["submission_raw_sha256"] != candidate["submission_sha256"]

    write_json(records_path, {
        "metadata": {"last_checkpoint_submission_sha256": "wrong"},
        "records": [],
    })
    assert coherent_candidate(sub_path, records_path) is None


def test_score_candidate_uses_full_task_denominator_and_keeps_failed_rows_visible():
    task_ids = ["a", "b", "c"]
    challenges = {
        "a": {"test": [{"input": [[0]]}, {"input": [[0]]}]},
        "b": {"test": [{"input": [[0]]}]},
        "c": {"test": [{"input": [[0]]}]},
    }
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]], "c": [[[4]]]}
    submission = {
        "a": [{"attempt_1": [[1]], "attempt_2": [[9]]},
              {"attempt_1": [[0]], "attempt_2": [[2]]}],
        "b": [{"attempt_1": None, "attempt_2": None}],
    }
    records = {"records": [
        {"task_id": "a", "test_index": 0, "attempt_1": [[1]]},
        {"task_id": "a", "test_index": 1, "attempt_1": [[0]]},
        # A terminal failed query is coverage, despite both slots being None.
        {"task_id": "b", "test_index": 0, "attempt_1": None, "attempt_2": None},
    ]}

    score = score_candidate(submission, task_ids, challenges, solutions, records)

    assert score["score_status"] == "interim"
    assert score["final"] is False
    assert score["expected_tasks"] == 3
    assert score["completed_tasks"] == 2
    assert score["expected_queries"] == 4
    assert score["completed_queries"] == 3
    assert score["full_denominator_top1_points"] == 0.5
    assert score["full_denominator_top2_points"] == 1.0
    assert score["full_denominator_top2_rate"] == 1.0 / 3.0
    assert score["official_top2_points"] is None
    assert score["task_scores"][1]["status"] == "complete"
    assert score["task_scores"][1]["top2_points"] == 0.0
    assert score["task_scores"][2]["status"] == "pending"


def test_score_candidate_does_not_reconstruct_missing_submission_from_records():
    task_ids = ["a"]
    challenges = {"a": {"test": [{"input": [[0]]}]}}
    solutions = {"a": [[[1]]]}
    records = {"records": [{"task_id": "a", "test_index": 0,
                              "attempt_1": [[1]], "attempt_2": None}]}

    score = score_candidate({}, task_ids, challenges, solutions, records)

    assert score["completed_tasks"] == 1
    assert score["full_denominator_top1_points"] == 0.0
    assert score["full_denominator_top2_points"] == 0.0


def test_publish_checkpoint_is_hash_addressed_durable_and_never_backdates(tmp_path):
    candidate = {
        "submission": {"a": [{"attempt_1": [[1]]}]},
        "submission_canonical": b'{"a":[{"attempt_1":[[1]]}]}',
        "submission_sha256": hashlib.sha256(b'{"a":[{"attempt_1":[[1]]}]}').hexdigest(),
        "submission_raw_sha256": "raw-sha",
        "records_sha256": "records-sha",
        "records": {"records": [{"task_id": "a"}]},
        "metadata": {"checkpoint_sequence": 7, "last_checkpoint_unix": 90.0,
                      "last_checkpoint_record_count": 1},
    }
    score = {
        "score_status": "interim", "final": False,
        "expected_tasks": 2, "completed_tasks": 1,
        "expected_queries": 2, "completed_queries": 1,
        "full_denominator_top1_points": 0.5,
        "full_denominator_top2_points": 0.5,
        "full_denominator_top1_rate": 0.25,
        "full_denominator_top2_rate": 0.25,
        "official_top1_points": None, "official_top2_points": None,
        "official_top1_rate": None, "official_top2_rate": None,
        "task_scores": [{"task_id": "a", "status": "complete"}],
    }
    directory = tmp_path / "prediction_checkpoints"

    first = publish_checkpoint(directory, candidate, score, started_unix=100.0,
                               observed_unix=130.0)
    second = publish_checkpoint(directory, candidate, score, started_unix=1.0,
                                observed_unix=999.0)

    assert first == second
    assert first["startup_inclusive_elapsed_seconds"] == 30.0
    assert first["source_checkpoint_unix"] == 90.0
    assert first["elapsed_basis"].endswith("never backdated")
    assert sorted(p.name for p in directory.iterdir()) == [
        f"{first['checkpoint_id']}.receipt.json",
        f"{candidate['submission_sha256']}.submission.json",
    ]
    curve = checkpoint_curve(directory)
    assert curve["count"] == 1
    assert curve["latest"]["observed_unix"] == 130.0


def test_identical_submission_gets_new_receipt_when_records_binding_changes(tmp_path):
    submission = b'{"a":[{"attempt_1":[[1]]}]}'
    candidate = {
        "submission": {"a": [{"attempt_1": [[1]]}]},
        "submission_canonical": submission,
        "submission_sha256": hashlib.sha256(submission).hexdigest(),
        "submission_raw_sha256": "raw", "records_sha256": "records-one",
        "records": {"records": []}, "metadata": {},
    }
    score = {"score_status": "interim", "final": False,
             "expected_tasks": 1, "completed_tasks": 0,
             "expected_queries": 1, "completed_queries": 0,
             "full_denominator_top1_points": 0.0,
             "full_denominator_top2_points": 0.0,
             "full_denominator_top1_rate": 0.0,
             "full_denominator_top2_rate": 0.0,
             "official_top1_points": None, "official_top2_points": None,
             "official_top1_rate": None, "official_top2_rate": None,
             "task_scores": []}
    first = publish_checkpoint(tmp_path, candidate, score, 100.0, 130.0)

    candidate["records_sha256"] = "records-two"
    candidate["records"] = {"records": [{"task_id": "a", "test_index": 0}]}
    score.update({"score_status": "final", "final": True, "completed_tasks": 1,
                  "completed_queries": 1, "full_denominator_top1_points": 1.0,
                  "full_denominator_top2_points": 1.0,
                  "full_denominator_top1_rate": 1.0,
                  "full_denominator_top2_rate": 1.0,
                  "official_top1_points": 1.0, "official_top2_points": 1.0,
                  "official_top1_rate": 1.0, "official_top2_rate": 1.0})
    second = publish_checkpoint(tmp_path, candidate, score, 100.0, 140.0)

    assert first["checkpoint_id"] != second["checkpoint_id"]
    assert first["submission_sha256"] == second["submission_sha256"]
    assert second["score_status"] == "final"
    assert len(list(tmp_path.glob("*.receipt.json"))) == 2


def test_publish_checkpoint_with_start_after_observation_has_no_negative_elapsed(tmp_path):
    candidate = {
        "submission": {}, "submission_canonical": b"{}",
        "submission_sha256": hashlib.sha256(b"{}").hexdigest(),
        "submission_raw_sha256": "raw", "records_sha256": "records",
        "records": {"records": []}, "metadata": {},
    }
    score = {"score_status": "interim", "final": False,
             "expected_tasks": 0, "completed_tasks": 0,
             "expected_queries": 0, "completed_queries": 0,
             "full_denominator_top1_points": 0,
             "full_denominator_top2_points": 0,
             "full_denominator_top1_rate": None,
             "full_denominator_top2_rate": None,
             "official_top1_points": None, "official_top2_points": None,
             "official_top1_rate": None, "official_top2_rate": None,
             "task_scores": []}

    receipt = publish_checkpoint(tmp_path, candidate, score, started_unix=200.0,
                                 observed_unix=199.0)

    assert receipt["startup_inclusive_elapsed_seconds"] is None


def test_durable_write_ignores_interrupted_hidden_temp_and_retries(tmp_path):
    destination = tmp_path / "immutable.json"
    (tmp_path / ".immutable.json.interrupted.tmp").write_bytes(b"partial")

    _durable_write(destination, b"complete")

    assert destination.read_bytes() == b"complete"
    assert (tmp_path / ".immutable.json.interrupted.tmp").read_bytes() == b"partial"


def test_durable_write_retry_after_atomic_link_interruption(tmp_path, monkeypatch):
    destination = tmp_path / "immutable.json"
    original_link = checkpoints.os.link
    interrupted = True

    def fail_once(source, target):
        nonlocal interrupted
        if interrupted:
            interrupted = False
            raise OSError("simulated atomic publish interruption")
        return original_link(source, target)

    monkeypatch.setattr(checkpoints.os, "link", fail_once)
    try:
        _durable_write(destination, b"complete")
    except OSError as exc:
        assert "simulated atomic publish interruption" in str(exc)
    else:
        raise AssertionError("simulated interruption unexpectedly succeeded")

    # An interrupted link must leave no visible final pathname or temp file.
    assert not destination.exists()
    assert not list(tmp_path.glob(".*.tmp"))

    _durable_write(destination, b"complete")
    assert destination.read_bytes() == b"complete"
