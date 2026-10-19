from __future__ import annotations

import pytest

from src.modules.nvarc_opencode_ensemble import (
    build_opencode_jobs,
    classify_nvarc_slots,
    merge_nvarc_with_opencode,
    summarize_slot_report,
    validate_slot_report,
    verify_retained_nvarc_slots,
)


def _fixture():
    challenges = {
        "task": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[4]]}],
        }
    }
    submission = {
        "task": [
            {"attempt_1": [[7]], "attempt_2": [[8]]},
            {"attempt_1": [[9]], "attempt_2": [[6]]},
        ]
    }
    slots = classify_nvarc_slots(submission, challenges, preserve_all_valid_candidates=True)
    row = slots["task"][0]
    row["replaceable"] = ["attempt_2"]
    row["kgmon_admission"] = {
        "metric": "score_kgmon",
        "top1_score": 0.125,
        "top1_grid": [[7]],
    }
    return challenges, submission, slots


def _record(candidate, **extra):
    return {
        "task_id": "task",
        "test_index": 0,
        "code_candidate_final": candidate,
        "code_candidate_source": "final_code",
        "source_written": True,
        "training_ok_final": True,
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
        **extra,
    }


def _nan_admission(row):
    row["kgmon_admission"] = {
        "metric": "score_kgmon",
        "top1_score": float("nan"),
        "top1_grid": [[7]],
    }


def _wrong_grid_admission(row):
    row["kgmon_admission"] = {
        "metric": "score_kgmon",
        "top1_score": 0.125,
        "top1_grid": [[6]],
    }


def test_replaceable_job_keeps_empty_bookkeeping_and_orders_by_kgmon():
    challenges, submission, slots = _fixture()
    validate_slot_report(slots, challenges, baseline_submission=submission)

    jobs = build_opencode_jobs(slots, challenges, baseline_submission=submission)
    assert jobs == [
        {
            "task_id": "task",
            "queries": [
                {
                    "test_index": 0,
                    "empty_slots": [],
                    "replaceable_slots": ["attempt_2"],
                    "kgmon_score": 0.125,
                }
            ],
            "all_test_indices": [0, 1],
            "priority": 1,
            "task_order": 0,
            "kgmon_score": 0.125,
        }
    ]
    summary = summarize_slot_report(slots)
    assert summary["replaceable_query_count"] == 1
    assert summary["replaceable_task_ids"] == ["task"]
    assert summary["replaceable_kgmon_min"] == 0.125


def test_empty_attempt_2_kgmon_score_is_exposed_for_job_priority():
    challenges = {
        "task": {
            "train": [],
            "test": [{"input": [[3]]}],
        }
    }
    submission = {"task": [{"attempt_1": [[7]], "attempt_2": [[0]]}]}
    slots = classify_nvarc_slots(submission, challenges)
    slots["task"][0]["kgmon_admission"] = {
        "metric": "score_kgmon",
        "top1_score": 3,
        "top1_grid": [[7]],
    }

    jobs = build_opencode_jobs(slots, challenges, baseline_submission=submission)
    assert jobs[0]["queries"] == [
        {"test_index": 0, "empty_slots": ["attempt_2"], "kgmon_score": 3.0}
    ]
    assert jobs[0]["kgmon_score"] == 3.0


def test_verified_arcsmith_replaces_only_attempt_2_and_retains_attempt_1():
    challenges, submission, slots = _fixture()
    merged, stats = merge_nvarc_with_opencode(
        submission,
        [_record([[5]])],
        challenges,
        slots,
    )

    assert merged["task"][0] == {"attempt_1": [[7]], "attempt_2": [[5]]}
    assert merged["task"][1] == submission["task"][1]
    assert stats["filled_replaceable_attempt_2"] == 1
    assert stats["filled_attempt_1"] == 0
    assert stats["remaining_replaceable_slots"] == 0
    # The authorized slot is excluded from the retained hash, while attempt_1
    # remains covered by the ordinary retention proof.
    proof = verify_retained_nvarc_slots(submission, merged, challenges, slots)
    assert proof["retained_nvarc_slots"] == 3


def test_verified_zero_grid_is_a_real_replacement_candidate():
    challenges, submission, slots = _fixture()
    record = _record(
        [[0]],
        code_candidate_source="final_code",
    )
    merged, stats = merge_nvarc_with_opencode(submission, [record], challenges, slots)

    assert merged["task"][0] == {"attempt_1": [[7]], "attempt_2": [[0]]}
    assert stats["filled_replaceable_attempt_2"] == 1


@pytest.mark.parametrize(
    "record",
    [
        None,
        _record([[7]]),  # duplicate of original attempt_1
        _record([[8]]),  # duplicate of original attempt_2
        _record([[5]], source_written=False),
        _record([[5]], training_ok_final=False),
        _record([[5]], audit={"protocol_clean": False}),
        _record([[5]], error="deadline"),
        _record([[5]], pred_present=False),
        _record([[5]], code_candidate_source=None),
    ],
)
def test_failed_or_duplicate_replacement_preserves_original_pair(record):
    challenges, submission, slots = _fixture()
    records = [] if record is None else [record]
    merged, stats = merge_nvarc_with_opencode(submission, records, challenges, slots)

    assert merged["task"][0] == submission["task"][0]
    assert stats["filled_replaceable_attempt_2"] == 0
    assert stats["remaining_replaceable_slots"] == 1


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda row: row.pop("kgmon_admission"), "kgmon_admission"),
        (lambda row: row.__setitem__("replaceable", ["attempt_1"]), "only attempt_2"),
        (_nan_admission, "finite"),
        (_wrong_grid_admission, "bound"),
    ],
)
def test_replaceable_admission_is_strictly_bound(change, message):
    challenges, submission, slots = _fixture()
    change(slots["task"][0])
    with pytest.raises(ValueError, match=message):
        validate_slot_report(slots, challenges, baseline_submission=submission)


def test_replaceable_cannot_turn_an_empty_slot_into_an_implicit_overwrite():
    challenges, submission, slots = _fixture()
    row = slots["task"][0]
    row["kept"] = ["attempt_1"]
    row["empty"] = ["attempt_2"]
    with pytest.raises(ValueError, match="requires both"):
        validate_slot_report(slots, challenges, baseline_submission=submission)
