"""The successor ranks a retained first answer even when attempt 2 is empty."""

from __future__ import annotations

from copy import deepcopy

from scripts.arcsmith_kgmon_admission_scored_holes_20260928 import prepare_kgmon_admission
from src.modules.nvarc_opencode_ensemble import build_opencode_jobs


def kgmon(samples):
    samples = list(samples)
    return len(samples) - sum(float(s["score_aug"][0]) for s in samples) / len(samples)


def fixture():
    challenges = {
        name: {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}
        for name in ("low_one", "high_one", "full", "blank")
    }
    submission = {
        "low_one": [{"attempt_1": [[1]], "attempt_2": [[0]]}],
        "high_one": [{"attempt_1": [[2]], "attempt_2": [[0]]}],
        "full": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
        "blank": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    slots = {
        "low_one": [{"kept": ["attempt_1"], "empty": ["attempt_2"],
                     "attempt_1": {"grid": [[1]], "keep": True},
                     "attempt_2": {"grid": [[0]], "keep": False}}],
        "high_one": [{"kept": ["attempt_1"], "empty": ["attempt_2"],
                      "attempt_1": {"grid": [[2]], "keep": True},
                      "attempt_2": {"grid": [[0]], "keep": False}}],
        "full": [{"kept": ["attempt_1", "attempt_2"], "empty": [],
                  "attempt_1": {"grid": [[3]], "keep": True},
                  "attempt_2": {"grid": [[4]], "keep": True}}],
        "blank": [{"kept": [], "empty": ["attempt_1", "attempt_2"],
                   "attempt_1": {"grid": [[0]], "keep": False},
                   "attempt_2": {"grid": [[0]], "keep": False}}],
    }
    decoded = {
        "low_one_0": [{"solution": [[1]], "score_aug": [3.0]}],
        "high_one_0": [{"solution": [[2]], "score_aug": [0.2]}],
        "full_0": [{"solution": [[3]], "score_aug": [0.1]}],
    }
    return submission, challenges, slots, decoded


def test_scored_one_answer_enters_quartile_and_blank_remains_after_it():
    submission, challenges, slots, decoded = fixture()
    frozen = deepcopy(slots)
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, kgmon, fraction=0.25,
    )

    assert receipt["eligible_count"] == 3
    assert receipt["selected_query_ids"] == ["low_one_0"]
    assert receipt["selected_order"][0]["admission_mode"] == "existing_hole_priority"
    assert receipt["existing_hole_order_after_selected"] == ["blank_0", "high_one_0"]
    assert receipt["excluded_counts"] == {"no_retained_first_answer": 1}
    assert output["low_one"][0]["kgmon_admission"]["top1_score"] == -2.0
    assert "replaceable" not in output["low_one"][0]
    assert output["low_one"][0]["empty"] == ["attempt_2"]
    assert output["blank"][0] == frozen["blank"][0]
    assert output["full"][0] == frozen["full"][0]
    assert slots == frozen


def test_blank_is_unscored_not_an_invented_low_kgmon_number():
    submission, challenges, slots, decoded = fixture()
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, kgmon, fraction=1.0,
    )
    assert receipt["selected_query_ids"] == ["low_one_0", "high_one_0", "full_0"]
    assert receipt["existing_hole_order_after_selected"] == ["blank_0"]
    assert "kgmon_admission" not in output["blank"][0]
    blank = next(row for row in receipt["excluded"] if row["query"] == "blank_0")
    assert blank["excluded_reason"] == "no_retained_first_answer"
    assert "score" not in blank


def test_invalid_one_answer_score_keeps_the_hole_without_ranking_it():
    submission, challenges, slots, decoded = fixture()
    decoded["low_one_0"][0]["score_aug"] = [float("nan")]
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, kgmon, fraction=0.25,
    )
    assert receipt["selected_query_ids"] == ["high_one_0"]
    assert receipt["existing_hole_order_after_selected"] == ["blank_0", "low_one_0"]
    assert "kgmon_admission" not in output["low_one"][0]
    assert receipt["unknown_score_count"] >= 1


def test_retained_zero_grid_is_scored_by_slot_provenance():
    submission, challenges, slots, decoded = fixture()
    submission["low_one"][0]["attempt_1"] = [[0]]
    slots["low_one"][0]["attempt_1"]["grid"] = [[0]]
    decoded["low_one_0"][0]["solution"] = [[0]]
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, kgmon, fraction=0.25,
    )
    assert receipt["selected_query_ids"] == ["low_one_0"]
    assert output["low_one"][0]["kgmon_admission"]["top1_grid"] == [[0]]


def test_selected_scored_hole_reaches_the_real_job_builder():
    submission, challenges, slots, decoded = fixture()
    output, receipt = prepare_kgmon_admission(
        submission, challenges, slots, decoded, kgmon, fraction=0.25,
    )
    selected = build_opencode_jobs(
        output, challenges, allowed_task_ids=receipt["selected_task_order"],
        baseline_submission=submission,
    )
    missing = build_opencode_jobs(
        output, challenges, allowed_task_ids=["blank"],
        baseline_submission=submission,
    )
    assert [job["task_id"] for job in selected] == ["low_one"]
    assert selected[0]["kgmon_score"] == -2.0
    assert selected[0]["queries"] == [{"test_index": 0, "empty_slots": ["attempt_2"], "kgmon_score": -2.0}]
    assert [job["task_id"] for job in missing] == ["blank"]
    assert "kgmon_score" not in missing[0]
