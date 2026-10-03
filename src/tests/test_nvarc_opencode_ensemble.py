from __future__ import annotations

import bz2
import pickle

from src.modules.nvarc_opencode_ensemble import (
    AIRVCandidate,
    aggregate_airv_view_records,
    build_opencode_jobs,
    build_progressive_view_plan,
    classify_nvarc_slots,
    combine_independent_opencode_records,
    load_nvarc_occurrence_counts,
    merge_nvarc_with_opencode,
    rank_airv_candidates,
    reconstruct_airv_view_records,
    route_airv_views,
    summarize_slot_report,
    transform_task_for_view,
    validate_slot_report,
    verify_retained_nvarc_slots,
    visible_task_cost,
)


class ArrayLike:
    def tolist(self):
        return [[4, 4]]


def challenges():
    return {
        "both": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        },
        "second": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[4]]}],
        },
        "complete": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[5]]}],
        },
    }


def nvarc_submission():
    return {
        "both": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        "second": [{"attempt_1": [[6]], "attempt_2": [[0]]}],
        "complete": [{"attempt_1": [[7]], "attempt_2": [[8]]}],
    }


def test_jobs_prioritize_both_missing_queries():
    slot_report = classify_nvarc_slots(nvarc_submission(), challenges())
    assert summarize_slot_report(slot_report) == {
        "query_count": 3,
        "kept_both": 1,
        "empty_attempt_1_only": 0,
        "empty_attempt_2_only": 1,
        "empty_both": 1,
        "remaining_task_count": 2,
        "remaining_task_ids": ["both", "second"],
    }
    assert build_opencode_jobs(slot_report, challenges()) == [
        {
            "task_id": "both",
            "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
            "all_test_indices": [0],
            "priority": 0,
            "task_order": 0,
        },
        {
            "task_id": "second",
            "queries": [{"test_index": 0, "empty_slots": ["attempt_2"]}],
            "all_test_indices": [0],
            "priority": 1,
            "task_order": 1,
        },
    ]


def test_holes_only_policy_preserves_copy_inputs_and_low_occurrence_candidates():
    task_subset = {
        "task": {
            "train": [],
            "test": [{"input": [[3]]}],
        }
    }
    submission = {
        "task": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
    }
    counts = {"task_0": {((9,),): 1}}

    filtered = classify_nvarc_slots(
        submission,
        task_subset,
        occurrence_counts=counts,
    )
    assert filtered["task"][0]["empty"] == ["attempt_1", "attempt_2"]

    holes_only = classify_nvarc_slots(
        submission,
        task_subset,
        occurrence_counts=counts,
        preserve_all_valid_candidates=True,
    )
    assert holes_only["task"][0]["kept"] == ["attempt_1", "attempt_2"]
    assert holes_only["task"][0]["attempt_1"]["copy_input"] is True


def test_holes_only_distinguishes_unfinished_zero_placeholder_from_decoded_zero_grid():
    task_subset = {
        "task": {
            "train": [{"input": [[1]], "output": [[0]]}],
            "test": [{"input": [[2]]}],
        }
    }
    submission = {"task": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}

    unfinished = classify_nvarc_slots(
        submission,
        task_subset,
        occurrence_counts={},
        preserve_all_valid_candidates=True,
    )
    assert unfinished["task"][0]["empty"] == ["attempt_1", "attempt_2"]

    decoded = classify_nvarc_slots(
        submission,
        task_subset,
        occurrence_counts={"task_0": {((0,),): 2}},
        preserve_all_valid_candidates=True,
    )
    assert decoded["task"][0]["kept"] == ["attempt_1", "attempt_2"]
    assert decoded["task"][0]["attempt_1"]["occurrences"] == 2


def test_frozen_slot_report_validation_rejects_truncated_or_inconsistent_reports():
    task_subset = {
        "task": {
            "train": [],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    # Build an equivalent report for the two-row fixture, then exercise the
    # two failure modes that could otherwise drop retained NVARC rows.
    valid = classify_nvarc_slots(
        {
            "task": [
                {"attempt_1": [[0]], "attempt_2": [[0]]},
                {"attempt_1": [[3]], "attempt_2": [[4]]},
            ]
        },
        task_subset,
        preserve_all_valid_candidates=True,
    )
    validate_slot_report(valid, task_subset)

    truncated = {"task": valid["task"][:1]}
    try:
        validate_slot_report(truncated, task_subset)
    except ValueError as exc:
        assert "query count" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("truncated slot report was accepted")

    inconsistent = {
        "task": [
            {
                **valid["task"][0],
                "attempt_1": {
                    **valid["task"][0]["attempt_1"],
                    "keep": not valid["task"][0]["attempt_1"]["keep"],
                },
            },
            valid["task"][1],
        ]
    }
    try:
        validate_slot_report(inconsistent, task_subset)
    except ValueError as exc:
        assert "bookkeeping" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("inconsistent slot report was accepted")

    malformed = {
        "task": [
            {**valid["task"][0], "kept": [["attempt_1"]]},
            valid["task"][1],
        ]
    }
    try:
        validate_slot_report(malformed, task_subset)
    except ValueError as exc:
        assert "kept/empty" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("unhashable slot bookkeeping was accepted")


def test_slot_report_validation_is_enforced_at_job_and_merge_boundaries():
    challenges_subset = {"t": {"train": [], "test": [{"input": [[1]]}]}}
    invalid = {"t": []}
    try:
        build_opencode_jobs(invalid, challenges_subset)
    except ValueError as exc:
        assert "query count" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("job builder accepted an invalid slot report")

    try:
        merge_nvarc_with_opencode(
            {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]},
            [],
            challenges_subset,
            invalid,
        )
    except ValueError as exc:
        assert "query count" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("merge accepted an invalid slot report")


def test_slot_report_validation_rejects_missing_baseline_rows():
    challenges_subset = {
        "t": {
            "train": [],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    baseline = {
        "t": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    slots = classify_nvarc_slots(baseline, challenges_subset)
    try:
        validate_slot_report(slots, challenges_subset, baseline_submission=baseline)
    except ValueError as exc:
        assert "baseline query count" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("slot report accepted a truncated NVARC baseline")


def test_merge_emits_immutable_retained_slot_hashes():
    slot_report = classify_nvarc_slots(
        nvarc_submission(),
        challenges(),
        preserve_all_valid_candidates=True,
    )
    merged, stats = merge_nvarc_with_opencode(nvarc_submission(), [], challenges(), slot_report)
    assert merged == nvarc_submission()
    assert stats["retained_nvarc_slots"] == 3
    assert stats["retained_nvarc_preserved"] is True
    assert stats["retained_nvarc_sha256"] == stats["retained_output_sha256"]
    assert verify_retained_nvarc_slots(nvarc_submission(), merged, challenges(), slot_report) == {
        "retained_nvarc_slots": 3,
        "retained_nvarc_sha256": stats["retained_nvarc_sha256"],
        "retained_output_sha256": stats["retained_output_sha256"],
        "retained_nvarc_preserved": True,
    }


def test_multi_test_task_is_one_atomic_job():
    task_subset = {
        "multi": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[4]]}],
        }
    }
    submission = {
        "multi": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[6]], "attempt_2": [[0]]},
        ]
    }
    slot_report = classify_nvarc_slots(submission, task_subset)
    assert build_opencode_jobs(slot_report, task_subset) == [
        {
            "task_id": "multi",
            "queries": [
                {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
                {"test_index": 1, "empty_slots": ["attempt_2"]},
            ],
            "all_test_indices": [0, 1],
            "priority": 0,
            "task_order": 0,
        }
    ]


def test_merge_preserves_nvarc_and_uses_code_then_frozen_answer():
    slot_report = classify_nvarc_slots(nvarc_submission(), challenges())
    records = [
        {
            "task_id": "both",
            "test_index": 0,
            "attempt_1": [[1, 1]],
            "attempt_2": [[2, 2]],
            "audit": {"protocol_clean": True},
        },
        {
            "task_id": "second",
            "test_index": 0,
            "attempt_1": [[9]],
            "attempt_2": [[2]],
            "audit": {"protocol_clean": True},
        },
        {
            "task_id": "complete",
            "test_index": 0,
            "attempt_1": [[1]],
            "attempt_2": [[2]],
            "audit": {"protocol_clean": True},
        },
    ]
    merged, stats = merge_nvarc_with_opencode(nvarc_submission(), records, challenges(), slot_report)
    assert merged["both"][0] == {"attempt_1": [[1, 1]], "attempt_2": [[2, 2]]}
    assert merged["second"][0] == {"attempt_1": [[6]], "attempt_2": [[9]]}
    assert merged["complete"][0] == {"attempt_1": [[7]], "attempt_2": [[8]]}
    assert stats["filled_attempt_1"] == 1
    assert stats["filled_attempt_2"] == 2
    assert stats["records_used"] == 2
    assert stats["remaining_empty_slots"] == 0


def test_merge_rejects_unclean_duplicate_copy_and_invalid_candidates():
    submission = {"both": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    task_subset = {"both": challenges()["both"]}
    slot_report = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "both",
            "test_index": 0,
            "attempt_1": [[3]],  # copy of the query input
            "attempt_2": [[11]],  # invalid ARC color
            "audit": {"protocol_clean": True},
        }
    ]
    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slot_report)
    assert merged == submission
    assert stats["remaining_empty_slots"] == 2

    records[0]["attempt_1"] = [[4]]
    records[0]["audit"] = {"protocol_clean": False}
    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slot_report)
    assert merged == submission
    assert stats["records_rejected_protocol"] == 1


def test_merge_rejects_duplicate_or_partial_saved_task_as_one_atomic_group():
    task_subset = {
        "multi": {
            "train": [],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    submission = {
        "multi": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[6]], "attempt_2": [[0]]},
        ]
    }
    slots = classify_nvarc_slots(submission, task_subset)

    def clean(index, value):
        return {
            "task_id": "multi",
            "test_index": index,
            "attempt_1": [[value]],
            "audit": {"protocol_clean": True},
        }

    for malformed in (
        [clean(0, 3), clean(0, 4)],
        [clean(0, 3)],
    ):
        merged, stats = merge_nvarc_with_opencode(submission, malformed, task_subset, slots)
        assert merged == submission
        assert stats["task_groups_rejected_structure"] == 1
        assert stats["records_used"] == 0


def test_merge_rejects_clean_rows_without_shared_task_group_evidence():
    task_subset = {
        "multi": {
            "train": [],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    submission = {
        "multi": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    slots = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "multi",
            "test_index": index,
            "attempt_1": [[3 + index]],
            # protocol_clean by itself is insufficient for a multi-test task.
            "audit": {"protocol_clean": True},
        }
        for index in range(2)
    ]

    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slots)

    assert merged == submission
    assert stats["records_rejected_protocol"] == 2
    assert stats["records_used"] == 0


def test_merge_rejects_candidates_marked_as_input_copies_even_if_grid_differs():
    task_subset = {"t": {"train": [], "test": [{"input": [[1]]}]}}
    submission = {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    slots = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[7]],
            "attempt_1_source": "fallback_input_copy",
            "audit": {"protocol_clean": True},
        }
    ]

    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slots)

    assert merged == submission
    assert stats["remaining_empty_slots"] == 2


def test_merge_keeps_verified_host_zero_grid_and_counts_it_as_filled():
    task_subset = {"t": {"train": [], "test": [{"input": [[1]]}]}}
    submission = {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    slots = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[0]],
            "attempt_2": [[7]],
            "attempt_1_source": "final_code",
            "attempt_2_source": "final_code",
            "training_ok_final": True,
            "audit": {"protocol_clean": True},
        }
    ]

    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slots)

    assert merged["t"] == [{"attempt_1": [[0]], "attempt_2": [[7]]}]
    assert stats["filled_attempt_1"] == stats["filled_attempt_2"] == 1
    assert stats["remaining_empty_slots"] == 0

    records[0] = {
        **records[0],
        "attempt_1_source": "frozen_precommit",
        "attempt_2": None,
    }
    rejected, rejected_stats = merge_nvarc_with_opencode(submission, records, task_subset, slots)
    assert rejected["t"] == submission["t"]
    assert rejected_stats["filled_attempt_1"] == 0


def test_verified_host_identity_with_explicit_copy_provenance_stays_rejected():
    task_subset = {"t": {"train": [], "test": [{"input": [[0]]}]}}
    submission = {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    slots = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[0]],
            "attempt_1_source": "final_code:copy_input",
            "training_ok_final": True,
            "audit": {"protocol_clean": True},
        }
    ]

    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slots)

    assert merged == submission
    assert stats["filled_attempt_1"] == 0


def test_verified_host_identity_output_is_accepted_for_single_row():
    task_subset = {"t": {"train": [], "test": [{"input": [[4]]}]}}
    submission = {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    slots = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[4]],
            "attempt_1_source": "final_code",
            "training_ok_final": True,
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }
    ]

    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slots)

    assert merged["t"] == [{"attempt_1": [[4]], "attempt_2": [[0]]}]
    assert stats["filled_attempt_1"] == 1


def test_verified_shared_transform_can_leave_one_multi_test_row_unchanged():
    task_subset = {
        "multi": {
            "train": [],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    submission = {
        "multi": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    slots = classify_nvarc_slots(submission, task_subset)

    def replica(first, second):
        return [
            {
                **_independent_record("multi", 0, first),
                "attempt_1_source": "final_code",
            },
            {
                **_independent_record("multi", 1, second),
                "attempt_1_source": "final_code",
            },
        ]

    combined, stats = combine_independent_opencode_records(
        [replica([[1]], [[9]]), replica([[1]], [[8]])],
        task_subset,
        slots,
    )
    merged, merge_stats = merge_nvarc_with_opencode(submission, combined, task_subset, slots)

    assert stats["tasks_with_two_bundles"] == 1
    assert [row["attempt_1"] for row in merged["multi"]] == [[[1]], [[9]]]
    # The second replica repeats the identity grid on row zero, so the
    # distinct-candidate merge policy keeps that slot empty while accepting
    # its changed row.  Identity is still retained in the first slot.
    assert [row["attempt_2"] for row in merged["multi"]] == [[[0]], [[8]]]
    assert merge_stats["remaining_empty_slots"] == 1


def test_merge_uses_direct_fallback_when_code_fields_exist_but_are_none():
    submission = {"both": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    task_subset = {"both": challenges()["both"]}
    slot_report = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "both",
            "test_index": 0,
            "code_candidate_final": None,
            "precommit_answer": None,
            "attempt_1": [[4]],
            "attempt_2": [[5]],
            "attempt_1_source": "post_code_direct_top_guess",
            "attempt_2_source": "post_code_direct_second_guess",
            "audit": {"protocol_clean": True},
        }
    ]
    merged, stats = merge_nvarc_with_opencode(submission, records, task_subset, slot_report)
    assert merged["both"][0] == {"attempt_1": [[4]], "attempt_2": [[5]]}
    assert stats["remaining_empty_slots"] == 0


def test_occurrence_counts_accept_numpy_like_solution_sidecars(tmp_path):
    with bz2.BZ2File(tmp_path / "both_0.0.bz2", "wb") as handle:
        pickle.dump([{"solution": ArrayLike()}, {"solution": [[4, 4]]}], handle)
    counts = load_nvarc_occurrence_counts(tmp_path)
    assert counts["both_0"][(4, 4),] == 2


def test_adaptive_airv_routing_is_slot_only_and_task_atomic():
    both_job, one_job = build_opencode_jobs(classify_nvarc_slots(nvarc_submission(), challenges()), challenges())
    assert route_airv_views(both_job, "adaptive2") == ["identity", "rot90"]
    assert route_airv_views(one_job, "adaptive2") == ["identity"]
    assert route_airv_views(both_job, "single") == ["identity"]
    assert route_airv_views(both_job, "adaptive_two_pass") == ["identity"]


def test_progressive_plan_is_phase_ordered_label_free_sjf():
    tasks = {
        "large": {
            "train": [{"input": [[1, 1]], "output": [[2, 2]]}],
            "test": [{"input": [[3, 3]], "output": [[9] * 30 for _ in range(30)]}],
        },
        "small": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]], "output": [[8] * 30 for _ in range(30)]}],
        },
        "one": {
            "train": [],
            "test": [{"input": [[4]]}],
        },
    }
    report = classify_nvarc_slots(
        {
            "large": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
            "small": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
            "one": [{"attempt_1": [[5]], "attempt_2": [[0]]}],
        },
        tasks,
    )
    jobs = build_opencode_jobs(report, tasks)
    plan = build_progressive_view_plan(jobs, tasks)
    assert [(row["phase"], row["task_id"], row["view"]) for row in plan] == [
        ("A", "small", "identity"),
        ("A", "large", "identity"),
        ("B", "one", "identity"),
        ("C", "small", "rot90"),
        ("C", "large", "rot90"),
    ]
    assert visible_task_cost(tasks["small"]) == visible_task_cost(
        {**tasks["small"], "test": [{"input": [[3]], "output": [[7]]}]}
    )


def test_progressive_plan_places_all_120_identity_attempts_before_any_rotation():
    tasks = {
        f"task_{index:03d}": {
            "train": [{"input": [[index % 10]], "output": [[(index + 1) % 10]]}],
            "test": [{"input": [[(index + 2) % 10]]}],
        }
        for index in range(120)
    }
    submission = {task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]}] for task_id in tasks}
    jobs = build_opencode_jobs(classify_nvarc_slots(submission, tasks), tasks)
    plan = build_progressive_view_plan(jobs, tasks)

    assert len(jobs) == 120
    assert len(plan) == 240
    assert all(item["view"] == "identity" for item in plan[:120])
    assert all(item["view"] == "rot90" for item in plan[120:])
    assert {item["task_id"] for item in plan[:120]} == set(tasks)


def test_progressive_reconstruct_rejects_partial_or_unclean_nested_view():
    specs = [
        {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
        {"test_index": 1, "empty_slots": ["attempt_2"]},
    ]

    def raw(index):
        return {
            "task_id": "t",
            "test_index": index,
            "attempt_1": [[index + 1]],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }

    aggregate = aggregate_airv_view_records("t", specs, ["identity"], {"identity": [raw(0), raw(1)]})
    recovered, errors = reconstruct_airv_view_records("t", specs, aggregate, "identity")
    assert not errors
    assert [row["test_index"] for row in recovered] == [0, 1]

    duplicate = [dict(aggregate[0]), dict(aggregate[0])]
    assert reconstruct_airv_view_records("t", specs, duplicate, "identity")[1]
    unclean = [dict(row) for row in aggregate]
    unclean[1] = {
        **unclean[1],
        "airv_view_records": {
            "identity": {
                **unclean[1]["airv_view_records"]["identity"],
                "audit": {
                    "protocol_clean": False,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                },
            }
        },
    }
    assert reconstruct_airv_view_records("t", specs, unclean, "identity")[1]


def test_airv_transform_and_vote_are_label_free_and_inverse_rectangles():
    task = {
        "train": [{"input": [[1, 2, 3], [4, 5, 6]], "output": [[7], [8], [9]]}],
        # A bogus extra field proves the task projection cannot carry a label.
        "test": [{"input": [[0, 1, 2], [3, 4, 5]], "output": [[9]]}],
    }
    transformed = transform_task_for_view(task, "rot90")
    assert transformed["test"] == [{"input": [[3, 0], [4, 1], [5, 2]]}]
    assert "output" not in transformed["test"][0]

    ranked = rank_airv_candidates(
        [
            AIRVCandidate([[1]], "identity", "final_code", True, 1),
            AIRVCandidate([[1]], "identity", "duplicate", False, 2),
            AIRVCandidate([[2]], "rot90", "final_code", True, 1),
            AIRVCandidate([[2]], "identity", "direct", False, 2),
        ],
        view_order=["identity", "rot90"],
    )
    assert ranked[0]["grid"] == [[2]]
    assert ranked[0]["votes"] == 2
    assert ranked[1]["votes"] == 1


def test_airv_aggregate_inverse_transforms_and_preserves_view_traces():
    query_specs = [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}]

    def row(view, prediction):
        return {
            "task_id": "t",
            "test_index": 0,
            "attempt_1": prediction,
            "attempt_2": None,
            "attempt_1_source": "final_code",
            "training_ok_final": True,
            "seconds": 2,
            "solver_source_final": f"# {view}",
            "stages": [{"name": "solver", "tool_trace": []}],
            "tool_trace": [{"name": "read", "status": "completed"}],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }

    records = aggregate_airv_view_records(
        "t",
        query_specs,
        ["identity", "rot90"],
        {
            "identity": [row("identity", [[1, 2]])],
            # rot90([[1,2]]) == [[1],[2]], so host inversion restores [[1,2]].
            "rot90": [row("rot90", [[1], [2]])],
        },
    )
    assert records[0]["attempt_1"] == [[1, 2]]
    assert records[0]["attempt_2"] is None
    assert records[0]["attempt_1_source"] == "airv_vote_verified"
    assert records[0]["airv_ranked_candidates"][0]["votes"] == 2
    assert set(records[0]["airv_view_records"]) == {"identity", "rot90"}
    assert [stage["name"] for stage in records[0]["stages"]] == [
        "airv:identity:solver",
        "airv:rot90:solver",
    ]


def test_airv_multi_query_voting_ranks_coherent_task_bundles():
    specs = [
        {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
        {"test_index": 1, "empty_slots": ["attempt_1", "attempt_2"]},
    ]

    def row(test_index, attempt_1, attempt_2):
        return {
            "task_id": "t",
            "test_index": test_index,
            "attempt_1": [[attempt_1]],
            "attempt_2": [[attempt_2]],
            "attempt_1_source": "final_code",
            "attempt_2_source": "direct",
            "training_ok_final": True,
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }

    records = aggregate_airv_view_records(
        "t",
        specs,
        ["identity", "rot90"],
        {
            "identity": [row(0, 1, 9), row(1, 2, 8)],
            # A per-query vote would combine q0=1 from attempt_1 with q1=8
            # from attempt_2. No rollout produced that task-level candidate.
            "rot90": [row(0, 1, 7), row(1, 4, 8)],
        },
    )

    assert [record["attempt_1"] for record in records] == [[[1]], [[2]]]
    first_bundle = records[0]["airv_ranked_candidates"][0]["outputs"]
    assert first_bundle == [
        {"test_index": 0, "grid": [[1]]},
        {"test_index": 1, "grid": [[2]]},
    ]
    assert records[1]["airv_ranked_candidates"][0]["outputs"] == first_bundle
    assert all(candidate["task_atomic_bundle"] for record in records for candidate in record["airv_ranked_candidates"])


def test_airv_clean_direct_fallback_survives_training_error_and_merges_atomically():
    task_subset = {
        "t": {
            "train": [{"input": [[8]], "output": [[9]]}],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    submission = {
        "t": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    specs = [
        {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
        {"test_index": 1, "empty_slots": ["attempt_1", "attempt_2"]},
    ]

    def direct_row(index, first, second):
        return {
            "task_id": "t",
            "test_index": index,
            "attempt_1": [[first]],
            "attempt_2": [[second]],
            "attempt_1_source": "post_code_direct_top_guess",
            "attempt_2_source": "post_code_direct_second_guess",
            "training_ok_final": False,
            "error": "training verification failed",
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }

    aggregate = aggregate_airv_view_records(
        "t",
        specs,
        ["identity"],
        {"identity": [direct_row(0, 3, 5), direct_row(1, 4, 6)]},
    )

    assert [row["attempt_1"] for row in aggregate] == [[[3]], [[4]]]
    assert [row["attempt_2"] for row in aggregate] == [[[5]], [[6]]]
    assert all(row["error"] is None for row in aggregate)
    assert all(row["audit"]["protocol_clean"] for row in aggregate)
    assert all(row["airv_view_errors"] == {"identity": "training verification failed"} for row in aggregate)
    assert all(row["airv_view_records"]["identity"]["error"] == "training verification failed" for row in aggregate)

    slots = classify_nvarc_slots(submission, task_subset)
    merged, stats = merge_nvarc_with_opencode(submission, aggregate, task_subset, slots)
    assert merged["t"] == [
        {"attempt_1": [[3]], "attempt_2": [[5]]},
        {"attempt_1": [[4]], "attempt_2": [[6]]},
    ]
    assert stats["records_used"] == 2
    assert stats["remaining_empty_slots"] == 0


def test_airv_duplicate_partial_or_unclean_view_fails_whole_task_closed():
    specs = [
        {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
        {"test_index": 1, "empty_slots": ["attempt_2"]},
    ]
    clean = {
        "task_id": "t",
        "test_index": 0,
        "attempt_1": [[1]],
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
    }
    duplicate_and_partial = [clean, dict(clean)]
    unclean = [
        clean,
        {
            **clean,
            "test_index": 1,
            "audit": {
                "protocol_clean": False,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
                "successful_forbidden_execution": [{"reasons": ["host_or_label_access"]}],
            },
        },
    ]
    records = aggregate_airv_view_records(
        "t",
        specs,
        ["identity", "rot90"],
        {"identity": duplicate_and_partial, "rot90": unclean},
    )
    assert [row["attempt_1"] for row in records] == [None, None]
    assert all(not row["audit"]["protocol_clean"] for row in records)
    assert all(row["error"] == "required AIRV view failed closed" for row in records)
    assert records[1]["audit"]["successful_forbidden_execution"] == [
        {"reasons": ["host_or_label_access"], "airv_view": "rot90"}
    ]
    assert "rot90" in records[1]["airv_view_records"]


def test_adaptive_airv_merge_never_overwrites_retained_nvarc_attempt():
    task_subset = {"second": challenges()["second"]}
    submission = {"second": [{"attempt_1": [[6]], "attempt_2": [[0]]}]}
    slots = classify_nvarc_slots(submission, task_subset)
    records = [
        {
            "task_id": "second",
            "test_index": 0,
            "attempt_1": [[8]],
            "attempt_2": [[9]],
            "airv_views": ["identity"],
            "audit": {"protocol_clean": True},
        }
    ]
    merged, _stats = merge_nvarc_with_opencode(submission, records, task_subset, slots)
    assert merged["second"][0] == {"attempt_1": [[6]], "attempt_2": [[8]]}


def _independent_record(task_id, test_index, attempt_1, attempt_2=None, *, clean=True):
    return {
        "task_id": task_id,
        "task_group_id": task_id,
        "test_index": test_index,
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "seconds": 10 + test_index,
        "training_ok_final": True,
        "tool_trace": [{"tool": "write", "path": "solver.py"}],
        "audit": {
            "protocol_clean": clean,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
    }


def test_independent_replicas_fill_two_slots_with_atomic_task_bundles():
    task_subset = {
        "multi": {
            "train": [{"input": [[8]], "output": [[9]]}],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    submission = {
        "multi": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    slots = classify_nvarc_slots(submission, task_subset)
    first = [
        _independent_record("multi", 0, [[3]]),
        _independent_record("multi", 1, [[4]]),
    ]
    second = [
        _independent_record("multi", 0, [[5]]),
        _independent_record("multi", 1, [[6]]),
    ]
    combined, pair_stats = combine_independent_opencode_records([first, second], task_subset, slots)
    assert [(row["attempt_1"], row["attempt_2"]) for row in combined] == [
        ([[3]], [[5]]),
        ([[4]], [[6]]),
    ]
    assert pair_stats["tasks_with_two_bundles"] == 1
    assert pair_stats["valid_source_task_groups"] == 2
    assert all(row["audit"]["independent_task_bundles"] for row in combined)
    assert {call["independent_source_index"] for call in combined[0]["tool_trace"]} == {
        0,
        1,
    }

    merged, merge_stats = merge_nvarc_with_opencode(submission, combined, task_subset, slots)
    assert merged["multi"] == [
        {"attempt_1": [[3]], "attempt_2": [[5]]},
        {"attempt_1": [[4]], "attempt_2": [[6]]},
    ]
    assert merge_stats["remaining_empty_slots"] == 0


def test_independent_verified_host_zero_bundle_survives_merge():
    task_subset = {
        "t": {
            "train": [],
            "test": [{"input": [[1]]}],
        }
    }
    submission = {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    slots = classify_nvarc_slots(submission, task_subset)
    first = _independent_record("t", 0, [[0]])
    first["attempt_1_source"] = "final_code"
    second = _independent_record("t", 0, [[7]])
    second["attempt_1_source"] = "final_code"

    combined, pair_stats = combine_independent_opencode_records([[first], [second]], task_subset, slots)
    merged, merge_stats = merge_nvarc_with_opencode(submission, combined, task_subset, slots)

    assert pair_stats["tasks_with_two_bundles"] == 1
    assert merged["t"] == [{"attempt_1": [[0]], "attempt_2": [[7]]}]
    assert merge_stats["filled_attempt_1"] == merge_stats["filled_attempt_2"] == 1


def test_independent_replica_partial_group_is_rejected_without_query_mixing():
    task_subset = {
        "multi": {
            "train": [],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    submission = {
        "multi": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    slots = classify_nvarc_slots(submission, task_subset)
    complete = [
        _independent_record("multi", 0, [[3]]),
        _independent_record("multi", 1, [[4]]),
    ]
    partial = [_independent_record("multi", 0, [[5]])]
    combined, stats = combine_independent_opencode_records([complete, partial], task_subset, slots)
    assert [row["attempt_1"] for row in combined] == [[[3]], [[4]]]
    assert [row["attempt_2"] for row in combined] == [None, None]
    assert stats["rejected_source_task_groups"] == 1
    assert stats["tasks_with_one_bundle"] == 1


def test_independent_replica_uses_only_complete_distinct_bundle_fields():
    task_subset = {
        "multi": {
            "train": [],
            "test": [{"input": [[1]]}, {"input": [[2]]}],
        }
    }
    submission = {
        "multi": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    slots = classify_nvarc_slots(submission, task_subset)
    first = [
        _independent_record("multi", 0, [[3]]),
        _independent_record("multi", 1, [[4]]),
    ]
    # This replica's attempt_1 is invalid as one atomic bundle because its
    # second row merely copies the visible query input.  Its complete attempt_2
    # bundle is valid and must be used as a unit instead.
    second = [
        _independent_record("multi", 0, [[5]], [[7]]),
        _independent_record("multi", 1, [[2]], [[8]]),
    ]
    combined, stats = combine_independent_opencode_records([first, second], task_subset, slots)
    assert [(row["attempt_1"], row["attempt_2"]) for row in combined] == [
        ([[3]], [[7]]),
        ([[4]], [[8]]),
    ]
    assert stats["tasks_with_two_bundles"] == 1
    assert [bundle["field"] for bundle in combined[0]["independent_candidate_bundles"]] == ["attempt_1", "attempt_2"]
