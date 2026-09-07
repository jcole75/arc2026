from __future__ import annotations

import bz2
from pathlib import Path
import pickle

from src.modules.qwen_drm_ensemble import (
    apply_qwen_slot_filter,
    as_arc_grid,
    atomic_write_json,
    classify_qwen_slots,
    combine_disjoint_drm_submissions,
    combine_fallback_candidate_maps,
    empty_submission,
    grid_key,
    group_fallback_targets_by_task,
    hidden_ttt_group_count,
    interactive_ttt_budget,
    is_valid_arc_grid,
    limit_fallback_items,
    limit_task_ids,
    load_drm_progress_submissions,
    load_json,
    load_qwen_occurrence_counts,
    merge_qwen_with_drm,
    merge_qwen_with_fallback_candidates,
    plan_hidden_drm_tasks,
    prioritize_drm_task_ids,
    prioritize_fallback_items,
    refresh_slot_report_after_fallback,
    remaining_task_ids,
    remap_itemized_fallback_candidates,
    remap_taskwise_fallback_candidates,
    select_drm_adaptation_ids,
    summarize_slot_report,
    write_itemized_fallback_challenges,
    write_itemized_fallback_solutions,
    write_taskwise_fallback_challenges,
    write_taskwise_fallback_solutions,
    write_remaining_challenges,
)


def _challenges() -> dict:
    return {
        "task_a": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3, 3], [3, 3]]}, {"input": [[4]]}],
        },
        "task_b": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[9, 9]]}],
        },
    }


def _write_decode(path: Path, grids: list[list[list[int]]]) -> None:
    payload = [{"solution": grid, "beam_score": 0.1} for grid in grids]
    with bz2.BZ2File(path, "w") as handle:
        pickle.dump(payload, handle)


def test_empty_submission_matches_challenge_shape():
    challenges = _challenges()
    submission = empty_submission(challenges)
    assert list(submission) == ["task_a", "task_b"]
    assert len(submission["task_a"]) == 2
    assert submission["task_a"][0] == {"attempt_1": [[0]], "attempt_2": [[0]]}


def test_placeholder_and_missing_slots_are_empty_without_decode_files():
    challenges = _challenges()
    submission = {
        "task_a": [
            {"attempt_1": [[5]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [
            {"attempt_1": [[1, 2], [3, 4]], "attempt_2": [[5, 6], [7, 8]]},
        ],
    }

    report = classify_qwen_slots(submission, challenges)
    assert report["task_a"][0]["kept"] == ["attempt_1"]
    assert report["task_a"][0]["empty"] == ["attempt_2"]
    assert report["task_a"][1]["empty"] == ["attempt_1", "attempt_2"]
    assert report["task_b"][0]["kept"] == ["attempt_1", "attempt_2"]
    assert remaining_task_ids(report) == ["task_a"]


def test_placeholder_kept_when_actually_decoded(tmp_path: Path):
    challenges = _challenges()
    submission = {
        "task_a": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    _write_decode(tmp_path / "task_a_0.rot90", [[[0]], [[7, 7]]])
    counts = load_qwen_occurrence_counts(tmp_path)
    report = classify_qwen_slots(submission, challenges, occurrence_counts=counts)

    assert report["task_a"][0]["attempt_1"]["keep"] is True
    assert report["task_a"][0]["attempt_2"]["keep"] is False
    assert report["task_a"][1]["empty"] == ["attempt_1", "attempt_2"]


def test_singleton_second_slot_is_vacated_when_counts_exist(tmp_path: Path):
    challenges = _challenges()
    first = [[1, 1], [1, 1]]
    second = [[2, 2], [2, 2]]
    submission = {
        "task_a": [
            {"attempt_1": first, "attempt_2": second},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    _write_decode(tmp_path / "task_a_0.aug0", [first, first, second])
    _write_decode(tmp_path / "task_a_0.aug1", [first])
    counts = load_qwen_occurrence_counts(tmp_path)
    report = classify_qwen_slots(
        submission,
        challenges,
        occurrence_counts=counts,
        min_occurrences_attempt_1=1,
        min_occurrences_attempt_2=2,
    )
    assert report["task_a"][0]["kept"] == ["attempt_1"]
    assert report["task_a"][0]["empty"] == ["attempt_2"]
    assert report["task_a"][0]["attempt_1"]["occurrences"] == 3
    assert report["task_a"][0]["attempt_2"]["occurrences"] == 1


def test_singleton_second_slot_is_preserved_when_filter_is_disabled(tmp_path: Path):
    challenges = _challenges()
    first = [[1, 1], [1, 1]]
    second = [[2, 2], [2, 2]]
    submission = {
        "task_a": [
            {"attempt_1": first, "attempt_2": second},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    _write_decode(tmp_path / "task_a_0.aug0", [first, first, second])
    counts = load_qwen_occurrence_counts(tmp_path)
    report = classify_qwen_slots(
        submission,
        challenges,
        occurrence_counts=counts,
        min_occurrences_attempt_1=1,
        min_occurrences_attempt_2=1,
    )
    assert report["task_a"][0]["kept"] == ["attempt_1", "attempt_2"]
    assert report["task_a"][0]["attempt_2"]["occurrences"] == 1


def test_as_arc_grid_accepts_numpy_shapes_and_rejects_bools():
    import numpy as np

    expected = [[1, 2], [3, 4]]
    assert as_arc_grid(expected) == expected
    assert as_arc_grid(np.asarray(expected, dtype=np.int64)) == expected
    assert as_arc_grid([np.asarray(row, dtype=np.int64) for row in expected]) == expected
    assert as_arc_grid([[np.int64(1), np.int64(2)], [np.int64(3), np.int64(4)]]) == expected
    assert grid_key(np.asarray(expected, dtype=int)) == ((1, 2), (3, 4))
    assert is_valid_arc_grid(np.asarray([[0]], dtype=int)) is True
    assert is_valid_arc_grid([[True]]) is False
    assert is_valid_arc_grid(np.asarray([[True]])) is False
    assert is_valid_arc_grid(np.asarray([[10]], dtype=int)) is False
    assert as_arc_grid(None) is None


def test_numpy_sidecar_solutions_vacate_singleton_second(tmp_path: Path):
    import numpy as np

    challenges = _challenges()
    first = [[1, 1], [1, 1]]
    second = [[2, 2], [2, 2]]
    submission = {
        "task_a": [
            {"attempt_1": first, "attempt_2": second},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    _write_decode(
        tmp_path / "task_a_0.aug0",
        [
            np.asarray(first, dtype=int),
            np.asarray(first, dtype=int),
            np.asarray(second, dtype=int),
        ],
    )
    _write_decode(tmp_path / "task_a_0.aug1", [np.asarray(first, dtype=int)])
    counts = load_qwen_occurrence_counts(tmp_path)
    assert counts["task_a_0"][grid_key(first)] == 3
    assert counts["task_a_0"][grid_key(second)] == 1

    report = classify_qwen_slots(
        submission,
        challenges,
        occurrence_counts=counts,
        min_occurrences_attempt_1=1,
        min_occurrences_attempt_2=2,
    )
    assert report["task_a"][0]["kept"] == ["attempt_1"]
    assert report["task_a"][0]["empty"] == ["attempt_2"]
    assert report["task_a"][0]["attempt_1"]["occurrences"] == 3
    assert report["task_a"][0]["attempt_2"]["occurrences"] == 1

    filtered = apply_qwen_slot_filter(submission, challenges, report)
    drm = {
        "task_a": [
            {"attempt_1": [[8, 8], [8, 8]], "attempt_2": [[9, 9], [9, 9]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    merged, stats = merge_qwen_with_drm(filtered, drm, challenges, report)
    assert merged["task_a"][0]["attempt_1"] == first
    assert merged["task_a"][0]["attempt_2"] == [[8, 8], [8, 8]]
    assert stats["filled_attempt_2"] == 1


def test_qwen_copy_input_is_treated_as_empty():
    challenges = _challenges()
    qwen = {
        "task_a": [
            {"attempt_1": [[3, 3], [3, 3]], "attempt_2": [[5, 5], [5, 5]]},
            {"attempt_1": [[4]], "attempt_2": [[0]]},
        ],
        "task_b": [
            {"attempt_1": [[9, 9]], "attempt_2": [[1, 2]]},
        ],
    }
    report = classify_qwen_slots(qwen, challenges)
    assert report["task_a"][0]["kept"] == ["attempt_2"]
    assert report["task_a"][0]["empty"] == ["attempt_1"]
    assert report["task_a"][0]["attempt_1"]["copy_input"] is True
    assert report["task_a"][1]["empty"] == ["attempt_1", "attempt_2"]
    assert report["task_b"][0]["kept"] == ["attempt_2"]
    assert report["task_b"][0]["empty"] == ["attempt_1"]
    assert remaining_task_ids(report) == ["task_a", "task_b"]

    drm = {
        "task_a": [
            {"attempt_1": [[8, 8], [8, 8]], "attempt_2": [[3, 3], [3, 3]]},
            {"attempt_1": [[6]], "attempt_2": [[4]]},
        ],
        "task_b": [
            {"attempt_1": [[9, 9]], "attempt_2": [[9, 9]]},
        ],
    }
    merged, stats = merge_qwen_with_drm(qwen, drm, challenges, report)
    assert merged["task_a"][0]["attempt_1"] == [[8, 8], [8, 8]]
    assert merged["task_a"][0]["attempt_2"] == [[5, 5], [5, 5]]
    assert merged["task_a"][1]["attempt_1"] == [[6]]
    assert merged["task_a"][1]["attempt_2"] == [[0]]
    # The copy-input primary remains until a non-copy replacement exists.
    assert merged["task_b"][0]["attempt_1"] == [[9, 9]]
    assert merged["task_b"][0]["attempt_2"] == [[1, 2]]
    assert stats["filled_attempt_1"] == 2
    assert stats["skipped_copy_input"] >= 1


def test_soft_invalid_primary_is_not_removed_before_replacement_exists():
    challenges = _challenges()
    qwen = {
        "task_a": [
            {"attempt_1": [[3, 3], [3, 3]], "attempt_2": [[5, 5], [5, 5]]},
            {"attempt_1": [[4]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[1]], "attempt_2": [[2]]}],
    }
    report = classify_qwen_slots(qwen, challenges)
    merged, stats = merge_qwen_with_fallback_candidates(qwen, {}, challenges, report)
    assert merged == qwen
    assert stats["filled_attempt_1"] == 0
    assert stats["remaining_replaceable_slots"] >= 1


def test_qwen_copy_input_vacated_even_when_decoded_often(tmp_path: Path):
    challenges = _challenges()
    copy = [[3, 3], [3, 3]]
    other = [[8, 8], [8, 8]]
    submission = {
        "task_a": [
            {"attempt_1": copy, "attempt_2": other},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
    }
    _write_decode(tmp_path / "task_a_0.aug0", [copy, copy, copy, other, other])
    counts = load_qwen_occurrence_counts(tmp_path)
    report = classify_qwen_slots(
        submission,
        challenges,
        occurrence_counts=counts,
        min_occurrences_attempt_1=1,
        min_occurrences_attempt_2=2,
    )
    assert report["task_a"][0]["kept"] == ["attempt_2"]
    assert report["task_a"][0]["empty"] == ["attempt_1"]
    assert report["task_a"][0]["attempt_1"]["copy_input"] is True
    assert report["task_a"][0]["attempt_1"]["occurrences"] == 3


def test_merge_fills_only_empty_slots_and_skips_copy_input():
    challenges = _challenges()
    qwen = {
        "task_a": [
            {"attempt_1": [[5, 5], [5, 5]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [
            {"attempt_1": [[1, 1]], "attempt_2": [[2, 2]]},
        ],
    }
    drm = {
        "task_a": [
            {
                "attempt_1": [[3, 3], [3, 3]],  # copy-input, must not fill
                "attempt_2": [[8, 8], [8, 8]],
            },
            {
                "attempt_1": [[6]],
                "attempt_2": [[7]],
            },
        ],
        "task_b": [
            {"attempt_1": [[9, 0]], "attempt_2": [[9, 1]]},
        ],
    }
    report = classify_qwen_slots(qwen, challenges)
    merged, stats = merge_qwen_with_drm(qwen, drm, challenges, report)

    assert merged["task_a"][0]["attempt_1"] == [[5, 5], [5, 5]]
    assert merged["task_a"][0]["attempt_2"] == [[8, 8], [8, 8]]
    assert merged["task_a"][1]["attempt_1"] == [[6]]
    assert merged["task_a"][1]["attempt_2"] == [[7]]
    assert merged["task_b"][0] == qwen["task_b"][0]
    assert stats["filled_attempt_1"] == 1
    assert stats["filled_attempt_2"] == 2
    assert stats["skipped_copy_input"] >= 1


def test_merge_does_not_duplicate_qwen_first_into_second():
    challenges = {
        "task_a": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        }
    }
    qwen = {"task_a": [{"attempt_1": [[5]], "attempt_2": [[0]]}]}
    drm = {"task_a": [{"attempt_1": [[5]], "attempt_2": [[5]]}]}
    report = classify_qwen_slots(qwen, challenges)
    merged, stats = merge_qwen_with_drm(qwen, drm, challenges, report)
    assert merged["task_a"][0]["attempt_1"] == [[5]]
    assert merged["task_a"][0]["attempt_2"] == [[0]]
    assert stats["filled_attempt_2"] == 0


def test_limit_task_ids_keeps_editor_scope():
    remaining = ["0934a4d8", "135a2760", "981571dc"]
    assert limit_task_ids(remaining, ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]) == [
        "0934a4d8",
        "981571dc",
    ]
    assert limit_task_ids(remaining, None) == remaining


def test_drm_priority_queues_both_missing_before_missing_second():
    report = {
        "both": [
            {"empty": ["attempt_1", "attempt_2"]},
            {"empty": []},
        ],
        "second": [{"empty": ["attempt_2"]}],
        "first_only": [{"empty": ["attempt_1"]}],
        "complete": [{"empty": []}],
    }
    assert prioritize_drm_task_ids(report) == {
        "both_missing": ["both"],
        "missing_second": ["second"],
        "ordered": ["both", "second"],
    }


def test_item_level_priority_and_round_trip(tmp_path: Path):
    challenges = _challenges()
    qwen = {
        "task_a": [
            {"attempt_1": [[5]], "attempt_2": [[6]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[9, 9]], "attempt_2": [[7, 7]]}],
    }
    report = classify_qwen_slots(qwen, challenges)
    priority = prioritize_fallback_items(report)
    assert [(item["task_id"], item["test_index"]) for item in priority["core"]] == [("task_a", 1)]
    assert [(item["task_id"], item["test_index"]) for item in priority["invalid"]] == [("task_b", 0)]
    assert limit_fallback_items(priority["ordered"], ["task_a"]) == priority["core"]

    challenge_path = tmp_path / "arc-agi_test_challenges.json"
    manifest = write_itemized_fallback_challenges(
        challenges,
        priority["ordered"],
        challenge_path,
        synthetic_prefix="unit",
    )
    written = load_json(challenge_path)
    assert len(written) == 2
    assert all(len(task["test"]) == 1 for task in written.values())
    first_id, second_id = manifest["order"]
    assert written[first_id]["test"][0] == challenges["task_a"]["test"][1]
    assert written[second_id]["test"][0] == challenges["task_b"]["test"][0]

    solutions = {"task_a": [[[8]], [[6]]], "task_b": [[[4, 4]]]}
    solutions_path = tmp_path / "arc-agi_evaluation_solutions.json"
    assert write_itemized_fallback_solutions(solutions, manifest, solutions_path) == solutions_path
    assert load_json(solutions_path) == {first_id: [[[6]]], second_id: [[[4, 4]]]}

    fallback_submission = {
        first_id: [{"attempt_1": [[6]], "attempt_2": [[7]]}],
        second_id: [{"attempt_1": [[8, 8]], "attempt_2": [[9, 9]]}],
    }
    candidate_map = remap_itemized_fallback_candidates(fallback_submission, manifest)
    assert candidate_map == {
        "task_a_1": [[[6]], [[7]]],
        "task_b_0": [[[8, 8]], [[9, 9]]],
    }
    assert combine_fallback_candidate_maps([candidate_map, {"task_a_1": [[[7]], [[8]]]}]) == {
        "task_a_1": [[[6]], [[7]], [[8]]],
        "task_b_0": [[[8, 8]], [[9, 9]]],
    }

    merged, stats = merge_qwen_with_fallback_candidates(qwen, candidate_map, challenges, report)
    assert merged["task_a"][0] == qwen["task_a"][0]
    assert merged["task_a"][1] == {"attempt_1": [[6]], "attempt_2": [[7]]}
    assert merged["task_b"][0] == {"attempt_1": [[8, 8]], "attempt_2": [[7, 7]]}
    assert stats["filled_attempt_1"] == 2
    refreshed = refresh_slot_report_after_fallback(qwen, merged, challenges, report)
    assert refreshed["task_a"][1]["kept"] == ["attempt_1", "attempt_2"]
    assert refreshed["task_a"][1]["attempt_1"]["reason"] == "fallback"
    assert refreshed["task_b"][0]["kept"] == ["attempt_1", "attempt_2"]
    assert prioritize_fallback_items(refreshed)["ordered"] == []


def test_taskwise_fallback_keeps_parent_queries_together_but_only_remaps_targets(
    tmp_path: Path,
):
    challenges = _challenges()
    targets = [
        {"task_id": "task_a", "test_index": 1, "priority": "both_missing"},
        {"task_id": "task_b", "test_index": 0, "priority": "both_missing"},
        {"task_id": "task_a", "test_index": 0, "priority": "missing_second"},
    ]
    groups = group_fallback_targets_by_task(targets, 1)
    assert [[target["task_id"] for target in group] for group in groups] == [
        ["task_a", "task_a"],
        ["task_b"],
    ]

    challenge_path = tmp_path / "arc-agi_test_challenges.json"
    manifest = write_taskwise_fallback_challenges(
        challenges,
        targets[:2],
        challenge_path,
        synthetic_prefix="whole",
    )
    written = load_json(challenge_path)
    first_id, second_id = manifest["order"]
    assert manifest["task_count"] == 2
    assert manifest["target_count"] == 2
    assert manifest["test_item_count"] == 3
    assert written[first_id] == challenges["task_a"]
    assert written[second_id] == challenges["task_b"]
    assert manifest["items"][first_id]["target_test_indices"] == [1]

    solutions = {"task_a": [[[8]], [[6]]], "task_b": [[[4, 4]]]}
    solutions_path = tmp_path / "arc-agi_evaluation_solutions.json"
    assert write_taskwise_fallback_solutions(solutions, manifest, solutions_path) == solutions_path
    assert load_json(solutions_path) == {
        first_id: solutions["task_a"],
        second_id: solutions["task_b"],
    }

    fallback_submission = {
        first_id: [
            {"attempt_1": [[99]], "attempt_2": [[98]]},
            {"attempt_1": [[6]], "attempt_2": [[7]]},
        ],
        second_id: [{"attempt_1": [[8, 8]], "attempt_2": [[9, 9]]}],
    }
    assert remap_taskwise_fallback_candidates(fallback_submission, manifest) == {
        "task_a_1": [[[6]], [[7]]],
        "task_b_0": [[[8, 8]], [[9, 9]]],
    }


def test_taskwise_fallback_compact_ids_are_safe_for_official_architects_loader(
    tmp_path: Path,
):
    manifest = write_taskwise_fallback_challenges(
        _challenges(),
        [{"task_id": "task_a", "test_index": 1}],
        tmp_path / "arc-agi_test_challenges.json",
        compact_ids=True,
    )
    synthetic_id = manifest["order"][0]
    assert synthetic_id.startswith("a00000")
    assert "_" not in synthetic_id
    assert manifest["items"][synthetic_id]["task_id"] == "task_a"
    assert manifest["items"][synthetic_id]["target_test_indices"] == [1]


def test_load_and_combine_progressive_priority_submissions(tmp_path: Path):
    first = {"task_a": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}
    second = {"task_b": [{"attempt_1": [[3]], "attempt_2": [[4]]}]}
    atomic_write_json(tmp_path / "priority_0_both_missing" / "submission.json", first)
    atomic_write_json(tmp_path / "priority_1_missing_second" / "submission.json", second)
    atomic_write_json(tmp_path / "ignored" / "submission.json", {"wrong": []})

    loaded = load_drm_progress_submissions(tmp_path)
    assert loaded == [first, second]
    assert combine_disjoint_drm_submissions(loaded) == {**first, **second}


def test_interactive_ttt_budget_scales_with_leftover_count():
    one = interactive_ttt_budget(1)
    four = interactive_ttt_budget(4)
    thirty = interactive_ttt_budget(30)
    assert one["epochs"] == 117
    assert one["max_steps"] == 117
    assert one["aug_pool"] == 32
    assert four["epochs"] == 467
    assert thirty["epochs"] == 3500
    assert thirty["max_steps"] == 3500
    assert interactive_ttt_budget(0) == {"epochs": 0, "max_steps": 0, "aug_pool": 0}


def test_hidden_ttt_group_count_prefers_clean_splits_and_one_wave():
    assert hidden_ttt_group_count(0, gpu_count=4) == 0
    assert hidden_ttt_group_count(3, gpu_count=4) == 1
    assert hidden_ttt_group_count(15, gpu_count=4) == 1
    assert hidden_ttt_group_count(25, gpu_count=4) == 1
    assert hidden_ttt_group_count(26, gpu_count=4) == 1
    assert hidden_ttt_group_count(30, gpu_count=4) == 2
    assert hidden_ttt_group_count(30, gpu_count=1) == 1
    assert hidden_ttt_group_count(40, gpu_count=4) == 2
    assert hidden_ttt_group_count(50, gpu_count=4) == 2
    assert hidden_ttt_group_count(80, gpu_count=4) == 4
    assert hidden_ttt_group_count(100, gpu_count=4) == 4
    assert hidden_ttt_group_count(110, gpu_count=4) == 4
    assert hidden_ttt_group_count(170, gpu_count=4) == 6


def test_plan_hidden_drm_tasks_ttts_leftovers_only():
    all_ids = [f"task_{index:03d}" for index in range(240)]
    remaining = ["task_001", "task_007", "task_019"]
    plan = plan_hidden_drm_tasks(
        all_task_ids=all_ids,
        remaining_ids=remaining,
        gpu_count=4,
        tasks_per_gpu=30,
        seed=0,
    )
    assert plan["airv_ids"] == remaining
    assert plan["ttt_ids"] == remaining
    assert plan["groups"] == [remaining]
    assert plan["group_size"] == 3
    assert plan["padded_task_count"] == 0
    assert plan["wave_count"] == 1
    assert (
        plan_hidden_drm_tasks(
            all_task_ids=all_ids,
            remaining_ids=remaining,
            gpu_count=4,
            seed=0,
        )
        == plan
    )

    thirty = all_ids[:30]
    split = plan_hidden_drm_tasks(
        all_task_ids=all_ids,
        remaining_ids=thirty,
        gpu_count=4,
    )
    assert split["airv_ids"] == thirty
    assert split["ttt_ids"] == [task_id for group in split["groups"] for task_id in group]
    assert set(split["ttt_ids"]) == set(thirty)
    assert len(split["groups"]) == 2
    assert [len(group) for group in split["groups"]] == [15, 15]
    assert split["group_size"] == 15
    assert split["padded_task_count"] == 0
    assert split["wave_count"] == 1
    assert set(thirty).isdisjoint(set(all_ids[30:]))

    eighty = all_ids[:80]
    wide = plan_hidden_drm_tasks(
        all_task_ids=all_ids,
        remaining_ids=eighty,
        gpu_count=4,
        tasks_per_gpu=30,
    )
    assert wide["airv_ids"] == eighty
    assert set(wide["ttt_ids"]) == set(eighty)
    assert wide["ttt_ids"] == [task_id for group in wide["groups"] for task_id in group]
    assert len(wide["groups"]) == 4
    assert all(len(group) == 20 for group in wide["groups"])
    assert wide["group_size"] == 20
    assert wide["padded_task_count"] == 0
    assert wide["wave_count"] == 1


def test_plan_hidden_drm_tasks_keeps_all_leftovers_when_they_exceed_one_wave():
    all_ids = [f"task_{index:03d}" for index in range(200)]
    remaining = all_ids[:170]
    plan = plan_hidden_drm_tasks(
        all_task_ids=all_ids,
        remaining_ids=remaining,
        gpu_count=4,
        tasks_per_gpu=30,
        seed=1,
    )
    assert plan["airv_ids"] == remaining
    assert set(plan["ttt_ids"]) == set(remaining)
    assert plan["ttt_ids"] == [task_id for group in plan["groups"] for task_id in group]
    assert len(plan["groups"]) == 6
    assert plan["group_size"] == 29
    assert plan["wave_count"] == 2
    assert plan["padded_task_count"] == 0
    assert set().union(*plan["groups"]) == set(remaining)
    assert plan_hidden_drm_tasks(
        all_task_ids=all_ids,
        remaining_ids=[],
        gpu_count=4,
    ) == {
        "ttt_ids": [],
        "airv_ids": [],
        "groups": [],
        "group_size": 0,
        "padded_task_count": 0,
        "wave_count": 0,
    }


def test_select_drm_adaptation_ids_full_suite_on_rerun_leftover_when_interactive():
    all_ids = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5", "135a2760"]
    remaining = ["981571dc", "135a2760"]
    eval_only = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]
    assert (
        select_drm_adaptation_ids(
            all_task_ids=all_ids,
            remaining_ids=remaining,
            interactive=True,
            eval_only_keys=eval_only,
        )
        == eval_only
    )
    assert (
        select_drm_adaptation_ids(
            all_task_ids=all_ids,
            remaining_ids=remaining,
            interactive=False,
            eval_only_keys=eval_only,
        )
        == all_ids
    )
    assert (
        select_drm_adaptation_ids(
            all_task_ids=all_ids,
            remaining_ids=[],
            interactive=False,
        )
        == []
    )


def test_write_remaining_challenges_and_filter(tmp_path: Path):
    challenges = _challenges()
    submission = {
        "task_a": [
            {"attempt_1": [[5]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "task_b": [{"attempt_1": [[1, 2]], "attempt_2": [[3, 4]]}],
    }
    report = classify_qwen_slots(submission, challenges)
    filtered = apply_qwen_slot_filter(submission, challenges, report)
    assert filtered["task_a"][0]["attempt_2"] == [[0]]
    assert filtered["task_b"][0]["attempt_1"] == [[1, 2]]

    dest = tmp_path / "arc-agi_test_challenges.json"
    write_remaining_challenges(challenges, remaining_task_ids(report), dest)
    written = dest.read_text(encoding="utf-8")
    assert "task_a" in written
    assert "task_b" not in written
    summary = summarize_slot_report(report)
    assert summary["remaining_task_count"] == 1
    assert summary["empty_both"] == 1
    assert summary["empty_attempt_2_only"] == 1
