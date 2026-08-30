from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from analyze_opencode_variant_ensemble import (  # noqa: E402
    analyze,
    merge_dashboard_shards,
)


def _task(*, first, second, gold, inspection=False):
    return {
        "task_id": "task",
        "phase": "complete",
        "test_count": 2,
        "completed_queries": 2,
        "seconds": 10.0,
        "solver_output_inspection": inspection,
        "queries": [
            {
                "test_index": 0,
                "attempt_1": first[0],
                "attempt_2": second[0],
                "gold": gold[0],
            },
            {
                "test_index": 1,
                "attempt_1": first[1],
                "attempt_2": second[1],
                "gold": gold[1],
            },
        ],
    }


def test_cross_variant_first_candidates_add_top2_coverage():
    zero = [[0]]
    one = [[1]]
    two = [[2]]
    first = {
        "tasks": [
            _task(first=[one, zero], second=[None, None], gold=[one, two])
        ]
    }
    second = {
        "tasks": [
            _task(first=[zero, two], second=[None, None], gold=[one, two])
        ]
    }

    result = analyze(first, second)

    assert result["orderings"]["a_native"]["official_top2_points"] == 0.5
    assert result["orderings"]["b_native"]["official_top2_points"] == 0.5
    assert result["orderings"]["a1_then_b1"]["official_top2_points"] == 1.0
    assert result["orderings"]["a_native"]["fully_solved_tasks_top2"] == 0
    assert result["orderings"]["a1_then_b1"]["fully_solved_tasks_top2"] == 1
    assert result["first_candidate_comparison"]["a_only_correct"]["count"] == 1
    assert result["first_candidate_comparison"]["b_only_correct"]["count"] == 1
    assert result["paired_tasks"][0]["delta_b_minus_a"]["official_top2_points"] == 0.0
    assert result["native_task_advantage_counts"]["official_top2"] == {
        "a_higher": 0,
        "b_higher": 0,
        "tied": 1,
    }
    assert result["native_task_advantage_counts"]["task_seconds"] == {
        "a_faster": 0,
        "b_faster": 0,
        "tied": 1,
    }
    assert result["orderings"]["a_native"]["task_seconds"] == 10.0
    assert result["orderings"]["a1_then_b1"]["task_seconds"] == 20.0
    assert (
        result["orderings"]["a1_then_b1"]["official_top2_points_per_accelerator_hour"]
        == 180.0
    )
    assert (
        result["orderings"]["a1_then_b1"]["linear_48_accelerator_hour_projection"][
            "official_top2_points"
        ]
        == 8640.0
    )
    capped_a = result["orderings"]["a_native"]["capped_target_projection"]
    assert capped_a["target_task_count"] == 120
    assert capped_a["accelerator_hour_budget"] == 48.0
    assert capped_a["completed_tasks"] == 120.0
    assert capped_a["official_top2_points"] == 60.0
    assert capped_a["official_top2_score_percent"] == 50.0
    capped_cross = result["orderings"]["a1_then_b1"]["capped_target_projection"]
    assert capped_cross["official_top2_points"] == 120.0
    assert capped_cross["official_top2_score_percent"] == 100.0


def test_strict_order_omits_candidates_from_inspecting_run():
    zero = [[0]]
    one = [[1]]
    two = [[2]]
    first = {
        "tasks": [
            _task(
                first=[one, two],
                second=[None, None],
                gold=[one, two],
                inspection=True,
            )
        ]
    }
    second = {
        "tasks": [
            _task(first=[zero, two], second=[None, None], gold=[one, two])
        ]
    }

    result = analyze(first, second)
    row = result["orderings"]["a1_then_b1"]

    assert row["official_top1_points"] == 1.0
    assert row["strict_top1_points"] == 0.5
    assert row["strict_top2_points"] == 0.5


def test_disjoint_dashboard_shards_merge_into_full_lineage():
    first_task = _task(
        first=[[[1]], [[2]]],
        second=[None, None],
        gold=[[[1]], [[2]]],
    )
    first_task["task_id"] = "first"
    second_task = _task(
        first=[[[3]], [[4]]],
        second=[None, None],
        gold=[[[3]], [[4]]],
    )
    second_task["task_id"] = "second"

    merged = merge_dashboard_shards(
        [{"tasks": [first_task]}, {"tasks": [second_task]}],
        lineage="a",
    )

    assert [row["task_id"] for row in merged["tasks"]] == ["first", "second"]


def test_dashboard_shard_merge_rejects_duplicate_task_ids():
    task = _task(
        first=[[[1]], [[2]]],
        second=[None, None],
        gold=[[[1]], [[2]]],
    )

    with pytest.raises(ValueError, match="duplicate task_id across shards: task"):
        merge_dashboard_shards(
            [{"tasks": [task]}, {"tasks": [task]}],
            lineage="a",
        )


def test_projection_rejects_nonpositive_contracts():
    task = _task(
        first=[[[1]], [[2]]],
        second=[None, None],
        gold=[[[1]], [[2]]],
    )
    payload = {"tasks": [task]}

    with pytest.raises(ValueError, match="target_task_count"):
        analyze(payload, payload, target_task_count=0)
    with pytest.raises(ValueError, match="accelerator_hour_budget"):
        analyze(payload, payload, accelerator_hour_budget=0)


def test_label_free_precommit_router_selects_complete_second_run():
    one = [[1]]
    two = [[2]]
    wrong = [[9]]
    first_task = _task(
        first=[wrong, wrong], second=[None, None], gold=[one, two]
    )
    first_task["seconds"] = 100.0
    second_task = _task(
        first=[one, two], second=[None, None], gold=[one, two]
    )
    second_task["seconds"] = 60.0
    second_task["queries"][0]["precommit_answer"] = one
    second_task["queries"][1]["precommit_answer"] = wrong
    second_task["stages"] = [
        {"name": "precommit_direct_task", "seconds": 10.0}
    ]

    result = analyze({"tasks": [first_task]}, {"tasks": [second_task]})
    router = result["routers"]["b_precommit_complete_else_a_native"]

    assert router["accepted_b_task_ids"] == ["task"]
    assert router["official_top1_points"] == 1.0
    assert router["fully_solved_tasks_top1"] == 1
    assert router["task_seconds"] == 60.0
    assert router["label_dependent_routing"] is False
