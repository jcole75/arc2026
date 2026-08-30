from scripts.analyze_nothink_airv_xhigh_gate import analyze, list_schedule_seconds


def _grid(value):
    return [[value]]


def test_list_schedule_preserves_launch_order():
    assert list_schedule_seconds([5, 3, 4], 2) == 7


def test_consensus_gate_skips_only_fully_accepted_tasks_and_escalates_the_rest():
    airv = {
        "summary": {
            "mode": "nested_airv",
            "defer_solutions_until_scoring": True,
            "consensus_min_votes": 3,
            "elapsed_s": 10,
        },
        "records": [
            {"task_id": "a", "test_index": 0, "gold": _grid(1), "attempt_1": _grid(1), "attempt_2": _grid(9), "consensus_accepted": True, "consensus_votes": 4},
            {"task_id": "b", "test_index": 0, "gold": _grid(2), "attempt_1": _grid(2), "attempt_2": _grid(8), "consensus_accepted": True, "consensus_votes": 3},
            {"task_id": "b", "test_index": 1, "gold": _grid(3), "attempt_1": _grid(7), "attempt_2": _grid(6), "consensus_accepted": False, "consensus_votes": 2},
        ],
    }
    xhigh = {
        "tasks": [
            {"task_id": "a", "seconds": 100, "queries": [{"test_index": 0, "gold": _grid(1), "attempt_1": _grid(0), "attempt_2": None}]},
            {"task_id": "b", "seconds": 20, "queries": [
                {"test_index": 0, "gold": _grid(2), "attempt_1": _grid(0), "attempt_2": None},
                {"test_index": 1, "gold": _grid(3), "attempt_1": _grid(3), "attempt_2": None},
            ]},
        ]
    }

    result = analyze(airv, xhigh, xhigh_concurrency=8)

    assert result["candidate_only_tasks"] == ["a"]
    assert result["escalated_tasks"] == ["b"]
    assert result["official_top1_points"] == 2.0
    assert result["official_top2_points"] == 2.0
    assert result["fully_solved_tasks_top1"] == 2
    assert result["projected_total_wall_seconds"] == 30
    assert [row["route"] for row in result["records"]] == [
        "airv_consensus_skip_xhigh",
        "airv_consensus_plus_xhigh",
        "xhigh_escalation",
    ]
