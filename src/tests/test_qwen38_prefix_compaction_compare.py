from __future__ import annotations

from copy import deepcopy

from scripts.compare_qwen38_prefix_compaction_dev4 import compare


def _score(*, worker_seconds: float, solved: set[str]) -> dict:
    task_specs = {
        "332f06d7": 1,
        "446ef5d2": 2,
        "581f7754": 2,
        "dd6b8c4b": 2,
    }
    tasks = []
    for task_id, queries in task_specs.items():
        hits = queries if task_id in solved else 0
        tasks.append(
            {
                "task_id": task_id,
                "queries": queries,
                "top1_hits": hits,
                "top2_hits": hits,
                "strict_admitted": True,
            }
        )
    return {
        "task_count": 4,
        "query_count": 7,
        "protocol_clean_tasks": 4,
        "successful_forbidden_executions": 0,
        "task_time_complete": True,
        "task_time_sum_seconds": worker_seconds,
        "task_time_median_seconds": worker_seconds / 4,
        "orchestrator_wall_seconds": worker_seconds / 4,
        "official_top1_points": float(len(solved)),
        "official_top2_points": float(len(solved)),
        "strict_top1_points": float(len(solved)),
        "strict_top2_points": float(len(solved)),
        "fully_solved_tasks_top1": len(solved),
        "fully_solved_tasks_top2": len(solved),
        "strict_fully_solved_tasks_top1": len(solved),
        "strict_fully_solved_tasks_top2": len(solved),
        "query_top1": sum(task_specs[task] for task in solved),
        "query_top2": sum(task_specs[task] for task in solved),
        "error_queries": 0,
        "tasks": tasks,
    }


def test_prefix_compaction_comparison_promotes_clean_speedup_without_solve_loss():
    control_records = {
        "metadata": {
            "context_compaction_threshold_chars": 1_000_000_000,
            "context_compaction_tail_chars": 500_000_000,
        }
    }
    candidate_records = {
        "metadata": {
            "context_compaction_threshold_chars": 131_072,
            "context_compaction_tail_chars": 65_536,
        }
    }
    control_events = [
        {
            "compacted": False,
            "reason": "below_threshold",
            "original_message_chars": 200_000,
            "retained_message_chars": 200_000,
        }
    ]
    candidate_events = [
        {
            "compacted": True,
            "reason": "prefix_and_recent_tool_rounds",
            "original_message_chars": 200_000,
            "retained_message_chars": 100_000,
        }
    ]

    report = compare(
        _score(worker_seconds=100.0, solved={"332f06d7"}),
        _score(worker_seconds=79.0, solved={"332f06d7"}),
        control_records,
        candidate_records,
        control_events,
        candidate_events,
    )

    assert report["status"] == "promote_to_label_free_confirm15"
    assert report["gates"]["quality_no_loss"] is True
    assert report["gates"]["speed_gate_20_percent"] is True
    assert report["gates"]["candidate_compaction_observed"] is True


def test_prefix_compaction_comparison_rejects_lost_control_solve():
    control_records = {
        "metadata": {
            "context_compaction_threshold_chars": 1_000_000_000,
            "context_compaction_tail_chars": 500_000_000,
        }
    }
    candidate_records = {
        "metadata": {
            "context_compaction_threshold_chars": 131_072,
            "context_compaction_tail_chars": 65_536,
        }
    }
    control_events = [
        {
            "compacted": False,
            "reason": "below_threshold",
            "original_message_chars": 200_000,
            "retained_message_chars": 200_000,
        }
    ]
    candidate_events = [
        {
            "compacted": True,
            "reason": "prefix_and_recent_tool_rounds",
            "original_message_chars": 200_000,
            "retained_message_chars": 50_000,
        }
    ]

    report = compare(
        _score(worker_seconds=100.0, solved={"332f06d7"}),
        _score(worker_seconds=40.0, solved=set()),
        deepcopy(control_records),
        deepcopy(candidate_records),
        control_events,
        candidate_events,
    )

    assert report["status"] == "do_not_promote"
    assert report["gates"]["quality_no_loss"] is False
    assert report["paired"]["fully_solved_losses"]["official_top1"] == [
        "332f06d7"
    ]
