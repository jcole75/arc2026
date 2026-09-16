from scripts.analyze_opencode_first_candidate_receipt_opportunity_20260915 import (
    FULL_RESCUE_RUN_IDS,
    summarize,
)


def row(task_id, *, available, passed, repaired, queries, hits):
    return {
        "task_id": task_id,
        "features": {"solver_progress_training_only": {
            "record_available": True,
            "first_candidate_boundary": {
                "available": available,
                "training_passed": passed,
            },
        }},
        "retrospective_action": {"first_candidate_repair_ran": repaired},
        "retrospective_host_only": {"query_count": queries, "top2_hits": hits},
    }


def test_summarize_counts_failed_candidate_opportunity():
    first = sorted(FULL_RESCUE_RUN_IDS)[0]
    rows = {run_id: [] for run_id in FULL_RESCUE_RUN_IDS}
    rows[first] = [
        row("a", available=True, passed=False, repaired=True, queries=2, hits=1),
        row("b", available=True, passed=True, repaired=False, queries=1, hits=1),
        row("c", available=False, passed=None, repaired=False, queries=1, hits=0),
    ]
    unreturned = row("d", available=False, passed=None, repaired=False, queries=2, hits=0)
    unreturned["features"]["solver_progress_training_only"]["record_available"] = False
    rows[first].append(unreturned)
    result = summarize(rows)
    assert result["returned_task_records"] == 3
    assert result["first_candidate_boundaries"] == 2
    assert result["failed_first_candidate_records"] == 1
    assert result["failed_boundary_repair_records"] == 1
    assert result["failed_boundary_query_opportunities"] == 2
    assert result["failed_boundary_later_top2_correct_outputs"] == 1
    assert result["failed_boundary_fraction_of_returned_records"] == 1 / 3
    assert result["failed_boundary_fraction_of_candidate_boundaries"] == 1 / 2
