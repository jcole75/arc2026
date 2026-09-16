from scripts.report_opencode_c15_task_allocation_seed17_interim_20260915 import summarize


def score(hits):
    rows = []
    for index in range(30):
        value = hits.get(index, 0)
        rows.append({
            "task_id": f"t{index}", "query_count": 2 if index == 0 else 1,
            "complete": index < 4, "top2_hits": value,
        })
    return {"task_rows": rows, "top2_hits": sum(hits.values()), "complete_tasks": 4}


def test_summarize_uses_controller_clock_and_task_contributions():
    result = summarize(score({0: 2, 1: 1}), score({2: 1}), 3600.0, 3600.0)
    assert result["paired_top2_output_delta_challenge_minus_random"] == 2
    assert result["paired_rate_delta_per_charged_hour"] == 2
    assert result["largest_positive_task_contribution"] == 2
    assert result["delta_after_removing_one_largest_positive_contributor"] == 0
    assert result["both_returned_task_count"] == 4
