from scripts.analyze_opencode_repair_by_query_count_20260915 import analyze


def test_analysis_rejects_query_count_only_repair_gate():
    full_records = {"records": [
        {"task_id": "one", "test_index": 0, "seconds": 20, "stages": [
            {"name": "first_candidate_thinking_repair", "seconds": 7},
        ]},
        {"task_id": "two", "test_index": 0, "seconds": 30, "stages": []},
        {"task_id": "two", "test_index": 1, "seconds": 30, "stages": []},
    ]}
    disabled_records = {"records": [
        {"task_id": "one", "test_index": 0, "seconds": 8, "stages": []},
        {"task_id": "two", "test_index": 0, "seconds": 12, "stages": []},
        {"task_id": "two", "test_index": 1, "seconds": 12, "stages": []},
    ]}
    full_score = {"task_count": 2, "query_count": 3, "complete_tasks": 2, "top2_hits": 2,
                  "task_rows": [
                      {"task_id": "one", "query_count": 1, "complete": True, "top2_hits": 1},
                      {"task_id": "two", "query_count": 2, "complete": True, "top2_hits": 1},
                  ]}
    disabled_score = {"task_count": 2, "query_count": 3, "complete_tasks": 2, "top2_hits": 0,
                      "task_rows": [
                          {"task_id": "one", "query_count": 1, "complete": True, "top2_hits": 0},
                          {"task_id": "two", "query_count": 2, "complete": True, "top2_hits": 0},
                      ]}

    result = analyze(full_records, full_score, disabled_records, disabled_score)

    assert result["arms"]["full_repair"]["by_query_count"]["1"]["summed_repair_seconds"] == 7
    assert result["single_query_tasks_with_more_outputs_under_full_repair"] == ["one"]
    assert result["decision"]["multi_query_only_repair"] == "reject_not_supported"
