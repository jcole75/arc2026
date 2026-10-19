import json

from scripts.analyze_opencode_loo_priority_run import summarize


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def test_summary_accounts_for_screen_and_priority_cells(tmp_path):
    tasks = [f"t{i:03d}" for i in range(120)]
    _json(tmp_path / "BUDGET_RESULT.json", {"actual_elapsed_seconds": 3600})
    score_rows = [
        {"task_id": task, "complete": index < 2, "top2_hits": 1 if index == 0 else 0,
         "query_count": 1}
        for index, task in enumerate(tasks)
    ]
    _json(tmp_path / "HOST_SCORE.json", {
        "top1_hits": 1, "top2_hits": 1, "complete_tasks": 2,
        "task_count": 120, "query_count": 120,
        "task_rows": score_rows,
    })
    _json(tmp_path / "text/pilot/records.json", {
        "records": [{"task_id": "t000", "training_ok_final": True}]
    })
    _json(tmp_path / "text/pilot/submission.json", {})
    _json(tmp_path / "text/loo_priority_screen/SCREEN_RECEIPT.json", {"wall_seconds": 200})
    rows = [
        {"task_id": task, "mean_pixel_accuracy": 1 - index / 120,
         "admission_role": "exploration" if index % 5 == 4 else "priority",
         "visible_query_count": 1}
        for index, task in enumerate(tasks)
    ]
    _json(tmp_path / "text/loo_priority_screen/task_order_manifest.json", {"rows": rows})
    for sample in (1, 2):
        path = tmp_path / f"text/loo_priority_screen/sample{sample}/scored_attempts.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps({
            "task_id": task, "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
        }) for task in tasks) + "\n")
    result = summarize(tmp_path, "test_taskcap1200")
    assert result["top2_exact_outputs_per_hour"] == 1.0
    assert result["official_top2_points"] == 1.0
    assert result["screen_tokens"] == {
        "prompt_tokens": 480, "completion_tokens": 720, "total_tokens": 1200, "requests": 240
    }
    assert result["exploration_tasks"] == 24
    q1_priority = next(
        row for row in result["priority_breakdown"]
        if row["priority_quintile"] == 1 and row["admission_role"] == "priority"
    )
    assert q1_priority["top2_exact_outputs"] == 1
    assert q1_priority["training_perfect_tasks"] == 1
