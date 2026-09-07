from scripts.train_qwen35_9b_arc_grpo import (
    chat_prefix,
    choose_schedule,
    extract_source,
    score_completion,
)


def test_prompt_excludes_query_output_and_reward_executes_host_side():
    task = {
        "train": [
            {"input": [[1, 0]], "output": [[0, 1]]},
            {"input": [[2, 3]], "output": [[3, 2]]},
        ],
        "test": [{"input": [[4, 5]]}],
    }
    gold = [[[5, 4]]]
    prompt = chat_prefix(task)
    assert "[[5,4]]" not in prompt.replace(" ", "")
    response = """PSEUDOCODE
Reverse every row.

PYTHON
```python
def transform(grid):
    return [row[::-1] for row in grid]
```"""
    scored = score_completion(
        task_id="unit-task",
        task=task,
        query_outputs=gold,
        text=response,
        timeout_seconds=5,
    )
    assert scored["all_demonstrations_exact"] is True
    assert scored["all_queries_exact"] is True
    assert scored["query_exact"] == 1
    assert scored["reward"] > 9


def test_invalid_and_partial_programs_receive_lower_rewards():
    task = {
        "train": [{"input": [[1, 0]], "output": [[0, 1]]}],
        "test": [{"input": [[4, 5]]}],
    }
    gold = [[[5, 4]]]
    partial = score_completion(
        task_id="unit-task",
        task=task,
        query_outputs=gold,
        text="PYTHON\n```python\ndef transform(grid):\n return grid\n```",
        timeout_seconds=5,
    )
    invalid = score_completion(
        task_id="unit-task",
        task=task,
        query_outputs=gold,
        text="No executable program.",
        timeout_seconds=5,
    )
    assert 0 < partial["reward"] < 3
    assert invalid["reward"] == 0


def test_schedule_alternates_sft_seen_and_new_tasks():
    schedule = choose_schedule(
        ["seen-a", "seen-b", "new-a", "new-b"],
        {"seen-a", "seen-b"},
        groups=4,
        seed=7,
    )
    assert [task_id.startswith("seen") for task_id in schedule] == [True, False, True, False]


def test_extract_source_prefers_last_python_fence():
    response = (
        "```python\ndef transform(grid): return []\n```\n"
        "```python\ndef transform(grid): return grid\n```"
    )
    assert "return grid" in extract_source(response)
