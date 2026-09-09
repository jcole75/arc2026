from scripts.build_qwen_pseudocode_code_distill_corpus import (
    assistant_target,
    iter_attempts,
    trim_pseudocode,
    transform_grid,
    transform_task,
    prompt_for_task,
)
import pytest


def test_trim_pseudocode_removes_rendered_query_but_keeps_rule():
    text = "Rule: reflect each object.\n\nQuery output:\n123\n456"
    assert trim_pseudocode(text) == "Rule: reflect each object."


@pytest.mark.parametrize(
    "heading",
    [
        "Applied to the query, the output is:",
        "Applied to Query 0, the output column is:",
        "For the query input, the output would be:",
        "Query 0 output:",
        "Query outputs:",
        "Optional query result:",
        "Applying it to the query input:",
    ],
)
def test_trim_pseudocode_rejects_observed_teacher_query_rendering_headings(heading):
    text = f"Rule: reflect each object.\n\n{heading}\n```text\n123\n456\n789\n```"
    assert trim_pseudocode(text) == "Rule: reflect each object."


def test_trim_pseudocode_removes_unlabelled_trailing_compact_grid():
    text = "Rule: reflect each object.\n\n```text\n123\n456\n789\n```"
    assert trim_pseudocode(text) == "Rule: reflect each object."


def test_outer_attempts_take_precedence_over_aggregate_records():
    attempt = {"task_id": "12345678", "raw_records": [{}]}
    assert iter_attempts({"metadata": {"outer_airv_attempts": [attempt]}, "records": [{"task_id": "x"}]}) == [attempt]


def test_assistant_target_has_stable_sections_and_complete_code_fence():
    value = assistant_target("copy the grid", "def transform(grid):\n    return grid\n")
    assert value.startswith("PSEUDOCODE\ncopy the grid\n\nPYTHON\n```python\n")
    assert value.endswith("\n```")


def test_assistant_target_can_preserve_sanitized_teacher_reasoning():
    value = assistant_target(
        "copy the grid",
        "def transform(grid):\n    return grid\n",
        "<think>Compare the objects, then preserve their positions.</think>",
    )
    assert value.startswith("<think>\nCompare the objects, then preserve their positions.\n</think>\n\nPSEUDOCODE")
    assert value.count("<think>") == 1
    assert value.count("</think>") == 1


def test_prompt_contract_excludes_query_outputs():
    task={"train":[{"input":[[0]],"output":[[1]]}],"test":[{"input":[[2]]}]}
    value=prompt_for_task(task)
    assert '"test":[{"input":[[2]]}]' in value
    assert "test output" not in value.lower()


def test_airv_rot90_corpus_view_keeps_prompt_source_coordinate_system_aligned():
    grid = [[1, 2, 3], [4, 5, 6]]
    assert transform_grid(grid, "rot90") == [[4, 1], [5, 2], [6, 3]]
    task = {
        "train": [{"input": grid, "output": [[7, 8, 9], [0, 1, 2]]}],
        "test": [{"input": [[3, 4], [5, 6]]}],
    }
    transformed = transform_task(task, "rot90")
    assert transformed["train"][0]["input"] == [[4, 1], [5, 2], [6, 3]]
    assert transformed["train"][0]["output"] == [[0, 7], [1, 8], [2, 9]]
    assert transformed["test"][0]["input"] == [[5, 3], [6, 4]]
