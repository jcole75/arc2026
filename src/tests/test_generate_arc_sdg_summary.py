from __future__ import annotations

from scripts.generate_arc_sdg_summary import build_prompt, solved_task, validate_summary


def test_solved_task_attaches_test_outputs_without_mutating_source() -> None:
    challenge = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    result = solved_task(challenge, [[[4]]])
    assert result["test"][0]["output"] == [[4]]
    assert "output" not in challenge["test"][0]


def test_prompt_and_validation_require_five_nvarc_sections() -> None:
    task = {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]], "output": [[4]]}]}
    prompt = build_prompt(task)
    assert "at least 30 distinct grids" in prompt
    complete = "".join(f"<{tag}>x</{tag}>" for tag in (
        "rules_summary", "input_generation", "solution_steps", "key_insight", "puzzle_concepts"
    ))
    assert validate_summary(complete)["valid"] is True
    assert validate_summary("<rules_summary>x</rules_summary>")["valid"] is False
