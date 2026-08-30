from __future__ import annotations

from scripts.pilot_arc_sdg_programs import consensus_summary, extract_python_code, validate_grid


def test_extract_python_code_selects_required_function() -> None:
    text = "analysis\n```python\ndef generate_puzzle_input(seed: int):\n    return [[seed % 10]]\n```"
    assert extract_python_code(text, "generate_puzzle_input").startswith("def generate_puzzle_input")
    assert extract_python_code(text, "generate_puzzle_output") is None


def test_extract_python_code_salvages_unclosed_leading_fence() -> None:
    text = "```python\ndef generate_puzzle_input(seed: int):\n    return [[seed % 10]]"
    assert extract_python_code(text, "generate_puzzle_input").startswith("def generate_puzzle_input")


def test_validate_grid_rejects_ragged_boolean_and_bad_color() -> None:
    assert validate_grid([[0, 1], [2, 3]]) == [[0, 1], [2, 3]]
    assert validate_grid([[0], [1, 2]]) is None
    assert validate_grid([[True]]) is None
    assert validate_grid([[10]]) is None


def test_consensus_requires_demo_exact_global_programs() -> None:
    programs = [
        {
            "program_id": index,
            "sandbox_ok": True,
            "demo_exact": index < 3,
            "generated_outputs": [[[1]], [[2]]],
        }
        for index in range(4)
    ]
    accepted = consensus_summary(programs, min_majority=3, min_pairs=2, min_global_programs=3)
    assert accepted["accepted"] is True
    assert accepted["globally_consistent_program_ids"] == [0, 1, 2]
    rejected = consensus_summary(programs, min_majority=3, min_pairs=2, min_global_programs=4)
    assert rejected["accepted"] is False


def test_consensus_can_use_execution_only_for_novel_mixes() -> None:
    programs = [
        {
            "program_id": index,
            "sandbox_ok": True,
            "demo_exact": False,
            "generated_outputs": [[[1]], [[2]]],
        }
        for index in range(3)
    ]
    result = consensus_summary(
        programs,
        min_majority=3,
        min_pairs=2,
        min_global_programs=3,
        require_demo_exact=False,
    )
    assert result["accepted"] is True
    assert result["thresholds"]["require_demo_exact"] is False
