import pytest
from scripts.filter_arc_eval_parent_ids import filter_sources


def test_filter_sources_removes_exact_task_ids_from_both_payloads() -> None:
    challenges = {"a": {"train": []}, "b": {"train": []}, "c": {"train": []}}
    solutions = {"a": [], "b": [], "c": []}

    kept_challenges, kept_solutions = filter_sources(challenges, solutions, {"b"})

    assert list(kept_challenges) == ["a", "c"]
    assert list(kept_solutions) == ["a", "c"]


def test_filter_sources_rejects_missing_exclusion() -> None:
    with pytest.raises(ValueError, match="absent"):
        filter_sources({"a": {}}, {"a": []}, {"missing"})
