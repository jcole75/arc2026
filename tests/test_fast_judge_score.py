"""Protect the legacy x3 scorer's distinct metrics and token-boundary semantics."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "fast_judge_score", Path(__file__).resolve().parents[1] / "flashnext_vllm/jobs/fast_judge/score.py")
score_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score_module)


def record(task, grid, tokens, attempt=1, finish="stop"):
    return dict(task=task, test_index=0, grid=grid, attempt=attempt, finish=finish,
                usage={"completion_tokens": tokens})


def test_distinct_slots_and_completion_order_budget_curve():
    # Exactly at 2.5M counts; the completion that crosses a budget counts only afterwards.
    # Repeated wrong grids occupy one distinct slot. A third distinct correct grid is
    # an x3 oracle success, but not a first-two-grids success; submitted slots may differ.
    rows = [record("a", [[0]], 1_000_000), record("a", [[0]], 1_000_000, 2),
            record("b", [[2]], 500_000), record("a", [[3]], 600_000, 3),
            record("a", [[1]], 1_000_000, 4, "length")]
    result = score_module.score(rows, {"a": [{"attempt_1": [[1]], "attempt_2": [[0]]}],
                                      "b": [{"attempt_1": [[0]], "attempt_2": [[0]]}]},
                                {"a": [[[1]]], "b": [[[2]]]}, [["a", 0], ["b", 0]])
    assert result["submission_2att"] == 1
    assert result["score_x3"] == 2
    assert result["first_two_grids"] == 1
    assert result["first_pass"] == 1
    assert list(result["curve"].values()) == [1, 1, 1, 1, 1]
    assert result["tokens_m"] == pytest.approx(4.1)
    assert result["cap_rate"] == 0.2


def test_refuses_contamination_from_another_panel():
    with pytest.raises(ValueError, match="outside frozen holdout"):
        score_module.score([record("other", [[1]], 10)], {}, {"a": [[[1]]]}, [["a", 0]])
