from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "analyze_w512_source_budget_frontier.py"
SPEC = importlib.util.spec_from_file_location("w512_source_frontier", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def candidate(name: str, grid: list[list[int]], digest: str) -> dict:
    return {
        "candidate_sha256": digest,
        "grid": grid,
        "origins": [{"source": name, "attempt": "attempt_1"}],
    }


def test_extra_source_can_add_a_label_safe_second_attempt() -> None:
    primary = candidate("primary", [[1]], "p")
    extra = candidate("extra", [[2]], "e")
    bank = {
        "task_ids": ["t"],
        "tasks": {"t": [{"input": [[0]], "candidates": [primary, extra]}]},
    }
    rankings = {
        "tasks": {"t": [{"formulas": {"f": ["e", "p"]}}]},
    }
    result = MODULE.score_subset(
        bank=bank,
        rankings=rankings,
        solutions={"t": [[[2]]]},
        formula="f",
        primary_source="primary",
        extra_sources=("extra",),
        panels={"dev15": ["t"]},
    )
    assert result["panels"]["dev15"]["hybrid_top2"]["official_points"] == 1.0
    assert result["panels"]["dev15"]["candidate_oracle"]["query_hits"] == 1


def test_primary_only_cannot_select_disallowed_candidate() -> None:
    primary = candidate("primary", [[1]], "p")
    extra = candidate("extra", [[2]], "e")
    bank = {
        "task_ids": ["t"],
        "tasks": {"t": [{"input": [[0]], "candidates": [primary, extra]}]},
    }
    rankings = {"tasks": {"t": [{"formulas": {"f": ["e", "p"]}}]}}
    result = MODULE.score_subset(
        bank=bank,
        rankings=rankings,
        solutions={"t": [[[2]]]},
        formula="f",
        primary_source="primary",
        extra_sources=(),
        panels={"dev15": ["t"]},
    )
    assert result["panels"]["dev15"]["hybrid_top2"]["official_points"] == 0.0
    assert result["selected_second_candidate_count"] == 0
