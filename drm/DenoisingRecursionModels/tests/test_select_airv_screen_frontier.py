from __future__ import annotations

import pytest

from scripts.select_airv_screen_frontier import select_frontier


def _payload(p1: float, p2: float, p5: float, p8: float):
    return {
        "metrics": {
            "ARC/pass@1": p1,
            "ARC/pass@2": p2,
            "ARC/pass@5": p5,
            "ARC/pass@8": p8,
            "ARC/arc15_hard100/pass@2": p2,
            "ARC/arc2_full120/pass@2": p2,
        }
    }


def test_airv8_frontier_keeps_static_holder_despite_wrong_p2_order() -> None:
    result = select_frontier(
        {
            "geometric": _payload(0.143182, 0.154545, 0.167424, 0.176515),
            "static": _payload(0.143182, 0.147727, 0.160606, 0.174242),
            "noaux": _payload(0.095455, 0.115152, 0.121970, 0.131061),
        },
        budget=8,
        epsilon=0.01,
        control_arm="geometric",
    )
    assert result["winner_selected"] is False
    assert result["retained_arms"] == ["geometric", "static"]
    assert result["rejected_arms"] == ["noaux"]
    static = next(row for row in result["rows"] if row["arm"] == "static")
    assert "pass@1" in static["within_epsilon_metrics"]


def test_control_is_retained_even_when_outside_frontier() -> None:
    result = select_frontier(
        {"treatment": _payload(0.3, 0.3, 0.3, 0.3),
         "control": _payload(0.1, 0.1, 0.1, 0.1)},
        budget=8,
        epsilon=0.01,
        control_arm="control",
    )
    assert result["retained_arms"] == ["treatment", "control"]


def test_rejects_incomplete_or_invalid_screen() -> None:
    with pytest.raises(ValueError, match="at least two"):
        select_frontier({"only": _payload(0.1, 0.1, 0.1, 0.1)}, budget=8)
    bad = _payload(0.1, 0.1, 0.1, 0.1)
    del bad["metrics"]["ARC/arc2_full120/pass@2"]
    with pytest.raises(ValueError, match="complete full-suite"):
        select_frontier({"a": bad, "b": _payload(0.1, 0.1, 0.1, 0.1)}, budget=8)
