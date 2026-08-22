from __future__ import annotations

import pytest

from scripts.analyze_airv_budget_signal import analyze_budget_signal


P2 = {
    "annealed": {8: 0.131818182, 16: 0.129545455, 32: 0.15, 128: 0.172727273},
    "continued": {8: 0.140151515, 16: 0.151515152, 32: 0.162878788, 128: 0.176515152},
    "geometric": {8: 0.154545455, 16: 0.162878788, 32: 0.176515152, 128: 0.196969697},
    "noaux": {8: 0.115151515, 16: 0.128787879, 32: 0.135606061, 128: 0.153787879},
    "ordinary": {8: 0.131060606, 16: 0.146969697, 32: 0.162878788, 128: 0.183333333},
    "static": {8: 0.147727273, 16: 0.177272727, 32: 0.181060606, 128: 0.201515152},
}


def _payload(values: dict[int, float]) -> dict:
    return {
        "rows": [
            {
                "airv_budget": budget,
                "pass": {"pass@1": value, "pass@2": value, "pass@5": value},
            }
            for budget, value in values.items()
        ]
    }


def test_reproduces_holder_airv8_pairwise_failures() -> None:
    result = analyze_budget_signal({name: _payload(values) for name, values in P2.items()})
    p2_at_8 = result["pairwise_order"]["8"]["pass@2"]
    assert p2_at_8["concordant"] == 12
    assert p2_at_8["reversed"] == 3
    assert p2_at_8["tied_or_unresolved"] == 0
    assert {tuple((row["left"], row["right"])) for row in p2_at_8["reversals"]} == {
        ("annealed", "ordinary"),
        ("continued", "ordinary"),
        ("geometric", "static"),
    }
    assert result["spearman_rank_correlation"]["8"]["pass@2"] == pytest.approx(
        0.7714285714
    )


def test_airv16_and_32_preserve_more_pairwise_order() -> None:
    result = analyze_budget_signal({name: _payload(values) for name, values in P2.items()})
    assert result["pairwise_order"]["16"]["pass@2"]["reversed"] == 1
    assert result["pairwise_order"]["32"]["pass@2"]["reversed"] == 0


def test_rejects_incomplete_analysis() -> None:
    with pytest.raises(ValueError, match="at least three"):
        analyze_budget_signal({"a": _payload(P2["annealed"])})
    incomplete = {name: _payload(values) for name, values in P2.items()}
    incomplete["static"] = _payload({8: 0.1, 16: 0.2, 32: 0.3})
    with pytest.raises(ValueError, match="reference budget"):
        analyze_budget_signal(incomplete)
