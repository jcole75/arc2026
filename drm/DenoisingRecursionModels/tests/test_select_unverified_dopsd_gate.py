import math

import pytest

from scripts.select_unverified_dopsd_gate import select_unverified_dopsd_gate


def summary(*, control: dict, verified: dict) -> dict:
    return {
        "status": "complete",
        "protocol": {
            "suite": "ARC-1.5 hard100 plus ARC-2 full120",
            "full_suite_query_label_selection": False,
        },
        "rows": [
            {"arm": "no_rl_noaux_control", **control},
            {"arm": "dopsd_symmetric_jsd_step125", **verified},
        ],
    }


def row(p1=0.1, p2=0.2, p5=0.3, p10=0.4, p32=0.5, cell=0.8) -> dict:
    return {
        "pass@1": p1,
        "pass@2": p2,
        "pass@5": p5,
        "pass@10": p10,
        "pass@32": p32,
        "cell_accuracy": cell,
    }


def test_runs_for_noninferior_pass2_and_secondary_gain() -> None:
    control = row()
    verified = row(p5=0.31)
    result = select_unverified_dopsd_gate(summary(control=control, verified=verified))
    assert result["run_unverified_dopsd"] is True
    assert result["decision"] == "run"
    assert result["deltas"]["pass@5"] == pytest.approx(0.01)


def test_skips_for_pass2_regression_even_with_secondary_gain() -> None:
    control = row()
    verified = row(p2=0.19, p32=0.6)
    result = select_unverified_dopsd_gate(summary(control=control, verified=verified))
    assert result["run_unverified_dopsd"] is False


def test_skips_exact_tie_without_evidence_of_benefit() -> None:
    control = row()
    result = select_unverified_dopsd_gate(summary(control=control, verified=control))
    assert result["run_unverified_dopsd"] is False


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda x: x.update(status="running"), "not complete"),
        (
            lambda x: x["protocol"].update(full_suite_query_label_selection=True),
            "provenance",
        ),
        (lambda x: x["rows"].pop(), "missing required"),
        (lambda x: x["rows"][1].update({"pass@2": math.nan}), "nonfinite"),
    ],
)
def test_fails_closed_on_invalid_evidence(mutation, match) -> None:
    payload = summary(control=row(), verified=row(p5=0.31))
    mutation(payload)
    with pytest.raises(ValueError, match=match):
        select_unverified_dopsd_gate(payload)
