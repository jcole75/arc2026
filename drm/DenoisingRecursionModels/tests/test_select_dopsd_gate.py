import math

import pytest

from scripts.select_dopsd_gate import RANK_KEYS, select_dopsd_gate


def row(*, p1: float, p2: float, p5: float, p10: float, cell: float) -> dict:
    return {
        "pass@1": p1,
        "pass@2": p2,
        "pass@5": p5,
        "pass@10": p10,
        "cell_accuracy": cell,
    }


def test_dopsd_gate_runs_when_one_dense_winner_improves_primary_metric() -> None:
    control = row(p1=0.14, p2=0.17, p5=0.18, p10=0.19, cell=0.84)
    dps = row(p1=0.13, p2=0.18, p5=0.18, p10=0.19, cell=0.83)
    gdsd = row(p1=0.15, p2=0.16, p5=0.19, p10=0.20, cell=0.85)

    result = select_dopsd_gate(control, dps, gdsd)

    assert result["run_dopsd"] is True
    assert result["rank_keys"] == list(RANK_KEYS)
    assert result["comparisons"]["denoising_progress"][
        "lexicographically_beats_control"
    ] is True
    assert result["comparisons"]["gdsd_tlc"][
        "lexicographically_beats_control"
    ] is False


def test_dopsd_gate_skips_when_both_dense_winners_are_noninferior_only_late() -> None:
    control = row(p1=0.14, p2=0.17, p5=0.18, p10=0.19, cell=0.84)
    dps = row(p1=0.13, p2=0.17, p5=0.20, p10=0.21, cell=0.86)
    gdsd = row(p1=0.16, p2=0.16, p5=0.20, p10=0.21, cell=0.86)

    result = select_dopsd_gate(control, dps, gdsd)

    assert result["run_dopsd"] is False


def test_dopsd_gate_rejects_nonfinite_metrics() -> None:
    control = row(p1=0.14, p2=0.17, p5=0.18, p10=0.19, cell=0.84)
    invalid = row(p1=0.14, p2=math.nan, p5=0.18, p10=0.19, cell=0.84)

    with pytest.raises(ValueError, match="finite"):
        select_dopsd_gate(control, invalid, control)
