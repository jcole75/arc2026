import json
from pathlib import Path

import pytest

from scripts.summarize_row_credit_activity import summarize


def _write(path: Path, *, treatment: bool, steps: int = 3) -> None:
    rows = []
    for step in range(1, steps + 1):
        row = {
            "step": step,
            "rl/reward": float(step),
            "rl/exact": 0.1 * step,
            "rl/cell_accuracy": 0.5 + 0.01 * step,
            "rl/active_group_fraction": 0.75,
            "train/grad_norm": 1.0,
            "train/steps_per_second": 0.1,
        }
        if treatment:
            row.update(
                {
                    "rl/reward": float(step) + 0.25,
                    "rl/row_exact_active_row_fraction": 0.4,
                    "rl/row_exact_policy_loss": -0.05,
                    "rl/row_exact_correct_fraction": 0.6,
                }
            )
        rows.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_summarizes_matched_trace_and_row_activity(tmp_path: Path) -> None:
    control, treatment = tmp_path / "control.jsonl", tmp_path / "treatment.jsonl"
    _write(control, treatment=False)
    _write(treatment, treatment=True)
    result = summarize(control, treatment, expected_steps=3)
    assert result["status"] == "pass"
    assert result["row_credit"]["nonzero_loss_updates"] == 3
    assert result["row_credit"]["active_row_fraction"]["mean"] == pytest.approx(0.4)
    assert result["treatment_minus_control_mean"]["rl/reward"] == pytest.approx(0.25)


def test_rejects_incomplete_trace(tmp_path: Path) -> None:
    control, treatment = tmp_path / "control.jsonl", tmp_path / "treatment.jsonl"
    _write(control, treatment=False, steps=2)
    _write(treatment, treatment=True, steps=2)
    with pytest.raises(ValueError, match="contiguous steps"):
        summarize(control, treatment, expected_steps=3)


def test_rejects_inactive_row_credit(tmp_path: Path) -> None:
    control, treatment = tmp_path / "control.jsonl", tmp_path / "treatment.jsonl"
    _write(control, treatment=False)
    _write(treatment, treatment=True)
    rows = [json.loads(line) for line in treatment.read_text().splitlines()]
    for row in rows:
        row["rl/row_exact_active_row_fraction"] = 0.0
        row["rl/row_exact_policy_loss"] = 0.0
    treatment.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="inactive"):
        summarize(control, treatment, expected_steps=3)
