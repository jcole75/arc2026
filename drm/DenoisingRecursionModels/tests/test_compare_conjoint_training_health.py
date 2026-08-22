import pytest

from scripts.compare_conjoint_training_health import compare_reports


def _report(arm: str, accuracy: float) -> dict:
    means = {"train/accuracy": accuracy, "train/lm_loss": 1 - accuracy}
    return {
        "arm": arm,
        "start_step": 100,
        "latest_step": 200,
        "milestone_steps": 100,
        "trailing_steps": 50,
        "early_window": {"means": means},
        "late_window": {"means": means},
        "milestones": [
            {
                "start_exclusive": 100,
                "target_end_step": 200,
                "complete": True,
                "logged_points": 2,
                "means": means,
            }
        ],
    }


def test_compare_reports_computes_matched_window_deltas() -> None:
    result = compare_reports(_report("treatment", 0.8), _report("control", 0.7))
    metric = result["milestones"][0]["metrics"]["train/accuracy"]
    assert metric == {
        "treatment": 0.8,
        "control": 0.7,
        "treatment_minus_control": pytest.approx(0.1),
    }


def test_compare_reports_rejects_boundary_mismatch() -> None:
    treatment = _report("treatment", 0.8)
    control = _report("control", 0.7)
    control["milestones"][0]["target_end_step"] = 201
    with pytest.raises(ValueError, match="milestone mismatch"):
        compare_reports(treatment, control)
