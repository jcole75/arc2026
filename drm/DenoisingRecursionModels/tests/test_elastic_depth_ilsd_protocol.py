from __future__ import annotations

import pytest

from scripts.elastic_depth_ilsd_protocol import (
    aggregate_metrics,
    layer_applications,
    rank_candidates,
    schedule_accounting,
    select_common_batch,
    wallclock_match_plan,
)


def _metric(arm: str, view: str, *, pass_sum: float, accuracy: float, loss: float):
    return {
        "arm": arm,
        "step": 1000,
        "weight_view": view,
        "pass_at_1": pass_sum,
        "pass_at_2": 0.0,
        "pass_at_32": 0.0,
        "accuracy": accuracy,
        "lm_loss": loss,
    }


def test_balanced_depths_exactly_match_fixed_c4_calls() -> None:
    accounting = schedule_accounting([2, 3, 4, 5, 6], [1000, 4000])
    assert layer_applications(4) == 30
    assert accounting["average_think_depth"] == 4
    assert accounting["average_layer_applications_per_example"] == 30
    assert accounting["calls_by_depth"] == {
        "2": 18,
        "3": 24,
        "4": 30,
        "5": 36,
        "6": 42,
    }
    for target in accounting["targets"]:
        assert target["remainder_steps"] == 0
        assert target["mean_layer_applications_per_example"] == 30
        assert len(set(target["depth_counts"].values())) == 1


def test_schedule_rejects_duplicate_or_nonpositive_depths() -> None:
    with pytest.raises(ValueError):
        schedule_accounting([2, 2, 4], [1000])
    with pytest.raises(ValueError):
        schedule_accounting([0, 4], [1000])


def test_common_batch_requires_headroom_and_all_arms() -> None:
    rows = []
    for arm, speeds in {"a": (90, 100), "b": (91, 99)}.items():
        for batch, speed in zip((128, 160), speeds):
            rows.append(
                {
                    "arm": arm,
                    "batch": batch,
                    "status": "ok",
                    "headroom_fraction": 0.11,
                    "examples_per_second": speed,
                }
            )
    result = select_common_batch(rows, ["a", "b"])
    assert result["selected_batch"] == 160
    assert result["cross_arm_runtime_correction_required"] is False
    rows[-1]["headroom_fraction"] = 0.09
    result = select_common_batch(rows, ["a", "b"])
    assert result["selected_batch"] == 128


def test_rank_uses_live_and_ema_and_applies_preregistered_gate() -> None:
    control_rows = [
        _metric("control", "live", pass_sum=1, accuracy=0.50, loss=1.0),
        _metric("control", "ema", pass_sum=1, accuracy=0.50, loss=1.0),
    ]
    winner_rows = [
        _metric("winner", "live", pass_sum=1, accuracy=0.504, loss=1.0),
        _metric("winner", "ema", pass_sum=1, accuracy=0.504, loss=1.0),
    ]
    loser_rows = [
        _metric("loser", "live", pass_sum=0, accuracy=0.9, loss=0.1),
        _metric("loser", "ema", pass_sum=0, accuracy=0.9, loss=0.1),
    ]
    result = rank_candidates(
        aggregate_metrics("control", control_rows, step=1000),
        [
            aggregate_metrics("winner", winner_rows, step=1000),
            aggregate_metrics("loser", loser_rows, step=1000),
        ],
    )
    assert result["winner"] == "winner"
    assert result["promoted"] is True


def test_aggregate_requires_exactly_live_and_ema() -> None:
    rows = [_metric("arm", "live", pass_sum=1, accuracy=0.5, loss=1.0)]
    with pytest.raises(ValueError, match=r"live\+EMA"):
        aggregate_metrics("arm", rows, step=1000)


def _timing_rows(
    arm: str, *, first_seconds: float, second_seconds: float
):
    rows = []
    for step, seconds, invocations in (
        (1000, first_seconds, 1000),
        (4000, second_seconds, 3000),
    ):
        for view in ("live", "ema"):
            rows.append(
                {
                    "arm": arm,
                    "step": step,
                    "weight_view": view,
                    "compute_seconds": seconds,
                    "invocation_steps": invocations,
                }
            )
    return rows


def test_wallclock_plan_skips_extension_within_three_percent() -> None:
    result = wallclock_match_plan(
        ("control", _timing_rows("control", first_seconds=100, second_seconds=300)),
        ("winner", _timing_rows("winner", first_seconds=102, second_seconds=306)),
    )
    assert result["extension_required"] is False
    assert result["extension_target_step"] == 4000


def test_wallclock_plan_does_not_extend_at_exact_three_percent() -> None:
    result = wallclock_match_plan(
        ("control", _timing_rows("control", first_seconds=100, second_seconds=300)),
        ("winner", _timing_rows("winner", first_seconds=103, second_seconds=309)),
    )
    assert result["slower_fraction_relative_to_faster"] == pytest.approx(0.03)
    assert result["extension_required"] is False


def test_wallclock_plan_extends_faster_arm_to_nearest_step() -> None:
    result = wallclock_match_plan(
        ("control", _timing_rows("control", first_seconds=100, second_seconds=300)),
        ("winner", _timing_rows("winner", first_seconds=125, second_seconds=375)),
    )
    assert result["extension_required"] is True
    assert result["faster_arm"] == "control"
    # Recent control speed is .1 second/step; the 100-second gap needs 1000
    # exact-resume updates.
    assert result["extension_target_step"] == 5000
    assert result["predicted_matched_cumulative_seconds"] == pytest.approx(500)
    assert result["extension_layer_applications_per_example"] == 30000


def test_wallclock_plan_rejects_inconsistent_duplicate_timings() -> None:
    control = _timing_rows("control", first_seconds=100, second_seconds=300)
    control[1]["compute_seconds"] = 101
    with pytest.raises(ValueError, match="duplicates disagree"):
        wallclock_match_plan(
            ("control", control),
            ("winner", _timing_rows("winner", first_seconds=100, second_seconds=300)),
        )
