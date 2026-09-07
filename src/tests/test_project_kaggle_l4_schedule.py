from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from project_kaggle_l4_schedule import Arm, TaskProfile, _run_trial, project_strategy  # noqa: E402


def _arm(
    label: str,
    rows: dict[str, tuple[float, float]],
    *,
    cap: float | None = None,
    startup: float = 0.0,
    time_scale: float = 1.0,
) -> Arm:
    return Arm(
        label=label,
        path=Path(f"/{label}.json"),
        sha256=label * 8,
        profiles={
            task_id: TaskProfile(
                task_id=task_id,
                seconds=seconds,
                official_points=points,
                strict_points=points,
                official_exact=int(points == 1.0),
                strict_exact=int(points == 1.0),
            )
            for task_id, (seconds, points) in rows.items()
        },
        task_cap_seconds=cap,
        stage_startup_seconds=startup,
        time_scale=time_scale,
    )


def test_explicit_workers_credit_only_tasks_finished_before_cutoff() -> None:
    arm = _arm(
        "base",
        {"a": (4.0, 1.0), "b": (4.0, 0.5), "c": (7.0, 1.0)},
    )
    result = _run_trial(
        arms=[arm],
        sampled_task_ids=["a", "b", "c"],
        workers=2,
        cutoff_seconds=10.0,
        base_startup_seconds=1.0,
    )
    assert result["official_points"] == 1.5
    assert result["official_exact"] == 1
    assert result["stages"][0]["attempted_tasks"] == 3
    assert result["stages"][0]["completed_tasks"] == 2


def test_shorter_cap_frees_worker_but_drops_counterfactual_score() -> None:
    arm = _arm("cap", {"a": (8.0, 1.0), "b": (2.0, 1.0)}, cap=5.0)
    result = _run_trial(
        arms=[arm],
        sampled_task_ids=["a", "b"],
        workers=1,
        cutoff_seconds=8.0,
        base_startup_seconds=0.0,
    )
    assert result["stages"][0]["completed_tasks"] == 2
    assert result["stages"][0]["score_eligible_tasks"] == 1
    assert result["official_points"] == 1.0


def test_deployment_time_scale_is_applied_before_cap() -> None:
    arm = _arm("scaled", {"a": (3.0, 1.0), "b": (1.0, 1.0)}, cap=5.0, time_scale=2.0)
    result = _run_trial(
        arms=[arm],
        sampled_task_ids=["a", "b"],
        workers=1,
        cutoff_seconds=8.0,
        base_startup_seconds=0.0,
    )
    assert result["stages"][0]["completed_tasks"] == 2
    assert result["stages"][0]["score_eligible_tasks"] == 1
    assert result["official_points"] == 1.0


def test_second_source_gets_zero_credit_when_barrier_starts_after_cutoff() -> None:
    first = _arm("first", {"a": (6.0, 0.0), "b": (6.0, 0.0)})
    second = _arm("second", {"a": (1.0, 1.0), "b": (1.0, 1.0)}, startup=1.0)
    result = _run_trial(
        arms=[first, second],
        sampled_task_ids=["a", "b"],
        workers=1,
        cutoff_seconds=10.0,
        base_startup_seconds=0.0,
    )
    assert result["official_points"] == 0.0
    assert result["stages"][1]["attempted_tasks"] == 0


def test_complementary_source_counts_only_when_it_runs() -> None:
    first = _arm("first", {"a": (2.0, 1.0), "b": (2.0, 0.0)})
    second = _arm("second", {"a": (2.0, 0.0), "b": (2.0, 1.0)})
    result = _run_trial(
        arms=[first, second],
        sampled_task_ids=["a", "b"],
        workers=2,
        cutoff_seconds=5.0,
        base_startup_seconds=0.0,
    )
    assert result["official_points"] == 2.0
    assert result["official_exact"] == 2
    assert result["stages"][1]["all_tasks_completed"] is True


def test_project_strategy_rejects_unmatched_panels() -> None:
    first = _arm("first", {"a": (1.0, 1.0)})
    second = _arm("second", {"b": (1.0, 1.0)})
    with pytest.raises(ValueError, match="exact matched task panel"):
        project_strategy(
            name="bad",
            arms=[first, second],
            workers=1,
            total_seconds=10,
            final_buffer_seconds=1,
            base_startup_seconds=0,
            hidden_task_count=2,
            trials=2,
            seed=1,
        )


def test_projection_is_deterministic_for_fixed_seed() -> None:
    arm = _arm("base", {"a": (1.0, 1.0), "b": (2.0, 0.0)})
    kwargs = {
        "name": "base",
        "arms": [arm],
        "workers": 1,
        "total_seconds": 5.0,
        "final_buffer_seconds": 0.0,
        "base_startup_seconds": 0.0,
        "hidden_task_count": 4,
        "trials": 20,
        "seed": 7,
    }
    assert project_strategy(**kwargs) == project_strategy(**kwargs)
