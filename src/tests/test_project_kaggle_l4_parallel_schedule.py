from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from project_kaggle_l4_parallel_schedule import (  # noqa: E402
    Lane,
    _run_parallel_trial,
    project_parallel_strategy,
)
from project_kaggle_l4_schedule import Arm, TaskProfile  # noqa: E402


def _arm(label: str, points: dict[str, float], seconds: float = 1.0) -> Arm:
    profiles = {
        task_id: TaskProfile(
            task_id=task_id,
            seconds=seconds,
            official_points=point,
            strict_points=point,
            official_exact=int(point == 1.0),
            strict_exact=int(point == 1.0),
        )
        for task_id, point in points.items()
    }
    return Arm(
        label=label,
        path=Path(f"{label}.json"),
        sha256=label,
        profiles=profiles,
        task_cap_seconds=None,
        stage_startup_seconds=0.0,
        time_scale=1.0,
    )


def test_reverse_lane_can_cover_a_different_task_before_cutoff() -> None:
    arm_a = _arm("a", {"t1": 1.0, "t2": 0.0})
    arm_b = _arm("b", {"t1": 0.0, "t2": 1.0})
    forward = _run_parallel_trial(
        lanes=[Lane(arm_a, 1, "forward"), Lane(arm_b, 1, "forward")],
        sampled_task_ids=["t1", "t2"],
        cutoff_seconds=1.5,
        base_startup_seconds=0.0,
    )
    split = _run_parallel_trial(
        lanes=[Lane(arm_a, 1, "forward"), Lane(arm_b, 1, "reverse")],
        sampled_task_ids=["t1", "t2"],
        cutoff_seconds=1.5,
        base_startup_seconds=0.0,
    )
    assert forward["official_points"] == 1.0
    assert forward["tasks_with_any_usable_source"] == 1
    assert split["official_points"] == 2.0
    assert split["tasks_with_any_usable_source"] == 2


def test_source_finishing_after_cutoff_gets_zero_credit() -> None:
    slow = _arm("slow", {"t1": 1.0}, seconds=2.0)
    row = _run_parallel_trial(
        lanes=[Lane(slow, 1, "forward")],
        sampled_task_ids=["t1"],
        cutoff_seconds=1.0,
        base_startup_seconds=0.0,
    )
    assert row["official_points"] == 0.0
    assert row["tasks_with_any_usable_source"] == 0


def test_capped_timeout_is_terminal_but_not_a_usable_source() -> None:
    base = _arm("capped", {"t1": 1.0}, seconds=2.0)
    capped = Arm(
        label=base.label,
        path=base.path,
        sha256=base.sha256,
        profiles=base.profiles,
        task_cap_seconds=1.0,
        stage_startup_seconds=0.0,
        time_scale=1.0,
    )
    row = _run_parallel_trial(
        lanes=[Lane(capped, 1, "forward")],
        sampled_task_ids=["t1"],
        cutoff_seconds=1.5,
        base_startup_seconds=0.0,
    )
    assert row["lanes"][0]["completed_tasks"] == 1
    assert row["lanes"][0]["score_eligible_tasks"] == 0
    assert row["tasks_with_any_usable_source"] == 0
    assert row["official_points"] == 0.0


def test_strategy_rejects_worker_overallocation() -> None:
    arm = _arm("a", {"t1": 1.0})
    try:
        project_parallel_strategy(
            name="bad",
            lanes=[Lane(arm, 3, "forward"), Lane(arm, 2, "reverse")],
            total_workers=4,
            total_seconds=10.0,
            final_buffer_seconds=1.0,
            base_startup_seconds=0.0,
            hidden_task_count=1,
            trials=1,
            seed=1,
        )
    except ValueError as exc:
        assert "allocated 5 workers" in str(exc)
    else:
        raise AssertionError("worker overallocation should fail")


def test_parallel_projection_reports_full_coverage_probability() -> None:
    arm = _arm("a", {"t1": 1.0, "t2": 1.0})
    report = project_parallel_strategy(
        name="single",
        lanes=[Lane(arm, 2, "forward")],
        total_workers=4,
        total_seconds=3.0,
        final_buffer_seconds=0.0,
        base_startup_seconds=0.0,
        hidden_task_count=2,
        trials=5,
        seed=1,
    )
    assert report["allocated_workers"] == 2
    assert report["unallocated_workers"] == 2
    assert report["probability_every_task_has_a_usable_source"] == 1.0
