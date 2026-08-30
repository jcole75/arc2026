from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_qwen38_kaggle_v23_push_gate import evaluate  # noqa: E402


PLAN = {
    "push_gate": {
        "maximum_confirm_task_worker_seconds_ratio": 0.85,
        "maximum_dev_official_and_strict_point_loss_for_speed_path": 0.5,
        "minimum_dev_fully_solved_tasks_per_hour_ratio_for_speed_path": 1.1,
    }
}


def _score(points: float, worker: float, wall: float, solved: int) -> dict:
    return {
        "official_top1_points": points,
        "official_top2_points": points,
        "strict_top1_points": points,
        "strict_top2_points": points,
        "fully_solved_tasks_top1": solved,
        "fully_solved_tasks_top2": solved,
        "query_top1": solved,
        "query_top2": solved,
        "error_queries": 0,
        "task_time_sum_seconds": worker,
        "orchestrator_wall_seconds": wall,
        "fully_solved_tasks_top2_per_hour": solved * 3600 / wall,
        "official_top2_points_per_hour": points * 3600 / wall,
    }


def test_exact_quality_and_confirm_speed_approve() -> None:
    report = evaluate(
        PLAN,
        _score(4, 1000, 400, 4),
        _score(4, 800, 350, 4),
        _score(3, 1000, 500, 3),
        _score(3, 900, 400, 3),
    )
    assert report["approved"] is True
    assert report["decision"] == "push_exact_v23_candidate"


def test_half_point_dev_loss_can_pass_only_with_material_solve_rate_gain() -> None:
    passing = evaluate(
        PLAN,
        _score(4, 1000, 400, 4),
        _score(4, 800, 350, 4),
        _score(3, 1000, 500, 3),
        _score(2.5, 700, 400, 3),
    )
    assert passing["approved"] is True
    failing = evaluate(
        PLAN,
        _score(4, 1000, 400, 4),
        _score(4, 800, 350, 4),
        _score(3, 1000, 500, 3),
        _score(2.5, 900, 500, 3),
    )
    assert failing["approved"] is False


def test_confirm_quality_loss_never_approves() -> None:
    report = evaluate(
        PLAN,
        _score(4, 1000, 400, 4),
        _score(3.5, 600, 300, 4),
        _score(3, 1000, 500, 3),
        _score(4, 600, 300, 4),
    )
    assert report["approved"] is False
