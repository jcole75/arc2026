from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.compare_opencode_full30_pairs import load_config, pairwise, select


def _score(path: Path, prefix: str, points: float, wall: float) -> Path:
    tasks = []
    exact = int(points)
    for index in range(15):
        hit = index < exact
        tasks.append(
            {
                "task_id": f"{prefix}{index:02d}",
                "queries": 1,
                "top2_hits": int(hit),
                "top2_points": float(hit),
            }
        )
    payload = {
        "task_count": 15,
        "query_count": 25,
        "protocol_clean_tasks": 15,
        "successful_forbidden_executions": 0,
        "official_top1_points": points,
        "official_top2_points": points,
        "strict_top1_points": points,
        "strict_top2_points": points,
        "fully_solved_tasks_top1": exact,
        "fully_solved_tasks_top2": exact,
        "strict_fully_solved_tasks_top2": exact,
        "error_queries": 0,
        "orchestrator_wall_seconds": wall,
        "tasks": tasks,
    }
    path.write_text(json.dumps(payload))
    return path


def test_load_config_combines_disjoint_panels(tmp_path: Path) -> None:
    first = _score(tmp_path / "first.json", "a", 4.0, 1800.0)
    second = _score(tmp_path / "second.json", "b", 5.0, 2700.0)
    row = load_config(["cfg", "host", "30000", "3000", str(first), str(second), "test"])
    assert row["task_count"] == 30
    assert row["query_count"] == 50
    assert row["official_top2_points"] == 9.0
    assert row["fully_solved_tasks_top2"] == 9
    assert row["wall_seconds"] == 4500.0
    assert row["official_top2_points_per_hour"] == pytest.approx(7.2)
    assert row["integrity_eligible"] is True


def test_load_config_rejects_overlapping_panels(tmp_path: Path) -> None:
    first = _score(tmp_path / "first.json", "a", 4.0, 1800.0)
    second = _score(tmp_path / "second.json", "a", 5.0, 2700.0)
    with pytest.raises(SystemExit, match="panels overlap"):
        load_config(["cfg", "host", "30000", "3000", str(first), str(second), "test"])


def test_selection_applies_quality_floor_before_throughput(tmp_path: Path) -> None:
    slow_first = _score(tmp_path / "slow-first.json", "a", 5.0, 3600.0)
    slow_second = _score(tmp_path / "slow-second.json", "b", 5.0, 3600.0)
    fast_first = _score(tmp_path / "fast-first.json", "a", 4.5, 1800.0)
    fast_second = _score(tmp_path / "fast-second.json", "b", 4.5, 1800.0)
    slow = load_config(["slow", "a", "32768", "3000", str(slow_first), str(slow_second), "test"])
    fast = load_config(["fast", "b", "30000", "3000", str(fast_first), str(fast_second), "test"])
    result = select([slow, fast])
    assert result["maximum_official_top2_points"] == 10.0
    assert result["selected_label"] == "fast"


def test_pairwise_reports_exact_coverage(tmp_path: Path) -> None:
    left_first = _score(tmp_path / "lf.json", "a", 3.0, 1800.0)
    left_second = _score(tmp_path / "ls.json", "b", 3.0, 1800.0)
    right_first = _score(tmp_path / "rf.json", "a", 4.0, 1800.0)
    right_second = _score(tmp_path / "rs.json", "b", 2.0, 1800.0)
    left = load_config(["left", "a", "32768", "3000", str(left_first), str(left_second), "test"])
    right = load_config(["right", "b", "30000", "3000", str(right_first), str(right_second), "test"])
    result = pairwise(left, right)
    assert len(result["union_exact_task_ids"]) == 7
    assert result["oracle_taskwise_top2_points"] == 7.0
