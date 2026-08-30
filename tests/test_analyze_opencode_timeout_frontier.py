from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_opencode_timeout_frontier.py"
SPEC = importlib.util.spec_from_file_location("timeout_frontier", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write_dashboard(path: Path, *, final: bool = True) -> None:
    payload = {
        "updated_at": "2026-08-29T00:00:00Z",
        "state": {"final": final, "wall_seconds": 2000},
        "metrics": {"expected_tasks": 3},
        "protocol": {"concurrency": 2},
        "tasks": [
            {
                "task_id": "fast_exact",
                "seconds": 1100,
                "top2_points": 1.0,
                "solver_output_inspection": False,
                "stages": [{"name": "precommit", "seconds": 100}, {"name": "solver", "seconds": 1000}],
            },
            {
                "task_id": "slow_partial",
                "seconds": 3300,
                "top2_points": 0.5,
                "solver_output_inspection": False,
                "stages": [{"name": "precommit", "seconds": 300}, {"name": "solver", "seconds": 3000}],
            },
            {
                "task_id": "inspected",
                "seconds": 1400,
                "top2_points": 1.0,
                "solver_output_inspection": True,
                "stages": [{"name": "precommit", "seconds": 200}, {"name": "solver", "seconds": 1200}],
            },
        ],
    }
    path.write_text(json.dumps(payload))


def test_frontier_retains_only_tasks_completed_within_cap(tmp_path: Path) -> None:
    dashboard = tmp_path / "dashboard.json"
    _write_dashboard(dashboard)
    result = MODULE.analyze_dashboard("synthetic", dashboard, [1100, 3000])

    assert result["baseline"]["official_points"] == 2.5
    assert result["baseline"]["strict_points"] == 1.5
    assert result["frontier"][0]["official_points"] == 1.0
    assert result["frontier"][0]["strict_points"] == 1.0
    assert result["frontier"][0]["cut_positive_task_ids"] == ["slow_partial", "inspected"]
    assert result["frontier"][1]["official_points"] == 2.5
    assert result["frontier"][1]["official_exact"] == 2


def test_incomplete_dashboard_is_rejected_by_default(tmp_path: Path) -> None:
    dashboard = tmp_path / "dashboard.json"
    _write_dashboard(dashboard, final=False)

    try:
        MODULE.analyze_dashboard("synthetic", dashboard, [3000])
    except ValueError as exc:
        assert "not terminal" in str(exc)
    else:
        raise AssertionError("expected incomplete dashboard rejection")
