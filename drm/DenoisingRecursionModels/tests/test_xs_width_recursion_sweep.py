from argparse import Namespace
import json

import pytest

from scripts.run_xs_width_recursion_sweep import _load_compute_step_plan


def _args(tmp_path, rows, **overrides):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    values = {
        "compute_match_summary": summary,
        "compute_target_seconds": 180.0,
        "compute_min_steps": 25,
        "compute_max_steps": 2000,
    }
    values.update(overrides)
    return Namespace(**values)


def test_compute_step_plan_scales_measured_training_rate(tmp_path):
    args = _args(
        tmp_path,
        [
            {"arm": "w16_r4", "ttt_steps": 100, "ttt_seconds": 10.0},
            {"arm": "w32_r8", "ttt_steps": 100, "ttt_seconds": 20.0},
        ],
    )

    assert _load_compute_step_plan(args, [(16, 4), (32, 8)]) == {
        "w16_r4": 1800,
        "w32_r8": 900,
    }


def test_compute_step_plan_applies_step_bounds(tmp_path):
    args = _args(
        tmp_path,
        [
            {"arm": "w16_r4", "ttt_steps": 100, "ttt_seconds": 1.0},
            {"arm": "w32_r8", "ttt_steps": 100, "ttt_seconds": 1000.0},
        ],
    )

    assert _load_compute_step_plan(args, [(16, 4), (32, 8)]) == {
        "w16_r4": 2000,
        "w32_r8": 25,
    }


def test_compute_step_plan_requires_every_selected_arm(tmp_path):
    args = _args(tmp_path, [])

    with pytest.raises(ValueError, match="no completed row for w16_r4"):
        _load_compute_step_plan(args, [(16, 4)])
