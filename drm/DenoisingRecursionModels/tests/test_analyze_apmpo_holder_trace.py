from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts.analyze_apmpo_holder_trace import (
    apmpo_feedback_parameters,
    read_trace,
    summarize_trace,
)


WATCHER = (
    Path(__file__).parents[1]
    / "scripts"
    / "run_w2048_apmpo_holder_trace_when_complete.sh"
)


def test_apmpo_feedback_parameters_follow_paper_equations() -> None:
    row = apmpo_feedback_parameters(
        0.25,
        gamma=0.8,
        delta=1e-6,
        clip_min=1e-4,
        clip_max=4e-4,
    )
    expected_std = math.sqrt(0.25 * 0.75)
    expected_fss = 0.25 / (expected_std + 1e-6)
    assert row["decoded_exact_std"] == pytest.approx(expected_std)
    assert row["feedback_stability_score"] == pytest.approx(expected_fss)
    assert row["p"] == pytest.approx(math.exp(-0.8 * 0.25))
    assert row["adaptive_upper_clip"] == pytest.approx(
        1e-4 + 3e-4 * math.tanh(expected_fss)
    )


def test_apmpo_feedback_handles_all_wrong_and_all_correct_batches() -> None:
    wrong = apmpo_feedback_parameters(0.0)
    correct = apmpo_feedback_parameters(1.0)
    assert wrong["p"] == 1.0
    assert wrong["feedback_stability_score"] == 0.0
    assert wrong["adaptive_upper_clip"] == pytest.approx(1e-4)
    assert correct["p"] == pytest.approx(math.exp(-0.8))
    assert correct["adaptive_upper_clip"] == pytest.approx(4e-4)


def test_trace_summary_is_partial_safe_and_reports_mechanism(tmp_path: Path) -> None:
    path = tmp_path / "training_metrics.jsonl"
    rows = [
        {
            "step": 1,
            "rl/decoded_exact": 0.0,
            "rl/holder_cell_log_ratio_std": 0.1,
            "rl/holder_weight_ess_fraction": 1.0,
            "rl/holder_weight_max": 0.01,
            "rl/token_clipped_fraction": 0.2,
        },
        {
            "step": 2,
            "rl/decoded_exact": 0.25,
            "rl/holder_cell_log_ratio_std": 0.3,
            "rl/holder_weight_ess_fraction": 0.5,
            "rl/holder_weight_max": 0.1,
            "rl/token_clipped_fraction": 0.9,
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = summarize_trace(
        read_trace(path),
        gamma=0.8,
        delta=1e-6,
        clip_min=1e-4,
        clip_max=4e-4,
        expected_steps=50,
    )
    assert summary["rows"] == 2
    assert summary["complete"] is False
    assert summary["decoded_exact"]["mean"] == pytest.approx(0.125)
    assert summary["apmpo_p"]["min"] == pytest.approx(math.exp(-0.2))
    assert summary["holder_weight_ess_fraction"]["min"] == 0.5
    assert summary["token_clipped_fraction"]["max"] == 0.9


def test_trace_rejects_noncontiguous_steps_and_unbounded_exact(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"step": 2, "rl/decoded_exact": 1.2}) + "\n")
    with pytest.raises(ValueError, match="not contiguous"):
        read_trace(path)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        apmpo_feedback_parameters(1.2)


def test_trace_watcher_is_cpu_only_and_requires_all_three_complete_arms() -> None:
    text = WATCHER.read_text()
    assert "ARMS=(geometric_p0 static_p2 linear_p2_m2)" in text
    assert 'test "$rows" -eq "$EXPECTED_STEPS" || complete=0' in text
    assert "scripts/analyze_apmpo_holder_trace.py" in text
    assert "APMPO_TRACE_DIAGNOSTIC_COMPLETE" in text
    assert "nvidia-smi" not in text
    assert "CUDA_VISIBLE_DEVICES" not in text
