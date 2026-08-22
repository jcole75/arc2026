import json
from pathlib import Path

import pytest

from scripts.summarize_strict_reward_training import summarize_training_metrics


def _row(step: int, *, content: float, strict: float) -> dict:
    return {
        "step": step,
        "rl/content_exact_without_shape": content,
        "rl/strict_exact": strict,
        "rl/exact_all_wrong_group_fraction": 0.75,
        "rl/exact_mixed_group_fraction": 0.25,
        "rl/active_group_fraction": 1.0,
        "rl/cell_accuracy": 0.8,
        "rl/dimensions": 0.125,
        "rl/invalid_fraction": 0.75,
        "train/grad_norm": 2.0,
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_summarizes_shape_invalid_historical_exact_activity(tmp_path: Path) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(path, [_row(1, content=0.25, strict=0.0), _row(2, content=0.5, strict=0.0)])

    result = summarize_training_metrics(path)

    assert result["mean_content_only_exact"] == pytest.approx(0.375)
    assert result["mean_strict_exact"] == 0.0
    assert result["shape_invalid_fraction_of_content_exact"] == 1.0
    assert result["updates_with_any_content_exact"] == 2
    assert result["updates_with_any_strict_exact"] == 0
    assert result["mean_mode_all_wrong_group_fraction"] == pytest.approx(0.75)
    assert result["mean_dimension_match"] == pytest.approx(0.125)
    assert result["mean_invalid_outside_fraction"] == pytest.approx(0.75)
    assert result["mean_historical_content_exact_bonus"] == pytest.approx(0.75)
    assert result["mean_strict_exact_bonus"] == 0.0
    assert result["mean_dimension_bonus"] == pytest.approx(0.0625)
    assert result["mean_outside_invalid_penalty"] == pytest.approx(-0.1875)
    assert result["mean_legacy_spatial_reward_term"] == pytest.approx(0.625)
    assert result["mean_strict_spatial_reward_term"] == pytest.approx(-0.125)


def test_rejects_noncontiguous_steps(tmp_path: Path) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(path, [_row(1, content=0.0, strict=0.0), _row(3, content=0.0, strict=0.0)])
    with pytest.raises(ValueError, match="contiguous"):
        summarize_training_metrics(path)


def test_rejects_strict_rate_above_content_rate(tmp_path: Path) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(path, [_row(1, content=0.0, strict=0.25)])
    with pytest.raises(ValueError, match="cannot exceed"):
        summarize_training_metrics(path)


def test_requires_reward_provenance_fields(tmp_path: Path) -> None:
    path = tmp_path / "training_metrics.jsonl"
    row = _row(1, content=0.0, strict=0.0)
    del row["rl/strict_exact"]
    _write(path, [row])
    with pytest.raises(ValueError, match="strict_exact"):
        summarize_training_metrics(path)
