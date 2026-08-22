import json

import pytest

from scripts import run_corrected_qwen4b_mix_winner_pretraining as launcher
from scripts.run_corrected_qwen4b_mix_winner_pretraining import resolve_winner_mix


def payload(name: str, original: float, rebuilt: float) -> dict:
    return {
        "status": "complete",
        "long_pretraining_authorized": True,
        "architecture": "longt5_layerdo_full_edit",
        "base_model_controls_eligible": False,
        "inherited_weights_reinitialized": False,
        "winner": {"arm": name, "original_weight": original, "rebuilt_weight": rebuilt},
    }


def test_resolve_winner_mix_accepts_preregistered_ratio() -> None:
    assert resolve_winner_mix(payload("qwen70_20", 0.56, 0.16)) == ("qwen70_20", 0.56, 0.16)


def test_resolve_winner_mix_rejects_modified_ratio() -> None:
    with pytest.raises(RuntimeError):
        resolve_winner_mix(payload("qwen70_20", 0.55, 0.17))


def test_report_distinguishes_relative_winner_from_absolute_regression(tmp_path, monkeypatch) -> None:
    screen_run = tmp_path / "screen"
    run = tmp_path / "run"
    screen_run.mkdir()
    run.mkdir()
    (screen_run / "summary.json").write_text(
        json.dumps(
            {
                "baseline": {
                    "pass_at_1": 0.0,
                    "pass_at_2": 0.0,
                    "pass_at_10": 0.0,
                    "cell_accuracy": 0.70,
                    "lm_loss": 1.10,
                },
                "rows": [
                    {
                        "arm": "v2_only",
                        "original_weight": 0.0,
                        "rebuilt_weight": 0.72,
                        "pass_at_1": 0.0,
                        "pass_at_2": 0.0,
                        "pass_at_10": 0.0,
                        "cell_accuracy": 0.60,
                        "lm_loss": 1.40,
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(launcher.screen, "RUN", screen_run)
    monkeypatch.setattr(launcher, "RUN", run)
    summary = {
        "aggregate": [
            {
                "arm": "v2_only",
                "original_weight": 0.0,
                "rebuilt_weight": 0.72,
                "replications": 2,
                "pass_at_1": 0.0,
                "pass_at_2": 0.0,
                "pass_at_10": 0.0,
                "cell_accuracy": 0.58,
                "lm_loss": 1.56,
                "mean_wall_seconds": 2200.0,
            }
        ]
    }
    manifest = {
        "lineage_filter": {"rows_before": 3_255_481, "rows_parent_excluded": 438_753},
        "total_families": 2_816_728,
        "total_examples": 15_380_430,
    }

    launcher.render_report(summary, manifest, "v2_only")

    report = (run / "research_report.md").read_text()
    assert "only the best relative mixture continuation" in report
    assert "cell-accuracy delta is -0.120000" in report
    assert "LM-loss delta is +0.460000" in report
    assert "does not show that short continued training improves clean27" in report
    assert "complete 2,816,728-family parent-clean corpus" in report
