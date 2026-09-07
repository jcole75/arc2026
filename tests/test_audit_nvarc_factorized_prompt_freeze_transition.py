from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_nvarc_factorized_prompt_freeze_transition as auditor  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def make_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    write_json(run / "config.json", {})
    write_json(
        run / "result.json",
        {
            "mode": "factorized",
            "prompt_enabled": True,
            "prompt_steps": 4,
            "steps_per_group": 8,
            "score": None,
            "score_receipt": None,
            "group_reports": [{"losses": [8.0, 6.0, 4.0, 2.0, 2.0, 1.0, 0.5, 0.25]}],
        },
    )
    write_json(
        run / "prediction_audit.json",
        {
            "status": "verified_prediction_only",
            "score_state": None,
            "config_sha256": auditor.sha256(run / "config.json"),
            "result_sha256": auditor.sha256(run / "result.json"),
        },
    )
    (run / "COMPLETE").touch()
    return run


def test_summarizes_pre_post_and_late_windows(tmp_path: Path) -> None:
    receipt = auditor.summarize(make_run(tmp_path), 2)
    assert receipt["pre_freeze"]["mean_loss"] == 3.0
    assert receipt["post_freeze"]["mean_loss"] == 1.5
    assert receipt["late"]["mean_loss"] == 0.375
    assert receipt["post_to_pre_mean_ratio"] == 0.5


def test_rejects_unavailable_post_freeze_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="windows unavailable"):
        auditor.summarize(make_run(tmp_path), 5)


def test_parser_accepts_no_solutions_argument() -> None:
    source = (ROOT / "scripts/audit_nvarc_factorized_prompt_freeze_transition.py").read_text()
    assert 'add_argument("--solutions"' not in source
