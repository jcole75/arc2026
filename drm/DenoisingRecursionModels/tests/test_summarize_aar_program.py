from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "summarize_aar_program.py"
    spec = importlib.util.spec_from_file_location("summarize_aar_program", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_metrics(path: Path, *, p1: float, p2: float, p32: float, accuracy: float, loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metrics": {"ARC/pass@1": p1, "ARC/pass@2": p2, "ARC/pass@32": p32, "all": {"accuracy": accuracy, "lm_loss": loss}}}))


def _write_diagnostics(path: Path, correct_task: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"queries": [{"task_name": correct_task, "query_index": 0, "ranked_candidates": [{"rank": 1, "prediction_hash": correct_task, "vote_count": 1, "mean_score": 1.0, "is_correct": True}]}]}))


def test_aar_gate_requires_novel_oracle_and_live_ema_nonregression(tmp_path: Path) -> None:
    module = _module()
    entries = []
    for arm, task, values in (
        ("shared_edit", "control", (2 / 24, 2 / 24, 2 / 24, 0.70, 1.0)),
        ("aar", "novel", (3 / 24, 3 / 24, 2 / 24, 0.706, 0.94)),
    ):
        for view in ("live", "ema"):
            metrics = tmp_path / arm / view / "metrics.json"
            diagnostics = tmp_path / arm / view / "candidate_diagnostics.json"
            _write_metrics(metrics, p1=values[0], p2=values[1], p32=values[2], accuracy=values[3], loss=values[4])
            _write_diagnostics(diagnostics, task)
            entries.append(f"{arm}={view}={metrics}={diagnostics}")
    payload = module.summarize(entries, task_count=24)
    module.add_gates(payload, wall_match={"aar": True})
    gate = payload["promotion_gate"]["arms"]["aar"]
    assert gate["promoted"]
    assert gate["novel_live_oracle_pass32_tasks"] == ["novel"]
    assert payload["promotion_gate"]["promoted_arms"] == ["aar"]


def test_aar_gate_rejects_oracle_gain_when_ema_pass_regresses(tmp_path: Path) -> None:
    module = _module()
    entries = []
    for arm, view, task, p1 in (
        ("shared_edit", "live", "control", 2 / 24),
        ("shared_edit", "ema", "control", 2 / 24),
        ("aar", "live", "novel", 3 / 24),
        ("aar", "ema", "novel", 1 / 24),
    ):
        metrics = tmp_path / arm / view / "metrics.json"
        diagnostics = tmp_path / arm / view / "candidate_diagnostics.json"
        _write_metrics(metrics, p1=p1, p2=2 / 24, p32=2 / 24, accuracy=0.71, loss=0.9)
        _write_diagnostics(diagnostics, task)
        entries.append(f"{arm}={view}={metrics}={diagnostics}")
    payload = _module().summarize(entries, task_count=24)
    _module().add_gates(payload, wall_match={"aar": True})
    assert not payload["promotion_gate"]["arms"]["aar"]["promoted"]
