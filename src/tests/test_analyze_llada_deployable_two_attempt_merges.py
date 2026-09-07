from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "analyze_llada_deployable_two_attempt_merges",
    ROOT / "scripts" / "analyze_llada_deployable_two_attempt_merges.py",
)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_fixed_merge_reports_gains_and_losses(tmp_path: Path, monkeypatch: object) -> None:
    production_root = tmp_path / "production"
    write(
        production_root / "a" / "submission.json",
        {"a": [{"attempt_1": [[1]], "attempt_2": [[2]]}]},
    )
    llada_run = tmp_path / "llada"
    write(
        llada_run / "submission_step_0.json",
        {"a": [{"attempt_1": [[3]], "attempt_2": [[4]]}]},
    )
    plan = tmp_path / "plan.json"
    write(plan, {"panel": {"task_ids": ["a"]}, "ttt": {"evaluation_checkpoints": [0]}})
    solutions = tmp_path / "solutions.json"
    write(solutions, {"a": [[[2]]]})
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--llada-run",
            str(llada_run),
            "--production-root",
            str(production_root),
            "--solutions",
            str(solutions),
            "--plan",
            str(plan),
            "--output-dir",
            str(output),
        ],
    )
    assert module.main() == 0
    report = json.loads((output / "two_attempt_merge_report.json").read_text())
    fixed = report["checkpoints"]["0"]["policies"]["production_1_llada_1"]
    assert report["production_top2_baseline"]["official_top2_points"] == 1.0
    assert fixed["official_top2_points"] == 0.0
    assert fixed["lost_query_keys_vs_production_top2"] == ["a_0"]
    assert fixed["gained_query_keys_vs_production_top2"] == []


def test_policy_definitions_are_label_independent() -> None:
    assert module.POLICIES["production_1_llada_1"] == (
        ("production", "attempt_1"),
        ("llada", "attempt_1"),
    )
