from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_nvarc_primary_fill_audit_20260922 import artifact, embedded_modules, load, sample
from test_nvarc_primary_fill_recovery_20260923 import scheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import create_nvarc93k_primary_fill_recovery_20260923 as builder
import nvarc_public_report as report


@pytest.fixture(scope="module")
def modules():
    return embedded_modules(builder.build_notebook())


def test_public_score_uses_all_selected_test_rows_and_counts_missing_predictions():
    challenges = {"multi": {"test": [{}, {}, {}]}, "single": {"test": [{}]}, "outside": {"test": [{}]}}
    solutions = {"multi": [[[1]], [[2]], [[3]]], "single": [[[4]]], "outside": [[[0]]]}
    submission = {"multi": [{"attempt_1": [[1]], "attempt_2": [[2]]},
                             {"attempt_1": [[8]], "attempt_2": [[2]]}],
                  "single": [{"attempt_1": [[4]], "attempt_2": [[5]]}],
                  "outside": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    score = report.score_public_submission(submission, challenges, solutions, ["multi", "single"])
    assert score["labeled_test_outputs"] == 4
    assert score["top1_correct"] == 2 and score["top2_correct"] == 3
    assert score["top1_rate"] == .5 and score["top2_rate"] == .75
    assert not score["rows"][2]["top2_correct"]


def test_missing_labels_are_explicit_not_silently_scored():
    score = report.score_public_submission({}, {"task": {"test": [{}, {}]}}, {}, ["task"])
    assert score["panel_test_outputs"] == 2 and score["labeled_test_outputs"] == 0
    assert score["top2_rate"] is None
    assert score["unlabeled_rows"] == ["task_0", "task_1"]


def test_hidden_report_does_not_even_probe_label_paths(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Hidden rerun touched public scoring files")
    monkeypatch.setattr(Path, "is_file", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    cfg = SimpleNamespace(is_rerun=lambda: True, solutions_path=forbidden, challenges_path=forbidden)
    assert report.main(cfg) == {"status": "hidden_skipped"}


def test_hidden_scheduler_ignores_public_deferral_and_reserve(modules, tmp_path, monkeypatch):
    ns, events = scheduler(modules, tmp_path, monkeypatch)
    ns["CFG"].PUBLIC_EXERCISE_FILL = True
    ns["CFG"].PUBLIC_FILL_RESERVE_SECONDS = 720
    ns["CFG"].is_rerun = lambda: True
    ns["main"](1000)
    assert events[0]["keys"] == [("covered",), ("partial",), ("empty",)]
    assert events[0]["rows"] is None
    phases = json.loads((tmp_path / "dual_lr_phase_receipt.json").read_text())
    assert phases["public_validation"] == {"enabled": False}
    assert phases["phases"][0]["end_time"] == 1000


def test_public_probe_exercises_real_eligibility_merge_and_primary_protection(modules, tmp_path, monkeypatch):
    ns, _ = scheduler(modules, tmp_path, monkeypatch)
    cfg = ns["CFG"]
    cfg.PUBLIC_EXERCISE_FILL = True
    cfg.PUBLIC_FILL_RESERVE_SECONDS = 720
    cfg.is_rerun = lambda: False
    cfg.N_GUESSES = 2
    cfg.SELECTION_ALGORITHM = "score_kgmon"
    cfg.SUBMISSION_PATH = str(tmp_path / "submission.json")
    # Simulate actual model output only for rows sent to each worker phase.
    for path in (tmp_path / "outputs" / "lr5e5").iterdir():
        path.unlink()
    def spawn(_worker, args, **kwargs):
        arm, targets = args[2], args[4]
        for key in targets:
            artifact(tmp_path / "outputs" / arm, key + ".identity", [sample(1), sample(2)])
    ns["mp"].spawn = spawn
    loader = load(modules["arc_loader.py"], {"ArcDataset"})
    decoder = load(modules["arc_decoder.py"])
    merger = load(modules["make_submission.py"], CFG=cfg, ARM_DIRS=("lr2e5", "lr5e5"),
                  ArcDataset=loader["ArcDataset"], ArcDecoder=decoder["ArcDecoder"])
    monkeypatch.setitem(sys.modules, "arc_loader", SimpleNamespace(ArcDataset=loader["ArcDataset"]))
    monkeypatch.setitem(sys.modules, "make_submission", SimpleNamespace(selected_submission=merger["selected_submission"]))
    ns["main"](10000)
    merger["main"]()
    phases = json.loads((tmp_path / "dual_lr_phase_receipt.json").read_text())
    assert phases["public_validation"]["deferred_rows"] == ["partial_2", "covered_0"]
    assert phases["phases"][0]["end_time"] == 9280
    assert phases["phases"][1]["end_time"] == 10000
    assert phases["after_primary"]["eligible_tasks"] == 2
    assert phases["after_primary"]["missing_outputs"] == 2
    assert phases["after_fill"]["missing_outputs"] == 0
    sub = json.loads((tmp_path / "submission.json").read_text())
    merge = json.loads((tmp_path / "dual_lr_merge_receipt.json").read_text())
    snapshot = json.loads((tmp_path / "public_primary_answers_before_fill.json").read_text())
    check = report.check_public_recovery(sub, phases, merge, snapshot)
    assert check["passed"] and check["protected_primary_rows"] == 3
    assert merge["primary_output_count"] == 3 and merge["fallback_output_count"] == 2
    # A placeholder that happens to have the right pixels cannot prove recovery.
    merge["row_sources"]["covered_0"] = "placeholder"
    assert report.check_public_recovery(sub, phases, merge, snapshot)["passed"] is False


def test_public_report_prints_scores_and_saves_machine_readable_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    challenges = {"a": {"test": [{}]}, "b": {"test": [{}]}}
    (tmp_path / "challenges.json").write_text(json.dumps(challenges))
    (tmp_path / "solutions.json").write_text(json.dumps({"a": [[[1]]], "b": [[[2]]]}))
    (tmp_path / "submission.json").write_text(json.dumps({"a": [{"attempt_1": [[0]], "attempt_2": [[1]]}],
                                                         "b": [{"attempt_1": [[2]], "attempt_2": [[0]]}]}))
    cfg = SimpleNamespace(is_rerun=lambda: False, SUBMISSION_PATH="submission.json", EVAL_ONLY_KEYS=["a", "b"],
                          solutions_path=lambda: "solutions.json", challenges_path=lambda: "challenges.json")
    result = report.main(cfg)
    output = capsys.readouterr().out
    assert "Top 1: 1/2 (50.0%)" in output and "Top 2: 2/2 (100.0%)" in output
    assert result["score"]["top2_correct"] == 2
    assert json.loads((tmp_path / "public_score_report.json").read_text())["top2_correct"] == 2


def test_public_report_without_answers_still_reports_recovery_status(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cfg = SimpleNamespace(is_rerun=lambda: False, SUBMISSION_PATH="absent.json",
                          solutions_path=lambda: "absent_solutions.json")
    assert report.main(cfg)["score"] is None
    assert "Public score unavailable" in capsys.readouterr().out
