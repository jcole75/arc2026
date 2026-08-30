from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "score_candidate_verifier_ranking",
    ROOT / "scripts" / "score_candidate_verifier_ranking.py",
)
assert SPEC is not None and SPEC.loader is not None
scorer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scorer
SPEC.loader.exec_module(scorer)

RENDER_SPEC = importlib.util.spec_from_file_location(
    "render_candidate_verifier_dashboard",
    ROOT / "scripts" / "render_candidate_verifier_dashboard.py",
)
assert RENDER_SPEC is not None and RENDER_SPEC.loader is not None
renderer = importlib.util.module_from_spec(RENDER_SPEC)
sys.modules[RENDER_SPEC.name] = renderer
RENDER_SPEC.loader.exec_module(renderer)


def _bank() -> dict:
    correct = [[1]]
    wrong = [[2]]
    return {
        "task_ids": ["task"],
        "sources": [{"name": "a"}, {"name": "b"}],
        "tasks": {
            "task": [
                {
                    "test_index": 0,
                    "candidates": [
                        {
                            "grid": wrong,
                            "origins": [
                                {"source": "a", "attempt": "attempt_1"}
                            ],
                        },
                        {
                            "grid": correct,
                            "origins": [
                                {"source": "b", "attempt": "attempt_1"},
                                {"source": "b", "attempt": "attempt_2"},
                            ],
                        },
                    ],
                }
            ]
        },
    }


def test_score_uses_task_macro_and_top2_union():
    correct = [[1]]
    wrong = [[2]]
    submission = {
        "task": [{"attempt_1": wrong, "attempt_2": correct}],
    }

    result = scorer.score(submission, {"task": [correct]}, ["task"])

    assert result["official_top1_points"] == 0.0
    assert result["official_top2_points"] == 1.0
    assert result["query_top1"] == 0
    assert result["query_top2"] == 1
    assert result["fully_solved_tasks_top1"] == 0
    assert result["fully_solved_tasks_top2"] == 1


def test_source_controls_and_oracle_are_independent_of_ranked_selection():
    bank = _bank()
    solutions = {"task": [[[1]]]}

    source_a = scorer.source_submission(bank, "a")
    source_b = scorer.source_submission(bank, "b")
    oracle = scorer.oracle_submission(bank, solutions)

    assert scorer.score(source_a, solutions, ["task"])["official_top2_points"] == 0.0
    assert scorer.score(source_b, solutions, ["task"])["official_top1_points"] == 1.0
    assert scorer.score(oracle, solutions, ["task"])["official_top1_points"] == 1.0


def test_source_control_preserves_missing_query_as_zero_coverage():
    bank = _bank()
    bank["sources"].append({"name": "missing"})

    submission = scorer.source_submission(bank, "missing")
    coverage = scorer.source_coverage(bank, "missing")

    assert submission == {"task": [{"attempt_1": [], "attempt_2": []}]}
    assert coverage == {
        "candidate_queries": 0,
        "missing_candidate_queries": 1,
        "query_count": 1,
    }


def test_frozen_receipt_scores_then_renders_dashboard(tmp_path, monkeypatch):
    bank = _bank()
    bank.update(
        {
            "selection_used_solution_labels": False,
            "solutions_present": False,
        }
    )
    panel = {"dev_task_ids": ["task"]}
    submission = {
        "task": [{"attempt_1": [[2]], "attempt_2": [[1]]}],
    }
    details = {
        "task_ids": ["task"],
        "selection_used_solution_labels": False,
        "tasks": {
            "task": [
                {
                    "ranking": [
                        {"grid": [[2]]},
                        {"grid": [[1]]},
                    ]
                }
            ]
        },
    }
    solutions = {"task": [[[1]]]}

    def write(name, value):
        path = tmp_path / name
        path.write_text(__import__("json").dumps(value) + "\n")
        return path

    bank_path = write("bank.json", bank)
    panel_path = write("panel.json", panel)
    submission_path = write("submission.json", submission)
    details_path = write("details.json", details)
    solutions_path = write("solutions.json", solutions)
    receipt_path = write(
        "receipt.json",
        {
            "status": "ranking_frozen_without_query_labels",
            "selection_used_solution_labels": False,
            "candidate_bank_sha256": scorer.sha256(bank_path),
            "ranked_submission_sha256": scorer.sha256(submission_path),
            "ranking_details_sha256": scorer.sha256(details_path),
        },
    )
    score_path = tmp_path / "score.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--receipt",
            str(receipt_path),
            "--submission",
            str(submission_path),
            "--details",
            str(details_path),
            "--candidate-bank",
            str(bank_path),
            "--panel",
            str(panel_path),
            "--solutions",
            str(solutions_path),
            "--output",
            str(score_path),
        ],
    )
    assert scorer.main() == 0

    audit_path = write(
        "audit.json",
        {
            "status": "pass",
            "fresh_stage_step": 5000,
            "generator_and_support_bit_identical": True,
        },
    )
    dashboard_json = tmp_path / "dashboard.json"
    dashboard_html = tmp_path / "dashboard.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render",
            "--score",
            str(score_path),
            "--receipt",
            str(receipt_path),
            "--details",
            str(details_path),
            "--training-audit",
            str(audit_path),
            "--output-json",
            str(dashboard_json),
            "--output-html",
            str(dashboard_html),
        ],
    )
    assert renderer.main() == 0
    assert "Verifier top-2" in dashboard_html.read_text()
    assert __import__("json").loads(score_path.read_text())["selected"][
        "official_top2_points"
    ] == 1.0
