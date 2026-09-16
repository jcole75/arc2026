import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from generate_opencode_experiment_report import build_report


def _live(*, status="running", final_allowed=False):
    return {
        "run_id": "opencode_fixture_random15",
        "title": "Fixture teacher analysis → coder",
        "status": status,
        "final_score_allowed": final_allowed,
        "model": "Qwen fixture",
        "expected_tasks": 15,
        "expected_queries": 23,
        "completed_tasks": 2,
        "timing": {"pipeline_elapsed_seconds": 120.0},
        "teacher_context": {
            "startup_inclusive_seconds": 100.0,
            "tokens": {"prompt": 20, "completion": 10, "total": 30},
        },
        "source": {
            "panel": "random15",
            "task_count": 15,
            "query_count": 23,
            "challenge_sha256": "challenge-hash",
        },
        "arms": [{
            "name": "coder27",
            "tokens": {"prompt": 200, "completion": 50, "total": 250},
            "checkpoint": {"curve": {"curve": [
                {"startup_inclusive_elapsed_seconds": 10,
                 "full_denominator_top1_points": 1,
                 "full_denominator_top2_points": 1,
                 "completed_tasks": 1},
                {"startup_inclusive_elapsed_seconds": 20,
                 "full_denominator_top1_points": 2,
                 "full_denominator_top2_points": 3,
                 "completed_tasks": 2},
            ]}},
        }],
    }


def test_report_charges_teacher_once_and_keeps_full_denominator(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "LIVE_STATUS.json").write_text(json.dumps(_live()), encoding="utf-8")

    metadata = build_report(run_dir)

    assert metadata["score_status"] == "interim"
    assert metadata["score"]["official_top2_points"] == 3
    assert metadata["panel"]["task_count"] == 15
    assert metadata["score"]["curve_points"] == 2
    # Coder-only 10/20 seconds plus the frozen 100-second teacher charge.
    assert metadata["timing"]["startup_inclusive_elapsed_seconds"] == 120
    assert metadata["tokens"]["total"] == 280
    assert metadata["tokens"]["total_per_completed_task"] == 140
    assert Path(metadata["artifacts"]["html"]).is_file()
    assert Path(metadata["artifacts"]["png"]).is_file()
    assert Path(metadata["artifacts"]["metadata"]).is_file()
    html = Path(metadata["artifacts"]["html"]).read_text(encoding="utf-8")
    assert "Official-equivalent top 2" in html
    assert "four L4 GPUs" in html


def test_report_prefers_terminal_host_score_and_direct_l4_implication(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    live = _live(status="complete", final_allowed=True)
    live["hardware"] = "Four L4s"
    (run_dir / "LIVE_STATUS.json").write_text(json.dumps(live), encoding="utf-8")
    (run_dir / "HOST_FINAL_SCORE.json").write_text(json.dumps({
        "task_count": 15,
        "query_count": 23,
        "completed_tasks": 15,
        "official_top1_points": 4.0,
        "official_top2_points": 5.0,
        "timing": {"startup_inclusive_elapsed_seconds": 360.0},
    }), encoding="utf-8")

    metadata = build_report(run_dir, next_experiment="held-out run", next_question="does it hold?")

    assert metadata["score_status"] == "final"
    assert metadata["score"]["official_top2_points"] == 5
    assert metadata["timing"]["startup_inclusive_elapsed_seconds"] == 360
    assert metadata["hardware"] == "Four L4s"
    assert "direct four-L4 evidence" in metadata["l4x4_implication"]
    assert metadata["next_experiment"] == "held-out run"
    assert metadata["next_question"] == "does it hold?"
    sources = {item["kind"] for item in metadata["source_files"]}
    assert "live_status" in sources and "host_final_score" in sources


def test_report_uses_actual_pipeline_clock_and_recorded_tokens(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    live = _live(status="complete", final_allowed=True)
    (run_dir / "LIVE_STATUS.json").write_text(json.dumps(live), encoding="utf-8")
    (run_dir / "HOST_FINAL_SCORE.json").write_text(json.dumps({
        "schema": "arc-public-score-observation-v1",
        "task_count": 15,
        "query_count": 23,
        "completed_tasks": 15,
        "official_top1_points": 5.0,
        "official_top2_points": 5.0,
        # This is the authoritative whole-pipeline timing; the nested timing
        # object below is intentionally coder-only.
        "timing": {"startup_inclusive_elapsed_seconds": 2214.270746946335},
        "pipeline_startup_inclusive_seconds": 2985.5930109463347,
        "actual_pipeline_recorded_tokens": 7943326,
        "pipeline_recorded_tokens": 7943326,
    }), encoding="utf-8")

    metadata = build_report(run_dir)

    assert metadata["timing"]["startup_inclusive_elapsed_seconds"] == pytest.approx(2985.5930109463347)
    assert metadata["tokens"]["total"] == 7943326
    assert metadata["tokens"]["total_source"] == "authoritative pipeline recorded tokens"
    assert metadata["score"]["official_top2_points_per_hour"] == pytest.approx(
        5 / (2985.5930109463347 / 3600), rel=1e-8
    )


def test_report_refuses_unknown_panel_denominator(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    live = _live()
    live.pop("expected_tasks")
    live["source"].pop("task_count")
    (run_dir / "LIVE_STATUS.json").write_text(json.dumps(live), encoding="utf-8")

    with pytest.raises(ValueError, match="refusing to assume a 15-task panel"):
        build_report(run_dir)


def test_direct_rlm_budget_censored_uses_stage_dictionary_and_no_teacher_charge(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    live = _live(status="budget_censored", final_allowed=True)
    live["title"] = "PUBLIC EVALUATION · direct 27B text RLM · half-budget"
    live.pop("teacher_context")
    live["completed_tasks"] = {"text": 2}
    live["timing"] = {"pipeline_elapsed_seconds": 863.8}
    live["hardware"] = "Four L4s"
    live["arms"][0]["name"] = "text"
    (run_dir / "LIVE_STATUS.json").write_text(json.dumps(live), encoding="utf-8")
    (run_dir / "HOST_FINAL_SCORE.json").write_text(json.dumps({
        "task_count": 15,
        "query_count": 23,
        "completed_tasks": 2,
        "official_top1_points": 2.0,
        "official_top2_points": 2.0,
        "budget_status": "budget_censored",
        "pipeline_startup_inclusive_seconds": 863.8,
        "pipeline_recorded_tokens": 370228,
    }), encoding="utf-8")

    metadata = build_report(run_dir)

    assert metadata["status"] == "budget_censored"
    assert metadata["panel"]["completed_tasks"] == 2
    assert metadata["score_status"] == "final"
    assert metadata["score"]["official_top2_points"] == 2
    assert metadata["timing"]["startup_inclusive_elapsed_seconds"] == pytest.approx(863.8)
    assert metadata["tokens"]["total"] == 370228
    assert "direct solver checkpoint curve; no teacher charge" in metadata["score"]["curve_basis"]
    assert "direct four-L4 evidence" in metadata["l4x4_implication"]


def test_report_appends_authoritative_terminal_clock_and_preserves_html(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "LIVE_STATUS.json").write_text(json.dumps(_live()), encoding="utf-8")
    (run_dir / "HOST_FINAL_SCORE.json").write_text(json.dumps({
        "task_count": 15,
        "query_count": 23,
        "completed_tasks": 2,
        "official_top1_points": 2.0,
        "official_top2_points": 3.0,
        # The explicit final receipt clock is later than the last checkpoint.
        "pipeline_startup_inclusive_seconds": 130.0,
    }), encoding="utf-8")
    existing_html = "<html>root-inserted notes</html>\n"
    html_path = run_dir / "EXPERIMENT_REPORT.html"
    html_path.write_text(existing_html, encoding="utf-8")

    metadata = build_report(run_dir, write_html=False)

    assert metadata["score"]["curve_points"] == 3
    assert metadata["score"]["terminal_clock_included"] is True
    assert metadata["score"]["terminal_clock_seconds"] == pytest.approx(130.0)
    assert "authoritative terminal clock appended" in metadata["score"]["curve_basis"]
    assert html_path.read_text(encoding="utf-8") == existing_html
    assert Path(metadata["artifacts"]["png"]).is_file()


def test_verified_cutoff_uses_terminal_clock_instead_of_delayed_host_poll(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "LIVE_STATUS.json").write_text(json.dumps(_live()))
    (run_dir / "HOST_FINAL_SCORE.json").write_text(json.dumps({
        "task_count": 15, "query_count": 23, "completed_tasks": 2,
        "official_top1_points": 2, "official_top2_points": 3,
        "pipeline_startup_inclusive_seconds": 115,
        "cutoff_predictions_unchanged": True,
        "budget_result_sha256": "verified-budget-receipt",
    }))
    original = (run_dir / "LIVE_STATUS.json").read_bytes()
    metadata = build_report(run_dir)
    assert metadata["score"]["terminal_clock_seconds"] == 115
    assert metadata["score"]["terminal_clock_included"] is True
    assert "later host polls omitted" in metadata["score"]["curve_basis"]
    assert (run_dir / "LIVE_STATUS.json").read_bytes() == original
