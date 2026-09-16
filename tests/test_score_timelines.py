"""Focused contracts for the dashboard score-by-time projection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "score_timeline_dashboard", ROOT / "scripts/serve_opencode_encoding_dashboard.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


PANEL_IDS = [f"task-{index:02d}" for index in range(15)]


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def test_points_keep_explicit_zero_and_dedupe_same_timestamp() -> None:
    points = MODULE._score_timeline_points([
        {"seconds": 10, "top1_points": 0, "top2_points": 0, "complete_tasks": 0},
        {"seconds": 20, "top1_points": 1, "top2_points": 1, "complete_tasks": 1},
        # A repeated checkpoint timestamp is one observation; keep its late
        # value rather than drawing a zero-length/backward segment.
        {"seconds": 20, "top1_points": 1.5, "top2_points": 1.5, "complete_tasks": 2},
    ])

    assert [(point["seconds"], point["top2_points"]) for point in points] == [
        (10.0, 0.0), (20.0, 1.5)
    ]
    assert points[0]["completed_tasks"] == 0


def test_checkpoint_series_uses_final_arm_clock_for_elapsed_metadata(tmp_path: Path) -> None:
    root = tmp_path / "run"
    live = {
        "schema": "opencode-eval15-live-host-score-v1",
        "run_id": "run-1",
        "panel_ids": PANEL_IDS,
        "public_eval_single_arm": True,
        "query_outputs_and_labels_absent_from_remote": True,
        "status": "complete",
        "run_terminal": True,
        "arms": {
            "original": {
                "arm": "original",
                "status": "frozen",
                "panel_task_count": 15,
                "complete_tasks": 1,
                "official_top1_points": 1,
                "official_top2_points": 1,
                "checkpoint_startup_inclusive_seconds": 10,
                "clock": {"startup_inclusive_elapsed_seconds": 12.5},
            }
        },
    }
    checkpoint = {
        "panel_task_count": 15,
        "panel_ids": PANEL_IDS,
        "query_labels_used_only_host_side": True,
        "checkpoint_startup_inclusive_seconds": 10,
        "official_top1_points": 1,
        "official_top2_points": 1,
        "complete_tasks": 1,
        "frozen": True,
    }
    _write(root / "live_score/LIVE_SCORE.json", live)
    _write(root / "live_score/checkpoints/original/0001.json", checkpoint)

    result = MODULE._score_timeline_checkpoint_series(
        root=root,
        checkpoint_arm="original",
        series_id="original",
        label="Original",
        hardware="GH200",
        run_id="run-1",
        expected_ids=PANEL_IDS,
        query_count=23,
        notes=[],
    )

    assert result is not None
    assert result["points"][0]["seconds"] == 10
    assert result["elapsed_seconds"] == 12.5


def test_teacher_analysis_curve_charges_teacher_once_and_keeps_label_safe_points(
    tmp_path: Path,
) -> None:
    control = tmp_path / "teacher-to-coder"
    _write(
        control / "LIVE_STATUS.json",
        {
            "schema_version": "opencode-teacher-analysis-27b-public-host-observer-v1",
            "run_id": "teacher-run",
            "status": "complete",
            "final_score_allowed": True,
            "source": {
                "task_ids": PANEL_IDS,
                "query_labels_used_only_host_side": True,
                "query_outputs_on_remote": False,
                "solutions_in_generation_bundle": False,
            },
            "teacher_context": {"startup_inclusive_seconds": 5.0},
            "timing": {"pipeline_elapsed_seconds": 20.0},
            "arms": [
                {
                    "name": "coder9",
                    "status": "complete",
                    "checkpoint": {
                        "curve": {
                            "curve": [
                                {
                                    "startup_inclusive_elapsed_seconds": 2.0,
                                    "full_denominator_top1_points": 0,
                                    "full_denominator_top2_points": 0,
                                    "completed_tasks": 0,
                                },
                                {
                                    "startup_inclusive_elapsed_seconds": 10.0,
                                    "full_denominator_top1_points": 2,
                                    "full_denominator_top2_points": 3,
                                    "completed_tasks": 3,
                                },
                            ]
                        }
                    },
                }
            ],
        },
    )

    result = MODULE._score_timeline_teacher_analysis_curve(
        control=control,
        run_id="teacher-run",
        series_id="teacher-9b",
        label="Teacher → 9B",
        coder_stage="coder9",
        expected_ids=PANEL_IDS,
        query_count=23,
        notes=[],
    )

    assert result is not None
    assert result["score_status"] == "final"
    assert [point["seconds"] for point in result["points"]] == [7.0, 15.0]
    assert result["points"][-1]["top2_points"] == 3.0
    assert result["elapsed_seconds"] == 25.0


def test_direct_rlm_curve_keeps_zero_and_budget_censored_terminal_point(tmp_path: Path) -> None:
    control = tmp_path / "direct-rlm"
    _write(
        control / "LIVE_STATUS.json",
        {
            "schema_version": "opencode-rlm-public-run-observer-v1",
            "run_id": "direct-run",
            "status": "budget_censored",
            "budget_censored": True,
            "source": {
                "task_ids": PANEL_IDS,
                "task_count": 15,
                "query_count": 23,
                "query_labels_used_only_host_side": True,
                "query_outputs_on_remote": False,
                "solutions_in_generation_bundle": False,
            },
            "timing": {"pipeline_elapsed_seconds": 19.0},
            "arms": [{
                "name": "text",
                "checkpoint": {"curve": {"curve": [
                    {"startup_inclusive_elapsed_seconds": 5,
                     "full_denominator_top1_points": 0,
                     "full_denominator_top2_points": 0,
                     "completed_tasks": 0},
                    {"startup_inclusive_elapsed_seconds": 10,
                     "full_denominator_top1_points": 1,
                     "full_denominator_top2_points": 1,
                     "completed_tasks": 1},
                ]}},
            }],
        },
    )
    _write(
        control / "HOST_FINAL_SCORE.json",
        {
            "run_id": "direct-run",
            "task_count": 15,
            "official_top1_points": 1,
            "official_top2_points": 1,
            "pipeline_startup_inclusive_seconds": 19,
            "completed_tasks": 1,
        },
    )

    result = MODULE._score_timeline_direct_rlm_curve(
        control=control,
        run_id="direct-run",
        series_id="direct",
        label="Direct RLM",
        expected_ids=PANEL_IDS,
        query_count=23,
        notes=[],
    )

    assert result is not None
    assert result["status"] == "budget_censored"
    assert "no teacher charge" in result["basis"]
    assert [point["seconds"] for point in result["points"]] == [5.0, 10.0, 19.0]
    assert result["points"][0]["top2_points"] == 0.0


def test_direct_rlm_curve_keeps_ongoing_rescue_label_and_explicit_plan_treatment(
    tmp_path: Path,
) -> None:
    control = tmp_path / "rescue-only-nonthinking"
    _write(
        control / "LIVE_STATUS.json",
        {
            "schema_version": "opencode-rlm-public-run-observer-v1",
            "run_id": "rescue-only-run",
            "status": "running",
            "variant": "Reasoning first, then nonthinking code delivery",
            "variant_key": "rescue_only_nonthinking",
            "timing": {"pipeline_elapsed_seconds": 42.0},
            "source": {
                "task_ids": PANEL_IDS,
                "task_count": 15,
                "query_count": 23,
                "variant": "Reasoning first, then nonthinking code delivery",
                "variant_key": "rescue_only_nonthinking",
                "query_labels_used_only_host_side": True,
                "query_outputs_on_remote": False,
                "solutions_in_generation_bundle": False,
            },
            "arms": [{"name": "text", "checkpoint": {"curve": {"curve": []}}}],
        },
    )
    _write(
        control / "PLAN.json",
        {
            "run_id": "rescue-only-run",
            "compaction_policy": "qwen27_nonthinking_matched",
            "terminal_artifact_recovery": True,
            "solver_tool_first": True,
            "single_factor_treatment": {
                "factor": "existing solver-tool-first executable artifact checkpoint instruction",
                "flag": "--solver-tool-first",
                "treatment_enabled": True,
            },
        },
    )

    result = MODULE._score_timeline_direct_rlm_curve(
        control=control,
        run_id="rescue-only-run",
        series_id="rescue-only",
        label="Direct RLM · rescue-only phase (PLAN-labelled)",
        expected_ids=PANEL_IDS,
        query_count=23,
        notes=[],
    )

    assert result is not None
    assert result["status"] == "running"
    assert result["points"] == []
    assert result["score_status"] == "unavailable"
    assert result["elapsed_seconds"] == 42.0
    assert "Reasoning first, then nonthinking code delivery" in result["label"]
    assert "--solver-tool-first" in result["label"]
    assert result["plan_treatment"]["compaction_policy"] == "qwen27_nonthinking_matched"
    assert result["plan_treatment"]["single_factor_flag"] == "--solver-tool-first"


def test_score_timeline_includes_recovery_toolfirst_arm(monkeypatch):
    captured = []
    captured_direct = []

    monkeypatch.setattr(MODULE, "_score_timeline_panel_binding", lambda: (PANEL_IDS, 23))
    monkeypatch.setattr(MODULE, "_score_timeline_checkpoint_series", lambda **kwargs: None)
    monkeypatch.setattr(MODULE, "_score_timeline_singlecall", lambda *args, **kwargs: [])
    monkeypatch.setattr(MODULE, "_score_timeline_l4", lambda *args, **kwargs: None)
    monkeypatch.setattr(MODULE, "KAGGLE_FULL_EVAL_CONTROL", Path("/tmp/score-timeline-test-no-kaggle"))

    def capture_teacher(**kwargs):
        captured.append(kwargs)
        return None

    monkeypatch.setattr(MODULE, "_score_timeline_teacher_analysis_curve", capture_teacher)
    def capture_direct(**kwargs):
        captured_direct.append(kwargs)
        return None
    monkeypatch.setattr(MODULE, "_score_timeline_direct_rlm_curve", capture_direct)
    MODULE.score_timelines_snapshot()
    successor = next(
        item for item in captured
        if item["run_id"] == MODULE.TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID
    )
    assert successor["control"] == MODULE.TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_CONTROL
    assert successor["archive"] == MODULE.TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_ARCHIVE
    assert "recovery + early executable" in successor["label"]
    assert {item["run_id"] for item in captured_direct} == {
        "opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910_importfix1",
        "opencode_rlm27_nowrite6_resume_halfbudget_seed09_random15_20260910",
        "opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910",
        "opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910_validationfix2",
        "opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_seed09_random15_20260910_validationfix2",
        "opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_thinking_repair_halfbudget_seed09_random15_20260910",
        "opencode_rlm27_first_candidate_preload_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_preload_halfbudget_seed09_random15_20260910",
        "opencode_rlm27_first_candidate_step3_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_step3_halfbudget_seed09_random15_20260910",
        "opencode_rlm27_first_candidate_step12_halfbudget_random15_20260910",
        "opencode_rlm27_rescue_mutation_watchdog_halfbudget_random15_20260910",
        "opencode_rlm27_rescue_mutation_watchdog_halfbudget_seed09_random15_20260910",
        "opencode_rlm27_first_candidate_medium_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_medium_halfbudget_seed09_random15_20260910",
        "opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_seed09_random15_20260910",
        "opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_executable_first_training_repair_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_text_only_runtime_v2_halfbudget_random15_20260910",
        "opencode_rlm27_first_candidate_executable_first_halfbudget_random15_20260910",
        "opencode_rlm27_commit_only_rescue_halfbudget_random15_20260910",
        MODULE.RLM27_EARLYCODE_RECOVERY_RUN_ID,
    }


def test_l4_uses_exact_sparse_curve_and_preserves_budget_censoring(
    monkeypatch, tmp_path: Path
) -> None:
    curve_path = tmp_path / "L4_SCORE_TIME_CURVE.json"
    _write(
        curve_path,
        {
            "schema": "opencode-kaggle-l4-v5-execution-and-score-curve-v1",
            "run_id": MODULE.SCORE_TIMELINE_L4_RUN_ID,
            "task_rows": [{"task_id": task_id} for task_id in PANEL_IDS],
            "score_curve": [
                {
                    "exact_timestamp": True,
                    "startup_inclusive_seconds": 100,
                    "top1_points": 0,
                    "top2_points": 0,
                    "returned_task_count": 0,
                },
                {
                    "exact_timestamp": False,
                    "startup_inclusive_seconds": 150,
                    "top1_points": 3,
                    "top2_points": 3,
                    "returned_task_count": 3,
                },
                {
                    "exact_timestamp": True,
                    "startup_inclusive_seconds": 200,
                    "top1_points": 3,
                    "top2_points": 3,
                    "returned_task_count": 3,
                    "budget_censored_task_count": 12,
                },
            ],
        },
    )
    monkeypatch.setattr(MODULE, "SCORE_TIMELINE_L4_CURVE", curve_path)
    monkeypatch.setattr(MODULE, "SCORE_TIMELINE_L4_HOST_SCORE", tmp_path / "missing.json")

    result = MODULE._score_timeline_l4(PANEL_IDS, 23, [])

    assert result is not None
    assert result["status"] == "budget_censored"
    assert result["history_available"] is False
    assert [point["seconds"] for point in result["points"]] == [100.0, 200.0]
    assert result["points"][-1]["completed_tasks"] == 3
