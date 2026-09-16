import importlib.util
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).parents[1]
BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_teacher_analysis_to_27b_random15_20260909_prepared/bundle"
)
SPEC = importlib.util.spec_from_file_location(
    "opencode_teacher_analysis_to_27b_observer_test",
    ROOT / "scripts/observe_opencode_teacher_analysis_to_27b_random15_20260909.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _paths():
    return {
        "plan_path": BUNDLE / "PLAN.json",
        "challenges_path": BUNDLE / "challenges.json",
        "handoff_path": BUNDLE / "teacher_analysis_handoff.json",
        "solutions_path": ROOT / "data/arc-agi-2_evaluation_solutions.json",
    }


def test_frozen_27b_binding_and_empty_snapshot_are_queue_safe(tmp_path):
    plan, _challenges, task_ids, binding = MODULE.validate_public_binding(**{
        key: value for key, value in _paths().items() if key != "solutions_path"
    })
    assert plan["schema"] == "opencode-teacher-analysis-to-27b-plan-v1"
    assert plan["dispatch_mode"] == "server_controller_then_direct_existing_coder_arm"
    assert len(task_ids) == 15
    assert binding["query_count"] == 23
    snapshot = MODULE.project_snapshot(**_paths(), archive_root=tmp_path / "archive", observed_unix=1789002156)
    assert snapshot["status"] == "queued"
    assert snapshot["run"] == "teacheranalysis27b"
    assert snapshot["model_id"] == "qwen38-nvfp4"
    assert snapshot["current_stage_progress"]["name"] == "coder27"
    assert snapshot["official_top2_points"] is None
    assert snapshot["source"]["query_labels_used_only_host_side"] is True


def test_queue_marker_is_published_without_coder_rows(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "QUEUE_STATUS.json").write_text(
        json.dumps({"status": "queued", "dispatcher_pid": 123, "predecessor_pid": 456}),
        encoding="utf-8",
    )
    snapshot = MODULE.project_snapshot(**_paths(), archive_root=archive, observed_unix=1789002156)
    assert snapshot["status"] == "queued"
    assert snapshot["queue_status"]["dispatcher_pid"] == 123
    assert snapshot["queue_state"] == "queued"
    assert snapshot["completed_tasks"] == 0
    assert all(row["status"] == "queued" for row in snapshot["rows"])


def test_allowlist_excludes_raw_remote_traces():
    source = (ROOT / "scripts/observe_opencode_teacher_analysis_to_27b_random15_20260909.py").read_text()
    assert 'raw_remote_traces_synced": False' in source
    assert "request.body" not in source
    assert "response.body" not in source
