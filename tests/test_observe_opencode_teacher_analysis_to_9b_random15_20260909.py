import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "opencode_teacher_analysis_to_9b_observer_test",
    ROOT / "scripts/observe_opencode_teacher_analysis_to_9b_random15_20260909.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_teacher_analysis_to_9b_random15_20260909_hashfix1_prepared/bundle"
)


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _paths():
    return {
        "plan_path": BUNDLE / "PLAN.json",
        "challenges_path": BUNDLE / "challenges.json",
        "handoff_path": BUNDLE / "teacher_analysis_handoff.json",
        "solutions_path": ROOT / "data/arc-agi-2_evaluation_solutions.json",
    }


def test_empty_archive_shows_teacher_context_without_coder_score(tmp_path):
    paths = _paths()
    snapshot = MODULE.project_snapshot(
        **paths, archive_root=tmp_path / "archive", observed_unix=1789001000,
    )
    assert snapshot["status"] == "queued"
    assert snapshot["completed_tasks"] == 0
    assert snapshot["official_top2_points"] is None
    assert snapshot["teacher_context"]["tokens"]["total"] == 582720
    assert snapshot["teacher_context"]["status_counts"] == {
        "natural_final": 1, "unfinished_reasoning": 14, "unavailable": 0,
    }
    assert snapshot["arms"][0]["label"].startswith("9B OpenCode coder")


def test_partial_coder_checkpoint_is_full_denominator_interim(tmp_path):
    paths = _paths()
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "STARTED").write_text("1789000000\n", encoding="utf-8")
    panel = json.loads(paths["challenges_path"].read_text(encoding="utf-8"))
    baseline = json.loads((BUNDLE / "empty_baseline.json").read_text(encoding="utf-8"))
    task_id = json.loads(paths["plan_path"].read_text(encoding="utf-8"))["task_ids"][0]
    baseline[task_id][0]["attempt_1"] = [[0]]
    canonical = json.dumps(baseline, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    records = {
        "metadata": {
            "checkpoint_sequence": 1,
            "last_checkpoint_submission_sha256": hashlib.sha256(canonical).hexdigest(),
            "last_checkpoint_record_count": 1,
        },
        "records": [{"task_id": task_id, "test_index": 0, "status": "complete"}],
    }
    _write_json(archive / "coder9/output/submission.json", baseline)
    _write_json(archive / "coder9/output/records.json", records)
    # The frozen arm has no STATUS.json contract; PROCESS is enough to show
    # that the wrapper is active while the checkpoint is being observed.
    _write_json(archive / "coder9/output/PROCESS.json", {"pid": 123, "started_unix": 1789000001})
    receipt = MODULE.base._score_stage(
        "coder9", archive / "coder9", archive=archive,
        task_ids=json.loads(paths["plan_path"].read_text())["task_ids"],
        challenges=panel,
        solutions=json.loads(paths["solutions_path"].read_text()),
        run_started_unix=1789000000, observed_unix=1789000100,
        run_id=MODULE.RUN_ID,
    )
    assert receipt is not None
    snapshot = MODULE.project_snapshot(**paths, archive_root=archive, observed_unix=1789000101)
    assert snapshot["status"] == "running"
    assert snapshot["completed_tasks"] == 1
    assert snapshot["completed_official_top2_points"] == 0.0
    assert snapshot["official_top2_points"] is None
    assert snapshot["score_status"] == "interim"
    assert snapshot["rows"][0]["status"] == "complete"


def test_failed_controller_is_explicit_and_scoreless(tmp_path):
    paths = _paths()
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "STARTED").write_text("1789000000\n", encoding="utf-8")
    (archive / "FAILED").write_text("child fallback runner exited with code 1\n", encoding="utf-8")
    (archive / "TERMINAL").write_text("1789000020\n", encoding="utf-8")
    _write_json(archive / "coder9/output/ARM_RECEIPT.json", {
        "schema": "opencode-teacher-analysis-9b-coder-arm-v1",
        "status": "failed",
        "error": "child fallback runner exited with code 1",
        "query_labels_deployed": False,
        "query_outputs_available": False,
    })
    snapshot = MODULE.project_snapshot(**paths, archive_root=archive, observed_unix=1789000030)
    assert snapshot["status"] == "failed"
    assert snapshot["final_score_allowed"] is False
    assert snapshot["official_top1_points"] is None
    assert snapshot["official_top2_points"] is None
    assert snapshot["completed_tasks"] == 0
    assert snapshot["failure"] == "child fallback runner exited with code 1"
    assert all(row["status"] == "failed" for row in snapshot["rows"])


def test_allowlist_does_not_include_raw_model_traces():
    source = (ROOT / "scripts/observe_opencode_teacher_analysis_to_9b_random15_20260909.py").read_text()
    assert "raw_remote_traces_synced\": False" in source
    assert "request.body" not in source
    assert "response.body" not in source
