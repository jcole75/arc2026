import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import threading
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]
BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_teacher_analysis_to_9b_random15_20260909_hashfix1_prepared/bundle"
)
SPEC = importlib.util.spec_from_file_location(
    "opencode_dashboard_teacher_analysis_9b_test",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path):
    preparation = tmp_path / "prepared"
    bundle = preparation / "bundle"
    bundle.mkdir(parents=True)
    for name in ("PLAN.json", "challenges.json", "teacher_analysis_handoff.json"):
        shutil.copy2(BUNDLE / name, bundle / name)
    control = tmp_path / "control"
    archive = tmp_path / "archive"
    snapshot_module = importlib.util.spec_from_file_location(
        "teacher_analysis_9b_observer_for_dashboard_test",
        ROOT / "scripts/observe_opencode_teacher_analysis_to_9b_random15_20260909.py",
    )
    observer = importlib.util.module_from_spec(snapshot_module)
    assert snapshot_module.loader is not None
    snapshot_module.loader.exec_module(observer)
    snapshot = observer.project_snapshot(
        plan_path=bundle / "PLAN.json", challenges_path=bundle / "challenges.json",
        handoff_path=bundle / "teacher_analysis_handoff.json",
        solutions_path=ROOT / "data/arc-agi-2_evaluation_solutions.json",
        archive_root=archive, observed_unix=1789001000,
    )
    plan = json.loads((bundle / "PLAN.json").read_text())
    plan_sha = hashlib.sha256((bundle / "PLAN.json").read_bytes()).hexdigest()
    challenge_sha = hashlib.sha256((bundle / "challenges.json").read_bytes()).hexdigest()
    _write_json(control / "DISPATCH_RECEIPT.json", {
        "run_id": plan["run_id"], "pid": 1234, "controller_pid": 1234,
        "plan_sha256": plan_sha, "challenge_sha256": challenge_sha,
        "remote_output": plan["remote_output"],
    })
    _write_json(control / "LIVE_STATUS.json", snapshot)
    return preparation, control, archive


def test_teacher_analysis_adapter_is_receipt_bound_and_scoreless_before_observer(monkeypatch, tmp_path):
    preparation, control, archive = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_9B_PREPARATION", preparation)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_9B_CONTROL", control)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_9B_ARCHIVE", archive)
    payload = MODULE.teacher_analysis_to_9b_snapshot()
    assert payload["status"] == "queued"
    assert payload["dispatch_receipt_valid"] is True
    assert payload["expected_tasks"] == 15
    assert payload["official_top2_points"] is None
    assert payload["teacher_context"]["score_available"] is False
    assert payload["teacher_context"]["status_counts"]["natural_final"] == 1


def test_teacher_analysis_route_returns_current_card(monkeypatch, tmp_path):
    preparation, control, archive = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_9B_PREPARATION", preparation)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_9B_CONTROL", control)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_9B_ARCHIVE", archive)
    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/gh200-teacher-analysis-9b-current",
            timeout=2,
        ) as response:
            payload = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert payload["run_id"] == MODULE.TEACHER_ANALYSIS_9B_RUN_ID
    assert payload["schema_version"] == "opencode-teacher-analysis-9b-public-host-observer-v1"
    assert payload["scope"] == "PUBLIC EVALUATION"


def test_dashboard_registers_teacher_analysis_card():
    backend = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    page = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "TEACHER_ANALYSIS_9B_CONTROL" in backend
    assert "/api/gh200-teacher-analysis-9b-current" in backend
    assert "teacher_analysis_to_9b_snapshot" in backend
    assert "teacher-analysis-9b-current" in page
    assert "renderTeacherAnalysis9b" in page
    assert "27B teacher analysis → 9B coder" in page
