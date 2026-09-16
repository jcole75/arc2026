import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]
BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_teacher_analysis_to_27b_random15_20260909_prepared/bundle"
)
SPEC = importlib.util.spec_from_file_location(
    "opencode_dashboard_teacher_analysis_27b_test",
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
        import shutil
        shutil.copy2(BUNDLE / name, bundle / name)
    control = tmp_path / "control"
    _write_json(control / "QUEUE_RECEIPT.json", {
        "run_id": "opencode_teacher_analysis_to_27b_random15_20260909",
        "status": "queued", "dispatcher_pid": 1452208,
        "predecessor_pid": 1423083,
        "remote_root": "/lambda/nfs/east-3/arc2026-drm/runs/opencode_teacher_analysis_to_27b_random15_20260909",
        "plan_sha256": hashlib.sha256((bundle / "PLAN.json").read_bytes()).hexdigest(),
        "challenge_sha256": hashlib.sha256((bundle / "challenges.json").read_bytes()).hexdigest(),
    })
    return preparation, control, tmp_path / "archive"


def test_teacher_analysis_27b_adapter_exposes_real_queue(monkeypatch, tmp_path):
    preparation, control, archive = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_PREPARATION", preparation)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_CONTROL", control)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_ARCHIVE", archive)
    payload = MODULE.teacher_analysis_to_27b_snapshot()
    assert payload["status"] == "queued"
    assert payload["dispatch_receipt_valid"] is True
    assert payload["queue_status"]["dispatcher_pid"] == 1452208
    assert payload["model_id"] == "qwen38-nvfp4"
    assert payload["official_top2_points"] is None


def test_teacher_analysis_27b_route_and_detail(monkeypatch, tmp_path):
    preparation, control, archive = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_PREPARATION", preparation)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_CONTROL", control)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_ARCHIVE", archive)
    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/gh200-teacher-analysis-27b-current",
            timeout=2,
        ) as response:
            payload = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert payload["run_id"] == MODULE.TEACHER_ANALYSIS_27B_RUN_ID
    assert payload["schema_version"] == "opencode-teacher-analysis-27b-public-host-observer-v1"
    task_id = payload["rows"][0]["task_id"]
    detail = MODULE.research_task_detail("teacheranalysis27b", "coder27", task_id)
    assert detail["schema_version"] == "opencode-teacher-analysis-27b-task-detail-v1"
    assert detail["task_id"] == task_id


def test_recovery_toolfirst_detail_route_uses_successor_archive(monkeypatch, tmp_path):
    preparation, control, archive = _fixture(tmp_path)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_PREPARATION", preparation)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_CONTROL", control)
    monkeypatch.setattr(MODULE, "TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_ARCHIVE", archive)
    task_id = next(iter(json.loads((preparation / "bundle/challenges.json").read_text())))
    detail = MODULE.research_task_detail(
        "teacheranalysis27brecoverytoolfirst", "coder27", task_id
    )
    assert detail["run_id"] == MODULE.TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID
    assert "recovery + early executable" in detail["provenance"]
    assert detail["archive_root"] == str(archive)


def test_dashboard_registers_27b_current_route_and_detail_target():
    backend = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    page = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "TEACHER_ANALYSIS_27B_CONTROL" in backend
    assert "/api/gh200-teacher-analysis-27b-current" in backend
    assert "teacher_analysis_to_27b_snapshot" in backend
    assert "teacher-analysis-27b-current" in page
    assert "renderTeacherAnalysis27b" in page
    assert "teacheranalysis27b:'running-now-research-detail'" in page
    assert "teacheranalysis27brecoverytoolfirst:'running-now-research-detail'" in page
    assert "teacher27:data[8]" in page
