from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import observe_opencode_rlm_mixed_helper_gpu_smoke as smoke
from scripts import serve_opencode_encoding_dashboard as dashboard


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _plan(tmp_path, **overrides):
    control = tmp_path / "control"
    plan = {
        "schema": smoke.SCHEMA,
        "run_id": smoke.RUN_ID,
        "remote_output": "/workspace/mixed-smoke",
        "source_asof": "2026-09-08T12:00:00Z",
        "status_files": ["STATUS.json", "RESULT.json", "root27/STARTUP_STATUS.json",
                          "helper9/STARTUP_STATUS.json"],
    }
    plan.update(overrides)
    path = control / "PLAN.json"
    _write_json(path, plan)
    return control, path, plan


def _dispatch(control, plan_path, *, run_id=smoke.RUN_ID, plan_hash=None):
    raw_hash = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    _write_json(control / "DISPATCH_RECEIPT.json", {
        "run_id": run_id,
        "plan_sha256": plan_hash or raw_hash,
        "controller_pid": 1234,
        "remote_bundle": "/workspace/bundle",
        "remote_output": "/workspace/mixed-smoke",
        "dispatched_unix": 1788867000.0,
    })


def test_prepared_plan_is_invisible_without_dispatch_receipt(tmp_path):
    control, _path, _plan_value = _plan(tmp_path)

    value = smoke.snapshot(control=control, archive=tmp_path / "archive")

    assert value["status"] == "prepared"
    assert value["visible"] is False
    assert value["activated"] is False
    assert value["activation_reason"] == "dispatch_receipt_missing"
    assert value["tasks"] is None
    assert value["scores"] is None
    assert value["tokens"] is None


def test_dispatch_requires_exact_plan_binding(tmp_path):
    control, plan_path, _plan_value = _plan(tmp_path)
    _dispatch(control, plan_path, run_id="wrong-run")

    value = smoke.snapshot(control=control, archive=tmp_path / "archive")

    assert value["visible"] is False
    assert value["activation_reason"] == "dispatch_run_id_mismatch"


def test_active_projection_is_runtime_only_and_uses_small_status(tmp_path):
    control, plan_path, _plan_value = _plan(tmp_path)
    _dispatch(control, plan_path)
    archive = tmp_path / "archive"
    _write_json(archive / "STATUS.json", {
        "status": "probing",
        "source_asof": "2026-09-08T12:01:00Z",
        "stages": [
            {"name": "root", "status": "running"},
            {"name": "helper", "status": "starting_helper"},
            {"name": "probe", "status": "probing"},
        ],
        "model_allocations": [
            {"name": "27B", "pid": 4321, "status": "running", "memory_mib": 94160,
             "prompt": "must not be projected"},
            {"name": "9B", "pid": 4322, "status": "ready", "memory_mib": 51540},
        ],
        "generation_validation": {"status": "pending", "outcome": None},
    })

    value = smoke.snapshot(control=control, archive=archive)

    assert value["visible"] is True
    assert value["activated"] is True
    assert value["status"] == "probing"
    assert value["source_asof"] == "2026-09-08T12:01:00Z"
    assert value["arc_tasks"] is False
    assert value["score_available"] is False
    assert value["tokens_available"] is False
    assert value["tasks"] is None
    assert value["scores"] is None
    assert value["tokens"] is None
    assert value["model_allocations"][0] == {
        "name": "27B", "pid": 4321, "status": "running", "memory_mib": 94160,
    }
    assert value["generation_validation"]["status"] == "pending"


def test_sync_does_not_contact_remote_before_matching_receipt(tmp_path, monkeypatch):
    control, _path, _plan_value = _plan(tmp_path)
    calls = []

    def fail_if_called(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("remote sync must remain gated")

    monkeypatch.setattr(smoke.subprocess, "run", fail_if_called)
    value = smoke.sync_once(control=control, archive=tmp_path / "archive")

    assert value["visible"] is False
    assert calls == []


def test_sync_requires_explicit_status_file_allowlist(tmp_path, monkeypatch):
    control, plan_path, plan_value = _plan(tmp_path)
    plan_value["status_files"] = ["unapproved.json"]
    _write_json(plan_path, plan_value)
    _dispatch(control, plan_path)
    calls = []
    monkeypatch.setattr(smoke.subprocess, "run", lambda *args, **kwargs: calls.append(args))

    value = smoke.sync_once(control=control, archive=tmp_path / "archive")

    assert value["visible"] is True
    assert value["status"] == "queued"
    assert value["sync_status"] == "missing_explicit_status_files"
    assert calls == []


def test_controller_waiting_and_probing_states_keep_stage_strings_separate(tmp_path):
    control, plan_path, _plan_value = _plan(tmp_path)
    _dispatch(control, plan_path)
    archive = tmp_path / "archive"
    _write_json(archive / "STATUS.json", {
        "schema": smoke.SCHEMA, "run_id": smoke.RUN_ID,
        "state": "waiting_for_predecessor", "observed_unix": 1788867001,
        "root_status": "queued", "helper_status": "queued", "probe_status": "queued",
    })
    waiting = smoke.snapshot(control=control, archive=archive)
    assert waiting["status"] == "waiting_for_predecessor"
    assert waiting["source_asof"] == "2026-09-08T11:30:01+00:00"
    assert {item["status"] for item in waiting["stages"]} == {"queued"}

    _write_json(archive / "STATUS.json", {
        "schema": smoke.SCHEMA, "run_id": smoke.RUN_ID,
        "state": "probing", "observed_unix": 1788867002,
        "root_status": "resident", "helper_status": "resident", "probe_status": "running",
    })
    probing = smoke.snapshot(control=control, archive=archive)
    assert probing["status"] == "probing"
    assert {item["status"] for item in probing["stages"]} == {"resident", "running"}


def test_controller_terminal_result_maps_success_and_failure_without_scores(tmp_path):
    control, plan_path, _plan_value = _plan(tmp_path)
    _dispatch(control, plan_path)
    archive = tmp_path / "archive"
    _write_json(archive / "STATUS.json", {
        "schema": smoke.SCHEMA, "run_id": smoke.RUN_ID,
        "state": "terminal", "observed_unix": 1788867003,
        "root_status": "stopped", "helper_status": "stopped", "probe_status": "passed",
        "outcome": "complete",
    })
    _write_json(archive / "RESULT.json", {
        "schema": smoke.SCHEMA, "run_id": smoke.RUN_ID, "status": "complete",
        "stages": {"root27": {"status": "stopped"}, "helper9": {"status": "stopped"}},
        "requests": {"root27": {"status": "passed"}, "helper9": {"status": "passed"}},
    })
    success = smoke.snapshot(control=control, archive=archive)
    assert success["status"] == "complete"
    assert success["generation_validation"]["status"] == "passed"
    assert success["score_available"] is False
    assert success["tasks"] is None

    _write_json(archive / "STATUS.json", {
        "schema": smoke.SCHEMA, "run_id": smoke.RUN_ID,
        "state": "terminal", "observed_unix": 1788867004,
        "root_status": "stopped", "helper_status": "stopped", "probe_status": "failed",
        "outcome": "failed",
    })
    _write_json(archive / "RESULT.json", {
        "schema": smoke.SCHEMA, "run_id": smoke.RUN_ID, "status": "failed",
        "error": "synthetic admission failed",
    })
    failed = smoke.snapshot(control=control, archive=archive)
    assert failed["status"] == "failed"
    assert failed["generation_validation"]["status"] == "failed"
    assert failed["scores"] is None


def test_dashboard_adapter_and_html_keep_preflight_separate_from_arc_results(tmp_path, monkeypatch):
    control, _path, _plan_value = _plan(tmp_path)
    monkeypatch.setattr(smoke, "CONTROL", control)
    monkeypatch.setattr(smoke, "ARCHIVE", tmp_path / "archive")

    value = dashboard.mixed_helper_gpu_smoke_snapshot()

    assert value["visible"] is False
    assert value["classification"] == "runtime/admission smoke"
    assert value["score_available"] is False
    html = Path("dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    assert 'id="mixed-helper-gpu-smoke-section" hidden' in html
    assert "/api/gh200-mixed-helper-gpu-smoke" in html
    assert "no ARC task panel, solver outputs, score, or token accounting" in html
