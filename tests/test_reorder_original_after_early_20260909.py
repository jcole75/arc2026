"""Offline safety/compilation checks for the one-off GH reorder script."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "reorder_original_after_early",
    ROOT / "scripts/reorder_original_after_early_20260909.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _data():
    return MODULE.validate_local_revision()


def test_revision_bundle_is_manifest_bound_and_solver_settings_unchanged():
    data = _data()
    MODULE.validate_source_unchanged(data)
    assert data["plan"]["predecessor"] == MODULE.REMOTE_EARLY_OUTPUT
    assert data["plan"]["remote_bundle"] == MODULE.REMOTE_REVISION_BUNDLE
    assert data["receipt"]["remote_mutation_performed"] is False


def test_embedded_remote_programs_and_resume_wrapper_compile(monkeypatch):
    captured = []

    def fake_remote(body, config, **kwargs):
        compile(MODULE._remote_program(body, config), "embedded-remote.py", "exec")
        captured.append(body)
        if "preflight_ok" in body:
            return {"status": "preflight_ok"}
        if "'status':'archived'" in body:
            return {"status": "archived"}
        if "original_retired_single_parked" in body:
            return {"status": "original_retired_single_parked"}
        if "uploaded_bundle_verified" in body:
            return {"status": "uploaded_bundle_verified"}
        if "runner_dispatched_waiting_for_early_predecessor" in body:
            return {"state": "runner_dispatched_waiting_for_early_predecessor", "pid": 123}
        if "watching_for_original_terminal_completed" in body:
            return {"status": "watching_for_original_terminal_completed", "pid": 456}
        return {"status": "destination_ready"}

    monkeypatch.setattr(MODULE, "remote_python", fake_remote)
    monkeypatch.setattr(
        MODULE.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""),
    )
    data = _data()
    MODULE.remote_preflight(data)
    MODULE.archive_remote(data)
    MODULE.park_and_retire(data)
    MODULE.upload_revision()
    dispatch = MODULE.dispatch_revision(data)
    MODULE.install_resume_wrapper(data, dispatch)
    compile(MODULE.RESUME_WRAPPER, "resume-wrapper.py", "exec")
    assert len(captured) >= 7


def test_default_mode_has_no_run_flag_side_effect_in_source():
    source = (ROOT / "scripts/reorder_original_after_early_20260909.py").read_text()
    assert "parser.add_argument(\"--run\"" in source
    assert "if not args.run:" in source


def test_upload_targets_revision_directory_not_generic_bundle(monkeypatch):
    calls = []
    monkeypatch.setattr(MODULE, "remote_python", lambda *args, **kwargs: {
        "status": "uploaded_bundle_verified",
    })
    def record(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")
    monkeypatch.setattr(MODULE.subprocess, "run", record)
    MODULE.upload_revision()
    assert calls[0][-1] == f"{MODULE.HOST}:{MODULE.REMOTE_REVISION_BUNDLE}"
