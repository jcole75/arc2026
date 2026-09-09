from __future__ import annotations

import hashlib
import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import vast_opencode_v25_l4x4_lifecycle_controller_20260907 as controller  # noqa: E402


def _manifest(root: Path, name: str, paths: list[str]) -> None:
    lines = []
    for relative in paths:
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        lines.append(f"{digest}  {relative}\n")
    (root / name).write_text("".join(lines), encoding="utf-8")


def _archive_fixture(tmp_path: Path, *, rc: int = 7, final: bool = True) -> Path:
    archive = tmp_path / "archive"
    (archive / "scratch/task/.sandbox").mkdir(parents=True)
    (archive / "scratch/task/.cache").mkdir(parents=True)
    (archive / "scratch/task/node_modules").mkdir(parents=True)
    (archive / "scratch/task/__pycache__").mkdir(parents=True)
    (archive / "bootstrap").mkdir()
    (archive / "TERMINAL.rc").write_text(f"{rc}\n", encoding="utf-8")
    (archive / "records.json").write_text('{"records": []}\n', encoding="utf-8")
    (archive / "scratch/task/solver.py").write_text(
        "def transform(grid):\n    return grid\n", encoding="utf-8"
    )
    (archive / "scratch/task/.sandbox/opencode.events.jsonl").write_text(
        '{"type":"step_finish"}\n', encoding="utf-8"
    )
    (archive / "scratch/task/.cache/duplicate.bin").write_bytes(b"cache")
    (archive / "scratch/task/node_modules/duplicate.bin").write_bytes(b"modules")
    (archive / "scratch/task/__pycache__/duplicate.pyc").write_bytes(b"pyc")
    (archive / "bootstrap/image-cache.bin").write_bytes(b"bootstrap")
    if final:
        _manifest(archive, "SHA256SUMS", ["TERMINAL.rc", "records.json"])
    else:
        _manifest(archive, "PARTIAL_SHA256SUMS", ["TERMINAL.rc", "records.json"])
    return archive


def test_sync_keeps_nested_workspaces_and_excludes_only_named_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "ARCHIVE", tmp_path / "archive")
    captured = {}

    def fake_command(args, timeout, cwd=None, input_text=None):
        captured["args"] = args
        return 0, "", False

    monkeypatch.setattr(controller, "command", fake_command)

    result = controller.sync_run("/workspace/run", final=True)

    assert result["returncode"] == 0
    assert "--exclude=scratch/" not in captured["args"]
    assert "--exclude=*.part" in captured["args"]
    assert "--exclude=.cache/" in captured["args"]
    assert "--exclude=node_modules/" in captured["args"]
    assert "--exclude=__pycache__/" in captured["args"]


def test_final_sync_of_direct_root_targets_archive_root(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(controller, "REMOTE_BASE", "/workspace/direct-root")

    captured = {}

    def fake_command(args, timeout, cwd=None, input_text=None):
        captured["args"] = args
        return 0, "", False

    monkeypatch.setattr(controller, "command", fake_command)

    result = controller.sync_run("/workspace/direct-root", final=True)

    assert result["target"] == str(tmp_path / "archive")
    assert str(tmp_path / "archive" / "bootstrap") not in captured["args"]


def test_nonzero_runner_with_complete_manifest_is_verified_and_classified(tmp_path, monkeypatch):
    archive = _archive_fixture(tmp_path, rc=124, final=True)
    monkeypatch.setattr(controller, "ARCHIVE", archive)

    result = controller.verify_archive(
        f"{controller.REMOTE_BASE}/run",
        {
            "terminal_rc": 124,
            "runner_rc": 124,
            "final_manifest": True,
            "partial_manifest": False,
        },
    )

    assert result["verified"] is True
    assert result["manifest"] == "SHA256SUMS"
    assert result["classification"] == "final_manifest_runner_error"
    assert result["recursive_evidence"]["files"] >= 4
    evidence_text = (archive / controller.EVIDENCE_MANIFEST).read_text(encoding="utf-8")
    assert "scratch/task/solver.py" in evidence_text
    assert "scratch/task/.sandbox/opencode.events.jsonl" in evidence_text
    assert ".cache/duplicate.bin" not in evidence_text
    assert "node_modules/duplicate.bin" not in evidence_text
    assert "bootstrap/image-cache.bin" not in evidence_text


def test_terminal_direct_base_root_is_verified_and_archived_at_archive_root(tmp_path, monkeypatch):
    archive = _archive_fixture(tmp_path, rc=1, final=True)
    monkeypatch.setattr(controller, "ARCHIVE", archive)
    monkeypatch.setattr(controller, "REMOTE_BASE", "/workspace/direct-root")

    result = controller.verify_archive(
        "/workspace/direct-root",
        {"terminal_rc": 1, "runner_rc": 1, "final_manifest": True, "partial_manifest": False},
    )

    assert result["verified"] is True
    assert result["classification"] == "final_manifest_runner_error"


def test_live_probe_clears_prepared_pending_status(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    status.write_text('{"active": false, "final": false, "actual_status": "pending", "error": "not started"}\n')
    monkeypatch.setattr(controller, "STATUS", status)

    result = controller.write_status(state="running", lifecycle="observing")

    assert result["active"] is True
    assert result["final"] is False
    assert result["actual_status"] == "running"
    assert result["error"] == ""


def test_partial_manifest_is_valid_only_for_nonzero_runner(tmp_path, monkeypatch):
    archive = _archive_fixture(tmp_path, rc=21, final=False)
    monkeypatch.setattr(controller, "ARCHIVE", archive)

    result = controller.verify_archive(
        f"{controller.REMOTE_BASE}/run",
        {"terminal_rc": 21, "runner_rc": 21, "partial_manifest": True},
    )

    assert result["verified"] is True
    assert result["classification"] == "partial_manifest"


def test_zero_runner_rc_cannot_be_verified_from_partial_manifest(tmp_path, monkeypatch):
    archive = _archive_fixture(tmp_path, rc=0, final=False)
    monkeypatch.setattr(controller, "ARCHIVE", archive)

    result = controller.verify_archive(
        f"{controller.REMOTE_BASE}/run",
        {"terminal_rc": 0, "runner_rc": 0, "partial_manifest": True},
    )

    assert result["verified"] is False
    assert result["reason"] == "manifest kind does not match terminal rc"


def test_only_successful_final_manifest_allows_auto_destroy():
    assert controller.destroy_allowed(
        {"verified": True, "classification": "final_manifest", "terminal_rc": "0"}
    )
    assert not controller.destroy_allowed(
        {"verified": True, "classification": "final_manifest_runner_error", "terminal_rc": "124"}
    )
    assert not controller.destroy_allowed(
        {"verified": True, "classification": "partial_manifest", "terminal_rc": "21"}
    )


def test_controller_identity_and_paths_are_cli_configurable(tmp_path):
    old = {
        name: getattr(controller, name)
        for name in (
            "INSTANCE_ID", "EXPECTED_LABEL", "REMOTE_HOST", "REMOTE_PORT",
            "REMOTE_KEY", "REMOTE_BASE", "ARCHIVE", "STATUS", "RECEIPT",
            "GUARD", "HARD_LIMIT_TIMER",
        )
    }
    args = argparse.Namespace(
        instance_id=123,
        expected_label="new-label",
        remote_host="root@example",
        remote_port=2222,
        remote_key=tmp_path / "key",
        remote_base="/workspace/new-run",
        archive=tmp_path / "archive",
        status=tmp_path / "status.json",
        receipt=tmp_path / "receipt.json",
        guard=tmp_path / "guard.py",
        hard_limit_timer="new-hard-limit.timer",
        keep_instance=True,
    )
    try:
        controller.configure_from_args(args)
        assert controller.INSTANCE_ID == 123
        assert controller.EXPECTED_LABEL == "new-label"
        assert controller.REMOTE_BASE == "/workspace/new-run"
        assert controller.ARCHIVE == tmp_path / "archive"
        assert controller.STATUS == tmp_path / "status.json"
        assert controller.KEEP_INSTANCE is True
    finally:
        for name, value in old.items():
            setattr(controller, name, value)


def test_keep_instance_marks_verified_terminal_run_complete_without_destroy(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    monkeypatch.setattr(controller, "STATUS", status)
    result = controller.write_status(
        state="archived_waiting_keep_instance",
        lifecycle="archived_waiting_keep_instance",
        archive_verification={
            "verified": True, "classification": "final_manifest", "terminal_rc": "0",
        },
        destroyed=False,
        destroy_deferred=True,
    )

    assert result["active"] is False
    assert result["final"] is True
    assert result["actual_status"] == "complete"
    assert result["destroyed"] is False
