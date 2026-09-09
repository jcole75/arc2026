"""Unit checks for the external scratch permission canary plan."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.smoke_opencode_external_scratch_permission_20260909 import (
    DENIED_TEXT,
    TARGET_TEXT,
    backend_plan,
    content_text,
    normalize_tool_arguments,
)
from src.modules.opencode_arc_runner import seed_task_code_workspace


def test_backend_plans_are_explicit_and_distinguish_guest_tmpfs_from_landlock(tmp_path):
    isolated = backend_plan("isolated")
    assert isolated["target_path"] == "/tmp/opencode/analysis.txt"
    assert isolated["denied_paths"] == [
        "/tmp/opencode-sibling/blocked.txt",
        "/tmp/outside-scratch.txt",
    ]
    assert isolated["evidence_kind"] == "guest_tmpfs_readback"

    landlock = backend_plan("landlock", tmp_path)
    assert landlock["target_path"] == str((tmp_path / ".tmp/opencode/analysis.txt").resolve())
    assert landlock["denied_paths"] == [
        "/tmp/opencode/analysis.txt",
        "/tmp/opencode-sibling/blocked.txt",
    ]
    assert landlock["mkdir_command"] == f"mkdir -p {(tmp_path / '.tmp/opencode').resolve()}"
    assert landlock["evidence_kind"] == "workspace_file_and_tmp_os_denial"


def test_tool_argument_and_content_normalizers_are_strict_enough():
    assert normalize_tool_arguments({"filePath": "/tmp/x", "content": TARGET_TEXT})["content"] == TARGET_TEXT
    assert normalize_tool_arguments(json.dumps({"filePath": "/tmp/x", "content": DENIED_TEXT}))["filePath"] == "/tmp/x"
    assert content_text([{"type": "text", "text": "denied"}]) == "denied"
    assert content_text(None) == ""


def test_seeded_workspace_contains_nested_tmp_permission_and_training_only_data(tmp_path):
    task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    seed_task_code_workspace(
        task,
        tmp_path,
        base_url="http://127.0.0.1:18000",
        model_id="canary",
        include_test_inputs=False,
    )
    config = json.loads((tmp_path / "opencode.json").read_text(encoding="utf-8"))
    assert config["permission"]["external_directory"] == {"*": "deny", "/tmp/opencode/*": "allow"}
    assert json.loads((tmp_path / "arc_data.json").read_text(encoding="utf-8")) == {"train": task["train"]}
    assert "/tmp/opencode/analysis.txt" not in (tmp_path / "README.md").read_text(encoding="utf-8")
