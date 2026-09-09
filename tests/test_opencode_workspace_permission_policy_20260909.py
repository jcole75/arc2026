from __future__ import annotations

import json
from fnmatch import fnmatchcase

from src.modules.opencode_arc_runner import (
    seed_code_workspace,
    seed_task_code_workspace,
)


TASK = {
    "train": [{"input": [[1]], "output": [[2]]}],
    "test": [{"input": [[3]]}],
}


def test_seeded_workspace_preserves_tool_allow_and_scopes_external_directory(tmp_path):
    """Only the bwrap-owned tmpfs scratch path may bypass external deny."""
    workspaces = (tmp_path / "query", tmp_path / "task")
    seed_code_workspace(
        TASK,
        0,
        workspaces[0],
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
    )
    seed_task_code_workspace(
        TASK,
        workspaces[1],
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
    )

    for workspace in workspaces:
        permissions = json.loads((workspace / "opencode.json").read_text())["permission"]
        assert permissions["*"] == "allow"
        assert permissions["external_directory"] == {
            "*": "deny",
            "/tmp/opencode/*": "allow",
        }
        assert permissions["webfetch"] == "deny"
        assert permissions["websearch"] == "deny"


def _effective_external_action(permission: dict, requested_pattern: str) -> str:
    """Model OpenCode's last matching external-directory rule."""
    rules = permission["external_directory"]
    action = "ask"
    for pattern, candidate in rules.items():
        if fnmatchcase(requested_pattern, pattern):
            action = candidate
    return action


def test_external_directory_rules_allow_guest_tmpfs_and_deny_other_paths(tmp_path):
    task = {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}
    seed_task_code_workspace(task, tmp_path, base_url="http://127.0.0.1:8085", model_id="qwen")
    permissions = json.loads((tmp_path / "opencode.json").read_text())["permission"]

    # OpenCode asks using the parent-directory glob, so test that exact form.
    assert _effective_external_action(permissions, "/tmp/opencode/*") == "allow"
    assert _effective_external_action(permissions, "/tmp/opencode/nested/*") == "allow"
    assert _effective_external_action(permissions, "/tmp/opencode-sibling/*") == "deny"
    assert _effective_external_action(permissions, "/workspace/*") == "deny"
