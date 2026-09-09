from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.arc_opencode_repl_tool import (  # noqa: E402
    PROTECTED_FILES,
    TOOL_INSTRUCTION,
    TOOL_NAME,
    TOOL_SOURCE,
    seed_native_repl_tool,
)


def _runtime_tree(root: Path) -> Path:
    modules = root / "node_modules"
    (modules / "@opencode-ai" / "plugin").mkdir(parents=True)
    (modules / "zod").mkdir(parents=True)
    (modules / "@opencode-ai" / "plugin" / "package.json").write_text("{}\n")
    (modules / "zod" / "package.json").write_text("{}\n")
    (modules.parent / "package.json").write_text('{"name":"offline-runtime"}\n')
    (modules.parent / "package-lock.json").write_text('{"lockfileVersion":3}\n')
    return modules


def _workspace(path: Path) -> tuple[dict[str, object], Path]:
    config: dict[str, object] = {
        "model": "llama.cpp/test",
        "provider": {"llama.cpp": {"options": {"baseURL": "http://127.0.0.1:8000/v1"}}},
        "permission": {
            "*": "allow",
            "bash": "allow",
            "write": "allow",
            "edit": "allow",
            "external_directory": "deny",
        },
    }
    (path / "opencode.json").write_text(json.dumps(config, indent=2) + "\n")
    (path / "arc_training_repl.py").write_text("# staged by the existing runtime\n")
    return config, path / "opencode.json"


def test_seed_preserves_provider_and_generic_permissions(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original, config_path = _workspace(workspace)
    runtime = _runtime_tree(tmp_path / "runtime")

    receipt = seed_native_repl_tool(workspace, runtime)

    config = json.loads(config_path.read_text())
    assert config["provider"] == original["provider"]
    assert config["permission"][TOOL_NAME] == "allow"
    for name in ("*", "bash", "write", "edit", "external_directory"):
        assert config["permission"][name] == original["permission"][name]
    assert receipt["generic_permissions_unchanged"] is True
    assert receipt["provider_configuration_unchanged"] is True
    assert receipt["instruction_injected"] is False
    assert receipt["sandbox_policy_changed"] is False
    assert ".opencode/node_modules" not in PROTECTED_FILES
    assert ".opencode/tools/arc_training_repl.ts" in PROTECTED_FILES
    assert Path(receipt["tool_path"]).read_text() == TOOL_SOURCE
    assert receipt["tool_source_sha256"] == hashlib.sha256(TOOL_SOURCE.encode()).hexdigest()


def test_seed_freezes_required_runtime_and_xdg_alias(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _workspace(workspace)
    runtime = _runtime_tree(tmp_path / "runtime")

    receipt = seed_native_repl_tool(workspace, runtime)

    assert (workspace / ".opencode/node_modules/@opencode-ai/plugin/package.json").is_file()
    assert (workspace / ".opencode/node_modules/zod/package.json").is_file()
    xdg_modules = workspace / ".config/opencode/node_modules"
    assert xdg_modules.is_symlink()
    assert xdg_modules.readlink() == Path("../../.opencode/node_modules")
    assert receipt["runtime"]["metadata"] == ["package.json", "package-lock.json"]


def test_tool_source_uses_context_directory_and_persistent_cli() -> None:
    assert 'context.directory' in TOOL_SOURCE
    assert '"arc_training_repl.py"' in TOOL_SOURCE
    assert 'operation === "state"' in TOOL_SOURCE
    assert ".training-repl.sock" not in TOOL_SOURCE  # the existing CLI owns socket details
    assert "/usr/bin/python3" in TOOL_SOURCE
    assert "stat(PYTHON)" in TOOL_SOURCE
    assert "pythonInfo.isSymbolicLink" not in TOOL_SOURCE
    assert "MAX_CAPTURE_BYTES = 1024 * 1024" in TOOL_SOURCE
    assert "refusing partial JSON" in TOOL_SOURCE
    assert "permission" not in TOOL_SOURCE
    assert "query outputs" in TOOL_INSTRUCTION


def test_seed_requires_frozen_runtime_before_mutating_config(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original, config_path = _workspace(workspace)

    with pytest.raises(FileNotFoundError, match="offline custom-tool runtime"):
        seed_native_repl_tool(workspace, tmp_path / "missing-runtime")

    # Configuration is never silently changed when the offline dependency gate
    # fails.
    assert json.loads(config_path.read_text()) == original


def test_seed_does_not_change_agent_or_provider_prompt_fields(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original, config_path = _workspace(workspace)
    original["agent"] = {"build": {"prompt": "provider prompt"}}
    config_path.write_text(json.dumps(original, indent=2) + "\n")
    runtime = _runtime_tree(tmp_path / "runtime")

    before = copy.deepcopy(json.loads(config_path.read_text()))
    seed_native_repl_tool(workspace, runtime)
    after = json.loads(config_path.read_text())

    before["permission"][TOOL_NAME] = "allow"
    assert after == before
    assert after["agent"] == {"build": {"prompt": "provider prompt"}}
