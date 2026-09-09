from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.arc_opencode_repl_runtime import runtime_manifest


def _runtime_tree(root: Path) -> Path:
    modules = root / "node_modules"
    (modules / "@opencode-ai" / "plugin").mkdir(parents=True)
    (modules / "zod").mkdir()
    (modules / "@opencode-ai" / "plugin" / "index.js").write_text("export {}\n")
    (modules / "zod" / "index.js").write_text("export {}\n")
    (modules / ".bin").mkdir()
    (modules / ".bin" / "zod").symlink_to("../zod/index.js")
    return modules


def test_manifest_is_json_serializable_and_root_path_independent(tmp_path: Path) -> None:
    source = _runtime_tree(tmp_path / "source")
    other = _runtime_tree(tmp_path / "other")

    source_manifest = runtime_manifest(source)
    other_manifest = runtime_manifest(other)

    json.dumps(source_manifest)
    assert source_manifest["sha256"] == other_manifest["sha256"]
    assert source_manifest["entry_count"] == 7


def test_literal_file_change_changes_digest(tmp_path: Path) -> None:
    modules = _runtime_tree(tmp_path)
    before = runtime_manifest(modules)
    (modules / "zod" / "index.js").write_text("export const changed = true\n")
    after = runtime_manifest(modules)

    assert before["sha256"] != after["sha256"]


def test_symlink_target_change_changes_digest(tmp_path: Path) -> None:
    modules = _runtime_tree(tmp_path)
    before = runtime_manifest(modules)
    link = modules / ".bin" / "zod"
    link.unlink()
    link.symlink_to("../@opencode-ai/plugin/index.js")
    after = runtime_manifest(modules)

    assert before["sha256"] != after["sha256"]
    assert next(entry for entry in after["entries"] if entry["path"] == ".bin/zod")["target"] == (
        "../@opencode-ai/plugin/index.js"
    )


def test_external_symlink_is_rejected(tmp_path: Path) -> None:
    modules = _runtime_tree(tmp_path)
    (modules / "outside").symlink_to("/etc/hosts")

    with pytest.raises(ValueError, match="escapes"):
        runtime_manifest(modules)
