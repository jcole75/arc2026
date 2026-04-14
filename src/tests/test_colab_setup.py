from __future__ import annotations

import importlib.util
from pathlib import Path


_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "setup_colab_nvarc_sweeps.py"
_SPEC = importlib.util.spec_from_file_location("setup_colab_nvarc_sweeps", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_ensure_persistent_symlink_moves_existing_repo_outputs(tmp_path):
    repo_root = tmp_path / "repo"
    persistent_root = tmp_path / "drive"
    repo_root.mkdir()
    (repo_root / "test_reports").mkdir()
    (repo_root / "test_reports" / "old_report.json").write_text("{}")

    _MODULE._ensure_persistent_symlink(repo_root, persistent_root, "test_reports")

    link_path = repo_root / "test_reports"
    target_path = persistent_root / "test_reports"
    assert link_path.is_symlink()
    assert link_path.resolve() == target_path.resolve()
    assert (target_path / "old_report.json").read_text() == "{}"


def test_write_env_script_contains_required_exports(tmp_path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    model_root = tmp_path / "model"
    persistent_root = tmp_path / "drive"

    env_script = _MODULE._write_env_script(repo_root, model_root, persistent_root)
    text = env_script.read_text()

    assert 'export NVARC_MODEL_PATH="' in text
    assert str(model_root) in text
    assert 'export NVARC_UNSLOTH_TEMP="/content/unsloth_offload"' in text
    assert 'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"' in text


def test_find_model_root_discovers_nested_config(tmp_path):
    root = tmp_path / "cache"
    nested = root / "Transformers" / "bfloat16" / "1"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}")

    resolved = _MODULE._find_model_root(root)
    assert resolved == nested
