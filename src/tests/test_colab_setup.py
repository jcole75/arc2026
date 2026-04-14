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
    persistent_model_root = persistent_root / "model_cache" / "nvarc" / "qwen"

    env_script = _MODULE._write_env_script(repo_root, model_root, persistent_root, persistent_model_root)
    text = env_script.read_text()

    assert 'export NVARC_MODEL_PATH="' in text
    assert str(model_root) in text
    assert 'export NVARC_UNSLOTH_TEMP="/content/unsloth_offload"' in text
    assert 'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"' in text
    assert 'export ARC2026_COLAB_PERSISTENT_MODEL_ROOT="' in text
    assert str(persistent_model_root) in text


def test_find_model_root_discovers_nested_config(tmp_path):
    root = tmp_path / "cache"
    nested = root / "Transformers" / "bfloat16" / "1"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}")

    resolved = _MODULE._find_model_root(root)
    assert resolved == nested


def test_workspace_has_repo_contents_detects_unpacked_repo(tmp_path):
    workspace = tmp_path / "repo"
    (workspace / "src").mkdir(parents=True)
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "scripts" / "setup_colab_nvarc_sweeps.py").write_text("# stub\n")

    assert _MODULE._workspace_has_repo_contents(workspace) is True


def test_clone_or_update_repo_reuses_existing_non_git_workspace(tmp_path):
    workspace = tmp_path / "repo"
    (workspace / "src").mkdir(parents=True)
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "scripts" / "setup_colab_nvarc_sweeps.py").write_text("# stub\n")

    calls: list[tuple[str, ...]] = []

    def _fake_run(cmd, *, cwd=None):
        calls.append(tuple(cmd))

    original_run = _MODULE._run
    try:
        _MODULE._run = _fake_run
        _MODULE._clone_or_update_repo("https://github.com/jcole75/arc2026.git", "dev", workspace)
    finally:
        _MODULE._run = original_run

    assert calls == []


def test_github_archive_url_builds_branch_zip_url():
    url = _MODULE._github_archive_url("https://github.com/jcole75/arc2026.git", "dev")
    assert url == "https://github.com/jcole75/arc2026/archive/refs/heads/dev.zip"


def test_resolve_github_token_prefers_explicit_value(tmp_path, monkeypatch):
    token_file = tmp_path / "github_pat.txt"
    token_file.write_text("file-token\n")
    monkeypatch.setenv("GITHUB_TOKEN", "env-token")

    resolved = _MODULE._resolve_github_token("explicit-token", token_file)

    assert resolved == "explicit-token"


def test_resolve_github_token_reads_file_when_env_missing(tmp_path, monkeypatch):
    token_file = tmp_path / "github_pat.txt"
    token_file.write_text("file-token\n")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)

    resolved = _MODULE._resolve_github_token("", token_file)

    assert resolved == "file-token"


def test_clone_or_update_repo_uses_archive_when_token_present(tmp_path):
    workspace = tmp_path / "repo"
    calls: list[tuple[str, str | None]] = []

    def _fake_download(repo_url, repo_ref, target, github_token=None):
        calls.append((repo_ref, github_token))
        target.mkdir(parents=True, exist_ok=True)
        (target / "src").mkdir(exist_ok=True)
        (target / "scripts").mkdir(exist_ok=True)
        (target / "scripts" / "setup_colab_nvarc_sweeps.py").write_text("# stub\n")

    original_download = _MODULE._download_repo_archive
    try:
        _MODULE._download_repo_archive = _fake_download
        _MODULE._clone_or_update_repo(
            "https://github.com/jcole75/arc2026.git",
            "dev",
            workspace,
            github_token="secret-token",
        )
    finally:
        _MODULE._download_repo_archive = original_download

    assert calls == [("dev", "secret-token")]


def test_resolve_requirements_path_defaults_relative_to_repo(tmp_path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    req = repo_root / "requirements.colab-nvarc-sweeps.txt"
    req.write_text("torch\n")

    resolved = _MODULE._resolve_requirements_path(repo_root, "requirements.colab-nvarc-sweeps.txt")

    assert resolved == req.resolve()
