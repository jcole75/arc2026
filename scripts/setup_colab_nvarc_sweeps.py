#!/usr/bin/env python3
"""Bootstrap a Google Colab runtime for NVARC Qwen sweeps."""

from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen, urlretrieve
import zipfile


DEFAULT_REPO_URL = "https://github.com/jcole75/arc2026.git"
DEFAULT_REPO_REF = "main"
DEFAULT_WORKSPACE = Path("/content/arc2026")
DEFAULT_PERSISTENT_ROOT = Path("/content/drive/MyDrive/arc2026-colab")
DEFAULT_KAGGLE_JSON = Path("/content/drive/MyDrive/kaggle/kaggle.json")
DEFAULT_GITHUB_TOKEN_FILE = Path("/content/drive/MyDrive/github/github_pat.txt")
DEFAULT_REQUIREMENTS_FILE = "requirements.colab-nvarc-sweeps.txt"
DEFAULT_LOCAL_MODEL_ROOT = Path("/content/arc2026-models/nvarc/qwen3_4b_grids15_sft139")
DEFAULT_PERSISTENT_MODEL_ROOT = DEFAULT_PERSISTENT_ROOT / "model_cache" / "nvarc" / "qwen3_4b_grids15_sft139"
SYNC_DIRS = ("test_reports", "logs")


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    display_cmd: list[str] | None = None,
) -> None:
    printable = " ".join(str(part) for part in (display_cmd or cmd))
    prefix = f"[cwd={cwd}] " if cwd is not None else ""
    print(f"[colab-setup] {prefix}{printable}", flush=True)
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        capture_output=True,
        env=env,
    )
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr, flush=True)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd, output=result.stdout, stderr=result.stderr)


def _workspace_has_repo_contents(workspace: Path) -> bool:
    return (
        workspace.is_dir()
        and (workspace / "src").is_dir()
        and (workspace / "scripts" / "setup_colab_nvarc_sweeps.py").is_file()
    )


def _remove_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    shutil.rmtree(path)


def _github_archive_url(repo_url: str, repo_ref: str) -> str:
    normalized = repo_url.removesuffix(".git").rstrip("/")
    if not normalized.startswith("https://github.com/"):
        raise RuntimeError(
            f"Archive fallback only supports https://github.com/... remotes, got: {repo_url}"
        )
    return f"{normalized}/archive/refs/heads/{quote(repo_ref, safe='')}.zip"


def _resolve_github_token(explicit_token: str | None, token_file: Path | None) -> str | None:
    token = (explicit_token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if token:
        return token
    if token_file is not None and token_file.is_file():
        file_token = token_file.read_text().strip()
        if file_token:
            return file_token
    return None


def _git_auth_env(github_token: str | None) -> dict[str, str] | None:
    if not github_token:
        return None
    basic = base64.b64encode(f"x-access-token:{github_token}".encode("utf-8")).decode("ascii")
    env = os.environ.copy()
    env["GIT_HTTP_EXTRAHEADER"] = f"AUTHORIZATION: basic {basic}"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _download_repo_archive(repo_url: str, repo_ref: str, workspace: Path, github_token: str | None = None) -> None:
    archive_url = _github_archive_url(repo_url, repo_ref) if not github_token else (
        f"{repo_url.removesuffix('.git').rstrip('/').replace('https://github.com/', 'https://api.github.com/repos/')}/zipball/{quote(repo_ref, safe='')}"
    )
    with tempfile.TemporaryDirectory(prefix="arc2026_colab_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        archive_path = tmp_root / "repo.zip"
        extract_root = tmp_root / "extract"
        print(f"[colab-setup] download fallback: {archive_url}", flush=True)
        if github_token:
            request = Request(
                archive_url,
                headers={
                    "Authorization": f"Bearer {github_token}",
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "arc2026-colab-bootstrap",
                },
            )
            with urlopen(request) as response, archive_path.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        else:
            urlretrieve(archive_url, archive_path)
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(extract_root)
        extracted_roots = [path for path in extract_root.iterdir() if path.is_dir()]
        if len(extracted_roots) != 1:
            raise RuntimeError(
                f"Expected exactly one extracted root from {archive_url}, found {len(extracted_roots)}"
            )
        workspace.parent.mkdir(parents=True, exist_ok=True)
        _remove_path(workspace)
        shutil.move(str(extracted_roots[0]), str(workspace))


def _clone_or_update_repo(repo_url: str, repo_ref: str, workspace: Path, github_token: str | None = None) -> None:
    git_env = _git_auth_env(github_token)
    if (workspace / ".git").is_dir():
        try:
            _run(["git", "fetch", "--all", "--tags"], cwd=workspace, env=git_env, display_cmd=["git", "fetch", "--all", "--tags"])
            _run(["git", "checkout", repo_ref], cwd=workspace, env=git_env, display_cmd=["git", "checkout", repo_ref])
            _run(["git", "pull", "--ff-only", "origin", repo_ref], cwd=workspace, env=git_env, display_cmd=["git", "pull", "--ff-only", "origin", repo_ref])
            return
        except subprocess.CalledProcessError:
            if not github_token:
                raise
            print("[colab-setup] git update failed, replacing workspace with authenticated archive", flush=True)
            _remove_path(workspace)
            _download_repo_archive(repo_url, repo_ref, workspace, github_token=github_token)
            return

    if _workspace_has_repo_contents(workspace):
        print(f"[colab-setup] using existing non-git workspace: {workspace}", flush=True)
        return

    if workspace.exists():
        print(f"[colab-setup] removing stale workspace before clone: {workspace}", flush=True)
        _remove_path(workspace)
    workspace.parent.mkdir(parents=True, exist_ok=True)

    if github_token:
        print("[colab-setup] using authenticated archive bootstrap for private repo access", flush=True)
        _download_repo_archive(repo_url, repo_ref, workspace, github_token=github_token)
        return

    try:
        _run(["git", "clone", "--branch", repo_ref, "--single-branch", repo_url, str(workspace)])
    except subprocess.CalledProcessError:
        print("[colab-setup] git clone failed, falling back to GitHub branch archive", flush=True)
        _download_repo_archive(repo_url, repo_ref, workspace)


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def _ensure_persistent_symlink(repo_root: Path, persistent_root: Path, relative: str) -> None:
    source = repo_root / relative
    target = persistent_root / relative
    target.mkdir(parents=True, exist_ok=True)

    if source.is_symlink():
        if source.resolve() == target.resolve():
            return
        source.unlink()
    elif source.exists():
        _copy_tree(source, target)
        if source.is_dir():
            shutil.rmtree(source)
        else:
            source.unlink()

    source.parent.mkdir(parents=True, exist_ok=True)
    source.symlink_to(target, target_is_directory=True)


def _ensure_make_available() -> None:
    if shutil.which("make"):
        return
    _run(["apt-get", "update"])
    _run(["apt-get", "install", "-y", "make"])


def _resolve_requirements_path(repo_root: Path, requirements_file: str) -> Path:
    candidate = Path(requirements_file)
    if not candidate.is_absolute():
        candidate = repo_root / requirements_file
    return candidate.resolve()


def _install_python_packages(repo_root: Path, requirements_file: str) -> None:
    requirements_path = _resolve_requirements_path(repo_root, requirements_file)
    if not requirements_path.is_file():
        raise FileNotFoundError(f"Requirements file not found: {requirements_path}")
    _run([sys.executable, "-m", "pip", "install", "-U", "pip", "wheel", "setuptools"])
    _run([sys.executable, "-m", "pip", "install", "kaggle"])
    _run([sys.executable, "-m", "pip", "install", "-r", str(requirements_path)])


def _ensure_kaggle_credentials(kaggle_json: Path) -> None:
    if not kaggle_json.is_file():
        raise FileNotFoundError(
            f"Kaggle credentials not found at {kaggle_json}. "
            "Put kaggle.json in Drive first or pass --kaggle-json."
        )
    destination = Path.home() / ".kaggle" / "kaggle.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(kaggle_json, destination)
    destination.chmod(0o600)


def _find_model_root(target: Path) -> Path | None:
    candidates = [target]
    if target.is_dir():
        try:
            candidates.extend(config_path.parent for config_path in target.rglob("config.json"))
        except OSError:
            pass
    for candidate in candidates:
        if (candidate / "config.json").is_file():
            return candidate
    return None


def _sync_dir(src: Path, dst: Path, *, force: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src}")
    if force and dst.exists():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        _run(["rsync", "-a", "--delete", f"{src}/", f"{dst}/"])
        return
    shutil.copytree(src, dst, dirs_exist_ok=True)


def _write_env_script(
    repo_root: Path,
    local_model_root: Path,
    persistent_root: Path,
    persistent_model_root: Path,
) -> Path:
    script_path = repo_root / "colab_env.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'export NVARC_MODEL_PATH="{local_model_root}"',
        'export NVARC_UNSLOTH_TEMP="/content/unsloth_offload"',
        'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
        'export HF_HOME="/content/.cache/huggingface"',
        'export TRANSFORMERS_CACHE="/content/.cache/huggingface"',
        f'export ARC2026_COLAB_PERSISTENT_ROOT="{persistent_root}"',
        f'export ARC2026_COLAB_PERSISTENT_MODEL_ROOT="{persistent_model_root}"',
        "",
    ]
    script_path.write_text("\n".join(lines))
    script_path.chmod(0o755)
    return script_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Set up a Colab runtime for NVARC sweeps.")
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="Git URL for the repo checkout.")
    parser.add_argument("--repo-ref", default=DEFAULT_REPO_REF, help="Branch, tag, or commit to checkout.")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE, help="Ephemeral local repo checkout path.")
    parser.add_argument(
        "--persistent-root",
        type=Path,
        default=DEFAULT_PERSISTENT_ROOT,
        help="Google Drive root used for persistent reports, logs, and cached model downloads.",
    )
    parser.add_argument(
        "--kaggle-json",
        type=Path,
        default=DEFAULT_KAGGLE_JSON,
        help="Path to kaggle.json inside Drive.",
    )
    parser.add_argument(
        "--github-token",
        default="",
        help="Optional GitHub token for private repo access. If omitted, GITHUB_TOKEN/GH_TOKEN or --github-token-file are used.",
    )
    parser.add_argument(
        "--github-token-file",
        type=Path,
        default=DEFAULT_GITHUB_TOKEN_FILE,
        help="Optional file containing a GitHub token for private repo access.",
    )
    parser.add_argument(
        "--local-model-root",
        type=Path,
        default=DEFAULT_LOCAL_MODEL_ROOT,
        help="Fast ephemeral model path used during the actual sweep run.",
    )
    parser.add_argument(
        "--persistent-model-root",
        type=Path,
        default=DEFAULT_PERSISTENT_MODEL_ROOT,
        help="Persistent Drive cache for the downloaded model archive and extracted model files.",
    )
    parser.add_argument(
        "--requirements-file",
        default=DEFAULT_REQUIREMENTS_FILE,
        help=(
            "Requirements file to install into the Colab runtime. "
            "Defaults to the minimal NVARC sweep set rather than the full workstation stack."
        ),
    )
    parser.add_argument("--skip-install", action="store_true", help="Skip apt/pip setup.")
    parser.add_argument("--skip-kaggle-auth", action="store_true", help="Skip copying kaggle.json into ~/.kaggle.")
    parser.add_argument("--skip-model-download", action="store_true", help="Skip Kaggle model download/extract.")
    parser.add_argument("--skip-model-sync", action="store_true", help="Skip syncing the model into /content.")
    parser.add_argument("--force-model-sync", action="store_true", help="Replace the local synced model before copying.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    workspace = args.workspace.expanduser().resolve()
    persistent_root = args.persistent_root.expanduser().resolve()
    kaggle_json = args.kaggle_json.expanduser().resolve()
    github_token_file = args.github_token_file.expanduser().resolve()
    persistent_model_root = args.persistent_model_root.expanduser().resolve()
    local_model_root = args.local_model_root.expanduser().resolve()
    github_token = _resolve_github_token(args.github_token, github_token_file)

    if not str(workspace).startswith("/content/"):
        raise RuntimeError(f"Expected a Colab-local workspace under /content, got: {workspace}")

    persistent_root.mkdir(parents=True, exist_ok=True)

    _clone_or_update_repo(args.repo_url, args.repo_ref, workspace, github_token=github_token)

    for relative in SYNC_DIRS:
        _ensure_persistent_symlink(workspace, persistent_root, relative)

    if not args.skip_install:
        _ensure_make_available()
        _install_python_packages(workspace, args.requirements_file)

    if not args.skip_kaggle_auth:
        _ensure_kaggle_credentials(kaggle_json)

    if not args.skip_model_download:
        download_script = workspace / "scripts" / "download_nvarc_model.py"
        _run([sys.executable, str(download_script), "--target", str(persistent_model_root)], cwd=workspace)

    persistent_model_actual_root = _find_model_root(persistent_model_root)
    if persistent_model_actual_root is None and not args.skip_model_sync:
        raise FileNotFoundError(
            f"No extracted model with config.json found under {persistent_model_root}. "
            "Either download the model first or pass --skip-model-sync."
        )

    if not args.skip_model_sync and persistent_model_actual_root is not None:
        _sync_dir(persistent_model_actual_root, local_model_root, force=args.force_model_sync)

    env_script = _write_env_script(workspace, local_model_root, persistent_root, persistent_model_root)
    print("")
    print("Colab sweep bootstrap complete.")
    print(f"Workspace: {workspace}")
    print(f"Reports symlink: {workspace / 'test_reports'} -> {persistent_root / 'test_reports'}")
    print(f"Logs symlink: {workspace / 'logs'} -> {persistent_root / 'logs'}")
    print(f"Persistent model cache: {persistent_model_root}")
    print(f"Active local model copy: {local_model_root}")
    print("Model handling: bootstrap downloads/extracts into the persistent cache only when missing,")
    print("then syncs that cached model into the local /content path for the active runtime.")
    print(f"Env script: {env_script}")
    print("")
    print("Dry run:")
    print(f"  cd {workspace} && source colab_env.sh && make grid-nvarc-qwen-single-task-joint DRY=1")
    print("")
    print("Real run:")
    print(f"  cd {workspace} && source colab_env.sh && make grid-nvarc-qwen-single-task-joint REPEAT=2")
    print("")
    print("Detached run:")
    print(
        "  cd {ws} && source colab_env.sh && nohup make grid-nvarc-qwen-single-task-joint REPEAT=2 "
        "> logs/colab_joint_$(date +%Y%m%d_%H%M%S).log 2>&1 &".format(ws=workspace)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
