"""Process-startup compatibility hooks for Kaggle runtime subprocesses."""

from __future__ import annotations

import os
import shutil
import sys
import sysconfig
from pathlib import Path

try:
    from torch_polyfill import *  # noqa: F401,F403
except Exception:
    pass


def _existing_executable(path: Path | None) -> Path | None:
    if path is None:
        return None
    try:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    except OSError:
        return None
    return None


def _configure_triton_ptxas_path() -> None:
    env_ptxas = os.environ.get("TRITON_PTXAS_PATH")
    if env_ptxas and _existing_executable(Path(env_ptxas)) is not None:
        return

    candidates: list[Path] = [
        Path("/usr/local/cuda-12.8/bin/ptxas"),
        Path("/usr/local/cuda-12.6/bin/ptxas"),
        Path("/usr/local/cuda/bin/ptxas"),
    ]
    which_ptxas = shutil.which("ptxas")
    if which_ptxas:
        candidates.append(Path(which_ptxas))
    for raw in [*sys.path, *sysconfig.get_paths().values()]:
        if not raw:
            continue
        root = Path(raw)
        candidates.extend(
            [
                root / "nvidia" / "cuda_nvcc" / "bin" / "ptxas",
                root / "triton" / "backends" / "nvidia" / "bin" / "ptxas",
            ]
        )

    for candidate in candidates:
        ptxas = _existing_executable(candidate)
        if ptxas is None:
            continue
        os.environ["TRITON_PTXAS_PATH"] = str(ptxas)
        path_parts = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
        ptxas_dir = str(ptxas.parent)
        if ptxas_dir not in path_parts:
            os.environ["PATH"] = os.pathsep.join([ptxas_dir, *path_parts]) if path_parts else ptxas_dir
        break


def _apply_vllm_tokenizer_compat_patch() -> None:
    backend = os.environ.get("NVARC_GLOBAL_INFERENCE_BACKEND", "").strip().lower()
    if backend != "vllm":
        return
    try:
        repo_root = Path(__file__).resolve().parents[2]
        repo_root_str = str(repo_root)
        if repo_root_str not in sys.path:
            sys.path.insert(0, repo_root_str)
        from src.modules.hf_compat import apply_tokenizer_specials_compat_patch

        apply_tokenizer_specials_compat_patch("external.nvarc_notebook.sitecustomize")
    except Exception:
        pass


_configure_triton_ptxas_path()
_apply_vllm_tokenizer_compat_patch()
