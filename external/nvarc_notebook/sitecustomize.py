"""Process-startup compatibility hooks for Kaggle runtime subprocesses."""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from torch_polyfill import *  # noqa: F401,F403
except Exception:
    pass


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


_apply_vllm_tokenizer_compat_patch()
