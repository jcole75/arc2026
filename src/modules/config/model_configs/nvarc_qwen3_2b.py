from __future__ import annotations

import copy
import os
from pathlib import Path

from . import nvarc_qwen3_4b as base


def _iter_candidate_roots(candidate: str | None):
    if not candidate:
        return
    root = Path(candidate)
    yield root
    if not root.is_dir():
        return
    try:
        for child in root.iterdir():
            if child.is_dir():
                yield child
    except OSError:
        return


def _resolve_model_path() -> str:
    env_override = (
        os.environ.get("NVARC_QWEN3_2B_MODEL_PATH")
        or os.environ.get("QWEN3_2B_GRIDS15_SFT141_PATH")
    )
    candidates = [
        env_override,
        "/media/jcole75/Acer/arc2026-models/nvarc/qwen3_2b_grids15_sft141",
        "/media/jcole75/Seagate Expansion Drive/arc2026-models/nvarc/qwen3_2b_grids15_sft141",
        "/media/jcole75/NetworkDisk/arc2026-models/nvarc/qwen3_2b_grids15_sft141",
        "/kaggle/input/qwen3_2b_grids15_sft141",
        "/kaggle/input/qwen3_2b_grids15_sft141/transformers/bfloat16/1",
        "/kaggle/input/qwen3_2b_grids15_sft141/Transformers/bfloat16/1",
        "/kaggle/input/models/sorokin/qwen3_2b_grids15_sft141/transformers/bfloat16/1",
        "/kaggle/input/models/sorokin/qwen3_2b_grids15_sft141/Transformers/bfloat16/1",
    ]
    for candidate in candidates:
        for root in _iter_candidate_roots(candidate):
            config_path = root / "config.json"
            if config_path.is_file():
                return str(config_path.parent)
    return str(candidates[1])


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False
MODEL_CONFIG = copy.deepcopy(base.MODEL_CONFIG)
MODEL_CONFIG.setdefault("general", {})["model_variant"] = "qwen3_2b_grids15_sft141"
