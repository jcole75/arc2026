from __future__ import annotations

import copy
import os
from pathlib import Path

from .. import env as env_mod
from .codet5_small import MODEL_CONFIG as BASE_MODEL_CONFIG


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    if raw is None:
        return default
    try:
        return int(raw)
    except Exception:
        return default


def _resolve_model_path() -> str:
    for env_name in (
        "ARC_CODET5_NVARC_SOLVE_MODEL_PATH",
        "CODET5_NVARC_SOLVE_MODEL_PATH",
        "ARC_CODET5_SMALL_MODEL_PATH",
        "CODET5_SMALL_MODEL_PATH",
    ):
        override = os.environ.get(env_name)
        if isinstance(override, str) and override.strip():
            return override.strip()

    pretrained_root = Path(os.environ.get("ARC_PRETRAINED_DIR") or "model_pretrained").expanduser()
    pretrained_subdir = os.environ.get("NVARC_CODET5_PRETRAIN_SUBDIR", "codet5_small_nvarc_augmented").strip()
    candidate = (pretrained_root / pretrained_subdir).resolve()
    if candidate.exists():
        return str(candidate)

    for fallback in ("/kaggle/input/codet5-small", "/kaggle/input/codet5_small"):
        if os.path.exists(fallback):
            return fallback

    return "Salesforce/codet5-small"


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(BASE_MODEL_CONFIG)

MODEL_CONFIG.setdefault("general", {})
MODEL_CONFIG["general"]["prompt_format"] = "legacy"
MODEL_CONFIG["general"]["use_notebook_runner"] = False

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["pretrain_file"] = None
training_cfg["pretrain_dir"] = None
training_cfg["pretraining_examples"] = None
training_cfg["pretraining_steps"] = None
training_cfg["target_total_ttt_items"] = _env_int("CODET5_NVARC_TTT_ITEMS", 50_000)

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = _env_int("CODET5_NVARC_INFERENCE_ITEMS", 10_000)
