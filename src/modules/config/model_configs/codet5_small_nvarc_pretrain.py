from __future__ import annotations

import copy
import os

from .. import env as env_mod
from .codet5_small import MODEL_CONFIG as BASE_MODEL_CONFIG


def _default_model_path() -> str:
    for env_name in ("ARC_CODET5_SMALL_MODEL_PATH", "CODET5_SMALL_MODEL_PATH"):
        override = os.environ.get(env_name)
        if isinstance(override, str) and override.strip():
            return override.strip()

    for candidate in ("/kaggle/input/codet5-small", "/kaggle/input/codet5_small"):
        if os.path.exists(candidate):
            return candidate

    return "Salesforce/codet5-small"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    if raw is None:
        return default
    try:
        return int(raw)
    except Exception:
        return default


MODEL_PATH = _default_model_path()
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(BASE_MODEL_CONFIG)

MODEL_CONFIG.setdefault("general", {})
MODEL_CONFIG["general"]["prompt_format"] = "legacy"
MODEL_CONFIG["general"]["use_notebook_runner"] = False

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["pretrain_file"] = None
training_cfg["pretrain_dir"] = os.environ.get(
    "NVARC_CODET5_PRETRAIN_DIR",
    "data/pretraining/nvarc_augmented_codet5",
)
training_cfg["pretraining_subdir"] = os.environ.get(
    "NVARC_CODET5_PRETRAIN_SUBDIR",
    "codet5_small_nvarc_augmented",
)
training_cfg["pretraining_examples"] = env_mod.PRETRAINING_EXAMPLES_OVERRIDE or 250_000
training_cfg["pretraining_steps"] = env_mod.PRETRAINING_STEPS_OVERRIDE
training_cfg["pretraining_seed"] = 42
training_cfg["save_steps"] = 1000
training_cfg["target_total_ttt_items"] = _env_int("CODET5_NVARC_TTT_ITEMS", 50_000)

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = _env_int("CODET5_NVARC_INFERENCE_ITEMS", 10_000)
