from __future__ import annotations

import copy
import os
from pathlib import Path

from .codet5_small_nvarc_solve import MODEL_CONFIG as SOLVE_MODEL_CONFIG


def _resolve_base_model_path() -> str:
    for env_name in (
        "ARC_CODET5_BASE_MODEL_PATH",
        "CODET5_BASE_MODEL_PATH",
        "ARC_CODET5_SMALL_MODEL_PATH",
        "CODET5_SMALL_MODEL_PATH",
    ):
        override = os.environ.get(env_name)
        if isinstance(override, str) and override.strip():
            return override.strip()

    for candidate in ("/kaggle/input/codet5-small", "/kaggle/input/codet5_small"):
        if os.path.exists(candidate):
            return candidate

    return "Salesforce/codet5-small"


def _resolve_finetuned_model_path() -> str:
    for env_name in (
        "ARC_CODET5_NVARC_SOLVE_MODEL_PATH",
        "CODET5_NVARC_SOLVE_MODEL_PATH",
        "ARC_CODET5_FINETUNED_MODEL_PATH",
        "CODET5_FINETUNED_MODEL_PATH",
    ):
        override = os.environ.get(env_name)
        if isinstance(override, str) and override.strip():
            return override.strip()

    pretrained_root = Path(os.environ.get("ARC_PRETRAINED_DIR") or "model_pretrained").expanduser()
    pretrained_subdir = os.environ.get("NVARC_CODET5_PRETRAIN_SUBDIR", "codet5_small_nvarc_augmented").strip()
    candidate = (pretrained_root / pretrained_subdir).resolve()
    if candidate.exists():
        return str(candidate)

    return _resolve_base_model_path()


BASE_MODEL_PATH = _resolve_base_model_path()
FINETUNED_MODEL_PATH = _resolve_finetuned_model_path()
DEFAULT_MODEL_PATHS = [BASE_MODEL_PATH, FINETUNED_MODEL_PATH]


def _build_variant_config(variant_name: str) -> dict:
    cfg = copy.deepcopy(SOLVE_MODEL_CONFIG)
    cfg.setdefault("general", {})
    cfg["general"]["grid_variant_name"] = variant_name
    return cfg


MODEL_SETTINGS = {
    BASE_MODEL_PATH: _build_variant_config("base"),
    FINETUNED_MODEL_PATH: _build_variant_config("nvarc_finetuned"),
}
