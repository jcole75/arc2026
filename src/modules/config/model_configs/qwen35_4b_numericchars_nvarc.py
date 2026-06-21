from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from .numericchars_causal_base import build_numericchars_causal_config


def _env_lookup(name: str) -> Any:
    env_map = getattr(env_mod, "_ENV", {}) if hasattr(env_mod, "_ENV") else {}
    return os.environ.get(name, env_map.get(name))


def _env_str(name: str, default: str) -> str:
    raw = _env_lookup(name)
    if raw is None:
        return default
    text = str(raw).strip()
    return text or default


PREFIX = "QWEN35_4B_NUMERICCHARS"

MODEL_PATH = _env_str(
    f"{PREFIX}_MODEL_PATH",
    "/media/jcole75/8T/arc2026-models/qwen/qwen3.5-4b-numericchars-textonly",
)
DEFAULT_ACTIVE = False

MODEL_CONFIG = build_numericchars_causal_config(
    prefix=PREFIX,
    model_variant="qwen35_4b_numericchars_textonly",
    pretraining_subdir_default="qwen35_4b_numericchars_nvarc_pretrain2k",
    lora_target_modules_default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
)
