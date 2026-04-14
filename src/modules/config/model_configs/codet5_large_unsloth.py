from __future__ import annotations

import copy
import os
from typing import Any

from .. import env as env_mod
from . import codet5_large as base_mod


def _env_lookup(name: str) -> Any:
    return os.environ.get(name)


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_lookup(name)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _env_str(name: str, default: str) -> str:
    raw = _env_lookup(name)
    if raw is None:
        return default
    text = str(raw).strip()
    return text or default


MODEL_PATH = base_mod.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = copy.deepcopy(base_mod.MODEL_CONFIG)

general = MODEL_CONFIG.setdefault("general", {})
general["fast_backend"] = _env_str("ARC_FAST_BACKEND", "unsloth").lower()
existing_notes = general.get("notes", [])
if isinstance(existing_notes, str):
    existing_notes = [existing_notes]
elif not isinstance(existing_notes, (list, tuple, set)):
    existing_notes = []
general["notes"] = [
    *list(existing_notes),
    "CodeT5-large Unsloth variant for Kaggle notebooks.",
    "Kaggle defaults assume Pascal/P100 hardware and prefer fp16 over bf16 for task-time training.",
]

unsloth_cfg = general.setdefault("unsloth", {})
unsloth_cfg["use_rslora"] = _env_bool("ARC_UNSLOTH_USE_RSLORA", bool(unsloth_cfg.get("use_rslora", True)))
unsloth_cfg["temporary_location"] = _env_str(
    "ARC_UNSLOTH_TEMP",
    "/kaggle/working/unsloth_offload" if getattr(env_mod, "IS_KAGGLE", False) else "/tmp/unsloth_offload",
)
unsloth_cfg["local_files_only"] = _env_bool(
    "ARC_UNSLOTH_LOCAL_FILES_ONLY",
    bool(unsloth_cfg.get("local_files_only", True)),
)

training = MODEL_CONFIG.setdefault("training", {})
if getattr(env_mod, "IS_KAGGLE", False):
    training["use_bf16"] = False
    training["use_fp16"] = True
