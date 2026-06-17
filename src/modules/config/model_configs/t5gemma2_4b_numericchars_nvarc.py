from __future__ import annotations

import copy
import os
from typing import Any


_DEFAULT_4B_PATH = "/media/jcole75/8T/arc2026-models/t5gemma2/t5gemma-2-4b-4b-numericchars-dropvision"


def _alias_4b_env_to_1b() -> None:
    for key, value in list(os.environ.items()):
        if not key.startswith("T5GEMMA2_4B_"):
            continue
        suffix = key.removeprefix("T5GEMMA2_4B_")
        alias = f"T5GEMMA2_1B_{suffix}"
        os.environ.setdefault(alias, value)
    if "T5GEMMA2_4B_NUMERICCHARS_MODEL_PATH" in os.environ:
        os.environ.setdefault(
            "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH",
            os.environ["T5GEMMA2_4B_NUMERICCHARS_MODEL_PATH"],
        )
    else:
        os.environ.setdefault("T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH", _DEFAULT_4B_PATH)


_alias_4b_env_to_1b()

from .t5gemma2_1b_numericchars_nvarc import MODEL_CONFIG as _BASE_MODEL_CONFIG  # noqa: E402


MODEL_PATH = os.environ.get("T5GEMMA2_4B_NUMERICCHARS_MODEL_PATH") or os.environ.get(
    "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH",
    _DEFAULT_4B_PATH,
)
DEFAULT_ACTIVE = False
MODEL_CONFIG: dict[str, Any] = copy.deepcopy(_BASE_MODEL_CONFIG)
MODEL_CONFIG["general"]["model_variant"] = "t5gemma2_4b_4b_numericchars_dropvision"
MODEL_CONFIG["training"]["pretraining_subdir"] = os.environ.get(
    "T5GEMMA2_4B_NVARC_PRETRAIN_SUBDIR",
    os.environ.get(
        "T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR",
        "t5gemma2_4b_4b_numericchars_nvarc_pretrain1k",
    ),
)
