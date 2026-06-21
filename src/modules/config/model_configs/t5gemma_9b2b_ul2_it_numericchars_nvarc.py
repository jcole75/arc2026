from __future__ import annotations

import copy
import os
from typing import Any


_DEFAULT_9B2B_PATH = "/media/jcole75/8T/arc2026-models/t5gemma/t5gemma-9b-2b-ul2-it-numericchars"


def _alias_9b2b_env_to_1b() -> None:
    for key, value in list(os.environ.items()):
        if not key.startswith("T5GEMMA_9B2B_"):
            continue
        suffix = key.removeprefix("T5GEMMA_9B2B_")
        os.environ.setdefault(f"T5GEMMA2_1B_{suffix}", value)
    if "T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH" in os.environ:
        os.environ.setdefault(
            "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH",
            os.environ["T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH"],
        )
    else:
        os.environ.setdefault("T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH", _DEFAULT_9B2B_PATH)


_alias_9b2b_env_to_1b()

from .t5gemma2_1b_numericchars_nvarc import MODEL_CONFIG as _BASE_MODEL_CONFIG  # noqa: E402


MODEL_PATH = os.environ.get("T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH") or os.environ.get(
    "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH",
    _DEFAULT_9B2B_PATH,
)
DEFAULT_ACTIVE = False
MODEL_CONFIG: dict[str, Any] = copy.deepcopy(_BASE_MODEL_CONFIG)
MODEL_CONFIG["general"]["model_variant"] = "t5gemma_9b2b_ul2_it_numericchars"
MODEL_CONFIG["training"]["pretraining_subdir"] = os.environ.get(
    "T5GEMMA_9B2B_NVARC_PRETRAIN_SUBDIR",
    os.environ.get(
        "T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR",
        "t5gemma_9b2b_ul2_it_numericchars_nvarc_pretrain1k",
    ),
)
