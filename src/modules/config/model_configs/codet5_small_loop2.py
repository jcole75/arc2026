"""Native CodeT5-small with decoder blocks 0 and 7 recurrently reused."""

from __future__ import annotations

import copy

from .codet5_small import MODEL_CONFIG as _BASE_MODEL_CONFIG
from .codet5_small import MODEL_PATH


MODEL_CONFIG = copy.deepcopy(_BASE_MODEL_CONFIG)
DEFAULT_ACTIVE = False
MODEL_CONFIG["general"]["looped_decoder"] = {
    "enabled": True,
    "source_layer_indices": [0, 7],
    "repeats": 4,
}
MODEL_CONFIG["general"]["use_unsloth"] = False
