"""Native CodeT5-small with early, middle, and late decoder blocks looped."""

from __future__ import annotations

import copy

from .codet5_small import MODEL_CONFIG as _BASE_MODEL_CONFIG
from .codet5_small import MODEL_PATH


MODEL_CONFIG = copy.deepcopy(_BASE_MODEL_CONFIG)
DEFAULT_ACTIVE = False
MODEL_CONFIG["general"]["looped_decoder"] = {
    "enabled": True,
    "source_layer_indices": [0, 3, 7],
    "repeats": 3,
}
MODEL_CONFIG["general"]["use_unsloth"] = False
