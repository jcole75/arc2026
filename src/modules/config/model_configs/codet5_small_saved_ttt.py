from __future__ import annotations

import copy
import os

from .codet5_small import MODEL_CONFIG as _CODET5_SMALL_MODEL_CONFIG


MODEL_PATH = os.environ.get("CODET5_SAVED_TTT_MODEL_PATH", "/home/jcole75/arc2026/model_fine_tuned")
DEFAULT_ACTIVE = True
MODEL_CONFIG = copy.deepcopy(_CODET5_SMALL_MODEL_CONFIG)
