from __future__ import annotations

import copy
import importlib

from . import giotto_longt5 as _base_module


_base_module = importlib.reload(_base_module)
BASE_MODEL_PATH = _base_module.MODEL_PATH
BASE_DEFAULT_ACTIVE = _base_module.DEFAULT_ACTIVE
BASE_MODEL_CONFIG = _base_module.MODEL_CONFIG


MODEL_PATH = BASE_MODEL_PATH
DEFAULT_ACTIVE = BASE_DEFAULT_ACTIVE

MODEL_CONFIG = copy.deepcopy(BASE_MODEL_CONFIG)

inference_cfg = MODEL_CONFIG.get("inference", {})
giotto_cfg = inference_cfg.get("giotto") if isinstance(inference_cfg, dict) else None
if isinstance(giotto_cfg, dict):
    giotto_cfg["filtering_fallback_enabled"] = [False, True]
    scoring_cfg = giotto_cfg.get("scoring")
    if isinstance(scoring_cfg, dict):
        scoring_cfg["candidate_limit"] = [0, 4]
        scoring_cfg["traversals"] = [
            ("row_by_row",),
            ("row_by_row", "snake"),
        ]
