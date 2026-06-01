from __future__ import annotations

import copy
import importlib

from . import giotto_longt5_fullft_best_support1 as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

giotto_cfg = MODEL_CONFIG.setdefault("inference", {}).setdefault("giotto", {})
giotto_cfg["group_all_tasks"] = True
giotto_cfg["force_single_worker"] = True
giotto_cfg["disable_task_sharding"] = True

giotto_cfg.setdefault("generation", {})["max_support_pairs"] = 1
giotto_cfg.setdefault("ttt", {})["max_support_pairs"] = 1
