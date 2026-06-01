from __future__ import annotations

import copy
from typing import Any

from . import giotto_longt5 as _base


MODEL_PATH = _base.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = copy.deepcopy(_base.MODEL_CONFIG)

MODEL_CONFIG.setdefault("training", {})["num_train_epochs"] = 1

giotto_cfg = MODEL_CONFIG.setdefault("inference", {}).setdefault("giotto", {})
giotto_cfg["ttt_train_epochs"] = 1
giotto_cfg.setdefault("adaptive", {})["enabled"] = False

ttt_cfg = giotto_cfg.setdefault("ttt", {})
ttt_cfg["max_items"] = [1, 2, 5, 10, 20, 40, 80, 0]

notes = MODEL_CONFIG.setdefault("general", {}).setdefault("notes", [])
if isinstance(notes, list):
    notes.append("Implicit-grid variant for sweeping the Giotto TTT item cap on small validation slices.")
