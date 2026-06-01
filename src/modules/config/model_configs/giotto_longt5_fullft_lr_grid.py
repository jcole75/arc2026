from __future__ import annotations

import copy
import importlib

from . import giotto_longt5_fullft_smoke as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["learning_rate"] = [3e-6, 8e-6, 1.5e-5, 3e-5, 8e-5]
training_cfg["weight_decay"] = [0.0, 0.01]
training_cfg["num_train_epochs"] = [1, 2]
training_cfg["train_batch_size"] = 1
training_cfg["gradient_accumulation_steps"] = 1
training_cfg["warmup_ratio"] = 0.0
training_cfg["lora"] = {"enabled": False}

giotto_cfg = MODEL_CONFIG.setdefault("inference", {}).setdefault("giotto", {})
giotto_cfg["ttt_train_epochs"] = [1, 2]
giotto_cfg.setdefault("generation", {})["max_support_pairs"] = 1
giotto_cfg.setdefault("ttt", {})["max_support_pairs"] = 1

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.num_train_epochs",
        "inference.giotto.ttt_train_epochs",
    ]
]
