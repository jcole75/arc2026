from __future__ import annotations

import copy
import importlib

from . import giotto_longt5_fullft_smoke as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["learning_rate"] = [8e-5, 1.5e-4, 3e-4, 8e-4, 1.2e-3]
training_cfg["weight_decay"] = 0.0
training_cfg["num_train_epochs"] = 2
training_cfg["train_batch_size"] = 2
training_cfg["gradient_accumulation_steps"] = 1
training_cfg["warmup_ratio"] = 0.0
training_cfg["lora"] = {"enabled": False}

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["eval_batch_size"] = 2

giotto_cfg = inference_cfg.setdefault("giotto", {})
giotto_cfg["ttt_train_epochs"] = 2
giotto_cfg.setdefault("generation", {})["max_support_pairs"] = 1
giotto_cfg.setdefault("ttt", {})["max_support_pairs"] = 1
