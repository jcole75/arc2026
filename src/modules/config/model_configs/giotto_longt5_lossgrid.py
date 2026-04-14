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

training_cfg = MODEL_CONFIG.get("training", {})
if isinstance(training_cfg, dict):
    training_cfg["loss_variant"] = ["standard", "focal"]
    training_cfg["label_smoothing"] = [0.0, 0.0]
    training_cfg["focal_gamma"] = [2.0, 1.5]
    training_cfg["focal_alpha"] = [0.25, 0.5]
    training_cfg["focal_gamma_scaling_enabled"] = [False, True]
    training_cfg["focal_gamma_start"] = [2.0, 1.0]
    training_cfg["focal_gamma_end"] = [2.0, 10.0]
    training_cfg["eos_weight"] = [1.0, 1.2]
    training_cfg["position_weight_scheme"] = ["none", "exp"]
    training_cfg["position_weight_max"] = [1.0, 1.0]
    training_cfg["_grid_zip_groups"] = [
        [
            "loss_variant",
            "label_smoothing",
            "focal_gamma",
            "focal_alpha",
            "focal_gamma_scaling_enabled",
            "focal_gamma_start",
            "focal_gamma_end",
            "eos_weight",
            "position_weight_scheme",
            "position_weight_max",
        ]
    ]
