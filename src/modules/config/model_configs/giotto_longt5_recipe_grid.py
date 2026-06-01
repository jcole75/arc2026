from __future__ import annotations

import copy
import importlib

from . import giotto_longt5 as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

# Zipped recipe grid for focused Giotto TTT tuning. Each list entry at the same
# index is one experimental recipe; `_grid_zip_groups` prevents a full cross
# product. Recipe intent:
# 0  baseline: 128 distinct TTT examples, 1 epoch
# 1  baseline with 2 epochs
# 2  baseline with 4 epochs
# 3  baseline with 8 epochs
# 4  256 distinct examples via more color permutations
# 5  256 distinct examples via more demo reorders
# 6  256 distinct examples via adding snake traversal
# 7  color-256 with 2 epochs
# 8  traversal-256 with 2 epochs
# 9  512 distinct examples via colors x reorders
# 10 lower LR at 128 x 2 epochs
# 11 higher LR at 128 x 2 epochs
# 12 higher LoRA rank at 128 x 2 epochs

epochs = [1, 2, 4, 8, 1, 1, 1, 2, 2, 1, 2, 2, 2]
learning_rates = [
    8e-4,
    8e-4,
    8e-4,
    8e-4,
    8e-4,
    8e-4,
    8e-4,
    8e-4,
    8e-4,
    8e-4,
    4e-4,
    1.2e-3,
    8e-4,
]
lora_r = [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 16]
lora_alpha = [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 32]
color_permutations = [2, 2, 2, 2, 4, 2, 2, 4, 2, 4, 2, 2, 2]
demo_reorders = [2, 2, 2, 2, 2, 4, 2, 2, 2, 4, 2, 2, 2]
ttt_traversals = [
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row", "snake"),
    ("row_by_row",),
    ("row_by_row", "snake"),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
]

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["learning_rate"] = learning_rates
lora_cfg = training_cfg.setdefault("lora", {})
lora_cfg["r"] = lora_r
lora_cfg["alpha"] = lora_alpha

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
giotto_cfg = inference_cfg.setdefault("giotto", {})
giotto_cfg["ttt_train_epochs"] = epochs
giotto_cfg["adaptive"] = {"enabled": False}
ttt_cfg = giotto_cfg.setdefault("ttt", {})
ttt_cfg["use_all_d4"] = True
ttt_cfg["color_permutations"] = color_permutations
ttt_cfg["demo_reorders"] = demo_reorders
ttt_cfg["traversals"] = ttt_traversals
ttt_cfg["max_items"] = 0

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.learning_rate",
        "training.lora.r",
        "training.lora.alpha",
        "inference.giotto.ttt_train_epochs",
        "inference.giotto.ttt.color_permutations",
        "inference.giotto.ttt.demo_reorders",
        "inference.giotto.ttt.traversals",
    ]
]
