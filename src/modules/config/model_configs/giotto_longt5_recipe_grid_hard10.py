from __future__ import annotations

import copy
import importlib

from . import giotto_longt5 as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

# Focused 10-task Giotto grid. The 5-task smoke run saturated at 4/5 for the
# multi-epoch baseline, so this grid drops the expensive 4/8 epoch rows and
# spends the budget on distinct TTT recipes plus a small snake-inference check.
#
# Distinct examples, before epochs:
# - base rows: 4 train pairs * 8 D4 * 2 colors * 2 demo reorders = 128
# - color4 rows: 256
# - demo4 rows: 256
# - traversal2 rows: 256
# - color4_demo4 rows: 512
recipe_names = [
    "base_e1_rbr",
    "base_e2_rbr",
    "color4_e1_rbr",
    "demo4_e1_rbr",
    "traversal2_e1_rbr",
    "color4_demo4_e1_rbr",
    "color4_e2_rbr",
    "traversal2_e2_rbr",
    "base_e2_lr4e4_rbr",
    "base_e2_lr12e4_rbr",
    "base_e2_r16_rbr",
    "base_e2_snakeinf",
    "color4_e1_snakeinf",
    "traversal2_e1_snakeinf",
]

epochs = [1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1]
learning_rates = [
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
    8e-4,
    8e-4,
    8e-4,
]
lora_r = [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 16, 8, 8, 8]
lora_alpha = [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 32, 16, 16, 16]
color_permutations = [2, 2, 4, 2, 2, 4, 4, 2, 2, 2, 2, 2, 4, 2]
demo_reorders = [2, 2, 2, 4, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2]
ttt_traversals = [
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row", "snake"),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row", "snake"),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row",),
    ("row_by_row", "snake"),
]
generation_traversals = [
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "row_by_row",
    "snake",
    "snake",
    "snake",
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
generation_cfg = giotto_cfg.setdefault("generation", {})
generation_cfg["traversal"] = generation_traversals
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
        "inference.giotto.generation.traversal",
    ]
]
