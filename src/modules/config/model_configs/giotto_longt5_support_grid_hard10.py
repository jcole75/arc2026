from __future__ import annotations

import copy
import importlib

from . import giotto_longt5 as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

support_caps = [1, 2]

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["learning_rate"] = 8e-4
training_cfg["num_train_epochs"] = 2
training_cfg["train_batch_size"] = 2
training_cfg["gradient_accumulation_steps"] = 1
training_cfg["gradient_checkpointing"] = True
training_cfg["logging_steps"] = 5
lora_cfg = training_cfg.setdefault("lora", {})
lora_cfg.update({"enabled": True, "r": 8, "alpha": 16, "dropout": 0.0})

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["eval_batch_size"] = 2
inference_cfg["num_beams"] = 3
inference_cfg["num_return_sequences"] = 3

giotto_cfg = inference_cfg.setdefault("giotto", {})
giotto_cfg["adaptive"] = {"enabled": False}
giotto_cfg["ttt_train_epochs"] = 2
giotto_cfg["group_all_tasks"] = False
giotto_cfg["force_single_worker"] = True
giotto_cfg["disable_task_sharding"] = True
giotto_cfg["return_top_k"] = 2
giotto_cfg["oom_retries"] = 2

generation_cfg = giotto_cfg.setdefault("generation", {})
generation_cfg.update(
    {
        "num_views": 4,
        "beam_size": 3,
        "traversal": "row_by_row",
        "max_support_pairs": support_caps,
    }
)

ttt_cfg = giotto_cfg.setdefault("ttt", {})
ttt_cfg.update(
    {
        "use_all_d4": True,
        "color_permutations": 2,
        "demo_reorders": 2,
        "traversals": ["row_by_row"],
        "max_items": 0,
        "max_support_pairs": support_caps,
    }
)

scoring_cfg = giotto_cfg.setdefault("scoring", {})
scoring_cfg.update({"use_d4": True, "traversals": ["row_by_row"], "candidate_limit": 4})

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "inference.giotto.ttt.max_support_pairs",
        "inference.giotto.generation.max_support_pairs",
    ]
]
