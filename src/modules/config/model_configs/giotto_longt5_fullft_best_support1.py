from __future__ import annotations

import copy
import importlib

from . import giotto_longt5_fullft_smoke as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["learning_rate"] = 8e-4
training_cfg["weight_decay"] = 0.0
training_cfg["num_train_epochs"] = 2
training_cfg["train_batch_size"] = 2
training_cfg["gradient_accumulation_steps"] = 1
training_cfg["warmup_ratio"] = 0.0
training_cfg["lora"] = {"enabled": False}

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
giotto_cfg["oom_retries"] = 1

generation_cfg = giotto_cfg.setdefault("generation", {})
generation_cfg.update(
    {
        "num_views": 4,
        "beam_size": 3,
        "traversal": "row_by_row",
        "max_support_pairs": 1,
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
        "max_support_pairs": 1,
    }
)

scoring_cfg = giotto_cfg.setdefault("scoring", {})
scoring_cfg.update({"use_d4": True, "traversals": ["row_by_row"], "candidate_limit": 4})
