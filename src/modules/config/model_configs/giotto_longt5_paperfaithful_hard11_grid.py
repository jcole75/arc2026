from __future__ import annotations

import copy
import importlib

from . import giotto_longt5 as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

# Follow-up to the D4-only grokking probe. This grid keeps Giotto-style LoRA
# TTT but varies the adaptation-set variety directly: color permutations,
# demonstration reorders, item cap, and epoch count. Rows are intentionally
# zipped so we test coherent recipes rather than a large Cartesian product.
recipe_names = [
    "cap64_c2_r2_e8_v12_b5",
    "cap64_c2_r2_e20_v12_b5",
    "cap64_c2_r2_e35_v18_b10",
    "cap96_c3_r2_e16_v18_b5",
    "all_c2_r2_e8_v18_b5",
]

epochs = [8, 20, 35, 16, 8]
ttt_max_items = [64, 64, 64, 96, 0]
ttt_color_permutations = [2, 2, 2, 3, 2]
ttt_demo_reorders = [2, 2, 2, 2, 2]
generation_views = [12, 12, 18, 18, 18]
generation_beams = [5, 5, 10, 5, 5]
scoring_candidate_limits = [8, 8, 16, 12, 12]

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["learning_rate"] = 8e-4
training_cfg["weight_decay"] = 0.0
training_cfg["num_train_epochs"] = epochs
training_cfg["train_batch_size"] = 2
training_cfg["gradient_accumulation_steps"] = 1
training_cfg["gradient_checkpointing"] = True
training_cfg["logging_steps"] = 10
training_cfg["warmup_ratio"] = 0.0
lora_cfg = training_cfg.setdefault("lora", {})
lora_cfg.update({"enabled": True, "r": 8, "alpha": 16, "dropout": 0.0})

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["eval_batch_size"] = 1
inference_cfg["num_beams"] = generation_beams
inference_cfg["num_return_sequences"] = generation_beams

giotto_cfg = inference_cfg.setdefault("giotto", {})
giotto_cfg["adaptive"] = {"enabled": False}
giotto_cfg["ttt_train_epochs"] = epochs
giotto_cfg["group_all_tasks"] = False
giotto_cfg["force_single_worker"] = True
giotto_cfg["disable_task_sharding"] = True
giotto_cfg["return_top_k"] = 2
giotto_cfg["oom_retries"] = 3

generation_cfg = giotto_cfg.setdefault("generation", {})
generation_cfg.update(
    {
        "num_views": generation_views,
        "beam_size": generation_beams,
        "traversal": "row_by_row",
        "max_support_pairs": 0,
    }
)

ttt_cfg = giotto_cfg.setdefault("ttt", {})
ttt_cfg.update(
    {
        "use_all_d4": True,
        "color_permutations": ttt_color_permutations,
        "demo_reorders": ttt_demo_reorders,
        "traversals": ["row_by_row"],
        "max_items": ttt_max_items,
        "max_support_pairs": 0,
    }
)

scoring_cfg = giotto_cfg.setdefault("scoring", {})
scoring_cfg.update(
    {
        "use_d4": True,
        "traversals": ["row_by_row"],
        "candidate_limit": scoring_candidate_limits,
    }
)

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "Paper-faithful Giotto hard11 grid: zipped recipes over TTT variety "
        "(color permutations, demo reorders, cap) and repeated epochs."
    )

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.num_train_epochs",
        "inference.num_beams",
        "inference.num_return_sequences",
        "inference.giotto.ttt_train_epochs",
        "inference.giotto.generation.num_views",
        "inference.giotto.generation.beam_size",
        "inference.giotto.ttt.color_permutations",
        "inference.giotto.ttt.demo_reorders",
        "inference.giotto.ttt.max_items",
        "inference.giotto.scoring.candidate_limit",
    ]
]
