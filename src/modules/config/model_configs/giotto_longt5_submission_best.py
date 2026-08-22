from __future__ import annotations

import copy
import importlib

from . import giotto_longt5 as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

_env_bool = _base_module._env_bool
_env_int = _base_module._env_int
_env_str = _base_module._env_str
_env_str_list = _base_module._env_str_list

_IS_KAGGLE = bool(getattr(_base_module, "_IS_KAGGLE", False))
_RAW_TRAIN_BATCH_SIZE = _env_int("GIOTTO_TRAIN_BATCH_SIZE", 1 if _IS_KAGGLE else 2)
_MAX_TRAIN_BATCH_SIZE = _env_int("GIOTTO_MAX_TRAIN_BATCH_SIZE", 2 if _IS_KAGGLE else 0)
_TRAIN_BATCH_SIZE = (
    max(1, min(_RAW_TRAIN_BATCH_SIZE, _MAX_TRAIN_BATCH_SIZE))
    if _MAX_TRAIN_BATCH_SIZE > 0
    else max(1, _RAW_TRAIN_BATCH_SIZE)
)
_TRAIN_EPOCHS = _env_int("GIOTTO_TRAIN_EPOCHS", 2)
_GRADIENT_ACCUMULATION_STEPS = _env_int("GIOTTO_GRADIENT_ACCUMULATION_STEPS", 1)
_GRADIENT_CHECKPOINTING = _env_bool("GIOTTO_USE_GRADIENT_CHECKPOINTING", True)
_EVAL_BATCH_SIZE = _env_int("GIOTTO_EVAL_BATCH_SIZE", 4)
_USE_LORA = _env_bool("GIOTTO_USE_LORA", False)
_WORKER_PROCESSES = _env_int("GIOTTO_NUM_PROCS", _env_int("GIOTTO_WORKER_PROCESSES", 4))
_FORCE_SINGLE_WORKER = _env_bool("GIOTTO_FORCE_SINGLE_WORKER", False)
_DISABLE_TASK_SHARDING = _env_bool("GIOTTO_DISABLE_TASK_SHARDING", False)
_GROUP_ALL_TASKS = _env_bool("GIOTTO_GROUP_ALL_TASKS", False)
_RETURN_TOP_K = _env_int("GIOTTO_RETURN_TOP_K", 2)
_ADAPTIVE_ENABLED = _env_bool("GIOTTO_ADAPTIVE_ENABLED", False)
_GENERATION_NUM_VIEWS = _env_int("GIOTTO_GENERATION_NUM_VIEWS", 12)
_GENERATION_BEAM_SIZE = _env_int("GIOTTO_GENERATION_BEAM_SIZE", 5)
_GENERATION_TRAVERSAL = _env_str("GIOTTO_GENERATION_TRAVERSAL", "row_by_row")
_TTT_USE_ALL_D4 = _env_bool("GIOTTO_TTT_USE_ALL_D4", True)
_TTT_COLOR_PERMUTATIONS = _env_int("GIOTTO_TTT_COLOR_PERMUTATIONS", 2)
_TTT_DEMO_REORDERS = _env_int("GIOTTO_TTT_DEMO_REORDERS", 2)
_TTT_TRAVERSALS = _env_str_list("GIOTTO_TTT_TRAVERSALS", ["row_by_row"])
_TTT_MAX_ITEMS = _env_int("GIOTTO_TTT_MAX_ITEMS", 0)
_TTT_MAX_SUPPORT_PAIRS = _env_int("GIOTTO_TTT_MAX_SUPPORT_PAIRS", _env_int("GIOTTO_MAX_SUPPORT_PAIRS", 1))
_INFERENCE_MAX_SUPPORT_PAIRS = _env_int(
    "GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS",
    _env_int("GIOTTO_MAX_SUPPORT_PAIRS", 1),
)
_SCORING_USE_D4 = _env_bool("GIOTTO_SCORING_USE_D4", True)
_SCORING_TRAVERSALS = _env_str_list("GIOTTO_SCORING_TRAVERSALS", ["row_by_row"])
_SCORING_CANDIDATE_LIMIT = _env_int("GIOTTO_SCORING_CANDIDATE_LIMIT", 12)
_CANDIDATE_POOL_TOP_K = _env_int("GIOTTO_CANDIDATE_POOL_TOP_K", _SCORING_CANDIDATE_LIMIT)
_RERANK_POLICY = _env_str("GIOTTO_RERANK_POLICY", "score_first")

# Submission variant based on the best observed ARC 1.5 hard10 full-FT
# support1 recipe. The default submission profile spends the additional L4x4
# budget on a wider Giotto-style candidate pool: 12 augmented views x 5 beams,
# with the top 12 candidates rescored under D4 likelihood scoring.
general_cfg = MODEL_CONFIG.setdefault("general", {})
notes = general_cfg.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        f"Submission profile: {'LoRA' if _USE_LORA else 'fullFT'} "
        f"support{_TTT_MAX_SUPPORT_PAIRS}/{_INFERENCE_MAX_SUPPORT_PAIRS} "
        f"color{_TTT_COLOR_PERMUTATIONS}_e{_TRAIN_EPOCHS}_rbr "
        f"capped{_TTT_MAX_ITEMS or 'all'} "
        f"(all D4={_TTT_USE_ALL_D4}, {_TTT_COLOR_PERMUTATIONS} color permutations, "
        f"{_TTT_DEMO_REORDERS} demo reorders, {_TRAIN_EPOCHS} TTT epoch(s), "
        f"max {_TTT_MAX_ITEMS or 'all'} TTT items)."
    )

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg.update(
    {
        "learning_rate": 8e-4,
        "num_train_epochs": _TRAIN_EPOCHS,
        "gradient_accumulation_steps": _GRADIENT_ACCUMULATION_STEPS,
        "gradient_checkpointing": _GRADIENT_CHECKPOINTING,
        "train_batch_size": _TRAIN_BATCH_SIZE,
        "logging_steps": 5,
    }
)
lora_cfg = training_cfg.setdefault("lora", {})
lora_cfg.clear()
if _USE_LORA:
    lora_cfg.update(
        {
            "enabled": True,
            "r": 8,
            "alpha": 16,
            "dropout": 0.0,
            "bias": "none",
            "task_type": "seq2seq_lm",
            "target_modules": ["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
        }
    )
else:
    lora_cfg.update({"enabled": False})

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg.update(
    {
        "eval_batch_size": _EVAL_BATCH_SIZE,
        "num_beams": _GENERATION_BEAM_SIZE,
        "num_return_sequences": _GENERATION_BEAM_SIZE,
    }
)

giotto_cfg = inference_cfg.setdefault("giotto", {})
giotto_cfg.update(
    {
        "enabled": True,
        "force_single_worker": _FORCE_SINGLE_WORKER,
        "disable_task_sharding": _DISABLE_TASK_SHARDING,
        "worker_processes": _WORKER_PROCESSES,
        "group_all_tasks": _GROUP_ALL_TASKS,
        "return_top_k": _RETURN_TOP_K,
        "candidate_pool_top_k": _CANDIDATE_POOL_TOP_K,
        "rerank_policy": _RERANK_POLICY,
        "oom_retries": 2,
        "filtering_fallback_enabled": True,
        "ttt_train_epochs": _TRAIN_EPOCHS,
        "adaptive": {"enabled": _ADAPTIVE_ENABLED},
    }
)

generation_cfg = giotto_cfg.setdefault("generation", {})
generation_cfg.update(
    {
        "num_views": _GENERATION_NUM_VIEWS,
        "beam_size": _GENERATION_BEAM_SIZE,
        "traversal": _GENERATION_TRAVERSAL,
        "max_support_pairs": _INFERENCE_MAX_SUPPORT_PAIRS,
    }
)

ttt_cfg = giotto_cfg.setdefault("ttt", {})
ttt_cfg.update(
    {
        "use_all_d4": _TTT_USE_ALL_D4,
        "color_permutations": _TTT_COLOR_PERMUTATIONS,
        "demo_reorders": _TTT_DEMO_REORDERS,
        "traversals": _TTT_TRAVERSALS,
        "max_items": _TTT_MAX_ITEMS,
        "max_support_pairs": _TTT_MAX_SUPPORT_PAIRS,
    }
)

scoring_cfg = giotto_cfg.setdefault("scoring", {})
scoring_cfg.update(
    {
        "use_d4": _SCORING_USE_D4,
        "traversals": _SCORING_TRAVERSALS,
        "candidate_limit": _SCORING_CANDIDATE_LIMIT,
    }
)
