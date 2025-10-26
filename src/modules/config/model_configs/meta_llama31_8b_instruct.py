from __future__ import annotations

from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "causal_lm",
        "airv_enabled": True,
        "ttt_enabled": True,
        "max_length": 3000,
        "enable_token_filtering": True,
        "model_parallel": {
            "enabled": False,
            "device_map": "auto",
            "allow_multi_process": False,
        },
        "prompt_settings": {
            "general_prefix": "",
            "refine_prefix": "",
        },
    },
    "training": {
        "self_ensemble_count": 1,
        "task_group_size": None,
        "model_averaging": False,
        "learning_rate": 3e-5,
        "weight_decay": 0.01,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "use_bf16": True,
        "train_batch_size": 6,
        "lora": {
            "enabled": False,
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "causal_lm",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "modules_to_save": ["lm_head"],
        },
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else 50000,
        "logging_steps": 5,
        "warmup_ratio": 0.1,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.001,
        "power_sampling": {
            "enabled": False,
            "targets": ["ttt", "inference"],
            "power": 1.1,
            "burn_in": 64,
            "seed": None,
            "min_weight": 1e-3,
        },
        "use_swp": False,
        "swp_scale": 0.0,
        "swp_step_interval": 1,
        "swp_apply_at_start": False,
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else 5000,
        "eval_batch_size": 40,
        "num_beams": 1,
        "num_return_sequences": 1,
        "top_k": 20,
        "top_p": 0.9,
        "temperature": 0.8,
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": True,
        "use_diverse_beam_search": False,
        "oom_reduction_factor": 0.5,
        "min_batch_size": 1,
        "max_oom_retries": 3,
    },
    "ensembling": {
        "enable_self_ensemble": True,
        "enable_model_ensemble": True,
        "enable_run_tracking": True,
        "iterative_ensemble_mode": False,
        "airv_last_cycle_only": False,
    },
}
