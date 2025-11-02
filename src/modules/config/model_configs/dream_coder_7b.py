from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


MODEL_PATH = "/home/ubuntu/jack-arc/isaiah_diffusion" #"Dream-org/Dream-Coder-v0-Instruct-7B"
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "dream_enabled": True,
        "model_type": "causal_lm",
        "airv_enabled": True,
        "ttt_enabled": True,
        "max_length": 2800,
        "prompt_format": "arc_diffusion",
        "output_label": "",
        "enable_token_filtering": False,
        "tokenizer_dropout": {
            "train": {"enabled": False, "rate": 0.0, "apply_to_labels": False},
            "inference": {"enabled": False, "rate": 0.0},
        },
        "bitsandbytes": {
            "enabled": False,
            "allow_training": False,
        },
        "notes": [
            "Dream diffusion LM (Dream-Coder 7B Instruct).",
            "Diffusion-style training/inference uses Dream tokenizer mask token <|mask|>.",
        ],
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "model_averaging": False,
        "learning_rate": 3e-5,
        "weight_decay": 0.01,
        "num_train_epochs": 1.0,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": False,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 1 if not env_mod.USE_FLAX else 12,
        "per_device_eval_batch_size": 2,
        "trainable_layer_patterns": None,
        "lora": {
            "enabled": True,
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "causal_lm",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "modules_to_save": ["lm_head"],
        },
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": 10,
        "warmup_ratio": 0.1,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        "label_smoothing": 0.0,
        "loss_variant": "standard",
        "focal_gamma": 2.0,
        "focal_alpha": 0.25,
        "eos_weight": 1.0,
        "position_weight_scheme": "none",
        "position_weight_max": 1.0,
        "pretrain_file": None,
        "pretrain_dir": os.environ.get("PRETRAINING_DATA_DIR"),
        "pretraining_examples": env_mod.PRETRAINING_EXAMPLES_OVERRIDE,
        "pretraining_steps": env_mod.PRETRAINING_STEPS_OVERRIDE,
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.0001,
        "use_swp": False,
        "dream": {
            "token_reweighting": False,
            "alpha": 0.25,
            "gamma": 2.0,
            "time_reweighting": "original",
            "cart_p": 0.1,
            "t_min": 0.0,
            "t_max": 1.0,
            "treat_eos_as_one": True,
        },
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "eval_batch_size": 32,
        "num_beams": 1,
        "num_return_sequences": 1,
        "top_k": None,
        "top_p": 0.9,
        "temperature": 0.6,
        "max_generation_length": 512,
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": True,
        "preview_interval_batches": 1,
        "preview_max_samples": 1,
        "preview_show_terminal_grid": True,
        "preview_snippet_chars": 160,
        "generation_mode": "diffusion",
        "diffusion_steps": 5,
        "diffusion_eps": 1e-3,
        "diffusion_alg": "origin",
        "diffusion_alg_temp": None,
    },
}
