from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)

MODEL_PATH = '/kaggle/input/lt5-xl-mod'
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": True,
        "ttt_enabled": True,
        "max_input_length": 2400,
        "max_target_length": 500,
        "max_generation_length": 500,
        "enable_token_filtering": True,
        "tokenizer_dropout": {
            "train": {"enabled": True, "rate": 0.2, "apply_to_labels": False},
            "inference": {"enabled": True, "rate": 0.1},
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "model_averaging": False,
        "learning_rate": 3e-5, #5e-5, # for lora 1e-3,
        "mini_lr_grid": {
            "enabled": False,
            "num_trials": 5,
            "min": 2e-6,
            "max": 5e-4,
            "spacing": "log",
            "metric": ["loss_train_min", "loss_train_final"],
            "ttt_items": 800,
            "max_steps": 10,
            "interpolation": "quadratic",
            "interpolation_verify": True,
            "interpolation_min_rel_distance": 0.05,
            "finalize_full_run": True,
        },
        "weight_decay": 0.0,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 3 if not env_mod.USE_FLAX else 3, # 3 for lora
        # Added optional fine-tuning control (present in small model as trainable_layer_patterns)
        "trainable_layer_patterns": None,
        "lora": {
            "enabled": True,
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "seq2seq_lm",
            "target_modules": ["q", "v"],
            "modules_to_save": ["lm_head"],
        },
        "encoder_layer_numbers_for_training": "all",
        "decoder_layer_numbers_for_training": "all",
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else 70000,
        "logging_steps": 10,
        "warmup_ratio": 0.0,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        "label_smoothing": 0.0,
        # Use a single value here to satisfy training_worker argparse choices
        "loss_variant": "focal",  # 'standard' | 'focal'
        "focal_gamma": 1.5,
        "focal_alpha": 0.2,
        "eos_weight": 1.2,
        "position_weight_scheme": "exp",  # 'none' | 'linear' | 'exp'
        "position_weight_max": 1.0,
        "focal_gamma_scaling_enabled": True,
        "focal_gamma_start": 1,
        "focal_gamma_end": 10.0, # 1,10 for start end are best
        # Pretraining controls (added for parity)
        "pretrain_file": None,
        "pretrain_dir": os.environ.get("PRETRAINING_DATA_DIR"),
        "pretraining_examples": env_mod.PRETRAINING_EXAMPLES_OVERRIDE,
        "pretraining_steps": env_mod.PRETRAINING_STEPS_OVERRIDE,
        # "pretraining_objective": "ul2",
        # "pretraining_objective_settings": {
        #     "mixture": {
        #         "r": {"weight": 0.5, "noise_density": 0.15, "mean_span_length": 3.0},
        #         "x": {"weight": 0.25, "noise_density": 0.5, "mean_span_length": 10.0},
        #         "s": {"weight": 0.25, "min_prefix_ratio": 0.20, "max_prefix_ratio": 0.80},
        #     }
        # },
        "rearc_pretraining": {
            "enabled": False,
            "exclude": ["ARC-2 eval"],
            "shuffle": True,
            "use_generators": True,
            "augment": True,
            "seed": None,
        },
        "power_sampling": {
            "enabled": False,
            "targets": ["ttt", "inference"],
            "power": 1.15,
            "burn_in": 64,
            "seed": None,
            "min_weight": 1e-3,
        },
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.1,
        "use_swp": False,
        "swp_scale": 0.05,
        "swp_step_interval": 1,
        "swp_apply_at_start": True,
        "refine": {
            "enabled": False,
            "mode": "span_corruption",
            "train_prob": 0.20,  # fraction of TTT rows converted to refine pairs
            "iterative_steps": 1,
            "mask_frac_start": 0.60,
            "mask_frac_end": 0.60,
            "mean_span_len": 1,
            "retry_p_factor": 0.95,
            "retry_p_floor": 0.08,
            "protect_header": True,
            "answer_only": True,
            "place_tag_after_prefix": True,
            "use_time_tag": True,
        },
        "early_stopping": {
            "enabled": False,
            "accuracy_pct_target": 99.0,
        },
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "eval_batch_size": 6 if not env_mod.USE_FLAX else 9,
        "num_beams": 4,
        "num_return_sequences": 4,
        "top_k": 50,
        "top_p": 0.95,
        "temperature": 0.0,
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": True,
        "preview_interval_batches": 5,
        "preview_max_samples": 1,
        "preview_show_terminal_grid": True,
        "preview_snippet_chars": 160,
        "use_diverse_beam_search": False,
        "diverse_num_groups": 2,
        "diverse_penalty": 0.6,
        "oom_reduction_factor": 0.2,
        "min_batch_size": 1,
        "max_oom_retries": 5,
        "refine": {
            "during": {
                "enabled": False,  # enable inference-time span-corruption refinement
                "iterative_steps": 1,
                "mask_frac_start": 0.60,
                "mask_frac_end": 0.60,
                "mean_span_len": 1,
                "retry_p_factor": 0.95,
                "retry_p_floor": 0.08,
                "top_k": 1,
                "batch_size": 4,
                "debug": True,
            },
            "after_vote": {
                "enabled": False,
                "model_path": None,  # override refine model; defaults to first in MODEL_PATHS or RELOAD_PATH
                "top_k": 2,
                "iterative_steps": 8,
                "mask_frac_start": 0.60,
                "mask_frac_end": 0.40,
                "mean_span_len": 1,
                "retry_p_factor": 0.5,
                "retry_p_floor": 0.08,
                "batch_size": 16,
                "temperature": 0.0,
                "num_beams": 1,
                "top_p": None,
                "replace_original": True,
                "debug": True,
            },
        },
    },
    "ensembling": {
        "enable_self_ensemble": True,
        "enable_model_ensemble": True,
        "enable_run_tracking": True,
        "iterative_ensemble_mode": False,
        "airv_last_cycle_only": False,
    },
}
