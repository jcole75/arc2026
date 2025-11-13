from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


MODEL_PATH =  "/home/ubuntu/jack-arc/outputs/arc-llama3.2-3b-full-sft" #/checkpoint-12500" #/checkpoint-122000 #"model_fine_tuned"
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
        # "attn_implementation": "flash_attention_2",  # Alternative attention kernels disabled
        "prompt_settings": {
            "general_prefix": "",
            "refine_prefix": "",
        },
        "tokenizer_dropout": {
            "train": {"enabled": True, "rate": 0.2, "apply_to_labels": False},
            "inference": {"enabled": False, "rate": 0.1},
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "model_averaging": False,
        "learning_rate": 2e-5, #6e-5+ no good 1e-5 decent
        # "mini_lr_grid": {
        #     "enabled": True,
        #     "num_trials": 5,
        #     "min": 2e-6,
        #     "max": 1e-3,
        #     "spacing": "log",
        #     "metric": ["loss_train_min", "loss_train_final"],
        #     "ttt_items": 1000,
        #     "max_steps": 3,
        #     "interpolation": "quadratic",
        #     "interpolation_verify": True,
        #     "interpolation_min_rel_distance": 0.05,
        #     "finalize_full_run": True,
        # },           
        "weight_decay": 0.0,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": True,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 8 if not env_mod.USE_FLAX else 3, # 10 when not using gpu for tokenizing
        # Added optional fine-tuning control (present in small model as trainable_layer_patterns)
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
        "encoder_layer_numbers_for_training": "all",
        "decoder_layer_numbers_for_training": "all",
        "target_total_ttt_items": [5000, 10000, 15000], #env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": 10,
        "warmup_ratio": 0.1,
        "dataloader_num_workers": 0,  # Set to 0 to avoid SIGBUS in multi-GPU training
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
        "focal_gamma_start": 1.0,
        "focal_gamma_end": 5.0,
        # Pretraining controls (added for parity)
        "pretrain_file": None,
        "pretrain_dir": os.environ.get("PRETRAINING_DATA_DIR"),
        "pretraining_examples": env_mod.PRETRAINING_EXAMPLES_OVERRIDE,
        "pretraining_steps": env_mod.PRETRAINING_STEPS_OVERRIDE,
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
        "gradient_noise_scale": 0.001,
        "use_swp": False,
        "swp_scale": 0.0,
        "swp_step_interval": 1,
        "refine": {
            "enabled": False,
            "mode": "uncertainty_guided",
            "train_prob": 0.10,  # fraction of TTT rows converted to refine pairs
            "iterative_steps": 4,  # refine passes at inference
            "mask_frac_start": 0.70,  # corruption fraction schedule (start)
            "mask_frac_end": 0.10,  # ...end
            "mask_mode": "random_uniform",  # corruption schedule sampler
            "arc_only": True,  # only build refine rows for ARC prompts
            "add_confidence_masks": True,  # reserved flag; Mode-A only
            # Independent prompt masking
            "prompt_mask_enable": True,
            "prompt_mask_frac_start": 0.15,
            "prompt_mask_frac_end": 0.05,
            "prompt_mask_mode": "random_uniform",
            "prompt_mask_guard_digits": True,
            "prompt_mask_marker_guard": r"^(solve:|train|test|input\d+|output\d+|tinput\d+|toutput\d+|[.,])$",
            "uncertainty": {
                "train_mask_frac": 0.18,
                "windows": (5, 4, 3, 2, 1),
            },
        },
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "eval_batch_size": 60 if not env_mod.USE_FLAX else 4,
        "num_beams": 1,
        "num_return_sequences": 1,
        "top_k": 50,
        "top_p": 0.95,
        "temperature": 0.0,
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": True,
        "preview_interval_batches": 1,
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
                "enabled": False,  # allow inference-time refine (overrides training.refine if desired)
                "mode": "uncertainty_guided",
                "iterative_steps": 4,
                "stop_if_stable_for": 2,
                "uncertainty": {
                    "percentile": 10.0,
                    "windows": (5, 4, 3, 2, 1),
                    "max_mask_frac": 0.18,
                    "trimmed": 1,
                    "candidates_per_prompt": 1,
                    "temperature": 0.0,
                    "max_new_tokens": 128,
                },
            },
            "after_vote": {
                "enabled": False,
                "model_path": None,  # override refine model; defaults to first in MODEL_PATHS or RELOAD_PATH
                "top_k": 1,  # number of top-voted unique predictions to refine per task
                "iterative_steps": 4,  # refine passes for this phase (override)
                "apply_masking": True,  # mask drafts before refining
                "mask_frac_start": 0.70,  # corruption schedule start
                "mask_frac_end": 0.40,  # corruption schedule end
                "add_confidence_masks": False,  # reserved flag; not used yet
                "stop_if_stable_for": 2,
                # optional overrides for generation during refine
                "temperature": None,
                "num_beams": None,
                "top_p": None,
                "top_k_sampling": None,
                "mode": "uncertainty_guided",
                "uncertainty": {
                    "percentile": 10.0,
                    "windows": (5, 4, 3, 2, 1),
                    "max_mask_frac": 0.18,
                    "trimmed": 1,
                    "candidates_per_prompt": 1,
                    "temperature": 0.0,
                    "max_new_tokens": 128,
                },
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
