from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


MODEL_PATH = '/kaggle/input/codet5_small'
DEFAULT_ACTIVE = True

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": True,
        "ttt_enabled": True,
        "max_input_length": 3200,
        "max_target_length": 800,
        "max_generation_length": 800,
        "enable_token_filtering": True,  # Enable token filtering completely for this model
        "graph_constraints": {
            "rule": {
                "enabled": True,
                "enforce_header": True,
            },
            "neural": {
                "enabled": [True, False],
                "train_during_ttt": True,
                "min_confidence": 0.55,
                "apply_after_length": 48,
                "checkpoint_name": "graph_nn_decoder.pt",
                "prompt_embed_batch_size": 200,
                "prompt_embed_device": "cuda",
                "ttt": {
                    "max_epochs": 2,
                    "learning_rate": 5e-4,
                    "batch_size": 500,
                    "min_examples": 256,
                        "max_examples": 4096,
                        "negatives_per_positive": 2,
                    },
            },
        },
        "tokenizer_dropout": {
            "train": {
                "enabled": True,
                "rate": 0.2,
                "apply_to_labels": False,  # If True, labels are tokenized with same dropout as inputs
            },
            "inference": {
                "enabled": True,
                "rate": 0.1,
            },
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "model_averaging": False,  # Disabled because TTT is disabled (nothing to average)
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": False,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 4 if not env_mod.USE_FLAX else 12, # 5 for lora 3 for full fine-tuning
        "mini_lr_grid": {
            "enabled": False,
            "metric": ["loss_train_min", "loss_train_final"],
            "num_trials": 0,
            "min": 2e-5,
            "max": 8e-5,
            "spacing": "log",
            "ttt_items": 512,
            "max_steps": 200,
            "interpolation": None,
            "interpolation_verify": True,
            "interpolation_min_rel_distance": 0.05,
        },
        "trainable_layer_patterns": None,
        "lora": {
            # '_grid_zip_groups': [['r', 'alpha']],
            "enabled": False,
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "seq2seq_lm",
            "target_modules": ["q", "v"],
            "modules_to_save": ["lm_head"],
        },
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": 10,
        "warmup_ratio": 0.1,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        # Loss settings: keep defaults; enable variants via model config or env
        "label_smoothing": 0.0,
        # Use a single value here to satisfy training_worker argparse choices
        "loss_variant": "standard",  # 'standard' | 'focal'
        "focal_gamma": 2.0,
        "focal_alpha": 0.25,
        "eos_weight": 1.0,
        "position_weight_scheme": "none",  # 'none' | 'linear' | 'exp'
        "position_weight_max": 1.0,
        # Pretraining controls:
        # - Use single file or a directory (directory takes precedence if set)
        # - Optionally cap steps via pretraining_steps (HF max_steps)
        "pretrain_file": None,  # Example: './data/pretrain_smoke.csv'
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
        "gradient_noise_scale": 0.00001,
        "use_swp": False,
        "swp_scale": 0.1,
        "swp_step_interval": 30,
        "swp_apply_at_start": True,
        # "use_swp": [True, False],
        # "swp_scale": [0.1, 0.5, 1.0],
        # "swp_step_interval": [1,5, 10],
        # Refine training configuration
        "refine": {
            "enabled": False,
            "mode": "span_corruption",
            "train_prob": 0.20,  # fraction of TTT rows converted to refine pairs
            "iterative_steps": 8,
            "mask_frac_start": 0.60,
            "mask_frac_end": 0.60,
            "mean_span_len": 1,
            "retry_p_factor": 0.5,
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
        "eval_batch_size": 25,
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
        # Diverse beam search settings
        "use_diverse_beam_search": False,  # Disabled for this model (num_beams=1)
        "diverse_num_groups": 2,
        "diverse_penalty": 0.6,
        # GPU OOM handling settings
        "oom_reduction_factor": 0.2,  # Factor to reduce batch size by on OOM
        "min_batch_size": 1,  # Minimum batch size before giving up
        "max_oom_retries": 5,  # Maximum number of OOM retry attempts
        "refine": {
            "during": {
                "enabled": False,  # allow inference-time refine (overrides training.refine if desired)
                "iterative_steps": 1,
                "mask_frac_start": 0.60,
                "mask_frac_end": 0.60,
                "mean_span_len": 1,
                "retry_p_factor": 0.5,
                "retry_p_floor": 0.08,
                "top_k": 1,
                "batch_size": 8,
                "debug": True,
            },
            "after_vote": {
                "enabled": False,
                "model_path": None,  # override refine model; defaults to first in MODEL_PATHS or RELOAD_PATH
                "top_k": 2,  # number of top-voted unique predictions to refine per task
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
        "iterative_ensemble_mode": False,  # False: all at once; True: iterative until convergence
        "airv_last_cycle_only": False,
    },
    "scaling": {
        "enabled_default": False,
        "phase_order": ["pretrain", "zero_shot", "airv_only", "ttft_only", "ttft_airv"],
        "phases": {
            "pretrain": {"ttt_enabled": False, "airv_enabled": False},
            "zero_shot": {"ttt_enabled": False, "airv_enabled": False},
            "airv_only": {"ttt_enabled": False, "airv_enabled": True},
            "ttft_only": {"ttt_enabled": True, "airv_enabled": False},
            "ttft_airv": {"ttt_enabled": True, "airv_enabled": True},
        },
        "ood_panel": {
            "enabled": False,
            "resource": "data/ood_panel",
            "target_inference": 20,
        },
    },
}
