from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


MODEL_PATH = "/mnt/models/jack-arc/arc-codet5-large-ar-refine"
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": True,
        "ttt_enabled": True,
        "max_input_length": 3400,
        "max_target_length": 800,
        "max_generation_length": 800,
        "enable_token_filtering": True,
        "filter_tokens_early": False,
        # Optional forced-from-flax conversion settings (added for parity with small model)
        "force_from_flax": False,
        "force_from_flax_convert_from_pt": False,
        "force_from_flax_cache_dir": "./model_caches/codet5_large_flax",
        "tokenizer_dropout": {
            "train": {"enabled": True, "rate": 0.2, "apply_to_labels": False},
            "inference": {"enabled": False, "rate": 0.1},
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "model_averaging": False,
        "learning_rate": 8e-5,
        "weight_decay": 0.03,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": True,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 20 if not env_mod.USE_FLAX else 3,
        # Added optional fine-tuning control (present in small model as trainable_layer_patterns)
        "trainable_layer_patterns": None,
        "lora": {
            "enabled": False,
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
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": 10,
        "warmup_ratio": 0.1,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        "label_smoothing": 0.1,
        "loss_variant": "standard",
        "focal_gamma": 2.0,
        "focal_alpha": 0.25,
        "eos_weight": 1.0,
        "position_weight_scheme": "none",
        "position_weight_max": 1.0,
        # Pretraining controls (added for parity)
        "pretrain_file": None,
        "pretrain_dir": os.environ.get("PRETRAINING_DATA_DIR"),
        "pretraining_examples": (
            int(os.environ.get("PRETRAINING_EXAMPLES")) if os.environ.get("PRETRAINING_EXAMPLES") else None
        ),
        "pretraining_steps": (
            int(os.environ.get("PRETRAINING_STEPS")) if os.environ.get("PRETRAINING_STEPS") else None
        ),
        "rearc_pretraining": {
            "enabled": False,
            "exclude": ["ARC-2 eval"],
            "shuffle": True,
            "use_generators": True,
            "augment": True,
            "seed": None,
        },
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.001,
        "use_swp": False,
        "swp_scale": 0.0,
        "swp_step_interval": 1,
        "refine": {
            "enabled": True,
            "mode": "span_corruption",
            "train_prob": 0.20,  # fraction of TTT rows converted to refine pairs
            "iterative_steps": 8,
            "mask_frac_start": 0.60,
            "mask_frac_end": 0.60,
            "mean_span_len": 1,
            "retry_p_factor": 0.5,
            "retry_p_floor": 0.08,
            "batch_size": 8,
            "protect_header": True,
            "answer_only": True,
            "place_tag_after_prefix": True,
            "use_time_tag": True,
        },
        "early_stopping": {
            "enabled": False,
            "metrics": ["accuracy_pct", "base_accuracy_pct"],
            "mode": "max",
            "patience": 6,
            "min_delta": 0.0,
            "warmup_steps": 50,
            "target": None,
        },
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "eval_batch_size": 80 if not env_mod.USE_FLAX else 4,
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
                "enabled": True,  # enable inference-time span-corruption refinement
                "iterative_steps": 8,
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
                "enabled": True,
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
