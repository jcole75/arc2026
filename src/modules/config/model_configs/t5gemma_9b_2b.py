from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


MODEL_PATH = "google/t5gemma-9b-2b-ul2-it"  # '/mnt/models/jack-arc/t5gemma-arc2-then-arc15-21c' #
DEFAULT_ACTIVE = True

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": True,
        "ttt_enabled": True,
        "max_input_length": 2800,
        "max_target_length": 600,
        "max_generation_length": 600,
        "enable_token_filtering": True,
        "filter_tokens_early": False,
        "force_from_flax": False,
        "force_from_flax_convert_from_pt": False,
        "force_from_flax_cache_dir": "./model_caches/t5gemma_2b_flax",
        "model_parallel": {
            "enabled": False,
            "device_map": "auto",
            "allow_multi_process": False,
        },
        "attn_implementation": "eager",  # Alternative attention kernels disabled
        "tokenizer_dropout": {
            "train": {
                "enabled": True,
                "rate": 0.1,
            },
            "inference": {
                "enabled": True,
                "rate": 0.1,
            },
        },
    },
    "prompt_settings": {
        "general_prefix": "<S> ",
        "refine_prefix": "<X> ",
    },
    "training": {
        "self_ensemble_count": 1,
        "task_group_size": None,
        "model_averaging": False,
        "learning_rate": 3e-5,
        "weight_decay": 0.01,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 12,
        "gradient_checkpointing": True,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 1 if not env_mod.USE_FLAX else 3,
        "trainable_layer_patterns": None,
        "lora": {
            "enabled": False,
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "seq2seq_lm",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "modules_to_save": ["lm_head"],
        },
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": 10,
        "warmup_ratio": 0.1,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        "label_smoothing": 0.05,
        "loss_variant": "standard",
        "focal_gamma": 2.0,
        "focal_alpha": 0.25,
        "eos_weight": 1.0,
        "position_weight_scheme": "none",
        "position_weight_max": 1.0,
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
            "include": None,
            # 'exclude': None,
            "exclude": ["ARC-1 eval"],
            "shuffle": True,
            "use_generators": True,
            "augment": True,
            "record_limit": 50_000,
            "seed": 1337,
            "max_examples_per_puzzle": 6,
            "min_examples_per_puzzle": 2,
            "train_only": False,
        },
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.001,
        "refine": {
            "enabled": False,
            "train_prob": 0.20,
            "iterative_steps": 2,
            "mask_frac_start": 0.70,
            "mask_frac_end": 0.10,
            "arc_only": True,
            "add_confidence_masks": True,
            "mask_mode": "random_uniform",
            "prompt_mask_enable": True,
            "prompt_mask_frac_start": 0.20,
            "prompt_mask_frac_end": 0.05,
            "prompt_mask_mode": "random_uniform",
            "prompt_mask_guard_digits": True,
            "prompt_mask_marker_guard": r"^(solve:|train|test|input\d+|output\d+|tinput\d+|toutput\d+|[.,])$",
        },
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else 5000,
        "eval_batch_size": 40 if not env_mod.USE_FLAX else 4,
        "num_beams": 1,
        "num_return_sequences": 1,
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
        "diverse_penalty": 0.5,
        "oom_reduction_factor": 0.2,
        "min_batch_size": 1,
        "max_oom_retries": 5,
        "refine": {
            "during": {
                "enabled": False,
                "iterative_steps": 2,
                "stop_if_stable_for": 2,
            },
            "after_vote": {
                "enabled": False,
                "model_path": None,
                "top_k": 1,
                "iterative_steps": 2,
                "apply_masking": True,
                "mask_frac_start": 0.70,
                "mask_frac_end": 0.40,
                "add_confidence_masks": False,
                "stop_if_stable_for": 2,
                "temperature": None,
                "num_beams": None,
                "top_p": None,
                "top_k_sampling": None,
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
    "scaling": {
        "enabled_default": False,
        "phase_order": [
            "pretrain",
            "zero_shot",
            "airv_only",
            "ttft_only",
            "ttft_airv",
        ],
        "phases": {
            "pretrain": {
                "ttt_enabled": False,
                "airv_enabled": False,
                "description": "Optional warm-start before downstream phases.",
            },
            "zero_shot": {
                "ttt_enabled": False,
                "airv_enabled": False,
                "description": "Inference directly from the pretrained weights.",
            },
            "airv_only": {
                "ttt_enabled": False,
                "airv_enabled": True,
                "description": "AIRV augmentations without TTFT.",
            },
            "ttft_only": {
                "ttt_enabled": True,
                "airv_enabled": False,
                "description": "TTFT fine-tuning pass prior to AIRV voting.",
            },
            "ttft_airv": {
                "ttt_enabled": True,
                "airv_enabled": True,
                "description": "TTFT followed by AIRV voting (full pipeline).",
            },
        },
        "ood_panel": {
            "enabled": True,
            "resource": "data/ood_panel",
            "notes": "See docs/pdfs for panel definition and evaluation protocol.",
        },
    },
}
