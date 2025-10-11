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
        "enable_token_filtering": False,  # Disable token filtering completely for this model
        "filter_tokens_early": False,  # When token filtering is enabled, avoid early filtering due to tokenizer dropout
        "force_from_flax": False,
        "force_from_flax_convert_from_pt": False,
        "force_from_flax_cache_dir": "./model_caches/codet5_small_flax",
        "tokenizer_dropout": {
            "train": {
                "enabled": True,
                "rate": 0.2,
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
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": False,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 2,
        "trainable_layer_patterns": None,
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
        "pretraining_steps": (
            int(os.environ.get("PRETRAINING_STEPS")) if os.environ.get("PRETRAINING_STEPS") else None
        ),
        "rearc_pretraining": {
            "enabled": False,
            "exclude": ["ARC-2 eval"],
            "shuffle": True,
            "use_generators": True,
            "augment": True,
            "limit": None,
            "record_limit": None,
            "seed": None,
            "epochs": 1,
        },
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.001,
        # Refine training configuration
        "refine": {
            "enabled": [True, False],
            "mode": "uncertainty_guided",
            "train_prob": 0.20,  # fraction of TTT rows converted to refine pairs
            "iterative_steps": 4,  # refine passes at inference
            "mask_frac_start": 0.70,  # corruption fraction schedule (start)
            "mask_frac_end": 0.10,  # ...end
            "mask_mode": "random_uniform",  # corruption schedule sampler
            "arc_only": True,  # only build refine rows for ARC prompts
            "add_confidence_masks": True,  # reserved flag; Mode-A only
            # Independent prompt masking
            "prompt_mask_enable": True,
            "prompt_mask_frac_start": 0.20,
            "prompt_mask_frac_end": 0.05,
            "prompt_mask_mode": "random_uniform",
            "prompt_mask_guard_digits": True,
            "prompt_mask_marker_guard": r"^(solve:|train|test|input\d+|output\d+|tinput\d+|toutput\d+|[.,])$",
            "uncertainty": {
                "train_mask_frac": 0.18,
                "windows": (5, 4, 3, 2, 1),
            },
        },
        "early_stopping": {
            "enabled": False,
            "metrics": ["accuracy_pct", "base_accuracy_pct"],
            "mode": "max",
            "patience": 6,
            "min_delta": 0.0,
            "warmup_steps": 50,
            "target": 98.0,
        },
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "eval_batch_size": 10,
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
                "mode": "uncertainty_guided",
                "iterative_steps": 3,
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
                "top_k": 2,  # number of top-voted unique predictions to refine per task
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
