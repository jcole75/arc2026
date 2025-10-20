from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


MODEL_PATH = "Salesforce/CoDA-v0-Instruct"
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "coda_enabled": True,
        "model_type": "causal_lm",
        "attn_implementation": "eager",
        "airv_enabled": True,
        "ttt_enabled": True,
        "max_length": 3072,
        "enable_token_filtering": False,
        "filter_tokens_early": False,
        "force_from_flax": False,
        "force_from_flax_convert_from_pt": False,
        "force_from_flax_cache_dir": "./model_caches/coda_instruct_flax",
        "tokenizer_dropout": {
            "train": {"enabled": False, "rate": 0.0, "apply_to_labels": False},
            "inference": {"enabled": False, "rate": 0.0},
        },
        "notes": [
            "Diffusion-based CoDA model. Requires eager attention kernels.",
            "Generation defaults and quality presets configured under inference.coda.",
            "TTT / AIRV runs should surface CoDA diffusion banners in the pipeline for quick verification.",
            "Look for diffusion step counts and algorithm details in both TTFT and inference phases.",
        ],
        "phase_markers": {
            "ttt": "[CoDA] Diffusion TTFT active – using SFT mode with masked prefix training.",
            "inference": "[CoDA] Diffusion inference engaged – sampling via diffusion_generate.",
            "airv": "[CoDA] AIRV/preview stages inherit diffusion settings from the active quality preset.",
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "model_averaging": False,
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "num_train_epochs": 1.0,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": False,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 5,
        "per_device_eval_batch_size": 5,
        "trainable_layer_patterns": None,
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
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": 5,
        "warmup_ratio": 0.05,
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
        "pretraining_examples": (
            int(os.environ.get("PRETRAINING_EXAMPLES")) if os.environ.get("PRETRAINING_EXAMPLES") else None
        ),
        "pretraining_steps": (
            int(os.environ.get("PRETRAINING_STEPS")) if os.environ.get("PRETRAINING_STEPS") else None
        ),
        "rearc_pretraining": {
            "enabled": True,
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
        "coda": {
            "training_mode": "sft",
            "masking_schedule": {
                "mask_block_sizes": [4, 8, 16, 32],
                "block_masking_probability": 0.5,
                "prefix_probability": 0.0,
                "truncate_probability": 0.0,
            },
            "sampling_eps": [1e-3],
        },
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
        "eval_batch_size": 40,
        "num_beams": 1,
        "num_return_sequences": 1,
        "top_k": None,
        "top_p": 0.95,
        "temperature": 0.7,
        "max_generation_length": 512,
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
        "generation_mode": "diffusion",
        "diffusion_steps": 128,
        "diffusion_eps": 1e-3,
        "diffusion_alg": "origin",
        "diffusion_alg_temp": None,
        "coda_quality_profile": "quality",
        "coda_quality_presets": {
            "fast": {
                "diffusion_steps": 64,
                "temperature": 0.0,
                "top_p": 0.8,
            },
            "quality": {
                "diffusion_steps": 128,
                "temperature": 0.7,
                "top_p": 0.9,
            },
            "high_quality": {
                "diffusion_steps": 256,
                "temperature": 0.5,
                "top_p": 0.95,
            },
        },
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
