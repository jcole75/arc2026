from __future__ import annotations

from typing import Any, Dict
import os

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)

MODEL_PATH = '/mnt/models/jack-arc/arc-lt5-xl-mod-pt'
DEFAULT_ACTIVE = False

MODEL_CONFIG: Dict[str, Any] = {
    'general': {
        'model_type': 'seq2seq',
        'airv_enabled': True,
        'ttt_enabled': True,
        'max_input_length': 3400,
        'max_target_length': 800,
        'max_generation_length': 800,
        'enable_token_filtering': True,
        # Optional forced-from-flax conversion settings (added for parity with small model)
        'force_from_flax': False,
        'force_from_flax_convert_from_pt': False,
        'force_from_flax_cache_dir': './model_caches/codet5_large_flax',
        'bitsandbytes': {
            'enabled': False,
            'load_in_4bit': False,
            'compute_dtype': 'bfloat16',
            'quant_type': 'nf4',
            'use_double_quant': True,
            'device_map': 'auto',
            'install_if_missing': False,
            'allow_training': False,
        },
        'tokenizer_dropout': {
            'train': {'enabled': True, 'rate': 0.2},
            'inference': {'enabled': True, 'rate': 0.1},
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "model_averaging": False,
        "learning_rate": 3e-5,
        "weight_decay": 0.01,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": True,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 30 if not env_mod.USE_FLAX else 3,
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
        "refine": {
            "enabled": True,
            "train_prob": 0.20,
            "iterative_steps": 2,
            "mask_frac_start": 0.50,
            "mask_frac_end": 0.10,
            "arc_only": True,
            "add_confidence_masks": True,
        },
    },
    'inference': {
        'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
        'eval_batch_size': 80 if not env_mod.USE_FLAX else 4,
        'num_beams': 4,
        'num_return_sequences': 4,
        'top_k': 50,
        'top_p': 0.95,
        'temperature': 0.0,
        'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
        'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
        'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
        'use_mixed_precision_inference': True,
        'preview_interval_batches': 5,
        'preview_max_samples': 1,
        'preview_show_terminal_grid': True,
        'preview_snippet_chars': 160,        
        'use_diverse_beam_search': False,
        'diverse_num_groups': 2,
        'diverse_penalty': 0.6,
        'oom_reduction_factor': 0.2,
        'min_batch_size': 1,
        'max_oom_retries': 5,
        'refine': {
            'during': {
                'enabled': True,
                # Extra inference refine controls for parity
                'iterative_steps': 2,
                'stop_if_stable_for': 2,
                'mode_b_init_at_inference': 'mixed',
            },
            'after_vote': {
                'enabled': False,
                'model_path': None,
                'top_k': 2,
                'iterative_steps': 2,
                'apply_masking': True,
                'mask_frac_start': 0.70,
                'mask_frac_end': 0.40,
                'add_confidence_masks': True,
                'mode_b_enable': False,
                'mode_b_init': 'from_test_input',
                'stop_if_stable_for': 2,
                'temperature': None,
                'num_beams': None,
                'top_p': None,
                'top_k_sampling': None,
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
