from __future__ import annotations

from typing import Any, Dict

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)

MODEL_PATH = 'Qwen/Qwen3-0.6B'
DEFAULT_ACTIVE = False

MODEL_CONFIG: Dict[str, Any] = {
    'general': {
        'model_type': 'causal_lm',
        'airv_enabled': True,
        'ttt_enabled': True,
        'max_length': 4096,
        'max_generation_length': 600,
        'enable_token_filtering': False,
        'filter_tokens_early': False,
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
        # Optional optimized attention controls
        'flash_attention': {
            'enabled': False,
            'require_fp16_bf16': True,
            'fallback_on_error': True,
        },
        'sdpa_attention': {
            'enabled': False,
            'fallback_on_error': True,
        },
    },
    'training': {
        'self_ensemble_count': env_mod.SE,
        'task_group_size': env_mod.GROUP_SIZE,
        'model_averaging': False,
        'learning_rate': 3e-5,
        'weight_decay': 0.01,
        'num_train_epochs': 1,
        'gradient_accumulation_steps': 16,
        'gradient_checkpointing': False,
        'use_bf16': True,
        'use_fp16': False,
        'train_batch_size': 3,
        'trainable_layer_patterns': None,
        # For causal LM, max_length is used; the helper maps max_input/target when needed
        'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        'logging_steps': 10,
        'dataloader_num_workers': 0,
        'use_torch_compile': False,
        'label_smoothing': 0.1,
        'loss_variant': 'standard',
        'focal_gamma': 2.0,
        'focal_alpha': 0.25,
        'eos_weight': 1.0,
        'position_weight_scheme': 'none',
        'position_weight_max': 1.0,
        'augmentation_scaling': {
            'max_ttt_augs_per_task': 300,
            'max_inference_augs_per_task': 120,
            'scale_targets_with_tasks': False,
            'target_scaling_factor': 0.6,
            'min_total_targets': 200,
            'ttt_aug_item_max_multiplier': 1.0,
            'inference_aug_item_max_multiplier': 1.0,
            'low_item_threshold': 0,
        },
        'refine': {
            'enabled': True,
            'train_prob': 0.20,
            'iterative_steps': 2,
            'mask_frac_start': 0.50,
            'mask_frac_end': 0.10,
            'arc_only': True,
            'add_confidence_masks': True
        },
    },
    'inference': {
        'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
        'eval_batch_size': 8 if not env_mod.USE_TPU else 5,
        'num_beams': 4,
        'num_return_sequences': 4,
        'top_k': 50,
        'top_p': 0.95,
        'temperature': 0.0,
        'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
        'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
        'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
        'use_mixed_precision_inference': True,
        'use_dynamic_batching': False,
        'max_tokens_per_batch': 40000,
        # Diverse beam knobs, disabled by default
        'use_diverse_beam_search': False,
        'diverse_num_groups': 2,
        'diverse_penalty': 0.6,
        # OOM handling settings
        'oom_reduction_factor': 0.2,
        'min_batch_size': 1,
        'max_oom_retries': 5,
        'refine': {
            'during': {
                'enabled': True,
            },
            'after_vote': {
                'enabled': True,
                'model_path': None,
                'top_k': 1,
                'iterative_steps': 5,
                'apply_masking': False,
                'mask_frac_start': 0.70,
                'mask_frac_end': 0.10,
                'add_confidence_masks': False,
                'temperature': None,
                'num_beams': None,
                'top_p': None,
                'top_k_sampling': None,
            },
        },
    },
    'ttrl': {
        'enabled': env_mod.USE_TTRL,
        'beam_search': {
            'num_beams': 2,
            'num_return_sequences': 2,
            'diversity_penalty': 1.0,
            'num_beam_groups': 2,
            'temperature': 1.2,
            'samples_per_task': 4,
            'selection_strategy': 'min_diff',
            'diff_method': 'rowwise_char',
            'exclude_when_first_correct': True,
            'prefer_unparsable_as_negative': True,
        },
        'dpo_training': {
            'enabled': env_mod.USE_TTRL,
            'learning_rate': 1e-6,
            'num_train_epochs': 1.0,
            'batch_size': 1,
            'beta': 0.6,
            'reference_free': False,
            'warmup_steps': 10,
            'gradient_accumulation_steps': 8,
            'weight_decay': 0.05,
            'logging_steps': 50,
        },
        'compatibility': {
            'requires_ttt': False,
            'run_after_ttt': True,
            'use_ttt_model': True,
        },
    },
    'ensembling': {
        'enable_self_ensemble': True,
        'enable_model_ensemble': True,
        'enable_run_tracking': False,
        'iterative_ensemble_mode': False,
        'airv_last_cycle_only': False,
    },
}
