from __future__ import annotations

from typing import Any, Dict

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)

MODEL_PATH = 'meta-llama/Llama-3.2-3B-Instruct'
DEFAULT_ACTIVE = False

MODEL_CONFIG: Dict[str, Any] = {
    'general': {
        'model_type': 'causal_lm',
        'airv_enabled': True,
        'ttt_enabled': True,
        'max_length': 3000,
        'enable_token_filtering': True,
        'flash_attention': {
            'enabled': False,
            'require_fp16_bf16': True,
            'fallback_on_error': True,
        },
        'bitsandbytes': {
            'enabled': True,
            'load_in_4bit': True,
            'compute_dtype': 'bfloat16',
            'quant_type': 'nf4',
            'use_double_quant': True,
            'device_map': 'auto',
            'install_if_missing': True,
            'allow_training': True,
        },
    },
    'training': {
        'self_ensemble_count': 1,
        'task_group_size': None,
        'model_averaging': False,
        'learning_rate': 3e-5,
        'weight_decay': 0.01,
        'num_train_epochs': 1,
        'gradient_accumulation_steps': 8,
        'gradient_checkpointing': True,
        'use_bf16': True,
        'train_batch_size': 10,
        'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else 50000,
        'logging_steps': 5,
        'dataloader_num_workers': 0,
        'use_torch_compile': False,
        'add_gradient_noise': False,
        'gradient_noise_scale': 0.001,
        'augmentation_scaling': {
            'max_ttt_augs_per_task': 200,
            'max_inference_augs_per_task': 200,
            'scale_targets_with_tasks': False,
            'target_scaling_factor': 0.6,
            'min_total_targets': 100,
            'ttt_aug_item_max_multiplier': 1.0,
            'inference_aug_item_max_multiplier': 1.0,
            'low_item_threshold': 0,
        },
    },
    'inference': {
        'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else 5000,
        'eval_batch_size': 40,
        'num_beams': 1,
        'num_return_sequences': 1,
        'top_k': 20,
        'top_p': 0.9,
        'temperature': 0.8,
        'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
        'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
        'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
        'use_mixed_precision_inference': True,
        'use_dynamic_batching': False,
        'max_tokens_per_batch': 20000,
        'use_diverse_beam_search': False,
        'oom_reduction_factor': 0.5,
        'min_batch_size': 1,
        'max_oom_retries': 3,
    },
    'ttrl': {
        'enabled': False,
        'beam_search': {
            'num_beams': 4,
            'num_return_sequences': 4,
            'diversity_penalty': 1.0,
            'num_beam_groups': 2,
            'temperature': 1.2,
            'samples_per_task': 10,
            'selection_strategy': 'min_max_diff',
            'diff_method': 'rowwise_char',
            'exclude_when_first_correct': True,
        },
        'dpo_training': {
            'enabled': True,
            'learning_rate': 1e-6,
            'num_train_epochs': 1.0,
            'batch_size': 4,
            'beta': 0.1,
            'reference_free': False,
            'warmup_steps': 20,
            'gradient_accumulation_steps': 16,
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
