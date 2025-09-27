from __future__ import annotations

from typing import Any, Dict

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)

MODEL_PATH = '/mnt/models/jack-arc/arc-codet5-large-latest' #'/mnt/models/jack-arc/arc-codet5-large-ar-refine'
DEFAULT_ACTIVE = False

MODEL_CONFIG: Dict[str, Any] = {
    'general': {
        'model_type': 'seq2seq',
        'airv_enabled': True,
        'ttt_enabled': True,
        'max_input_length': 3200,
        'max_target_length': 800,
        'max_generation_length': 800,
        'enable_token_filtering': True,
        'filter_tokens_early': False,
        'tokenizer_dropout': {
            'train': {'enabled': True, 'rate': 0.2},
            'inference': {'enabled': False, 'rate': 0.1},
        },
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
        'gradient_checkpointing': True,
        'use_bf16': True,
        'use_fp16': False,
        'train_batch_size': 15 if not env_mod.USE_FLAX else 3,
        'encoder_layer_numbers_for_training': 'all',
        'decoder_layer_numbers_for_training': 'all',
        'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        'logging_steps': 10,
        'warmup_ratio': 0.1,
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
            'max_ttt_augs_per_task': 400,
            'max_inference_augs_per_task': 400,
            'scale_targets_with_tasks': False,
            'target_scaling_factor': 0.6,
            'min_total_targets': 2000,
            'ttt_aug_item_max_multiplier': 1.0,
            'inference_aug_item_max_multiplier': 1.0,
            'low_item_threshold': 0,
        },
        'refine': {
            'enabled': False,
            'train_prob': 0.20,
            'iterative_steps': 2,
            'mask_frac_start': 0.70,
            'mask_frac_end': 0.10,
            'arc_only': True,
            'add_confidence_masks': True
        },
    },
    'inference': {
        'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
        'eval_batch_size': 20 if not env_mod.USE_FLAX else 4,
        'num_beams': 4,
        'num_return_sequences': 4,
        'top_k': 50,
        'top_p': 0.95,
        'temperature': 0.0,
        'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
        'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
        'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
        'use_mixed_precision_inference': True,
        'use_diverse_beam_search': False,
        'diverse_num_groups': 2,
        'diverse_penalty': 0.6,
        'oom_reduction_factor': 0.2,
        'min_batch_size': 1,
        'max_oom_retries': 5,
        'refine': {
            'during': {
                'enabled': False,
            },
            'after_vote': {
                'enabled': False,
                'model_path': None,
                'top_k': 2,
                'iterative_steps': 3,
                'apply_masking': True,
                'mask_frac_start': 0.70,
                'mask_frac_end': 0.40,
                'add_confidence_masks': False,
                'temperature': None,
                'num_beams': None,
                'top_p': None,
                'top_k_sampling': None,
            },
        },
    },
    'ensembling': {
        'enable_self_ensemble': True,
        'enable_model_ensemble': True,
        'enable_run_tracking': True,
        'iterative_ensemble_mode': False,
        'airv_last_cycle_only': False,
    },
}
