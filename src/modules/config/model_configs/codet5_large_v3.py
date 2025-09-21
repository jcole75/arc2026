from __future__ import annotations

from typing import Any, Dict

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)

MODEL_PATH = '/kaggle/input/codet5-large-v3'
DEFAULT_ACTIVE = False

MODEL_CONFIG: Dict[str, Any] = {
    'general': {
        'model_type': 'seq2seq',
        'airv_enabled': True,
        'ttt_enabled': True,
        'max_input_length': 2900,
        'max_target_length': 600,
        'max_generation_length': 600,
        'enable_token_filtering': True,
        'filter_tokens_early': False,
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
        'train_batch_size': 1 if not env_mod.USE_FLAX else 1,
        'encoder_layer_numbers_for_training': 'all',
        'decoder_layer_numbers_for_training': 'all',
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
            'max_ttt_augs_per_task': 400,
            'max_inference_augs_per_task': 400,
            'scale_targets_with_tasks': False,
            'target_scaling_factor': 0.6,
            'min_total_targets': 2000,
            'ttt_aug_item_max_multiplier': 1.0,
            'inference_aug_item_max_multiplier': 1.0,
            'low_item_threshold': 0,
        },
        # Refine training configuration
        'refine': {
            'enabled': True,
            'train_prob': 0.80,          # fraction of TTT rows converted to refine pairs
            'iterative_steps': 2,        # refine passes at inference
            'mask_frac_start': 0.70,     # corruption fraction schedule (start)
            'mask_frac_end': 0.10,       # ...end
            'mask_mode': 'random_uniform', # corruption schedule sampler
            'arc_only': True,            # only build refine rows for ARC prompts
            'add_confidence_masks': True, # reserved flag; Mode-A only
            # Mode-B (grid repair) settings
            'mode_b_enable': False,
            'mode_b_fraction': 0.40,
            'mode_b_init': 'mixed',      # 'from_test_input' | 'random' | 'zeros' | 'mixed'
            'mode_b_random_corrupt_min': 0.30,
            'mode_b_random_corrupt_max': 0.70,
            'mode_b_zero_start_prob': 0.05,
            # Independent prompt masking
            'prompt_mask_enable': True,
            'prompt_mask_frac_start': 0.15,
            'prompt_mask_frac_end': 0.05,
            'prompt_mask_mode': 'random_uniform',
            'prompt_mask_guard_digits': True,
            'prompt_mask_marker_guard': r'^(solve:|train|test|input\d+|output\d+|tinput\d+|toutput\d+|[.,])$'
        },
    },
    'inference': {
        'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
        'eval_batch_size': 9 if not env_mod.USE_FLAX else 9,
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
        'use_diverse_beam_search': False,
        'diverse_num_groups': 2,
        'diverse_penalty': 0.6,
        'oom_reduction_factor': 0.2,
        'min_batch_size': 1,
        'max_oom_retries': 5,
        'refine': {
            'during': {
                'enabled': True,  # allow inference-time refine (overrides training.refine if desired)
                'iterative_steps': 4,
                'stop_if_stable_for': 2,
                'mode_b_init_at_inference': 'mixed', # 'from_test_input' | 'random' | 'zeros' | 'mixed'
            },
            'after_vote': {
                'enabled': True,
                'model_path': None,       # override refine model; defaults to first in MODEL_PATHS or RELOAD_PATH
                'top_k': 1,               # number of top-voted unique predictions to refine per task
                'iterative_steps': 2,     # refine passes for this phase (override)
                'apply_masking': True,    # mask drafts before refining
                'mask_frac_start': 0.70,  # corruption schedule start
                'mask_frac_end': 0.40,    # corruption schedule end
                'add_confidence_masks': False, # reserved flag; not used yet
                'mode_b_enable': False,
                'mode_b_init': 'from_test_input',
                'stop_if_stable_for': 2,
                # optional overrides for generation during refine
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
            'samples_per_task': 2,
            'selection_strategy': 'min_max_diff',
            'diff_method': 'rowwise_char',
            'exclude_when_first_correct': True,
            'prefer_unparsable_as_negative': True,
        },
        'dpo_training': {
            'enabled': env_mod.USE_TTRL,
            'learning_rate': 1e-6,
            'num_train_epochs': 1.0,
            'batch_size': 1,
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
        'enable_run_tracking': True,
        'iterative_ensemble_mode': False,
        'airv_last_cycle_only': False,
    },
}
