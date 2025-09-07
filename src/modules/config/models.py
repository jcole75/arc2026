from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from . import env as env_mod
from .paths import DATA_PATH


# Scoring thresholds
Z_SCORE_THRESHOLD = 999999
MIN_VOTES_SINGLE_PRED = 999999
MIN_VOTES_AMBIGUOUS = 999999

MAX_GRID_SIZE = 100
MAX_SYMBOLS = 10
MAX_PERMUTATIONS_TO_SAMPLE = 500

# Symbol encoding configuration
# When enabled, grids in prompts/targets use letters (a-j) instead of digits (0-9).
# Decoding logic translates letters back to digits after inference.
SYMBOL_ENCODING: Dict[str, Any] = {
    'enabled': True,
    'scheme': 'letters',  # currently supports 'letters' for a-j
}


CAUSAL_LM_CONFIG: Dict[str, Any] = {
    'prompt_format': {
        'system_prompt': 'You are an expert at solving ARC puzzles.',
        'input_template': "Examples:\n{examples}\n\nTest input:\n{test_input}\n\nTest output:",
        'example_template': "Input: {input}\nOutput: {output}",
        'separator': "\n\n",
        'max_examples': 3,
    },
    'generation': {
        'do_sample': True,
        'temperature': 0.7,
        'top_p': 0.9,
        'top_k': 50,
        'pad_token_id': None,
        'eos_token_id': None,
    },
    'training': {
        'response_template': "Test output:",
        'ignore_index': -100,
        'max_length': 4096,
    },
}


MODEL_PATHS: List[str] = [
    '/kaggle/input/codet5-small'
]

MODEL_SETTINGS: Dict[str, Any] = {
    '/kaggle/input/codet5-small': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 5000,
            'max_target_length': 1200,
            'max_generation_length': 1200,
            'enable_token_filtering': False,  # Disable token filtering completely for this model
            'filter_tokens_early': False,    # When token filtering is enabled, avoid early filtering due to tokenizer dropout
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.2,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            }
        },
        'training': {
            'self_ensemble_count': env_mod.SE,
            'task_group_size': env_mod.GROUP_SIZE,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 200,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0  # Disabled early termination to ensure all ensemble runs complete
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
            'use_dynamic_batching': False if not env_mod.USE_TPU else False,
            'max_tokens_per_batch': 200000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ttrl': {
            'enabled': False,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 4,                 # Number of beams for candidate generation
                'num_return_sequences': 4,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': 10,               # Number of samples per task for TTRL training
                'selection_strategy': 'min_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
                'exclude_when_first_correct': True,  # Exclude items from TTRL training when first generation is correct
            },
            'dpo_training': {
                'enabled': False,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 2,                # DPO training batch size per device
                'beta': 0.6,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 5,             # Warmup steps for DPO
                'gradient_accumulation_steps': 2, # Gradient accumulation for DPO
                'weight_decay': 0.05,            # Weight decay for DPO
                'logging_steps': 50,            # Logging frequency for DPO
            },
            'compatibility': {
                'requires_ttt': False,          # TTRL can run independently without TTT
                'run_after_ttt': True,          # Run TTRL after regular TTT phase
                'use_ttt_model': True,          # Use TTT-trained model as starting point
            }
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False,
            'airv_last_cycle_only': False
        }
    },
    '/kaggle/input/codet5-large': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 2900,
            'max_target_length': 600,
            'max_generation_length': 600,
            'enable_token_filtering': True,
            'filter_tokens_early': False,
            'tokenizer_dropout': {
                'train': {'enabled': True, 'rate': 0.2},
                'inference': {'enabled': True, 'rate': 0.1},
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
            'train_batch_size': 1 if not env_mod.USE_TPU else 3,
            'encoder_layer_numbers_for_training': 'all',
            'decoder_layer_numbers_for_training': 'all',
            'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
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
        },
        'inference': {
            'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
            'eval_batch_size': 9 if not env_mod.USE_TPU else 4,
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
            'enable_run_tracking': False,
            'iterative_ensemble_mode': False,
            'airv_last_cycle_only': False,
        },
    },
    '/kaggle/input/codet5-large-v2': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 2800,
            'max_target_length': 600,
            'max_generation_length': 600,
            'enable_token_filtering': True,
            'filter_tokens_early': False,
            'tokenizer_dropout': {
                'train': {'enabled': True, 'rate': 0.2},
                'inference': {'enabled': True, 'rate': 0.1},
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
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not env_mod.USE_TPU else 3,
            'encoder_layer_numbers_for_training': 'all',
            'decoder_layer_numbers_for_training': 'all',
            'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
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
        },
        'inference': {
            'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
            'eval_batch_size': 10 if not env_mod.USE_TPU else 4,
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
            'enable_run_tracking': False,
            'iterative_ensemble_mode': False,
            'airv_last_cycle_only': False,
        },
    },
    '/kaggle/input/codet5-large-v3': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 2600,
            'max_target_length': 600,
            'max_generation_length': 600,
            'enable_token_filtering': True,
            'filter_tokens_early': False,
            'tokenizer_dropout': {
                'train': {'enabled': True, 'rate': 0.2},
                'inference': {'enabled': True, 'rate': 0.1},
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
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not env_mod.USE_TPU else 3,
            'encoder_layer_numbers_for_training': 'all',
            'decoder_layer_numbers_for_training': 'all',
            'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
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
        },
        'inference': {
            'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
            'eval_batch_size': 9 if not env_mod.USE_TPU else 4,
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
            'enable_run_tracking': False,
            'iterative_ensemble_mode': False,
            'airv_last_cycle_only': False,
        },
    },
}


def get_model_type(model_path: Optional[str] = None) -> str:
    if model_path is None and MODEL_PATHS:
        model_path = MODEL_PATHS[0]
    return MODEL_SETTINGS.get(model_path or '', {}).get('general', {}).get('model_type', 'seq2seq')


def get_nested_setting(setting_name: str, section: str, default_value: Any, model_path: Optional[str] = None) -> Any:
    if model_path is None and MODEL_PATHS:
        model_path = MODEL_PATHS[0]
    mc = MODEL_SETTINGS.get(model_path or '', {})
    sec = mc.get(section, {}) if isinstance(mc, dict) else {}
    if setting_name in sec:
        return sec[setting_name]
    if mc.get('general', {}).get('model_type') == 'causal_lm':
        if setting_name == 'max_input_length':
            return get_nested_setting('max_length', section, 4096, model_path)
        if setting_name == 'max_target_length':
            max_len = get_nested_setting('max_length', section, 4096, model_path)
            base = default_value if default_value is not None else 512
            return min(max_len // 4, base)
        if setting_name == 'max_generation_length':
            return default_value if default_value is not None else 600
    return default_value


def get_ensemble_settings(model_path: Optional[str] = None) -> Dict[str, Any]:
    if model_path is None and MODEL_PATHS:
        model_path = MODEL_PATHS[0]
    defaults = {
        'enable_self_ensemble': True,
        'enable_model_ensemble': True,
        'enable_run_tracking': False,
        'iterative_ensemble_mode': False,
    }
    cfg = MODEL_SETTINGS.get(model_path or '', {}).get('ensembling', {})
    out = defaults.copy()
    out.update({k: v for k, v in cfg.items() if k in defaults})
    return out


def get_ttrl_config(model_path: str) -> Optional[Dict[str, Any]]:
    mc = MODEL_SETTINGS.get(model_path)
    if not mc:
        return None
    ttrl = mc.get('ttrl')
    if not ttrl or not ttrl.get('enabled', False):
        return None
    return ttrl


def is_ttrl_enabled(model_path: str) -> bool:
    return get_ttrl_config(model_path) is not None
