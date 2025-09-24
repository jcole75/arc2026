from __future__ import annotations

import os
from typing import Any, Dict

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)

MODEL_PATH = 'model_fine_tuned' #/kaggle/input/arc_codet5_small_refiner_latest' #codet5-small'  # default baseline; override MODEL_PATHS env for refine checkpoints
DEFAULT_ACTIVE = True

MODEL_CONFIG: Dict[str, Any] = {
    'general': {
        'model_type': 'seq2seq',
        'airv_enabled': True,
        'ttt_enabled': False,
        'max_input_length': 3200,
        'max_target_length': 800,
        'max_generation_length': 800,
        'enable_token_filtering': False,  # Disable token filtering completely for this model
        'filter_tokens_early': False,    # When token filtering is enabled, avoid early filtering due to tokenizer dropout
        'force_from_flax': False,
        'force_from_flax_convert_from_pt': False,
        'force_from_flax_cache_dir': './model_caches/codet5_small_flax',
        # Optional per-model bitsandbytes 4-bit quantization for inference
        'bitsandbytes': {
            'enabled': False,            # set True to enable 4-bit loading
            'load_in_4bit': False,       # alias support
            'compute_dtype': 'bfloat16', # 'bfloat16' or 'float16'
            'quant_type': 'nf4',         # 'nf4' or 'fp4'
            'use_double_quant': True,
            'device_map': 'auto',        # 'auto' maps to current rank GPU per worker
            'install_if_missing': False, # attempt pip install when missing
            'allow_training': False,     # require True (or --allow_4bit_training) to try 4-bit in training
        },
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
        'train_batch_size': 2,
        'trainable_layer_patterns': None,
        'target_total_ttt_items': env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        'logging_steps': 10,
        'warmup_ratio': 0.1,
        'dataloader_num_workers': 0,
        'use_torch_compile': False,
        # Loss settings: keep defaults; enable variants via model config or env
        'label_smoothing': 0.0,
        # Use a single value here to satisfy training_worker argparse choices
        'loss_variant': 'standard',  # 'standard' | 'focal'
        'focal_gamma': 2.0,
        'focal_alpha': 0.25,
        'eos_weight': 1.0,
        'position_weight_scheme': 'none',  # 'none' | 'linear' | 'exp'
        'position_weight_max': 1.0,
        # Pretraining controls:
        # - Use single file or a directory (directory takes precedence if set)
        # - Optionally cap steps via pretraining_steps (HF max_steps)
        'pretrain_file': None,  # Example: './data/pretrain_smoke.csv'
        'pretrain_dir': os.environ.get('PRETRAINING_DATA_DIR'),
        'pretraining_steps': (int(os.environ.get('PRETRAINING_STEPS')) if os.environ.get('PRETRAINING_STEPS') else None),
        'rearc_pretraining': {
            'enabled': False,
            'exclude': ['ARC-2 eval'],
            'shuffle': True,
            'use_generators': True,
            'augment': True,
            'limit': None,
            'record_limit': None,
            'seed': None,
            'epochs': 1,
        },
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
        # Refine training configuration
        'refine': {
            'enabled': False,
            'train_prob': 0.80,          # fraction of TTT rows converted to refine pairs
            'iterative_steps': 5,        # refine passes at inference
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
            'prompt_mask_frac_start': 0.20,
            'prompt_mask_frac_end': 0.05,
            'prompt_mask_mode': 'random_uniform',
            'prompt_mask_guard_digits': True,
            'prompt_mask_marker_guard': r'^(solve:|train|test|input\d+|output\d+|tinput\d+|toutput\d+|[.,])$'
        }
    },
    'inference': {
        'target_total_inference_items': env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES,
        'eval_batch_size': 10,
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
        # Diverse beam search settings
        'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
        'diverse_num_groups': 2,
        'diverse_penalty': 0.6,
        # GPU OOM handling settings
        'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
        'min_batch_size': 1,               # Minimum batch size before giving up
        'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        'refine': {
            'during': {
                'enabled': False,  # allow inference-time refine (overrides training.refine if desired)
                'iterative_steps': 5,
                'stop_if_stable_for': 2,
                'mode_b_init_at_inference': 'mixed', # 'from_test_input' | 'random' | 'zeros' | 'mixed'
            },
            'after_vote': {
                'enabled': False,
                'model_path': None,       # override refine model; defaults to first in MODEL_PATHS or RELOAD_PATH
                'top_k': 1,               # number of top-voted unique predictions to refine per task
                'iterative_steps': 4,     # refine passes for this phase (override)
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
        'enabled': False, #env_mod.USE_TTRL,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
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
            'prefer_unparsable_as_negative': True, # Prefer unparsable generations as negative examples
        },
        'dpo_training': {
            'enabled': env_mod.USE_TTRL,                # Enable DPO training phase
            'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
            'num_train_epochs': 1.0,        # Number of DPO training epochs
            'batch_size': 5,                # DPO training batch size per device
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
        'enable_self_ensemble': True,
        'enable_model_ensemble': True,
        'enable_run_tracking': True,
        'iterative_ensemble_mode': False,  # False: all at once; True: iterative until convergence
        'airv_last_cycle_only': False,
    },
    'scaling': {
        'enabled_default': False,
        'phase_order': ['pretrain', 'zero_shot', 'airv_only', 'ttft_only', 'ttft_airv'],
        'phases': {
            'pretrain': {'ttt_enabled': False, 'airv_enabled': False},
            'zero_shot': {'ttt_enabled': False, 'airv_enabled': False},
            'airv_only': {'ttt_enabled': False, 'airv_enabled': True},
            'ttft_only': {'ttt_enabled': True, 'airv_enabled': False},
            'ttft_airv': {'ttt_enabled': True, 'airv_enabled': True},
        },
        'ood_panel': {
            'enabled': False,
            'resource': 'data/ood_panel',
            'target_inference': 20,
        },
    }
}
