"""
Configuration module for ARC Prize 2025 solution
Contains all configuration constants and model settings
"""

import time
import os
import collections.abc
from pathlib import Path

# =============================================================================
# ENVIRONMENT VARIABLE LOADING
# =============================================================================

def load_env_file():
    """Load environment variables from .env file if it exists"""
    # Get the project root directory (3 levels up from this file)
    config_dir = Path(__file__).parent
    project_root = config_dir.parent.parent
    env_file = project_root / '.env'
    
    env_vars = {}
    if env_file.exists():
        try:
            with open(env_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    # Skip empty lines and comments
                    if not line or line.startswith('#'):
                        continue
                    # Parse key=value pairs
                    if '=' in line:
                        key, value = line.split('=', 1)
                        key = key.strip()
                        value = value.strip()
                        # Convert string boolean values
                        if value.lower() in ('true', 'false'):
                            value = value.lower() == 'true'
                        env_vars[key] = value
        except Exception as e:
            print(f"Warning: Could not load .env file: {e}")
    
    return env_vars

# Load environment variables
_env_vars = load_env_file()

# =============================================================================
# CORE CONFIGURATION
# =============================================================================

# TIMING CONFIGURATION
START_TIME = time.time()
TOTAL_TIME = 999 * 60 * 60  # 12 hours
BUFFER_TIME = 15 * 60      # 15 minutes
# For testing - override above
# TOTAL_TIME = 25 * 60       # 25 minutes for testing
# BUFFER_TIME = 2 * 60       # 2 minutes for testing

# DEBUG AND LOGGING CONFIGURATION
DEBUG_MODE = False  # Set to True to enable detailed debugging output
VERBOSE_LOGGING = False  # Set to True for extra verbose logging

# RUN IDENTIFICATION
RUN_TITLE = None  # Will be set after MODEL_PATHS and DATA_PATH are defined

# TEST MODE CONFIGURATION
TEST_MODE = False
TEST_MODE_NUM_TASKS = 10
TEST_MODE_TTT_ITEMS = 50
TEST_MODE_INFERENCE_ITEMS = 60

# ENVIRONMENT DETECTION
def detect_environment():
    """Detect the current execution environment"""
    if os.path.exists('/kaggle'):
        return 'kaggle'
    elif os.environ.get('SKYPILOT_TASK_ID'):
        return 'skypilot'
    else:
        return 'local'

ENVIRONMENT = detect_environment()
IS_KAGGLE = ENVIRONMENT == 'kaggle'
IS_SKYPILOT = ENVIRONMENT == 'skypilot'
IS_LOCAL = ENVIRONMENT == 'local'

# GLOBAL DEFAULTS
USE_TPU = _env_vars.get('USE_TPU', True)  # Enable TPU for TPU systems, can be overridden
                                          # Set to True to use JAX/Flax TPU training and inference
                                          # NOTE: Diverse beam search is only supported with PyTorch (USE_TPU=False)
TEST_SIZE = 0.0 # Used in src/main.py for dataset splitting
GLOBAL_TTT_ENABLED = True  # Global toggle for TTT training
EXPAND_FACTOR = 0
PRUNE_FACTOR = 0


# CAUSAL LM CONFIGURATION
CAUSAL_LM_CONFIG = {
    'prompt_format': {
        'system_prompt': 'You are an expert at solving ARC (Abstraction and Reasoning Corpus) puzzles. Given the input and output examples, identify the pattern and apply it to the test input.',
        'input_template': "Examples:\n{examples}\n\nTest input:\n{test_input}\n\nTest output:",
        'example_template': "Input: {input}\nOutput: {output}",
        'separator': "\n\n",
        'max_examples': 3  # Limit number of examples for context length
    },
    'generation': {
        'do_sample': True,
        'temperature': 0.7,
        'top_p': 0.9,
        'top_k': 50,
        'repetition_penalty': 1.1,
        'pad_token_id': None,  # Will be set to eos_token_id if pad_token doesn't exist
        'eos_token_id': None,  # Will be auto-detected from tokenizer
    },
    'training': {
        'response_template': "Test output:",  # Used to identify where the answer starts for training
        'ignore_index': -100,  # Token ID to ignore in loss calculation
        'max_length': 4096,  # Single max_length for causal LM (no separate input/target)
    }
}

# FILTERING THRESHOLDS
Z_SCORE_THRESHOLD = 999999  # Disabled: set to very high value so no z-score filtering occurs
MIN_VOTES_SINGLE_PRED = 999999  # Disabled: set to very high value so no single prediction filtering occurs
MIN_VOTES_AMBIGUOUS = 999999  # Disabled: set to very high value so no ambiguous filtering occurs

# GRID CONSTANTS
MAX_GRID_SIZE = 100
MAX_SYMBOLS = 10
MAX_PERMUTATIONS_TO_SAMPLE = 500

# FILE PATHS
def get_data_path():
    """Get the appropriate data path based on current environment and TEST_MODE setting"""
    if IS_KAGGLE:
        return (
            # "/kaggle/input/arc-1-5-json/challenges.json" if TEST_MODE
            # else '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'
            # '/kaggle/input/arc-prize-2024/arc-agi_training_challenges.json' if TEST_MODE
            # else '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'
            # '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'
            "/kaggle/input/arc-1-5-json/challenges.json"
            # '/kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json'
        )
    elif IS_SKYPILOT:
        # SkyPilot cluster - data files in ./data directory
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(project_root, 'data', 'arc-agi_test_challenges.json')
        # Uncomment the data file you want to use:
        # os.path.join(project_root, 'data', 'arc-agi_test_challenges.json')  # Test challenges
        # os.path.join(project_root, 'data', 'arc-agi_evaluation_challenges.json')  # Evaluation challenges
        # os.path.join(project_root, 'data', 'arc-agi_training_challenges.json')  # Training challenges (for validation)
        # os.path.join(project_root, 'data', 'challenges.json')  # Generic challenges file
        # os.path.join(project_root, 'src', 'tests', 'test_data.json')  # Fallback test data
    else:
        # Local development paths
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(project_root, 'src', 'tests', 'test_data.json')

# Dynamic data path that respects current environment and TEST_MODE
DATA_PATH = get_data_path()

# Environment-specific paths
if IS_KAGGLE:
    RELOAD_PATH = '/kaggle/working/model_fine_tuned'
    SUBMISSION_PATH = '/kaggle/working/submission.json'
    TRAIN_DATA_DISK_PATH = "/kaggle/working/train_dataset_prepared"
elif IS_SKYPILOT:
    # Use NFS mounted directories for persistent storage
    ARTIFACTS_DIR = os.environ.get('ARTIFACTS_DIR', '/mnt/artifacts')
    CHECKPOINTS_DIR = os.environ.get('CHECKPOINTS_DIR', '/mnt/checkpoints')
    LOGS_DIR = os.environ.get('LOGS_DIR', '/mnt/logs')
    
    # Ensure directories exist
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True) 
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    RELOAD_PATH = os.path.join(CHECKPOINTS_DIR, 'model_fine_tuned')
    SUBMISSION_PATH = os.path.join(ARTIFACTS_DIR, 'submission.json')
    TRAIN_DATA_DISK_PATH = os.path.join(CHECKPOINTS_DIR, 'train_dataset_prepared')
else:
    # Local development paths
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    RELOAD_PATH = os.path.join(PROJECT_ROOT, 'model_fine_tuned')
    SUBMISSION_PATH = os.path.join(PROJECT_ROOT, 'submission.json')
    TRAIN_DATA_DISK_PATH = os.path.join(PROJECT_ROOT, 'train_dataset_prepared')

# MODEL CONFIGURATION
if IS_KAGGLE:
    MODEL_PATHS = [
        # 'model_fine_tuned',  # Fine-tuned model path
        # '/kaggle/input/codet5-large',
        # '/kaggle/input/lt5-arc',
        # '/kaggle/input/arc-lt5-large',
        '/kaggle/input/codet5-small',
        # 'google/t5gemma-s-s-ul2',
        # 'Qwen/Qwen3-0.6B'
    ]
elif IS_SKYPILOT:
    # SkyPilot cluster - use T5Gemma small model for testing
    MODEL_PATHS = [
        # 'google/t5gemma-s-s-ul2',  # T5Gemma small model (0.3B parameters)
        'google/t5gemma-9b-2b-ul2-it'
        # 'local-dummy-model',  # Fallback dummy model
    ]
else:
    # Local development - use T5Gemma model
    MODEL_PATHS = [
        'google/t5gemma-s-s-ul2',  # T5Gemma model for local testing
    ]

# Generate auto run title now that MODEL_PATHS and DATA_PATH are defined
def generate_auto_run_title():
    """Generate automatic run title based on current configuration"""
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%m%d_%H%M")
    mode = "TEST" if TEST_MODE else "PROD"
    
    # Extract model name from path
    if len(MODEL_PATHS) > 1:
        model_name = "Mixed"
    else:
        model_path = MODEL_PATHS[0]
        model_name = os.path.basename(model_path).replace('/kaggle/input/', '').replace('-', '').replace('_', '')
    
    # Extract dataset info
    dataset_name = "challenges" if "challenges.json" in DATA_PATH else "eval"
    
    # TTT status
    ttt_suffix = "TTT" if GLOBAL_TTT_ENABLED else "NoTTT"
    
    return f"ARC_{timestamp}_{mode}_{model_name}_{dataset_name}_{ttt_suffix}"

# Set the auto-generated run title
if RUN_TITLE is None:
    RUN_TITLE = generate_auto_run_title()

# AUGMENTATION CONFIGURATION
# AUGMENTATION_CONFIG = {
#     'combined': {
#         'enabled': True,
#         'reversible': True,
#         'use_for_ttt': True,
#         'use_for_inference': True,
#         'weight': 1.0,
#         'description': 'Combined geometric + color augmentation (like original system)'
#     },
#     'geometric': {
#         'enabled': False,  # Disabled in favor of combined
#         'reversible': True,
#         'use_for_ttt': True,
#         'use_for_inference': True,
#         'weight': 1.0,
#         'description': 'Geometric transformations only'
#     },
#     'color': {
#         'enabled': False,  # Disabled in favor of combined
#         'reversible': True,
#         'use_for_ttt': True,
#         'use_for_inference': True,
#         'weight': 1.0,
#         'description': 'Color permutations only'
#     },
#     'order': {
#         'enabled': True,  # Enable order permutation for TTT
#         'reversible': False,
#         'use_for_ttt': True,
#         'use_for_inference': False,
#         'weight': 1.0,
#         'description': 'Training example order permutation (non-reversible)'
#     },
#     'noise': {
#         'enabled': False,
#         'reversible': False,
#         'use_for_ttt': True,
#         'use_for_inference': False,
#         'weight': 0.1,
#         'description': 'Add random noise to grids (non-reversible)'
#     },
#     'crop': {
#         'enabled': True,  # Enable crop for TTT
#         'reversible': False,
#         'use_for_ttt': True,
#         'use_for_inference': False,
#         'weight': 0.1,
#         'description': 'Random cropping augmentation (non-reversible)'
#     },
#     'duplicate': {
#         'enabled': False, 
#         'reversible': False,
#         'use_for_ttt': True,
#         'use_for_inference': True,
#         'weight': 1.0,
#         'description': 'Duplicate augmentation that creates extra copies of the same riddle'
#     },
#     'mixup': {
#         'enabled': True,  # Enable mixup for TTT
#         'reversible': False,
#         'use_for_ttt': True,
#         'use_for_inference': False,
#         'weight': 0.1,
#         'description': 'Mixup augmentation that combines tasks by adding numbers mod 10'
#     },
#     'input_output_swap': {
#         'enabled': True,  # Enable input-output swap for TTT
#         'reversible': False,
#         'use_for_ttt': True,
#         'use_for_inference': False,
#         'weight': 0.2,
#         'swap_probability': 0.3,
#         'description': 'Input-output swap augmentation with configurable probability'
#     }
# }

AUGMENTATION_CONFIG = {
    'geometric_color': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'description': 'Combined geometric + color augmentation (like original system)'
    },
    # 'order': {
    #     'enabled': True,
    #     'reversible': False,
    #     'use_for_ttt': True,
    #     'use_for_inference': False,  # Non-reversible, only for TTT
    #     'weight': 0.8,
    #     'description': 'Training example order permutation (non-reversible)'
    # },
    # 'geometric': {
    #     'enabled': False,  # Disabled in favor of geometric_color
    #     'reversible': True,
    #     'use_for_ttt': True,
    #     'use_for_inference': True,
    #     'weight': 1.0,
    #     'description': 'Geometric transformations only'
    # },
    # 'color': {
    #     'enabled': False,  # Disabled in favor of geometric_color
    #     'reversible': True,
    #     'use_for_ttt': True,
    #     'use_for_inference': True,
    #     'weight': 1.0,
    #     'description': 'Color permutations only'
    # },
    # 'order': {
    #     'enabled': True,
    #     'reversible': False,
    #     'use_for_ttt': True,
    #     'use_for_inference': False,
    #     'weight': 1.0,
    #     'description': 'Training example order permutation (non-reversible)'
    # },
    # 'noise': {
    #     'enabled': True,
    #     'reversible': False,
    #     'use_for_ttt': True,
    #     'use_for_inference': False,
    #     'weight': 0.1,
    #     'description': 'Add random noise to grids (non-reversible)'
    # },
    # 'crop': {
    #     'enabled': True,
    #     'reversible': False,
    #     'use_for_ttt': True,
    #     'use_for_inference': False,
    #     'weight': 0.1,
    #     'description': 'Random cropping augmentation (non-reversible)'
    # },
    # 'duplicate': {
    #     'enabled': False, 
    #     'reversible': False,
    #     'use_for_ttt': True,
    #     'use_for_inference': True,
    #     'weight': 1.0,  # This creates 10x duplicates instead of multiple config entries
    #     'description': 'Duplicate augmentation that creates extra copies of the same riddle'
    # },
    'mixup': {
        'enabled': True,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.1,
        'description': 'Mixup augmentation that combines tasks by adding numbers mod 10'
    },
    'input_output_swap': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.2,
        'swap_probability': 0.3,
        'description': 'Input-output swap augmentation with configurable probability'
    },
    'combine': {
        'enabled': False,  # Enable for experimental use
        'reversible': True,   # Can be reversed by splitting the combined output
        'use_for_ttt': True,
        'use_for_inference': False,  # Now usable for inference since it's reversible
        'weight': 0.1,
        'max_tasks_to_combine': 2,
        'test_board_combination_methods': ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical'], #
        'augment_train_pairs': True,  # Whether to augment/combine training pairs. If False, only test pairs are combined
        'description': 'Combines multiple riddles by merging training pairs and test boards in various ways'
    }
}


# PER-MODEL SETTINGS
MODEL_SETTINGS = {
    'google/t5gemma-s-s-ul2': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3000,
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': False,  # Disable token filtering completely for this model
            'filter_tokens_early': False,    # When token filtering is enabled, avoid early filtering due to tokenizer dropout
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.2,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            }
        },
        'training': {
            'self_ensemble_count': 2,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 2 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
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
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 6 if not USE_TPU else 5,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': False if not USE_TPU else False,
            'max_tokens_per_batch': 200000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    },       
    '/kaggle/input/codet5-large': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 2600,
            'max_target_length': 550,
            'max_generation_length': 550,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
            },
        },
        'training': {
            'self_ensemble_count': 3,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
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
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 2 if TEST_MODE else 15
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 20 if not USE_TPU else 4,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Temporarily disabled for debugging empty outputs
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    },
    '/kaggle/input/lt5-arc': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3400,
            'max_target_length': 600,
            'max_generation_length': 600,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': True,     # When token filtering is enabled, filter early since tokenizer dropout is disabled
            'tokenizer_dropout': {
                'train': {
                    'enabled': False,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            },
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.03,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'train_batch_size': 8,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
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
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 2 if TEST_MODE else 15
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 500,
            'num_beams': 2,
            'num_return_sequences': 2,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': True if not USE_TPU else False,
            'max_tokens_per_batch': 300000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,   # Temporarily disabled for debugging
            'diverse_num_groups': 2,           # Number of diverse groups
            'diverse_penalty': 0.8,            # Higher penalty for more diversity
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    },
    '/kaggle/input/codet5-small': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3000,
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': False,  # Disable token filtering completely for this model
            'filter_tokens_early': False,    # When token filtering is enabled, avoid early filtering due to tokenizer dropout
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            },
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
            },
        },
        'training': {
            'self_ensemble_count': 5,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 2 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 100000,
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
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 6 if not USE_TPU else 5,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': False if not USE_TPU else False,
            'max_tokens_per_batch': 200000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    },     
    '/kaggle/input/arc-lt5-large': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 2000,
            'max_target_length': 500,
            'max_generation_length': 500,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': True,     # When token filtering is enabled, filter early since tokenizer dropout is disabled
            'tokenizer_dropout': {
                'train': { 'enabled': False, 'rate': 0.1 },
                'inference': { 'enabled': False, 'rate': 0.1 }
            },
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
            },
        },
        'training': {
            'self_ensemble_count': 2,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.03,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 40000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'min_ttt_augmentations': 4 if TEST_MODE else 90,
            'max_ttt_augmentations': 4 if TEST_MODE else 100,
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 2 if TEST_MODE else 15
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 15,
            'num_beams': 2,
            'num_return_sequences': 2,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': True if not USE_TPU else False,
            'max_tokens_per_batch': 55000,
            'min_inference_augmentations': 4 if TEST_MODE else 90,
            'max_inference_augmentations': 4 if TEST_MODE else 100,
            # Diverse beam search settings
            'use_diverse_beam_search': False,   # Temporarily disabled for debugging
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,            # Moderate diversity penalty
            # GPU OOM handling settings
            'oom_reduction_factor': 0.5,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 3,              # Maximum number of OOM retry attempts
        }
    },
    'Qwen/Qwen3-0.6B': {
        'general': {
            'model_type': 'causal_lm',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_length': 1200,
            'enable_token_filtering': False,
            'flash_attention': {
                'enabled': False,  # Disabled for causal LM models - may need different implementation
                'require_fp16_bf16': True,
                'fallback_on_error': True,
            },
        },
        'training': {
            'self_ensemble_count': 1, 
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 8, 
            'gradient_checkpointing': True, 
            'use_bf16': True,
            'train_batch_size': 1,  # Larger batch for small model
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 10000,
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
                'low_item_threshold': 1 if TEST_MODE else 3
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 3,
            'num_beams': 1,  # Use sampling for causal LM
            'num_return_sequences': 1,
            'top_k': 40,
            'top_p': 0.9,
            'temperature': 0.8,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': False,
            'max_tokens_per_batch': 20000,
            'use_diverse_beam_search': False,
            'oom_reduction_factor': 0.5,
            'min_batch_size': 1,
            'max_oom_retries': 3,
        }
    },
    'google-t5/t5-small': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 512,  # T5-small has smaller context
            'max_target_length': 256,
            'max_generation_length': 256,
            'enable_token_filtering': False,  # Disable token filtering initially
            'filter_tokens_early': False,
            'tokenizer_dropout': {
                'train': {
                    'enabled': False,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'model_averaging': False,
            'learning_rate': 5e-4,  # Higher LR for small model
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 4,  # Smaller accumulation
            'gradient_checkpointing': False,  # Not needed for small model
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 4,  # Higher batch size for small model
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 5000,
            'logging_steps': 5,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 50,
                'max_inference_augs_per_task': 25,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 100,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 1 if TEST_MODE else 5
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 2000,
            'eval_batch_size': 16,  # Higher batch size for inference
            'num_beams': 2,  # Smaller beam size for speed
            'num_return_sequences': 2,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': False,
            'max_tokens_per_batch': 50000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable for speed in testing
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.5,
            'min_batch_size': 1,
            'max_oom_retries': 3,
        }
    },
    'google/t5gemma-2b-2b-ul2-it': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 4000,  # Increased from 2600 to handle longer prompts
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 10 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 10000,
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
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 2 if TEST_MODE else 15
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 5000,
            'eval_batch_size': 150 if not USE_TPU else 4,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable diverse beam search for T5Gemma compatibility
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    }, 
    'google/t5gemma-ml-ml-ul2': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 3400,  # Increased from 2600 to handle longer prompts
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 15 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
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
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 2 if TEST_MODE else 15
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 75 if not USE_TPU else 4,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable diverse beam search for T5Gemma compatibility
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    },     
    'google/t5gemma-9b-2b-ul2-it': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 3400,  # Increased from 2600 to handle longer prompts
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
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
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 2 if TEST_MODE else 15
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 25 if not USE_TPU else 4,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable diverse beam search for T5Gemma compatibility
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    },
    'google/t5gemma-s-s-ul2': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3000,
            'max_target_length': 600,
            'max_generation_length': 600,
            'enable_token_filtering': False,  # Disable token filtering for T5Gemma initially
            'filter_tokens_early': False,
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': False,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'model_averaging': False,
            'learning_rate': 5e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 8,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 30 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 200000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 100,
                'max_inference_augs_per_task': 50,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 500,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 2 if TEST_MODE else 10
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 80,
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
            'max_tokens_per_batch': 100000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Keep disabled for T5Gemma compatibility
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.3,
            'min_batch_size': 1,
            'max_oom_retries': 5,
        }
    },
    'local-dummy-model': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': False, # Test 0-shot locally
            'ttt_enabled': True,
            'max_input_length': 512,
            'max_target_length': 256,
            'max_generation_length': 256,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': True,     # When token filtering is enabled, filter early for local testing
            'flash_attention': {
                'enabled': False,  # Disabled for local dummy model
                'require_fp16_bf16': True,
                'fallback_on_error': True,
            },
        },
        'training': {
            'self_ensemble_count': 2,
            'model_averaging': True,
            'target_total_ttt_items': 10,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 5,
                'max_inference_augs_per_task': 3,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 1.0,
                'min_total_targets': 5,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 1 if TEST_MODE else 2
            },
        },
        'inference': {
            'target_total_inference_items': 10,
            'eval_batch_size': 2,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for dummy model
            'diverse_num_groups': 2,
            'diverse_penalty': 0.5,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.5,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 3,              # Maximum number of OOM retry attempts
        }
    }
}

# =============================================================================
# PRETRAINING CONFIGURATION
# =============================================================================

# Pre-training mode configuration
PRETRAINING_ENABLED = _env_vars.get('PRETRAINING_ENABLED', False)  # Enable pre-training mode

# Pre-training dataset configuration
PRETRAINING_DATASET_CONFIG = {
    'dataset_files': [
        # Add your pre-training dataset file paths here
        # Example: 'path/to/pretraining_data1.csv.gz',
        # Example: 'path/to/pretraining_data2.csv.gz',
    ],
    'max_samples_per_file': 50000,  # Maximum samples to load from each file
    'total_max_samples': 200000,    # Maximum total samples for pre-training
    'shuffle_files': True,          # Shuffle the order of dataset files
    'sample_fraction': 1.0,         # Fraction of each file to use (1.0 = use all)
}

# Pre-training augmentation configuration (using flax_pod_trainer_hydra.py methods)
PRETRAINING_AUGMENTATION_CONFIG = {
    # Character answer reversal augmentation
    'char_answer_reversal_enabled': True,
    'char_answer_reversal_fraction': 0.15,
    
    # Multi-answer augmentation (from flax_pod_trainer_hydra.py)
    'multi_answer_aug_percent': 0.12,
    'multi_answer_max_answers': 4,
    
    # Span masking augmentation
    'apply_span_masking': True,
    'span_masking_apply_percentage': 0.08,
    'span_masking_augmentation_count': 8,
    'span_masking_min_percent': 0.01,
    'span_masking_max_percent': 0.2,
    'span_masking_include_answer_percent': 0.45,
    'span_masking_preprompt_length': 0,
    'sequential_parts_split': 0,
    
    # Word reversal augmentations
    'word_prompt_reversal_fraction': 0.06,
    'word_answer_reversal_fraction': 0.06,
    'word_both_reversal_fraction': 0.04,
    
    # Span corruption augmentation
    'span_corruption_probability': 0.18,
    'span_corruption_mean_length': 3,
    'span_corruption_augmentation_probability': 0.12,
}

# Pre-training model configuration
PRETRAINING_MODEL_CONFIG = {
    # Training configuration for GPU mode (PyTorch)
    'gpu_training': {
        'per_device_train_batch_size': 2,
        'gradient_accumulation_steps': 32,
        'learning_rate': 3e-5,
        'weight_decay': 0.01,
        'num_train_epochs': 1,
        'warmup_ratio': 0.1,
        'logging_steps': 50,
        'save_steps': 2000,
        'save_total_limit': 3,
        'dataloader_num_workers': 4,
        'use_bf16': True,
        'use_fp16': False,
        'use_gradient_checkpointing': True,
        'max_grad_norm': 1.0,
        'lr_scheduler_type': 'linear',
        'seed': 42,
    },
    
    # Training configuration for TPU mode (JAX/Flax)
    'tpu_training': {
        'per_device_train_batch_size': 8,
        'gradient_accumulation_steps': 8,
        'learning_rate': 5e-5,
        'weight_decay': 0.01,
        'num_train_epochs': 1,
        'warmup_steps': 1000,
        'logging_steps': 100,
        'save_steps': 2000,
        'adam_beta1': 0.9,
        'adam_beta2': 0.999,
        'adam_epsilon': 1e-8,
        'label_smoothing_factor': 0.1,
        'use_gradient_checkpointing': True,
        'dtype': 'bfloat16',
        'seed': 42,
        
        # Stochastic Weight Perturbation (from flax_pod_trainer_hydra.py)
        'use_swp': True,
        'swp_steps': 150,
        'swp_ratio': 0.008,
        'swp_tensor_perturb_prob': 0.15,
        
        # Layer dropout (from flax_pod_trainer_hydra.py)
        'layer_dropout_rate': 0.1,
        'layer_dropout_exclude_layers': [0, -1],  # Exclude first and last layers
        
        # Additional Flax-specific settings
        'reset_lr_each_epoch': False,
        'shuffle_training_data': True,
        'random_dataset_order': True,
        'non_arc_data_percentage': 0.0,  # Use only ARC-style data for pre-training
        
        # Tokenizer dropout (from flax_pod_trainer_hydra.py)
        'tokenizer_dropout': {
            'enabled': True,
            'rate': 0.15,
        }
    },
    
    # Model and tokenizer configuration
    'max_source_length': 3200,
    'max_target_length': 1200,
    'max_generation_length': 1000,
    'preprocessing_num_workers': 8,
}

# Pre-training paths configuration
def get_pretraining_paths():
    """Get pre-training specific paths"""
    if IS_KAGGLE:
        return {
            'base_model_path': '/kaggle/input',  # Base path for input models
            'output_base_path': '/kaggle/working/pretrained_models',
            'dataset_base_path': '/kaggle/input',
            'temp_path': '/kaggle/working/pretraining_temp',
        }
    elif IS_SKYPILOT:
        return {
            'base_model_path': '/mnt/models',
            'output_base_path': '/mnt/pretrained_models', 
            'dataset_base_path': '/mnt/datasets',
            'temp_path': '/mnt/pretraining_temp',
        }
    else:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return {
            'base_model_path': os.path.join(project_root, 'models'),
            'output_base_path': os.path.join(project_root, 'pretrained_models'),
            'dataset_base_path': os.path.join(project_root, 'datasets'),
            'temp_path': os.path.join(project_root, 'temp', 'pretraining'),
        }

PRETRAINING_PATHS = get_pretraining_paths()

# Pre-training execution modes
PRETRAINING_MODES = {
    'full': {
        'description': 'Full pre-training with all augmentations',
        'enable_all_augmentations': True,
        'max_samples': None,  # Use all available samples
    },
    'fast': {
        'description': 'Fast pre-training with reduced augmentations for testing',
        'enable_all_augmentations': False,
        'max_samples': 10000,
        'augmentation_overrides': {
            'char_answer_reversal_fraction': 0.05,
            'multi_answer_aug_percent': 0.05,
            'span_masking_apply_percentage': 0.03,
        }
    },
    'test': {
        'description': 'Minimal pre-training for testing',
        'enable_all_augmentations': False,
        'max_samples': 1000,
        'augmentation_overrides': {
            'char_answer_reversal_fraction': 0.02,
            'multi_answer_aug_percent': 0.02,
            'span_masking_apply_percentage': 0.01,
        }
    }
}

# Get current pre-training mode from environment or default
PRETRAINING_MODE = _env_vars.get('PRETRAINING_MODE', 'full')
if PRETRAINING_MODE not in PRETRAINING_MODES:
    print(f"Warning: Unknown pretraining mode '{PRETRAINING_MODE}', defaulting to 'full'")
    PRETRAINING_MODE = 'full'

# Helper function to get merged pretraining config
def get_pretraining_config():
    """Get complete pre-training configuration with mode-specific overrides"""
    base_config = {
        'datasets': PRETRAINING_DATASET_CONFIG,
        'augmentations': PRETRAINING_AUGMENTATION_CONFIG.copy(),
        'model': PRETRAINING_MODEL_CONFIG,
        'paths': PRETRAINING_PATHS,
        'mode': PRETRAINING_MODE,
        'enabled': PRETRAINING_ENABLED,
        'use_tpu': USE_TPU,
    }
    
    # Apply mode-specific overrides
    mode_config = PRETRAINING_MODES[PRETRAINING_MODE]
    
    if not mode_config.get('enable_all_augmentations', True):
        # Disable some augmentations for faster modes
        for key in ['word_prompt_reversal_fraction', 'word_answer_reversal_fraction', 
                    'word_both_reversal_fraction', 'span_corruption_probability']:
            base_config['augmentations'][key] = 0.0
    
    # Apply augmentation overrides
    if 'augmentation_overrides' in mode_config:
        base_config['augmentations'].update(mode_config['augmentation_overrides'])
    
    # Apply sample limit
    if mode_config.get('max_samples'):
        base_config['datasets']['total_max_samples'] = mode_config['max_samples']
    
    return base_config

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_nested_setting(setting_name, section, default_value, model_path=None):
    """
    Get a setting from model configuration with fallback to default.
    Automatically handles model type (causal LM vs seq2seq) differences.
    
    Args:
        setting_name (str): Name of the setting
        section (str): Section name ('general', 'training', 'inference')
        default_value: Default value if setting not found
        model_path (str, optional): Model path to get settings for
        
    Returns:
        The setting value or default_value if not found
    """
    # If no specific model path, try to get from first model in MODEL_PATHS
    if model_path is None and MODEL_PATHS:
        model_path = MODEL_PATHS[0]
    
    if model_path and model_path in MODEL_SETTINGS:
        model_config = MODEL_SETTINGS[model_path]
        if section in model_config and setting_name in model_config[section]:
            return model_config[section][setting_name]
    
    # Handle causal LM specific settings
    if model_path:
        # Get model type from config
        model_type = 'seq2seq'  # default
        if model_path in MODEL_SETTINGS:
            model_config = MODEL_SETTINGS[model_path]
            if 'general' in model_config:
                model_type = model_config['general'].get('model_type', 'seq2seq')
        
        if model_type == 'causal_lm':
            # Map seq2seq settings to causal LM equivalents
            if setting_name == 'max_input_length':
                max_length = get_nested_setting('max_length', section, 4096, model_path)
                return max_length if max_length is not None else (default_value if default_value is not None else 4096)
            elif setting_name == 'max_target_length':
                # For causal LM, target length is part of the total max_length
                max_length = get_nested_setting('max_length', section, 4096, model_path)  # Use reasonable default
                if max_length is None:
                    max_length = 4096
                if default_value is None:
                    default_value = 512
                return min(max_length // 4, default_value)  # Reserve 1/4 for generation
            elif setting_name == 'max_generation_length':
                # For causal LM models, use a reasonable generation length, not the full max_length
                if model_type == 'causal_lm':
                    return default_value if default_value is not None else 600
                else:
                    max_length = get_nested_setting('max_length', section, 4096, model_path)
                    return max_length if max_length is not None else (default_value if default_value is not None else 600)
    
    return default_value

def get_model_type(model_path):
    """Get the model type for a given model path from config"""
    if model_path in MODEL_SETTINGS:
        model_config = MODEL_SETTINGS[model_path]
        if 'general' in model_config:
            return model_config['general'].get('model_type', 'seq2seq')
    return 'seq2seq'  # default

def is_causal_lm(model_path):
    """Check if a model is a causal LM (decoder-only) model"""
    return get_model_type(model_path) == 'causal_lm'

def is_seq2seq(model_path):
    """Check if a model is a seq2seq (encoder-decoder) model"""
    return get_model_type(model_path) == 'seq2seq'

def get_causal_lm_config():
    """Get causal LM configuration"""
    return CAUSAL_LM_CONFIG

# =============================================================================
# CYCLIC FORWARD PASS REVISION (CFPR) WRAPPER CONFIGURATION
# =============================================================================

# Global toggle for the CFPR iterative wrapper system. If False, it won't be used
# regardless of per-model settings.
CFPR_ENABLED = True

# Default configuration for the CFPR wrapper. These can be overridden in
# the `cfpr` section of a model's settings in MODEL_SETTINGS.
CFPR_DEFAULT_CONFIG = {
    'enabled': True,  # Whether to use the CFPR wrapper for a specific model
    
    # --- Training (TTT) Settings ---
    'num_cycles_train': 6,  # Number of reasoning cycles during training
    'random_cycles_train': True,  # Use random number of cycles (1 to num_cycles_train) during training
    
    # --- Inference Settings ---
    'num_cycles_inference': 6,  # Number of reasoning cycles during inference
    'adaptive_stopping_inference': True,  # Enable early stopping if output converges
    'convergence_threshold': 1.0, # Similarity threshold for adaptive stopping
    
    # --- Architecture Settings ---
    'controller_hidden_size': 512,  # Hidden dimension of the GRU controller.
                                    # Should ideally match the T5 model's hidden size (d_model).
    'context_injection_method': 'gated', # Method to inject context ('gated' or 'additive')
    
    # --- Persistence Settings ---
    'checkpoint_dir': './cfpr_checkpoints',  # Directory to save/load CFPR parameters
    
    # --- Visualization Settings ---
    'show_visualization': True,    # Enable terminal visualization of CFPR cycles
    'visualization_delay': 0.3      # Delay between cycle displays (seconds)
}

# =============================================================================
# CONFIG VALIDATION FUNCTIONS
# =============================================================================

def validate_model_config(model_path, model_config):
    """
    Validate model configuration for common incompatibilities and issues.
    
    Args:
        model_path (str): Path/name of the model
        model_config (dict): Model configuration dictionary
        
    Raises:
        ValueError: If configuration contains incompatible settings
    """
    # Check CFPR + beam search incompatibility
    cfpr_enabled = model_config.get('cfpr', {}).get('enabled', False)
    num_beams = model_config.get('inference', {}).get('num_beams', 1)
    
    if cfpr_enabled and num_beams > 1:
        print(f"⚠️  Warning for model '{model_path}': CFPR (enabled=True) is incompatible with beam search (num_beams={num_beams}).")
        print(f"   CFPR provides diversity through iterative reasoning cycles. Auto-correcting to num_beams=1.")
        # Auto-correct the configuration
        model_config.setdefault('inference', {})['num_beams'] = 1
        model_config['inference']['num_return_sequences'] = 1  # Also fix return sequences

def validate_all_model_configs():
    """Validate all model configurations in MODEL_SETTINGS"""
    for model_path, model_config in MODEL_SETTINGS.items():
        try:
            validate_model_config(model_path, model_config)
        except ValueError as e:
            print(f"❌ {e}")
            raise

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def debug_print(*args, **kwargs):
    """Print debug messages only if DEBUG_MODE is enabled"""
    if DEBUG_MODE:
        print("[DEBUG]", *args, **kwargs)

def verbose_print(*args, **kwargs):
    """Print verbose messages only if VERBOSE_LOGGING is enabled"""
    if VERBOSE_LOGGING:
        print("[VERBOSE]", *args, **kwargs)

# =============================================================================
# NOTEBOOK OVERRIDE MECHANISM
# =============================================================================

def deep_update(d, u):
    """
    Recursively update a dictionary.
    If a key in u exists in d and both values are dicts, update d's value recursively.
    Otherwise, set d's value to u's value.
    """
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = deep_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d

def apply_notebook_config(notebook_config=None, notebook_model_settings=None, notebook_augmentation_config=None):
    """Apply configuration from Kaggle notebook to override defaults"""
    global TEST_MODE, TEST_MODE_NUM_TASKS, TEST_MODE_TTT_ITEMS, TEST_MODE_INFERENCE_ITEMS
    global GLOBAL_TTT_ENABLED, EXPAND_FACTOR, PRUNE_FACTOR
    global MODEL_PATHS, MODEL_SETTINGS, DATA_PATH
    global DEBUG_MODE, VERBOSE_LOGGING, RUN_TITLE
    global TOTAL_TIME, BUFFER_TIME, START_TIME
    global USE_TPU, AUGMENTATION_CONFIG

    if notebook_config:
        # Override main config values
        TEST_MODE = notebook_config.get('TEST_MODE', TEST_MODE)
        TEST_MODE_NUM_TASKS = notebook_config.get('TEST_MODE_NUM_TASKS', TEST_MODE_NUM_TASKS)
        TEST_MODE_TTT_ITEMS = notebook_config.get('TEST_MODE_TTT_ITEMS', TEST_MODE_TTT_ITEMS)
        TEST_MODE_INFERENCE_ITEMS = notebook_config.get('TEST_MODE_INFERENCE_ITEMS', TEST_MODE_INFERENCE_ITEMS)
        GLOBAL_TTT_ENABLED = notebook_config.get('GLOBAL_TTT_ENABLED', GLOBAL_TTT_ENABLED)
        EXPAND_FACTOR = notebook_config.get('EXPAND_FACTOR', EXPAND_FACTOR)
        PRUNE_FACTOR = notebook_config.get('PRUNE_FACTOR', PRUNE_FACTOR)

        # Override debug settings
        DEBUG_MODE = notebook_config.get('DEBUG_MODE', DEBUG_MODE)
        VERBOSE_LOGGING = notebook_config.get('VERBOSE_LOGGING', VERBOSE_LOGGING)
        RUN_TITLE = notebook_config.get('RUN_TITLE', RUN_TITLE)

        # Override TPU setting
        USE_TPU = notebook_config.get('USE_TPU', USE_TPU)

        # Override timing settings
        if 'TOTAL_TIME_HOURS' in notebook_config:
            TOTAL_TIME = notebook_config['TOTAL_TIME_HOURS'] * 60 * 60  # Convert hours to seconds
        elif 'TOTAL_TIME_MINUTES' in notebook_config:
            TOTAL_TIME = notebook_config['TOTAL_TIME_MINUTES'] * 60  # Convert minutes to seconds

        if 'BUFFER_TIME_MINUTES' in notebook_config:
            BUFFER_TIME = notebook_config['BUFFER_TIME_MINUTES'] * 60  # Convert minutes to seconds

        # Reset start time if specified (useful for notebook restarts)
        if 'RESET_START_TIME' in notebook_config and notebook_config['RESET_START_TIME']:
            START_TIME = time.time()

        # Override paths
        if 'MODEL_PATHS' in notebook_config:
            MODEL_PATHS = notebook_config['MODEL_PATHS']
        if 'DATA_PATH' in notebook_config:
            DATA_PATH = notebook_config['DATA_PATH']
            
        # Regenerate RUN_TITLE if not explicitly overridden
        if 'RUN_TITLE' not in notebook_config:
            RUN_TITLE = generate_auto_run_title()

    if notebook_model_settings:
        # Override model settings using deep update
        for model_key, notebook_settings_for_model in notebook_model_settings.items():
            if model_key in MODEL_SETTINGS and \
               isinstance(MODEL_SETTINGS[model_key], collections.abc.Mapping) and \
               isinstance(notebook_settings_for_model, collections.abc.Mapping):
                deep_update(MODEL_SETTINGS[model_key], notebook_settings_for_model)
            else:
                # If model_key not in MODEL_SETTINGS or types don't allow deep merge,
                # replace entire model config
                MODEL_SETTINGS[model_key] = notebook_settings_for_model

    if notebook_augmentation_config:
        # Override augmentation settings using deep update
        for aug_key, notebook_aug_settings in notebook_augmentation_config.items():
            if aug_key in AUGMENTATION_CONFIG and \
               isinstance(AUGMENTATION_CONFIG[aug_key], collections.abc.Mapping) and \
               isinstance(notebook_aug_settings, collections.abc.Mapping):
                deep_update(AUGMENTATION_CONFIG[aug_key], notebook_aug_settings)
            else:
                # If aug_key not in AUGMENTATION_CONFIG or types don't allow deep merge,
                # replace entire augmentation config
                AUGMENTATION_CONFIG[aug_key] = notebook_aug_settings


# =============================================================================
# GRID SEARCH SYSTEM
# =============================================================================

import itertools
import copy

class GridSearch:
    """
    Grid search system for hyperparameter optimization
    Allows testing different combinations of parameters with test_mode overrides
    """
    
    def __init__(self, test_mode_overrides=None):
        """
        Initialize grid search
        
        Args:
            test_mode_overrides (dict): Override test mode settings
                - num_tasks: Number of tasks to test on
                - ttt_items: Number of TTT items per run  
                - inference_items: Number of inference items per run
        """
        self.test_mode_overrides = test_mode_overrides or {}
        self.parameter_grids = {}
        self.fixed_parameters = {}
        self.current_combination = None
        self.results = []
        
    def add_parameter_grid(self, grid_name, parameters):
        """
        Add a parameter grid for search
        
        Args:
            grid_name (str): Name of the parameter grid
            parameters (dict): Dictionary of parameter names to lists of values
                               e.g., {'learning_rate': [1e-5, 3e-5, 5e-5]}
        """
        self.parameter_grids[grid_name] = parameters
        
    def add_fixed_parameters(self, parameters):
        """
        Add fixed parameters that won't be searched over
        
        Args:
            parameters (dict): Fixed parameter values
        """
        self.fixed_parameters.update(parameters)
        
    def generate_combinations(self):
        """
        Generate all parameter combinations from the grids
        
        Returns:
            list: List of parameter combination dictionaries
        """
        combinations = []
        
        for grid_name, grid_params in self.parameter_grids.items():
            # Get all parameter names and their value lists
            param_names = list(grid_params.keys())
            param_values = [grid_params[name] for name in param_names]
            
            # Generate all combinations using itertools.product
            for combination in itertools.product(*param_values):
                combo_dict = {
                    'grid_name': grid_name,
                    'combination_id': len(combinations),
                    'parameters': dict(zip(param_names, combination))
                }
                
                # Add fixed parameters
                combo_dict['parameters'].update(self.fixed_parameters)
                
                # Add test mode overrides if specified
                if self.test_mode_overrides:
                    combo_dict['test_mode_overrides'] = self.test_mode_overrides.copy()
                
                combinations.append(combo_dict)
                
        return combinations
    
    def apply_combination(self, combination, model_settings=None, augmentation_config=None):
        """
        Apply a parameter combination to model settings and config
        
        Args:
            combination (dict): Parameter combination from generate_combinations()
            model_settings (dict): Model settings to modify (optional)
            augmentation_config (dict): Augmentation config to modify (optional)
            
        Returns:
            tuple: (modified_config, modified_model_settings, modified_augmentation_config)
        """
        self.current_combination = combination
        
        # Create deep copies to avoid modifying originals
        if model_settings is None:
            model_settings = copy.deepcopy(MODEL_SETTINGS)
        else:
            model_settings = copy.deepcopy(model_settings)
            
        if augmentation_config is None:
            augmentation_config = copy.deepcopy(AUGMENTATION_CONFIG)
        else:
            augmentation_config = copy.deepcopy(augmentation_config)
        
        # Apply parameter combination
        params = combination['parameters']
        
        # Handle test mode overrides
        config_overrides = {}
        if 'test_mode_overrides' in combination:
            overrides = combination['test_mode_overrides']
            config_overrides['TEST_MODE'] = True
            config_overrides['TEST_MODE_NUM_TASKS'] = overrides.get('num_tasks', TEST_MODE_NUM_TASKS)
            config_overrides['TEST_MODE_TTT_ITEMS'] = overrides.get('ttt_items', TEST_MODE_TTT_ITEMS)
            config_overrides['TEST_MODE_INFERENCE_ITEMS'] = overrides.get('inference_items', TEST_MODE_INFERENCE_ITEMS)
        
        # Apply parameters to model settings
        for param_name, param_value in params.items():
            self._apply_parameter_to_models(param_name, param_value, model_settings, config_overrides)
        
        # Apply parameters to augmentation config
        for param_name, param_value in params.items():
            if param_name.startswith('aug_'):
                # Extract augmentation name and property
                if param_name.endswith('_enabled'):
                    aug_name = param_name[4:-8]  # Remove 'aug_' prefix and '_enabled' suffix
                    if aug_name in augmentation_config:
                        augmentation_config[aug_name]['enabled'] = param_value
                elif param_name.endswith('_weight'):
                    aug_name = param_name[4:-7]  # Remove 'aug_' prefix and '_weight' suffix
                    if aug_name in augmentation_config:
                        augmentation_config[aug_name]['weight'] = param_value
        
        return config_overrides, model_settings, augmentation_config
    
    def _apply_parameter_to_models(self, param_name, param_value, model_settings, config_overrides):
        """Apply parameter to all models or specific sections"""
        
        # Handle test mode overrides for model settings
        if param_name in ['num_tasks', 'ttt_items', 'inference_items']:
            if param_name == 'ttt_items':
                for model_path in model_settings:
                    if 'training' in model_settings[model_path]:
                        model_settings[model_path]['training']['target_total_ttt_items'] = param_value
            elif param_name == 'inference_items':
                for model_path in model_settings:
                    if 'inference' in model_settings[model_path]:
                        model_settings[model_path]['inference']['target_total_inference_items'] = param_value
            return
        
        # Apply to all models
        for model_path in model_settings:
            model_config = model_settings[model_path]
            
            # Try to apply to appropriate section
            if param_name in ['learning_rate', 'weight_decay', 'num_train_epochs', 
                             'gradient_accumulation_steps', 'train_batch_size', 'use_bf16', 'use_fp16',
                             'self_ensemble_count', 'model_averaging']:
                if 'training' in model_config:
                    model_config['training'][param_name] = param_value
                    
            elif param_name in ['eval_batch_size', 'num_beams', 'num_return_sequences',
                               'top_k', 'top_p', 'temperature', 'use_diverse_beam_search',
                               'diverse_num_groups', 'diverse_penalty']:
                if 'inference' in model_config:
                    model_config['inference'][param_name] = param_value
                    
            elif param_name in ['max_input_length', 'max_target_length', 'max_generation_length',
                               'ttt_enabled', 'airv_enabled']:
                if 'general' in model_config:
                    model_config['general'][param_name] = param_value
            
            else:
                # Try to find the parameter in any section
                for section in ['general', 'training', 'inference']:
                    if section in model_config and param_name in model_config[section]:
                        model_config[section][param_name] = param_value
                        break
    
    def log_result(self, combination, metrics, metadata=None):
        """
        Log results for a parameter combination
        
        Args:
            combination (dict): Parameter combination that was tested
            metrics (dict): Performance metrics (score, accuracy, etc.)
            metadata (dict): Additional metadata (timing, etc.)
        """
        result = {
            'combination_id': combination['combination_id'],
            'grid_name': combination['grid_name'],
            'parameters': combination['parameters'],
            'metrics': metrics,
            'metadata': metadata or {},
            'timestamp': time.time()
        }
        
        if 'test_mode_overrides' in combination:
            result['test_mode_overrides'] = combination['test_mode_overrides']
            
        self.results.append(result)
    
    def get_best_combination(self, metric_name='score', maximize=True):
        """
        Get the best parameter combination based on a metric
        
        Args:
            metric_name (str): Name of the metric to optimize
            maximize (bool): Whether to maximize (True) or minimize (False) the metric
            
        Returns:
            dict: Best parameter combination and its results
        """
        if not self.results:
            return None
            
        best_result = None
        best_value = float('-inf') if maximize else float('inf')
        
        for result in self.results:
            if metric_name in result['metrics']:
                value = result['metrics'][metric_name]
                if maximize and value > best_value:
                    best_value = value
                    best_result = result
                elif not maximize and value < best_value:
                    best_value = value
                    best_result = result
        
        return best_result
    
    def save_results(self, filepath):
        """Save grid search results to file"""
        with open(filepath, 'w') as f:
            json.dump({
                'parameter_grids': self.parameter_grids,
                'fixed_parameters': self.fixed_parameters,
                'test_mode_overrides': self.test_mode_overrides,
                'results': self.results,
                'summary': {
                    'total_combinations': len(self.results),
                    'best_result': self.get_best_combination() if self.results else None
                }
            }, f, indent=2, default=str)
    
    def load_results(self, filepath):
        """Load grid search results from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.parameter_grids = data['parameter_grids']
            self.fixed_parameters = data['fixed_parameters']
            self.test_mode_overrides = data.get('test_mode_overrides', {})
            self.results = data['results']

# Pre-defined parameter grids for common use cases
STANDARD_PARAMETER_GRIDS = {
    'learning_rate_sweep': {
        'learning_rate': [1e-5, 3e-5, 5e-5, 1e-4]
    },
    
    'batch_size_sweep': {
        'train_batch_size': [1, 2, 4],
        'eval_batch_size': [5, 10, 20]
    },
    
    'beam_search_sweep': {
        'num_beams': [1, 2, 4],
        'num_return_sequences': [1, 2, 4],
        'diverse_num_groups': [1, 2, 3],
        'diverse_penalty': [0.3, 0.5, 0.8]
    },
    
    'generation_params_sweep': {
        'top_k': [20, 50, 100],
        'top_p': [0.8, 0.9, 0.95],
        'temperature': [0.0, 0.1, 0.3]
    },
    
    'augmentation_sweep': {
        'aug_combined_enabled': [True, False],
        'aug_noise_enabled': [True, False],
        'aug_noise_weight': [0.1, 0.2, 0.3],
        'aug_crop_enabled': [True, False],
        'aug_mixup_enabled': [True, False]
    },
    
    'ttt_inference_items_sweep': {
        'ttt_items': [500, 1000, 2000],
        'inference_items': [100, 200, 500]
    },
    
    'mixed_precision_sweep': {
        'use_bf16': [True, False],
        'use_fp16': [True, False],
        'use_mixed_precision_inference': [True, False]
    }
}

def create_grid_search(grid_names=None, test_mode_overrides=None, custom_grids=None):
    """
    Create a grid search instance with predefined or custom parameter grids
    
    Args:
        grid_names (list): Names of predefined grids to use
        test_mode_overrides (dict): Test mode overrides
        custom_grids (dict): Custom parameter grids
        
    Returns:
        GridSearch: Configured grid search instance
    """
    gs = GridSearch(test_mode_overrides=test_mode_overrides)
    
    # Add predefined grids
    if grid_names:
        for grid_name in grid_names:
            if grid_name in STANDARD_PARAMETER_GRIDS:
                gs.add_parameter_grid(grid_name, STANDARD_PARAMETER_GRIDS[grid_name])
            else:
                print(f"Warning: Unknown predefined grid '{grid_name}'")
    
    # Add custom grids
    if custom_grids:
        for grid_name, grid_params in custom_grids.items():
            gs.add_parameter_grid(grid_name, grid_params)
    
    return gs

# =============================================================================
# RUN TRACKING AND LOGGING SYSTEM
# =============================================================================

import uuid
import json
from datetime import datetime

def generate_run_id():
    """Generate a unique run ID"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    return f"run_{timestamp}_{unique_id}"

def get_run_logs_dir():
    """Get the directory for storing run logs"""
    if IS_KAGGLE:
        return "/kaggle/working/run_logs"
    elif IS_SKYPILOT:
        logs_dir = os.environ.get('LOGS_DIR', '/mnt/logs')
        return os.path.join(logs_dir, "run_logs")
    else:
        PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(PROJECT_ROOT, "run_logs")

def ensure_run_logs_dir():
    """Ensure the run logs directory exists"""
    run_logs_dir = get_run_logs_dir()
    os.makedirs(run_logs_dir, exist_ok=True)
    return run_logs_dir

class RunLogger:
    """Centralized run logging system"""
    
    def __init__(self, run_id=None):
        self.run_id = run_id or generate_run_id()
        self.run_logs_dir = ensure_run_logs_dir()
        self.run_log_file = os.path.join(self.run_logs_dir, f"{self.run_id}.json")
        self.start_time = time.time()
        
        # Initialize run log structure
        self.run_data = {
            "run_id": self.run_id,
            "run_title": RUN_TITLE,
            "start_time": self.start_time,
            "start_time_formatted": datetime.fromtimestamp(self.start_time).isoformat(),
            "environment": "kaggle" if IS_KAGGLE else "local",
            "test_mode": TEST_MODE,
            "config": {
                "test_mode_num_tasks": TEST_MODE_NUM_TASKS,
                "test_mode_ttt_items": TEST_MODE_TTT_ITEMS,
                "test_mode_inference_items": TEST_MODE_INFERENCE_ITEMS,
                "global_ttt_enabled": GLOBAL_TTT_ENABLED,
                "expand_factor": EXPAND_FACTOR,
                "prune_factor": PRUNE_FACTOR,
                "total_time": TOTAL_TIME,
                "buffer_time": BUFFER_TIME,
                "debug_mode": DEBUG_MODE,
                "verbose_logging": VERBOSE_LOGGING
            },
            "models": [],
            "task_stats": {},
            "overall_stats": {},
            "scoring_results": {},
            "end_time": None,
            "end_time_formatted": None,
            "total_duration": None,
            "status": "running"
        }
        
        # Save initial run data
        self.save_run_data()
    
    def log_model_start(self, model_path, model_settings):
        """Log the start of processing a model"""
        model_data = {
            "model_path": model_path,
            "model_basename": os.path.basename(model_path),
            "start_time": time.time(),
            "settings": model_settings,
            "runs": [],
            "status": "running"
        }
        self.run_data["models"].append(model_data)
        self.save_run_data()
        return len(self.run_data["models"]) - 1  # Return model index
    
    def log_model_run(self, model_idx, run_num, run_stats):
        """Log statistics for a model run"""
        if model_idx < len(self.run_data["models"]):
            run_data = {
                "run_number": run_num,
                "start_time": run_stats.get("start_time", time.time()),
                "duration": run_stats.get("duration", 0),
                "ttt_items": run_stats.get("ttt_items", 0),
                "inference_items": run_stats.get("inference_items", 0),
                "active_tasks_before": run_stats.get("active_tasks_before", 0),
                "active_tasks_after": run_stats.get("active_tasks_after", 0),
                "raw_outputs": run_stats.get("raw_outputs", 0),
                "parsed_outputs": run_stats.get("parsed_outputs", 0),
                "valid_outputs": run_stats.get("valid_outputs", 0)
            }
            self.run_data["models"][model_idx]["runs"].append(run_data)
            self.save_run_data()
    
    def log_model_end(self, model_idx):
        """Log the end of processing a model"""
        if model_idx < len(self.run_data["models"]):
            self.run_data["models"][model_idx]["end_time"] = time.time()
            self.run_data["models"][model_idx]["status"] = "completed"
            self.save_run_data()
    
    def log_task_stats(self, task_stats):
        """Log overall task statistics"""
        self.run_data["task_stats"] = task_stats
        self.save_run_data()
    
    def log_overall_stats(self, overall_stats):
        """Log overall processing statistics"""
        self.run_data["overall_stats"] = overall_stats
        self.save_run_data()
    
    def log_scoring_results(self, scoring_results):
        """Log scoring results if available"""
        self.run_data["scoring_results"] = scoring_results
        self.save_run_data()
    
    def finalize_run(self, status="completed"):
        """Mark the run as completed and log final statistics"""
        self.run_data["end_time"] = time.time()
        self.run_data["end_time_formatted"] = datetime.fromtimestamp(self.run_data["end_time"]).isoformat()
        self.run_data["total_duration"] = self.run_data["end_time"] - self.run_data["start_time"]
        self.run_data["status"] = status
        self.save_run_data()
    
    def save_run_data(self):
        """Save run data to file"""
        try:
            with open(self.run_log_file, 'w') as f:
                json.dump(self.run_data, f, indent=2, default=str)
        except Exception as e:
            print(f"Warning: Failed to save run log: {e}")

def get_all_run_logs():
    """Get all run logs sorted by start time (newest first)"""
    run_logs_dir = get_run_logs_dir()
    if not os.path.exists(run_logs_dir):
        return []
    
    run_logs = []
    for filename in os.listdir(run_logs_dir):
        if filename.endswith('.json') and filename.startswith('run_'):
            try:
                with open(os.path.join(run_logs_dir, filename), 'r') as f:
                    run_data = json.load(f)
                    run_logs.append(run_data)
            except Exception as e:
                print(f"Warning: Failed to load run log {filename}: {e}")
    
    # Sort by start time, newest first
    run_logs.sort(key=lambda x: x.get('start_time', 0), reverse=True)
    return run_logs

# Global run logger instance (will be initialized in main.py)
current_run_logger = None

