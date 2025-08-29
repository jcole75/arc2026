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
TEST_MODE_NUM_TASKS = 100
TEST_MODE_TTT_ITEMS = 5000
TEST_MODE_INFERENCE_ITEMS = 2000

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
# Parse USE_TPU from environment variables with proper boolean conversion
_use_tpu_raw = _env_vars.get('USE_TPU', os.environ.get('USE_TPU', 'True'))
USE_TPU = _use_tpu_raw.lower() in ('true', '1', 'yes') if isinstance(_use_tpu_raw, str) else bool(_use_tpu_raw)  # Enable TPU for TPU systems, can be overridden
                                          # Set to True to use JAX/Flax TPU training and inference
                                          # NOTE: Diverse beam search is only supported with PyTorch (USE_TPU=False)
TEST_SIZE = 0.0 # Used in src/main.py for dataset splitting
GLOBAL_TTT_ENABLED = True  # Global toggle for TTT training
EXPAND_FACTOR = 0
PRUNE_FACTOR = 0

# MODEL PRESERVATION
# Optional flag to preserve previously fine-tuned model artifacts between runs.
# Default is False to keep existing behavior (clean directory before each run).
# Can be enabled via environment variable PRESERVE_FINETUNED_MODEL=true
_preserve_ft_raw = _env_vars.get('PRESERVE_FINETUNED_MODEL', os.environ.get('PRESERVE_FINETUNED_MODEL', 'False'))
PRESERVE_FINETUNED_MODEL = _preserve_ft_raw.lower() in ('true', '1', 'yes') if isinstance(_preserve_ft_raw, str) else bool(_preserve_ft_raw)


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
            # "/kaggle/input/arc-1-5-json/challenges.json"
            # "/kaggle/input/arc-prize-2025/arc-agi_training_challenges.json"
            '/kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json'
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
        '/kaggle/input/codet5-large',
        # '/kaggle/input/lt5-arc',
        # '/kaggle/input/arc-lt5-large',
        # '/kaggle/input/codet5-small',
        # '/kaggle/working/model_fine_tuned/ttrl_work/codet5-small_ttrl_dpo',
        # '/kaggle/working/model_fine_tuned',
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
        'weight': 1.0,
        'max_tasks_to_combine': 2,
        'test_board_combination_methods': ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical'],
        'augment_train_pairs': True,  # Whether to augment/combine training pairs. If False, only test pairs are combined
        'description': 'Combines multiple riddles by merging training pairs and test boards in various ways'
    }
}

# =============================================================================
# ENSEMBLE CONTROL CONFIGURATION
# =============================================================================

"""
ENSEMBLE CONTROL BEHAVIORAL MATRIX

The ensemble control system provides granular control over prediction aggregation
at three levels: individual runs, model-level ensembling, and cross-model ensembling.

Configuration flags in each model's 'ensembling' section:
- enable_self_ensemble: Aggregate predictions within model runs (default: True)
- enable_model_ensemble: Aggregate predictions across different models (default: True)  
- enable_run_tracking: Track and report scores for individual runs (default: False)

Behavioral Matrix:
+--------------------+---------------------+-------------------+------------------------------------------+
| enable_self_       | enable_model_       | enable_run_       | Result                                   |
| ensemble           | ensemble            | tracking          |                                          |
+--------------------+---------------------+-------------------+------------------------------------------+
| True               | True                | False             | Current behavior - full aggregation     |
|                    |                     |                   | across all runs and models              |
+--------------------+---------------------+-------------------+------------------------------------------+
| True               | False               | False             | Per-model scores shown separately,      |
|                    |                     |                   | but self-ensemble within each model     |
+--------------------+---------------------+-------------------+------------------------------------------+
| False              | False               | True              | Individual run scores for every single  |
|                    |                     |                   | run (no aggregation at any level)       |
+--------------------+---------------------+-------------------+------------------------------------------+
| False              | True                | False             | All runs treated as separate "models",   |
|                    |                     |                   | then aggregated across all runs         |
+--------------------+---------------------+-------------------+------------------------------------------+

Usage Examples:
- Research/debugging: Set enable_run_tracking=True to see individual run performance
- Model comparison: Set enable_model_ensemble=False to compare models independently  
- Production: Keep defaults (True, True, False) for maximum ensemble power
"""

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
            'task_group_size': None,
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
            'self_ensemble_count': 1,
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0  # Disabled early termination to ensure all ensemble runs complete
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
                'samples_per_task': 10,              # Number of samples per task for TTRL training
                'selection_strategy': 'min_max_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
            },
            'dpo_training': {
                'enabled': False,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 4,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 20,             # Warmup steps for DPO
                'gradient_accumulation_steps': 16, # Gradient accumulation for DPO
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
            'enable_run_tracking': False       # Track and report scores for individual runs
        }
    },
    '/kaggle/working/model_fine_tuned': {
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
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not USE_TPU else 2,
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
                'low_item_threshold': 0 if TEST_MODE else 0  # Disabled early termination to ensure all ensemble runs complete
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
                'samples_per_task': 10,              # Number of samples per task for TTRL training
                'selection_strategy': 'min_max_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
            },
            'dpo_training': {
                'enabled': False,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 4,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 20,             # Warmup steps for DPO
                'gradient_accumulation_steps': 16, # Gradient accumulation for DPO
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
            'enable_run_tracking': False       # Track and report scores for individual runs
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0  # Disabled early termination to ensure all ensemble runs complete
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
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
                    'rate': 0.2,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            }
        },
        'cfpr': {
            'enabled': False,
            'checkpoint_dir': './cfpr_checkpoints',  # Use separate directory for CFPR parameters
            'num_cycles_train': 3,
            'num_cycles_inference': 3,
            'controller_hidden_size': 512,
            'simplified_mode': False,
            'adaptive_stopping_inference': True,
            'convergence_threshold': 0.99,
            'context_injection_method': 'gated',
            'show_visualization': True,
            'visualization_delay': 0.3,
            'learning_rate': 1e-4  # Separate learning rate for CFPR parameters (higher than T5)
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': 5,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 3,  # Use batch size 1 for CFPR to prevent memory issues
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
                'samples_per_task': 10,              # Number of samples per task for TTRL training
                'selection_strategy': 'min_max_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
                'exclude_when_first_correct': True,  # Exclude items from TTRL training when first generation is correct
            },
            'dpo_training': {
                'enabled': False,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 4,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 20,             # Warmup steps for DPO
                'gradient_accumulation_steps': 16, # Gradient accumulation for DPO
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
            'enable_run_tracking': False       # Track and report scores for individual runs
        }
    },     
    '/kaggle/working/model_fine_tuned': {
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
                    'enabled': True,
                    'rate': 0.1,
                }
            }
        },
        'cfpr': {
            'enabled': False,
            'checkpoint_dir': './cfpr_checkpoints',  # Use separate directory for CFPR parameters
            'num_cycles_train': 3,
            'num_cycles_inference': 3,
            'controller_hidden_size': 512,
            'simplified_mode': False,
            'adaptive_stopping_inference': True,
            'convergence_threshold': 0.99,
            'context_injection_method': 'gated',
            'show_visualization': True,
            'visualization_delay': 0.3,
            'learning_rate': 1e-4  # Separate learning rate for CFPR parameters (higher than T5)
        },
        'training': {
            'self_ensemble_count': 4,
            'task_group_size': 5,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 3,  # Use batch size 1 for CFPR to prevent memory issues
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
        },
        'ttrl': {
            'enabled': True,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 2,                 # Number of beams for candidate generation
                'num_return_sequences': 2,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': 4,              # Number of samples per task for TTRL training
                'selection_strategy': 'min_max_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
                'exclude_when_first_correct': True,  # Exclude items from TTRL training when first generation is correct
            },
            'dpo_training': {
                'enabled': True,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 1,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 20,             # Warmup steps for DPO
                'gradient_accumulation_steps': 16, # Gradient accumulation for DPO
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
            'enable_run_tracking': False       # Track and report scores for individual runs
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0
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
            'task_group_size': None,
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
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 5000,
            'eval_batch_size': 1000 if not USE_TPU else 4,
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
        },
        'ttrl': {
            'enabled': True,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 8,                 # Number of beams for candidate generation
                'num_return_sequences': 6,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': 2,              # Number of samples per task for TTRL training
                'selection_strategy': 'max_diff',   # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
                'exclude_when_first_correct': True,  # Exclude items from TTRL training when first generation is correct
            },
            'dpo_training': {
                'enabled': True,                # Enable DPO training phase
                'learning_rate': 1e-6,          # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 4,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 50,             # Warmup steps for DPO
                'gradient_accumulation_steps': 2, # Gradient accumulation for DPO
                'weight_decay': 0.0,            # Weight decay for DPO
                'logging_steps': 50,            # Logging frequency for DPO
            },
            'compatibility': {
                'requires_ttt': False,          # TTRL can run independently without TTT
                'run_after_ttt': True,          # Run TTRL after regular TTT phase
                'use_ttt_model': True,          # Use TTT-trained model as starting point
            }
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
            'task_group_size': None,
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
                'low_item_threshold': 0 if TEST_MODE else 0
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
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
        }
    }
}

# =============================================================================
# SIMPLE PRETRAINING CONFIGURATION
# =============================================================================

# Simple per-model pretraining settings
# Each model can specify its own pretraining dataset and parameters
# Just add a 'pretraining' section to any model in MODEL_SETTINGS above

# Example of pretraining configuration in MODEL_SETTINGS:
# 'pretraining': {
#     # Data source options (use one of these):
#     'file_name': 'path/to/pretraining_data.csv.gz',             # Single CSV/CSV.gz file
#     # OR
#     'file_name': ['file1.csv.gz', 'file2.csv', 'file3.csv.gz'], # List of CSV/CSV.gz files (combines all)
#     # OR  
#     'dataset_directory': 'path/to/csv/files/',                  # Directory containing .csv/.csv.gz files (reads all)
#     
#     # Output options:
#     'output_directory': 'path/to/custom/output/',    # Optional: Custom output directory (default: {model_path}_pretrained)
#     
#     # Training parameters:
#     'lr': 3e-5,                                       # Learning rate
#     'wd': 0.01,                                       # Weight decay  
#     'train_examples': 10000,                          # Max training examples to use
#     'input_context_size': 2048,                       # Max input tokens
#     'output_context_size': 512,                       # Max output tokens
#     'batch_size': 4,                                  # Per-device batch size
#     'gradient_accumulation_steps': 16,                # Gradient accumulation
#     'num_epochs': 1,                                  # Training epochs
#     'warmup_ratio': 0.1,                              # Warmup ratio
#     'use_mixed_precision': True,                      # Enable BF16/FP16
#     'use_gradient_checkpointing': True,               # Enable gradient checkpointing
#     'save_steps': 1000,                               # Save every N steps
#     'logging_steps': 100,                             # Log every N steps
# }

def get_pretraining_config_for_model(model_path):
    """Get pretraining configuration for a specific model"""
    if model_path not in MODEL_SETTINGS:
        return None
        
    model_config = MODEL_SETTINGS[model_path]
    if 'pretraining' not in model_config:
        return None
        
    pretraining_config = model_config['pretraining'].copy()
    
    # Set defaults for any missing values
    defaults = {
        'lr': 3e-5,
        'wd': 0.01, 
        'train_examples': 10000,
        'input_context_size': 2048,
        'output_context_size': 512,
        'batch_size': 4,
        'gradient_accumulation_steps': 16,
        'num_epochs': 1,
        'warmup_ratio': 0.1,
        'use_mixed_precision': True,
        'use_gradient_checkpointing': True,
        'save_steps': 1000,
        'logging_steps': 100,
        'seed': 42,
    }
    
    for key, default_value in defaults.items():
        if key not in pretraining_config:
            pretraining_config[key] = default_value
            
    return pretraining_config

def has_pretraining_config(model_path):
    """Check if a model has pretraining configuration"""
    if model_path not in MODEL_SETTINGS:
        return False
    
    if 'pretraining' not in MODEL_SETTINGS[model_path]:
        return False
        
    pretraining_config = MODEL_SETTINGS[model_path]['pretraining']
    
    # Check if either file_name or dataset_directory is specified
    return ('file_name' in pretraining_config) or ('dataset_directory' in pretraining_config)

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

def get_ensemble_settings(model_path):
    """
    Get ensemble control settings for a given model path with fallback defaults.
    
    Args:
        model_path (str): Path to the model
        
    Returns:
        dict: Dictionary with ensemble control settings:
            - enable_self_ensemble (bool): Aggregate predictions within model runs
            - enable_model_ensemble (bool): Aggregate predictions across different models  
            - enable_run_tracking (bool): Track and report scores for individual runs
    """
    defaults = {
        'enable_self_ensemble': True,   # Default: aggregate within model runs
        'enable_model_ensemble': True,  # Default: aggregate across models
        'enable_run_tracking': False    # Default: don't track individual runs
    }
    
    if model_path not in MODEL_SETTINGS:
        return defaults
    
    model_config = MODEL_SETTINGS[model_path]
    
    # Get ensembling section if it exists
    if 'ensembling' not in model_config:
        return defaults
    
    ensembling_config = model_config['ensembling']
    
    # Merge with defaults, prioritizing config values
    result = defaults.copy()
    for key in defaults.keys():
        if key in ensembling_config:
            result[key] = ensembling_config[key]
    
    return result

def get_causal_lm_config():
    """Get causal LM configuration"""
    return CAUSAL_LM_CONFIG

def get_ttrl_config(model_path):
    """
    Get TTRL (Test-Time Reinforcement Learning) configuration for a model.
    
    Args:
        model_path (str): Path to the model
        
    Returns:
        dict: TTRL configuration or None if TTRL is disabled
    """
    if model_path not in MODEL_SETTINGS:
        return None
        
    model_config = MODEL_SETTINGS[model_path]
    if 'ttrl' not in model_config:
        return None
        
    ttrl_config = model_config['ttrl']
    
    # Check if TTRL is enabled
    if not ttrl_config.get('enabled', False):
        return None
        
    return ttrl_config

def is_ttrl_enabled(model_path):
    """Check if TTRL is enabled for a specific model"""
    ttrl_config = get_ttrl_config(model_path)
    return ttrl_config is not None

# =============================================================================
# CYCLIC FORWARD PASS REVISION (CFPR) WRAPPER CONFIGURATION
# =============================================================================

# Global toggle for the CFPR iterative wrapper system. If False, it won't be used
# regardless of per-model settings.
CFPR_ENABLED = False

# Default configuration for the CFPR wrapper. These can be overridden in
# the `cfpr` section of a model's settings in MODEL_SETTINGS.
CFPR_DEFAULT_CONFIG = {
    'enabled': False,  # Whether to use the CFPR wrapper for a specific model
    'simplified_mode': False,  # Enable simplified mode for reduced complexity (more like mcdo)
    # --- Training (TTT) Settings ---
    'num_cycles_train': 3,  # Number of reasoning cycles during training (reduced for memory)
    'random_cycles_train': False,  # Use fixed number of cycles for consistent memory usage
    
    # --- Inference Settings ---
    'num_cycles_inference': 6,  # Number of reasoning cycles during inference
    'adaptive_stopping_inference': True,  # Enable early stopping if output converges
    'convergence_threshold': 0.99, # Similarity threshold for adaptive stopping
    
    # --- Architecture Settings ---
    'controller_hidden_size': 64,  # Hidden dimension of the GRU controller.
                                    # Should ideally match the T5 model's hidden size (d_model).
    'context_injection_method': 'gated', # Method to inject context ('gated' or 'additive')
    
    # --- Learning Rate Settings ---
    'learning_rate': None,  # Separate learning rate for CFPR parameters (if None, uses main T5 learning rate)
    
    # --- Persistence Settings ---
    'checkpoint_dir': './cfpr_checkpoints',  # Directory to save/load CFPR parameters
    # --- Visualization Settings ---
    'show_visualization': True,   # Enable terminal visualization of CFPR cycles (disabled for cleaner logs)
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
# IMPLICIT GRID SEARCH SYSTEM
# =============================================================================
"""
IMPLICIT GRID SEARCH CONFIGURATION GUIDE

The configuration system now supports implicit grid search through list values in model settings.
When any parameter in a model's configuration contains a list with multiple values, the system
automatically generates all combinations for grid search.

HOW IT WORKS:
1. Any model setting parameter can be specified as a list instead of a single value
2. The system detects list parameters and generates all combinations using itertools.product
3. Each combination runs as a separate experiment with its own results

EXAMPLES:

Basic parameter sweep:
    'training': {
        'learning_rate': [1e-5, 3e-5, 5e-5],  # 3 values
        'weight_decay': [0.01, 0.03],         # 2 values  
        # Creates 3 × 2 = 6 combinations total
    }

Mixed single and list values:
    'training': {
        'learning_rate': [1e-5, 3e-5],        # List - will be varied
        'weight_decay': 0.01,                 # Single - stays constant
        'num_train_epochs': 1                 # Single - stays constant
    }

Inference parameter sweep:
    'inference': {
        'num_beams': [1, 2, 4],               # Beam search sweep
        'temperature': [0.0, 0.3, 0.7],       # Temperature sweep
        'top_p': 0.95                         # Fixed value
    }

Ensemble control sweep:
    'ensembling': {
        'enable_self_ensemble': [True, False],  # Test with/without self-ensemble
        'enable_run_tracking': [True, False],   # Test with/without run tracking
    }

SUPPORTED SECTIONS:
- 'general': Model architecture settings
- 'training': Training hyperparameters  
- 'inference': Generation parameters
- 'ensembling': Ensemble control flags

LIMITATIONS:
- Currently supports one model with list parameters per run
- If multiple models have list parameters, only the first is used
- Large parameter spaces can create many combinations - use carefully

OUTPUT:
The system automatically logs detected combinations:
    📊 Detected implicit grid search: 6 parameter combinations
       Combination 0: learning_rate=1e-5, weight_decay=0.01
       Combination 1: learning_rate=1e-5, weight_decay=0.03
       ...

Each combination generates separate results and scoring metrics.
"""

import itertools
import copy

def detect_list_parameters(model_settings):
    """
    Detect parameters that contain list values for implicit grid search.
    
    Args:
        model_settings (dict): Model settings dictionary
        
    Returns:
        dict: Dictionary mapping model paths to their list parameters
              Format: {model_path: {section: {param_name: [values]}}}
    """
    list_parameters = {}
    
    for model_path, model_config in model_settings.items():
        model_list_params = {}
        
        for section_name, section_config in model_config.items():
            if not isinstance(section_config, dict):
                continue
                
            section_list_params = {}
            for param_name, param_value in section_config.items():
                if isinstance(param_value, list) and len(param_value) > 1:
                    section_list_params[param_name] = param_value
                    
            if section_list_params:
                model_list_params[section_name] = section_list_params
                
        if model_list_params:
            list_parameters[model_path] = model_list_params
    
    return list_parameters

def expand_model_configurations(model_settings):
    """
    Expand model configurations based on list parameters to create grid search combinations.
    
    Args:
        model_settings (dict): Model settings dictionary
        
    Returns:
        list: List of expanded model configurations for grid search
              Each item is: {
                  'combination_id': int,
                  'model_settings': dict,
                  'parameters_used': dict  # For logging which params were varied
              }
    """
    list_parameters = detect_list_parameters(model_settings)
    
    if not list_parameters:
        # No list parameters found, return original configuration
        return [{
            'combination_id': 0,
            'model_settings': copy.deepcopy(model_settings),
            'parameters_used': {}
        }]
    
    # Generate all combinations
    combinations = []
    combination_id = 0
    
    # For each model that has list parameters
    models_with_lists = list(list_parameters.keys())
    
    if len(models_with_lists) == 1:
        # Simple case: only one model has list parameters
        model_path = models_with_lists[0]
        model_list_params = list_parameters[model_path]
        
        # Collect all parameter names and their values
        all_param_names = []
        all_param_values = []
        param_locations = []  # Track which section each param belongs to
        
        for section_name, section_params in model_list_params.items():
            for param_name, param_values in section_params.items():
                all_param_names.append(param_name)
                all_param_values.append(param_values)
                param_locations.append((model_path, section_name))
        
        # Generate cartesian product of all parameter combinations
        for param_combination in itertools.product(*all_param_values):
            # Create a copy of the original model settings
            expanded_settings = copy.deepcopy(model_settings)
            parameters_used = {}
            
            # Apply each parameter value
            for i, param_value in enumerate(param_combination):
                param_name = all_param_names[i]
                model_path, section_name = param_locations[i]
                
                # Update the setting
                expanded_settings[model_path][section_name][param_name] = param_value
                
                # Track what was changed
                param_key = f"{model_path}.{section_name}.{param_name}"
                parameters_used[param_key] = param_value
            
            combinations.append({
                'combination_id': combination_id,
                'model_settings': expanded_settings,
                'parameters_used': parameters_used
            })
            combination_id += 1
    
    else:
        # Complex case: multiple models have list parameters
        # For now, handle each model independently (could be extended later)
        print(f"Warning: Multiple models have list parameters: {models_with_lists}")
        print("Currently handling each model's parameters independently.")
        
        # Take the first model with list parameters for simplicity
        model_path = models_with_lists[0]
        model_list_params = list_parameters[model_path]
        
        # Same logic as single model case
        all_param_names = []
        all_param_values = []
        param_locations = []
        
        for section_name, section_params in model_list_params.items():
            for param_name, param_values in section_params.items():
                all_param_names.append(param_name)
                all_param_values.append(param_values)
                param_locations.append((model_path, section_name))
        
        for param_combination in itertools.product(*all_param_values):
            expanded_settings = copy.deepcopy(model_settings)
            parameters_used = {}
            
            for i, param_value in enumerate(param_combination):
                param_name = all_param_names[i]
                model_path, section_name = param_locations[i]
                
                expanded_settings[model_path][section_name][param_name] = param_value
                
                param_key = f"{model_path}.{section_name}.{param_name}"
                parameters_used[param_key] = param_value
            
            combinations.append({
                'combination_id': combination_id,
                'model_settings': expanded_settings,
                'parameters_used': parameters_used
            })
            combination_id += 1
    
    if len(combinations) > 1:
        print(f"📊 Detected implicit grid search: {len(combinations)} parameter combinations")
        for combo in combinations:
            params_str = ", ".join([f"{k.split('.')[-1]}={v}" for k, v in combo['parameters_used'].items()])
            print(f"   Combination {combo['combination_id']}: {params_str}")
    
    return combinations

def has_implicit_grid_search(model_settings):
    """
    Check if any model settings contain list parameters that would trigger implicit grid search.
    
    Args:
        model_settings (dict): Model settings dictionary
        
    Returns:
        bool: True if implicit grid search would be triggered
    """
    list_parameters = detect_list_parameters(model_settings)
    return len(list_parameters) > 0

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
    
    def save_run_data(self, max_size_mb=10):
        """Save run data to file with size limits"""
        try:
            # Create a trimmed version of run_data if it's getting too large
            run_data_to_save = self.run_data.copy()
            
            # First, serialize to check size
            test_content = json.dumps(run_data_to_save, indent=2, default=str)
            content_size_mb = len(test_content.encode('utf-8')) / (1024 * 1024)
            
            if content_size_mb > max_size_mb:
                print(f"Warning: Run log is large ({content_size_mb:.1f}MB), trimming data")
                
                # Trim large sections that can grow unbounded
                if 'models' in run_data_to_save:
                    for model_data in run_data_to_save['models'].values():
                        # Limit model outputs and predictions
                        if 'outputs' in model_data and isinstance(model_data['outputs'], list):
                            if len(model_data['outputs']) > 100:
                                model_data['outputs'] = model_data['outputs'][:50] + ["... truncated ..."] + model_data['outputs'][-50:]
                        
                        # Limit training logs
                        if 'training_logs' in model_data and isinstance(model_data['training_logs'], list):
                            if len(model_data['training_logs']) > 500:
                                model_data['training_logs'] = model_data['training_logs'][:100] + ["... truncated ..."] + model_data['training_logs'][-100:]
                
                # Limit task results 
                if 'task_results' in run_data_to_save and isinstance(run_data_to_save['task_results'], dict):
                    if len(run_data_to_save['task_results']) > 100:
                        # Keep first 50 and last 50 tasks
                        task_items = list(run_data_to_save['task_results'].items())
                        limited_tasks = dict(task_items[:50] + [("... truncated ...", "truncated")] + task_items[-50:])
                        run_data_to_save['task_results'] = limited_tasks
                
                # Re-check size after trimming
                test_content = json.dumps(run_data_to_save, indent=2, default=str)
                new_size_mb = len(test_content.encode('utf-8')) / (1024 * 1024)
                print(f"Trimmed log size: {new_size_mb:.1f}MB")
                
                # If still too large, further reduce
                if new_size_mb > max_size_mb:
                    print(f"Warning: Log still large after trimming, keeping only essential data")
                    # Keep only essential data
                    essential_data = {
                        "run_id": run_data_to_save.get("run_id"),
                        "run_title": run_data_to_save.get("run_title"),
                        "start_time": run_data_to_save.get("start_time"),
                        "end_time": run_data_to_save.get("end_time"),
                        "status": run_data_to_save.get("status"),
                        "config": run_data_to_save.get("config", {}),
                        "summary": run_data_to_save.get("summary", {}),
                        "note": "Log data truncated due to size limits"
                    }
                    run_data_to_save = essential_data
            
            with open(self.run_log_file, 'w') as f:
                json.dump(run_data_to_save, f, indent=2, default=str)
                
        except Exception as e:
            print(f"Warning: Failed to save run log: {e}")
            # Try to save just essential data
            try:
                essential_data = {
                    "run_id": self.run_id,
                    "start_time": self.start_time,
                    "error": str(e),
                    "note": "Partial log due to save error"
                }
                with open(self.run_log_file, 'w') as f:
                    json.dump(essential_data, f, indent=2)
            except Exception as e2:
                print(f"Warning: Failed to save even essential run log data: {e2}")

def cleanup_old_run_logs(max_logs=50, max_age_days=30):
    """Clean up old run logs to prevent accumulation"""
    run_logs_dir = get_run_logs_dir()
    if not os.path.exists(run_logs_dir):
        return
    
    log_files = []
    current_time = time.time()
    
    # Collect all log files with their info
    for filename in os.listdir(run_logs_dir):
        if filename.endswith('.json') and filename.startswith('run_'):
            filepath = os.path.join(run_logs_dir, filename)
            try:
                stat = os.stat(filepath)
                log_files.append({
                    'filename': filename,
                    'filepath': filepath,
                    'mtime': stat.st_mtime,
                    'size': stat.st_size,
                    'age_days': (current_time - stat.st_mtime) / (24 * 3600)
                })
            except Exception as e:
                print(f"Warning: Could not stat log file {filename}: {e}")
    
    # Sort by modification time, newest first
    log_files.sort(key=lambda x: x['mtime'], reverse=True)
    
    files_deleted = 0
    
    # Remove files older than max_age_days
    for log_file in log_files:
        if log_file['age_days'] > max_age_days:
            try:
                os.remove(log_file['filepath'])
                print(f"Deleted old log file: {log_file['filename']} (age: {log_file['age_days']:.1f} days)")
                files_deleted += 1
            except Exception as e:
                print(f"Warning: Could not delete old log file {log_file['filename']}: {e}")
    
    # Keep only the newest max_logs files
    remaining_files = [f for f in log_files if os.path.exists(f['filepath'])]
    if len(remaining_files) > max_logs:
        files_to_delete = remaining_files[max_logs:]
        for log_file in files_to_delete:
            try:
                os.remove(log_file['filepath'])
                print(f"Deleted excess log file: {log_file['filename']}")
                files_deleted += 1
            except Exception as e:
                print(f"Warning: Could not delete excess log file {log_file['filename']}: {e}")
    
    if files_deleted > 0:
        print(f"Cleaned up {files_deleted} old log files")


def get_all_run_logs(max_file_size_mb=50):
    """Get all run logs sorted by start time (newest first) with size limits"""
    run_logs_dir = get_run_logs_dir()
    if not os.path.exists(run_logs_dir):
        return []
    
    # Clean up old logs first
    cleanup_old_run_logs()
    
    run_logs = []
    max_file_size_bytes = max_file_size_mb * 1024 * 1024
    
    for filename in os.listdir(run_logs_dir):
        if filename.endswith('.json') and filename.startswith('run_'):
            filepath = os.path.join(run_logs_dir, filename)
            try:
                # Check file size before trying to read
                file_size = os.path.getsize(filepath)
                if file_size > max_file_size_bytes:
                    print(f"Warning: Skipping large log file {filename} (size: {file_size / (1024*1024):.1f}MB)")
                    # Delete extremely large files
                    if file_size > max_file_size_bytes * 2:  # If over 2x the limit
                        try:
                            os.remove(filepath)
                            print(f"Deleted extremely large log file: {filename}")
                        except Exception as e:
                            print(f"Warning: Could not delete large log file {filename}: {e}")
                    continue
                
                # Try to read the file with size protection
                with open(filepath, 'r') as f:
                    # Read only first part if file is large
                    if file_size > max_file_size_bytes // 2:
                        content = f.read(max_file_size_bytes // 2)
                        if not content.strip().endswith('}'):
                            print(f"Warning: Truncating potentially corrupted large log file {filename}")
                            continue
                        run_data = json.loads(content)
                    else:
                        run_data = json.load(f)
                    
                    run_logs.append(run_data)
                    
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse JSON in log file {filename}: {e}")
                # Remove corrupted files
                try:
                    file_size = os.path.getsize(filepath)
                    if file_size > 1024 * 1024:  # If > 1MB, likely corrupted
                        print(f"Removing large corrupted log file: {filename}")
                        os.remove(filepath)
                except Exception as cleanup_e:
                    print(f"Warning: Could not clean up corrupted log file {filename}: {cleanup_e}")
                    
            except Exception as e:
                print(f"Warning: Failed to load run log {filename}: {e}")
                # If file is causing memory issues, remove it
                try:
                    file_size = os.path.getsize(filepath)
                    if file_size > max_file_size_bytes:
                        print(f"Removing problematic large log file: {filename}")
                        os.remove(filepath)
                except Exception as cleanup_e:
                    print(f"Warning: Could not clean up problematic log file {filename}: {cleanup_e}")
    
    # Sort by start time, newest first
    run_logs.sort(key=lambda x: x.get('start_time', 0), reverse=True)
    
    # Limit the number of logs returned to prevent memory issues
    max_logs_returned = 100
    if len(run_logs) > max_logs_returned:
        print(f"Limiting returned logs to most recent {max_logs_returned} entries")
        run_logs = run_logs[:max_logs_returned]
    
    return run_logs

# Global run logger instance (will be initialized in main.py)
current_run_logger = None

# =============================================================================
# GOOGLE CLOUD STORAGE CONFIGURATION
# =============================================================================

# GCS bucket and authentication configuration
GCS_CONFIG = {
    # Bucket name for storing models, datasets, and results
    'bucket_name': _env_vars.get('GCS_BUCKET_NAME', None),
    
    # Authentication method: 'service_account', 'application_default', or 'key_file'
    'auth_method': _env_vars.get('GCS_AUTH_METHOD', 'application_default'),
    
    # Path to service account key file (if using service_account method)
    'service_account_key_path': _env_vars.get('GCS_SERVICE_ACCOUNT_KEY_PATH', None),
    
    # Project ID (required for some operations)
    'project_id': _env_vars.get('GCS_PROJECT_ID', None),
    
    # Paths within bucket for different types of data
    'paths': {
        'models': _env_vars.get('GCS_MODELS_PATH', 'models/'),
        'datasets': _env_vars.get('GCS_DATASETS_PATH', 'datasets/'),
        'results': _env_vars.get('GCS_RESULTS_PATH', 'results/'),
        'checkpoints': _env_vars.get('GCS_CHECKPOINTS_PATH', 'checkpoints/'),
        'logs': _env_vars.get('GCS_LOGS_PATH', 'logs/')
    },
    
    # Transfer settings
    'chunk_size': int(_env_vars.get('GCS_CHUNK_SIZE', 262144)),  # 256KB chunks
    'timeout': int(_env_vars.get('GCS_TIMEOUT', 300)),  # 5 minutes
    'max_retries': int(_env_vars.get('GCS_MAX_RETRIES', 3)),
    
    # Enable/disable GCS integration
    'enabled': _env_vars.get('GCS_ENABLED', 'false').lower() == 'true'
}

