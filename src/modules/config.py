"""
Configuration module for ARC Prize 2025 solution
Contains all configuration constants and model settings
"""

import time

# =============================================================================
# TIMING CONFIGURATION
# =============================================================================

START_TIME = time.time()
TOTAL_TIME = 12 * 60 * 60  # 12 hours
BUFFER_TIME = 15 * 60      # 15 minutes
# For testing - override above
TOTAL_TIME = 25 * 60       # 25 minutes for testing
BUFFER_TIME = 2 * 60       # 2 minutes for testing

# =============================================================================
# TEST MODE CONFIGURATION
# =============================================================================

TEST_MODE = True
TEST_MODE_NUM_TASKS = 3
TEST_MODE_TTT_ITEMS = 10
TEST_MODE_INFERENCE_ITEMS = 5

# =============================================================================
# FILE PATHS
# =============================================================================

DATA_PATH = (
    '/kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json' 
    if TEST_MODE else 
    '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'
)
RELOAD_PATH = '/kaggle/working/model_fine_tuned'
SUBMISSION_PATH = '/kaggle/working/submission.json'
TRAIN_DATA_DISK_PATH = "/kaggle/working/train_dataset_prepared"

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

MODEL_PATHS = [
    '/kaggle/input/lt5-arc',
]

# =============================================================================
# GLOBAL DEFAULTS
# =============================================================================

GLOBAL_TTT_ENABLED = True
MAX_GENERATION_LENGTH = 600
MAX_INPUT_LENGTH = 2200
MAX_TARGET_LENGTH = 600
BATCH_SIZE = 16
TEST_SIZE = 0.0
EXPAND_FACTOR = 0
PRUNE_FACTOR = 0

# =============================================================================
# FILTERING THRESHOLDS
# =============================================================================

Z_SCORE_THRESHOLD = 1.5
MIN_VOTES_SINGLE_PRED = 2 if TEST_MODE else 7
MIN_VOTES_AMBIGUOUS = 2 if TEST_MODE else 10

# =============================================================================
# GRID CONSTANTS
# =============================================================================

MAX_GRID_SIZE = 32
MAX_SYMBOLS = 10
MAX_PERMUTATIONS_TO_SAMPLE = 500

# =============================================================================
# PER-MODEL SETTINGS
# =============================================================================

MODEL_SETTINGS = {
    '/kaggle/input/codet5-large': {
        'ttt_enabled': True,
        'self_ensemble_count': 2,
        'learning_rate': 3e-5,
        'weight_decay': 0.0,
        'num_train_epochs': 1,
        'gradient_accumulation_steps': 16,
        'gradient_checkpointing': True,
        'use_bf16': True,
        'use_fp16': False,
        'train_batch_size': 3,
        'trainable_layer_patterns': None,
        'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 20000,
        'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
        'eval_batch_size': 15,
        'num_beams': 2,
        'num_return_sequences': 2,
        'top_k': 50,
        'top_p': 0.95,
        'temperature': 0.1,
        'max_input_length': 2100,
        'max_target_length': 550,
        'max_generation_length': 550,
        'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
        'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
        'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
        'logging_steps': 10,
        'dataloader_num_workers': 0,
        'use_torch_compile': False,
        'use_mixed_precision_inference': True,
        'use_dynamic_batching': True,
        'max_tokens_per_batch': 55000,
    },
    '/kaggle/input/lt5-arc': {
        'ttt_enabled': True,
        'self_ensemble_count': 2,
        'learning_rate': 3e-5,
        'weight_decay': 0.03,
        'num_train_epochs': 1,
        'gradient_accumulation_steps': 16,
        'gradient_checkpointing': False,
        'use_bf16': True,
        'train_batch_size': 10,
        'trainable_layer_patterns': None,
        'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
        'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
        'eval_batch_size': 500,
        'num_beams': 2,
        'num_return_sequences': 2,
        'top_k': 50,
        'top_p': 0.95,
        'temperature': 0.1,
        'max_input_length': 3400,
        'max_target_length': 600,
        'max_generation_length': 600,
        'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
        'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
        'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
        'use_torch_compile': False,
        'use_mixed_precision_inference': True,
        'use_dynamic_batching': True,
        'max_tokens_per_batch': 300000,
    },
}