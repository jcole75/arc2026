"""
Configuration module for ARC Prize 2025 solution
Contains all configuration constants and model settings
"""

import time
import os
import collections.abc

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
    global DEBUG_MODE, VERBOSE_LOGGING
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
# TIMING CONFIGURATION
# =============================================================================

START_TIME = time.time()
TOTAL_TIME = 12 * 60 * 60  # 12 hours
BUFFER_TIME = 15 * 60      # 15 minutes
# For testing - override above
# TOTAL_TIME = 25 * 60       # 25 minutes for testing
# BUFFER_TIME = 2 * 60       # 2 minutes for testing

# =============================================================================
# DEBUG AND LOGGING CONFIGURATION
# =============================================================================

DEBUG_MODE = True  # Set to True to enable detailed debugging output
VERBOSE_LOGGING = False  # Set to True for extra verbose logging

def debug_print(*args, **kwargs):
    """Print debug messages only if DEBUG_MODE is enabled"""
    if DEBUG_MODE:
        print("[DEBUG]", *args, **kwargs)

def verbose_print(*args, **kwargs):
    """Print verbose messages only if VERBOSE_LOGGING is enabled"""
    if VERBOSE_LOGGING:
        print("[VERBOSE]", *args, **kwargs)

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

# =============================================================================
# TEST MODE CONFIGURATION
# =============================================================================

TEST_MODE = False
TEST_MODE_NUM_TASKS = 10
TEST_MODE_TTT_ITEMS = 1000
TEST_MODE_INFERENCE_ITEMS = 200

# =============================================================================
# ENVIRONMENT DETECTION
# =============================================================================

IS_KAGGLE = os.path.exists('/kaggle')
IS_LOCAL = not IS_KAGGLE

# =============================================================================
# FILE PATHS
# =============================================================================

def get_data_path():
    """Get the appropriate data path based on current TEST_MODE setting"""
    if IS_KAGGLE:
        return (
            # "/kaggle/input/arc-1-5-json/challenges.json" if TEST_MODE
            # else '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'
            # '/kaggle/input/arc-prize-2024/arc-agi_training_challenges.json' if TEST_MODE
            # else '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'
            "/kaggle/input/arc-1-5-json/challenges.json"
            # '/kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json'
        )
    else:
        # Local development paths
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(project_root, 'src', 'tests', 'test_data.json')

# Dynamic data path that respects current TEST_MODE
DATA_PATH = get_data_path()

if IS_KAGGLE:
    RELOAD_PATH = '/kaggle/working/model_fine_tuned'
    SUBMISSION_PATH = '/kaggle/working/submission.json'
    TRAIN_DATA_DISK_PATH = "/kaggle/working/train_dataset_prepared"
else:
    # Local development paths
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    RELOAD_PATH = os.path.join(PROJECT_ROOT, 'model_fine_tuned')
    SUBMISSION_PATH = os.path.join(PROJECT_ROOT, 'submission.json')
    TRAIN_DATA_DISK_PATH = os.path.join(PROJECT_ROOT, 'train_dataset_prepared')

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

if IS_KAGGLE:
    MODEL_PATHS = [
        # 'model_fine_tuned',  # Fine-tuned model path
        '/kaggle/input/codet5-large',
        # '/kaggle/input/lt5-arc',
        # '/kaggle/input/arc-lt5-large',
        # '/kaggle/input/codet5-small',
    ]
else:
    # Local development - use dummy path or skip training
    MODEL_PATHS = [
        'local-dummy-model',  # Will skip actual model loading in local mode
    ]

# =============================================================================
# GLOBAL DEFAULTS
# =============================================================================

USE_TPU = False  # Set to True to use JAX/Flax TPU training and inference
TEST_SIZE = 0.0 # Used in src/main.py for dataset splitting
GLOBAL_TTT_ENABLED = True  # Global toggle for TTT training
EXPAND_FACTOR = 0
PRUNE_FACTOR = 0

# =============================================================================
# FILTERING THRESHOLDS
# =============================================================================

Z_SCORE_THRESHOLD = 1.5
MIN_VOTES_SINGLE_PRED = 2 if TEST_MODE else 7
MIN_VOTES_AMBIGUOUS = 2 if TEST_MODE else 10

# =============================================================================
# AUGMENTATION CONFIGURATION
# =============================================================================

AUGMENTATION_CONFIG = {
    'combined': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'description': 'Combined geometric + color augmentation (like original system)'
    },
    'geometric': {
        'enabled': False,  # Disabled in favor of combined
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'description': 'Geometric transformations only'
    },
    'color': {
        'enabled': False,  # Disabled in favor of combined
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'description': 'Color permutations only'
    },
    'order': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 1.0,
        'description': 'Training example order permutation (non-reversible)'
    },
    'noise': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.2,
        'description': 'Add random noise to grids (non-reversible)'
    },
    'crop': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.3,
        'description': 'Random cropping augmentation (non-reversible)'
    },
    'duplicate': {
        'enabled': False, 
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,  # This creates 10x duplicates instead of multiple config entries
        'description': 'Duplicate augmentation that creates extra copies of the same riddle'
    },
    'mixup': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.4,
        'description': 'Mixup augmentation that combines tasks by adding numbers mod 10'
    },
    'input_output_swap': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.6,
        'swap_probability': 0.3,
        'description': 'Input-output swap augmentation with configurable probability'
    }
}

# =============================================================================
# GRID CONSTANTS
# =============================================================================

MAX_GRID_SIZE = 50
MAX_SYMBOLS = 10
MAX_PERMUTATIONS_TO_SAMPLE = 500

# =============================================================================
# PER-MODEL SETTINGS
# =============================================================================

MODEL_SETTINGS = {
    '/kaggle/input/codet5-large': {
        'general': {
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 2100,
            'max_target_length': 550,
            'max_generation_length': 550,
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
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 20000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 10 if not USE_TPU else 5,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
        }
    },
    '/kaggle/input/lt5-arc': {
        'general': {
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3400,
            'max_target_length': 600,
            'max_generation_length': 600,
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
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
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
        }
    },
    '/kaggle/input/codet5-small': {
        'general': {
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 2600,
            'max_target_length': 600,
            'max_generation_length': 600,
            'tokenizer_dropout': {
                'train': {
                    'enabled': False,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            }
        },
        'training': {
            'self_ensemble_count': 1,
            'learning_rate': 3e-5,
            'weight_decay': 0.03,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 3 if not USE_TPU else 14,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 80 if not USE_TPU else 18,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'use_dynamic_batching': True if not USE_TPU else False,
            'max_tokens_per_batch': 1500000,
        }
    },     
    '/kaggle/input/arc-lt5-large': {
        'general': {
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 2000,
            'max_target_length': 500,
            'max_generation_length': 500,
            'tokenizer_dropout': {
                'train': { 'enabled': False, 'rate': 0.1 },
                'inference': { 'enabled': False, 'rate': 0.1 }
            },
        },
        'training': {
            'self_ensemble_count': 2,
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
            'min_ttt_augmentations': 4 if TEST_MODE else 90,
            'max_ttt_augmentations': 4 if TEST_MODE else 100,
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
        }
    },
    'local-dummy-model': { # Example for local testing
        'general': {
            'airv_enabled': False, # Test 0-shot locally
            'ttt_enabled': False,
            'max_input_length': 512,
            'max_target_length': 256,
            'max_generation_length': 256,
        },
        'training': {
            'self_ensemble_count': 1,
            'target_total_ttt_items': 10,
        },
        'inference': {
            'target_total_inference_items': 10,
            'eval_batch_size': 2,
        }
    }
}