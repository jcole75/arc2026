#!/usr/bin/env python3
"""
Main solution script for ARC Prize 2025
Kaggle submission entry point
"""

import os
import sys
import time
import json
import shutil
from pathlib import Path
import traceback # For detailed error printing

from .modules.config import *
from .modules import config
from .modules.config import get_ensemble_settings, is_ttrl_enabled

# Import torch only if not using TPU
if not USE_TPU:
    try:
        import torch
    except ImportError:
        torch = None
else:
    torch = None
from .modules.data_loader import load_data
from .modules.dataset_generator import make_datasets, prep_ttt_dataset
from .modules.distributed_executor import train_distributed, predict_distributed
from .modules.ttrl_executor import run_ttrl_for_model
from .modules.submission_handler import make_submission
from .modules.confidence_filter import apply_confidence_filter
from .modules.utils import (setup_multiprocessing, cleanup_directories, setup_kaggle_environment, 
                             display_working_directory_contents, average_model_weights, validate_models_for_averaging,
                             get_model_ensemble_paths, cleanup_ensemble_models)
from .modules.scoring import score_if_solutions_available
from .modules.session_logger import initialize_session_logger, finalize_session_logger, get_session_logger

# Ensure these are available for the new post-processing logic
from .modules.grid_utils import output_to_grid, is_valid_prediction # is_valid_prediction for filtering
from .modules.transformations import apply_decoder_description

def convert_ttt_items_to_dataframe(ttt_items):
    """
    Convert TTT items list to pandas DataFrame for TTRL processing.
    
    Args:
        ttt_items: List of dictionaries with 'prompt' and 'target' keys
    
    Returns:
        pandas.DataFrame with 'prompt' and 'correct_answer' columns, or None if conversion fails
    """
    if not ttt_items:
        return None
        
    try:
        import pandas as pd
        
        # Handle both old tuple format and new dict format for backward compatibility
        if isinstance(ttt_items[0], dict):
            # New dict format: [{'prompt': '...', 'target': '...', 'task_key': '...'}, ...]
            data = {
                'prompt': [item['prompt'] for item in ttt_items],
                'correct_answer': [item['target'] for item in ttt_items],
                'original_task_id': [item.get('task_key', 'unknown') for item in ttt_items]
            }
        elif isinstance(ttt_items[0], tuple):
            # Old tuple format: [('prompt', 'target'), ...]
            data = {
                'prompt': [item[0] for item in ttt_items],
                'correct_answer': [item[1] for item in ttt_items],
                'original_task_id': ['unknown' for _ in ttt_items]  # No task_key available in old format
            }
        else:
            print(f"❌ Unknown TTT items format: {type(ttt_items[0])}")
            return None
            
        return pd.DataFrame(data)
        
    except Exception as e:
        print(f"❌ Failed to convert TTT items to DataFrame: {e}")
        return None

def create_ttrl_dataset(active_task_keys, all_task_data, samples_per_task, model_path_current):
    """
    Create a dedicated TTRL dataset using make_datasets with proper task IDs.
    
    Args:
        active_task_keys: List of actual task IDs from loaded test set
        all_task_data: Dictionary of task data
        samples_per_task: Number of samples to generate per task
        model_path_current: Model path for tokenizer
    
    Returns:
        pandas.DataFrame with proper task_id, prompt, and correct_answer columns
    """
    try:
        import pandas as pd
        from .modules.dataset_generator import make_datasets
        from .modules.config import get_nested_setting
        
        # Calculate target TTT items based on samples_per_task
        target_ttt_items = len(active_task_keys) * samples_per_task
        
        print(f"    Creating dedicated TTRL dataset:")
        print(f"      Active tasks: {len(active_task_keys)}")
        print(f"      Samples per task: {samples_per_task}")
        print(f"      Target TTRL items: {target_ttt_items}")
        
        # Get model settings for dataset generation
        max_input_tokens = get_nested_setting('max_input_length', 'general', 3000)
        max_target_tokens = get_nested_setting('max_target_length', 'general', 800)
        enable_token_filtering = get_nested_setting('enable_token_filtering', 'general', True)
        filter_tokens_early = get_nested_setting('filter_tokens_early', 'general', True)
        
        # For controlled per-task generation, we'll generate for each task individually
        all_ttrl_items = []
        
        # Generate samples for each task individually to ensure distribution control
        for task_key in active_task_keys:
            print(f"      🎯 Generating {samples_per_task} samples for task {task_key}")
            
            # Set augmentation limits for this specific task
            task_augmentation_limits = {
                'max_ttt_augs_per_task': samples_per_task,
                'max_inference_augs_per_task': 0  # We don't need inference data for TTRL
            }
            
            # Generate for this single task
            task_items, _, task_stats = make_datasets(
                train_data={task_key: all_task_data[task_key]},  # Single task data
                keys=[task_key],  # Single task key
                target_ttt=samples_per_task,  # Samples for this task
                target_inference=0,  # No inference data needed
                max_input_tokens=max_input_tokens,
                max_target_tokens=max_target_tokens,
                model_path=model_path_current,
                airv_enabled_for_model=True,  # Use AIRV for augmentation
                augmentation_limits=task_augmentation_limits,
                filter_tokens_early=filter_tokens_early,
                enable_token_filtering=enable_token_filtering
            )
            
            if task_items:
                all_ttrl_items.extend(task_items)
                print(f"      ✅ Generated {len(task_items)} items for task {task_key}")
            else:
                print(f"      ❌ No items generated for task {task_key}")
        
        ttrl_items = all_ttrl_items
        
        if not ttrl_items:
            print(f"    ❌ No TTRL items generated")
            return None
            
        print(f"    ✅ Generated {len(ttrl_items)} TTRL items")
        
        # Convert to DataFrame with proper task_id mapping
        data_rows = []
        task_id_issues = []
        
        for i, item in enumerate(ttrl_items):
            if isinstance(item, dict):
                # Extract task_key as the original_task_id, otherwise use a placeholder
                original_task_id = item.get('task_key', 'unknown')
                
                # Log detailed info for debugging
                item_info = {
                    'index': i,
                    'original_task_id': original_task_id,
                    'keys': list(item.keys()),
                    'prompt_preview': str(item.get('prompt', ''))[:100] + '...',
                    'target_preview': str(item.get('target', ''))[:50] + '...',
                    'prompt_type': type(item.get('prompt')),
                    'target_type': type(item.get('target')),
                    'prompt_is_nan': pd.isna(item.get('prompt')),
                    'target_is_nan': pd.isna(item.get('target'))
                }
                task_id_issues.append(item_info)
                
                data_rows.append({
                    'task_id': original_task_id,
                    'prompt': item['prompt'], 
                    'correct_answer': item['target']
                })
            elif isinstance(item, tuple):
                # Old tuple format - we can't get task_id, use placeholder
                item_info = {
                    'index': i,
                    'original_task_id': 'legacy_format',
                    'format': 'tuple',
                    'length': len(item),
                    'item0_preview': str(item[0])[:100] + '...' if len(item) > 0 else 'N/A',
                    'item1_preview': str(item[1])[:50] + '...' if len(item) > 1 else 'N/A'
                }
                task_id_issues.append(item_info)
                
                data_rows.append({
                    'task_id': 'legacy_format',
                    'prompt': item[0],
                    'correct_answer': item[1]
                })
        
        ttrl_df = pd.DataFrame(data_rows)
        
        # Check for NaN values in critical columns and log them
        nan_issues = []
        if 'correct_answer' in ttrl_df.columns:
            nan_mask = ttrl_df['correct_answer'].isna()
            if nan_mask.any():
                print(f"    ⚠️  Found {nan_mask.sum()} NaN values in correct_answer column!")
                
                # Log the problematic rows
                nan_rows = ttrl_df[nan_mask].copy()
                for idx, row in nan_rows.iterrows():
                    nan_issue = {
                        'row_index': idx,
                        'task_id': row.get('task_id', 'unknown'),
                        'prompt_preview': str(row.get('prompt', ''))[:200] + '...',
                        'correct_answer_value': row.get('correct_answer'),
                        'correct_answer_type': type(row.get('correct_answer')),
                        'issue': 'NaN in correct_answer'
                    }
                    nan_issues.append(nan_issue)
        
        # Save debugging info to CSV for inspection
        try:
            all_debug_data = task_id_issues + nan_issues
            debug_df = pd.DataFrame(all_debug_data)
            debug_filename = f"ttrl_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            debug_path = os.path.join(os.getcwd(), "ttrl_datasets", debug_filename)
            debug_df.to_csv(debug_path, index=False)
            print(f"    🔍 Debug info saved to: {debug_path}")
            
            # Also save the raw TTRL dataset for inspection
            ttrl_filename = f"ttrl_raw_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            ttrl_path = os.path.join(os.getcwd(), "ttrl_datasets", ttrl_filename)
            ttrl_df.to_csv(ttrl_path, index=False)
            print(f"    📁 Raw TTRL dataset saved to: {ttrl_path}")
            
        except Exception as e:
            print(f"    ⚠️  Could not save debug info: {e}")
        
        # Verify task_id distribution
        if 'task_id' in ttrl_df.columns:
            task_distribution = ttrl_df['task_id'].value_counts().sort_index()
            print(f"    📊 Task distribution:")
            for task_id, count in task_distribution.head(5).items():
                print(f"      {task_id}: {count} samples")
            if len(task_distribution) > 5:
                print(f"      ... and {len(task_distribution)-5} more tasks")
                
        return ttrl_df
        
    except Exception as e:
        print(f"    ❌ Failed to create TTRL dataset: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main execution function."""
    print("="*70)
    print("ARC Prize 2025 Solution - MindsAI Team")
    print("Authors: Jack Cole, Dries Smit")
    print("="*70)
    
    start_time = time.time()
    
    # Initialize session logger early to capture all activity
    session_logger = initialize_session_logger()
    session_logger.log_custom_event("session_start", "Starting ARC Prize 2025 solution execution")
    
    # Setup Kaggle environment and code first
    code_setup_success, is_kaggle = setup_kaggle_environment()
    
    if is_kaggle:
        display_working_directory_contents()
        session_logger.log_custom_event("environment", "Running in Kaggle environment")
    else:
        session_logger.log_custom_event("environment", "Running in local environment")
        
    # Initialize run logging system
    global current_run_logger
    current_run_logger = RunLogger()
    print(f"🎯 Starting: {RUN_TITLE}")
    print(f"🆔 Run ID: {current_run_logger.run_id}")
    session_logger.log_custom_event("run_id", f"Run ID: {current_run_logger.run_id}")
    
    # Initialize global statistics counters
    total_raw_model_outputs_all_runs = 0
    total_successfully_parsed_initial_all_runs = 0
    total_successfully_decoded_final_all_runs = 0
    
    # Empty output tracking
    empty_output_stats = {
        'total_empty_outputs': 0,
        'zero_length_outputs': 0,
        'parsing_failed_outputs': 0,
        'empty_outputs_by_task': {},
        'mixed_precision_correlation': {'with_mp': 0, 'without_mp': 0, 'empty_with_mp': 0, 'empty_without_mp': 0}
    }
    empty_output_samples_logged = 0  # Counter for sample logging
    MAX_EMPTY_OUTPUT_SAMPLES = 5   # Maximum number of detailed samples to log
    
    # Initialize global augmentation statistics
    global_augmentation_stats = {
        'total_augmentations_generated': 0,
        'successful_augmentations': 0,
        'failed_augmentations': 0,
        'augmentation_type_breakdown': {}
    }
    
    # Initialize global filtering statistics
    global_filtering_stats = {
        'total_filtering_calls': 0,
        'total_tasks_filtered': 0,
        'total_correct_filtered': 0,
        'total_remaining_tasks': 0,
        'total_correct_remaining': 0,
        'filtering_history': []
    }
    
    # Check for persistent notebook config (survives process restarts)
    config_override_file = '/kaggle/working/notebook_config.json' if is_kaggle else 'notebook_config.json'
    if os.path.exists(config_override_file):
        try:
            with open(config_override_file, 'r') as f:
                persistent_config = json.load(f)
            print(f"📁 Found persistent config file: {config_override_file}")
            
            # Apply persistent overrides
            if 'DATA_PATH' in persistent_config:
                import src.modules.config as config_module
                config_module.DATA_PATH = persistent_config['DATA_PATH']
                globals()['DATA_PATH'] = persistent_config['DATA_PATH']
                print(f"📁 Applied persistent DATA_PATH: {persistent_config['DATA_PATH']}")
                
        except Exception as e:
            print(f"⚠️  Failed to load persistent config: {e}")
    
    # Check for environment variable overrides (survive process restarts)
    if os.getenv('ARC_DATA_PATH'):
        import src.modules.config as config_module
        config_module.DATA_PATH = os.getenv('ARC_DATA_PATH')
        globals()['DATA_PATH'] = os.getenv('ARC_DATA_PATH')
        print(f"🌍 Applied environment DATA_PATH: {os.getenv('ARC_DATA_PATH')}")
    
    # Check for TEST_MODE environment variable override
    if os.getenv('TEST_MODE', '').lower() in ('true', '1', 'yes'):
        # Update both global and imported variables
        import src.modules.config as config_module
        config_module.TEST_MODE = True
        globals()['TEST_MODE'] = True
        
        # Override model settings to use test mode values
        for model_path in config_module.MODEL_SETTINGS:
            if 'training' in config_module.MODEL_SETTINGS[model_path]:
                config_module.MODEL_SETTINGS[model_path]['training']['target_total_ttt_items'] = config_module.TEST_MODE_TTT_ITEMS
                # Update augmentation scaling thresholds for test mode
                if 'augmentation_scaling' in config_module.MODEL_SETTINGS[model_path]['training']:
                    scaling_config = config_module.MODEL_SETTINGS[model_path]['training']['augmentation_scaling']
                    # Re-evaluate conditional threshold for test mode
                    scaling_config['low_item_threshold'] = 2  # TEST_MODE value
            if 'inference' in config_module.MODEL_SETTINGS[model_path]:
                config_module.MODEL_SETTINGS[model_path]['inference']['target_total_inference_items'] = config_module.TEST_MODE_INFERENCE_ITEMS
        
        # Update DATA_PATH to reflect new TEST_MODE setting
        config_module.DATA_PATH = config_module.get_data_path()
        globals()['DATA_PATH'] = config_module.DATA_PATH
        
        print("🧪 TEST_MODE enabled via environment variable")
    
    # Setup
    setup_multiprocessing()
    if is_kaggle:
        os.makedirs("/kaggle/working", exist_ok=True)
    
    # Check if challenges file contains task ID 00576224 and enable test mode if found
    try:
        with open(DATA_PATH, 'r') as f:
            challenges_data = json.load(f)
        
        if '00576224' in challenges_data:
            print("🧪 Detected task ID 00576224 in challenges file - automatically enabling TEST_MODE")
            # Update both global and imported variables
            import src.modules.config as config_module
            config_module.TEST_MODE = True
            globals()['TEST_MODE'] = True
            
            # Override model settings to use test mode values
            for model_path in config_module.MODEL_SETTINGS:
                if 'training' in config_module.MODEL_SETTINGS[model_path]:
                    config_module.MODEL_SETTINGS[model_path]['training']['target_total_ttt_items'] = config_module.TEST_MODE_TTT_ITEMS
                    # Update augmentation scaling thresholds for test mode
                    if 'augmentation_scaling' in config_module.MODEL_SETTINGS[model_path]['training']:
                        scaling_config = config_module.MODEL_SETTINGS[model_path]['training']['augmentation_scaling']
                        # Re-evaluate conditional threshold for test mode
                        scaling_config['low_item_threshold'] = 2  # TEST_MODE value
                if 'inference' in config_module.MODEL_SETTINGS[model_path]:
                    config_module.MODEL_SETTINGS[model_path]['inference']['target_total_inference_items'] = config_module.TEST_MODE_INFERENCE_ITEMS
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        print(f"Warning: Could not check for task ID 00576224: {e}")

    # Load task data
    if TEST_MODE:
        # In TEST_MODE: Load all data for complete submission, but only process a subset
        print(f"TEST_MODE: Loading all challenges for complete submission generation...")
        all_task_data_complete = load_data(DATA_PATH, limit=None)  # Load all challenges
        
        print(f"TEST_MODE: Sampling {TEST_MODE_NUM_TASKS} challenges for processing...")
        all_task_data = load_data(DATA_PATH, limit=TEST_MODE_NUM_TASKS, random_seed=42)  # Load subset for processing with fixed seed
        
        if not all_task_data_complete:
            print("Critical Error: No complete data loaded. Submission cannot be generated. Exiting.", file=sys.stderr)
            make_submission({}, [], SUBMISSION_PATH)
            return
        
        if not all_task_data:
            print("Critical Error: No processing data loaded. Cannot process tasks. Exiting.", file=sys.stderr)
            make_submission({}, [], SUBMISSION_PATH)
            return
        
        # Use complete data for submission, subset for processing
        all_task_keys_for_submission = list(all_task_data_complete.keys())
        all_task_keys_loaded = list(all_task_data.keys())  # Only the subset for processing
        active_task_keys = list(all_task_keys_loaded)
        
        print(f"TEST_MODE: Will generate submission for {len(all_task_keys_for_submission)} total tasks")
        print(f"TEST_MODE: Will process {len(all_task_keys_loaded)} tasks for predictions")
        
    else:
        # In production mode: Load all data and process all
        all_task_data = load_data(DATA_PATH, limit=None)
        
        if not all_task_data:
            print("Critical Error: No data loaded. Submission cannot be generated. Exiting.", file=sys.stderr)
            make_submission({}, [], SUBMISSION_PATH)
            return
        
        all_task_keys_for_submission = list(all_task_data.keys())
        all_task_keys_loaded = list(all_task_data.keys())
        active_task_keys = list(all_task_keys_loaded)
    
    # aggregated_predictions will store the final, processed grids for each task key
    # Initialize with all submission task keys, but only processing tasks will get predictions
    aggregated_predictions = {key: [] for key in all_task_keys_for_submission}
    
    # Initialize granular prediction tracking structures
    # per_run_predictions[model_idx][run_idx][task_key] = [predictions]  
    per_run_predictions = {}
    # per_model_predictions[model_idx][task_key] = [predictions]
    per_model_predictions = {}
    # Track model paths for reporting
    model_paths_for_tracking = [] 
    
    # Create initial empty submission file for safety
    print("Creating initial submission file...")
    make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
    
    # Pre-training phase (if any models have pretraining config)
    from .modules.pretraining import run_pretraining_for_model, has_pretraining_config
    
    # Check if any models need pretraining
    models_needing_pretraining = []
    for model_path in MODEL_PATHS:
        if has_pretraining_config(model_path):
            models_needing_pretraining.append(model_path)
    
    if models_needing_pretraining:
        print("\n" + "="*70)
        print("🚀 SIMPLE PRETRAINING PHASE")
        print("="*70)
        print(f"Target devices: {'TPU' if USE_TPU else 'GPU'}")
        print(f"Found {len(models_needing_pretraining)} models with pretraining configuration")
        
        # Run pre-training for each model with pretraining config
        for model_idx, model_path_current in enumerate(MODEL_PATHS):
            if not has_pretraining_config(model_path_current):
                continue  # Skip models without pretraining config
                
            model_basename = os.path.basename(model_path_current)
            
            # Check if this is a local dummy model (skip pre-training)
            if model_basename.startswith('local-dummy'):
                print(f"Skipping pre-training for dummy model: {model_basename}")
                continue
            
            # Check time constraints
            if (time.time() - start_time + BUFFER_TIME) >= TOTAL_TIME:
                print(f"Time limit approaching. Stopping pre-training phase.")
                break
            
            # Determine where the pretrained model should be saved
            from .modules.config import get_pretraining_config_for_model
            pretraining_config = get_pretraining_config_for_model(model_path_current)
            
            if 'output_directory' in pretraining_config and pretraining_config['output_directory']:
                pretrained_model_path = pretraining_config['output_directory']
            else:
                pretrained_model_path = f"{model_path_current}_pretrained"
            
            # Check if pre-trained model already exists
            if os.path.exists(pretrained_model_path) and os.path.exists(os.path.join(pretrained_model_path, "config.json")):
                print(f"✅ Pre-trained model already exists: {pretrained_model_path}")
                # Update model path to use pre-trained version
                MODEL_PATHS[model_idx] = pretrained_model_path
                continue
            
            print(f"\n--- Pre-training Model {model_idx+1}/{len(MODEL_PATHS)}: {model_basename} ---")
            
            # Run pre-training
            pretrain_start_time = time.time()
            success = run_pretraining_for_model(model_path_current)
            pretrain_duration = time.time() - pretrain_start_time
            
            if success:
                print(f"✅ Pre-training completed in {pretrain_duration:.1f}s")
                # Update model path to use pre-trained version  
                MODEL_PATHS[model_idx] = pretrained_model_path
                print(f"Updated model path: {MODEL_PATHS[model_idx]}")
            else:
                print(f"❌ Pre-training failed for {model_basename} (duration: {pretrain_duration:.1f}s)")
                print(f"Continuing with original model: {model_path_current}")
        
        print("\n" + "="*70)
        print("✅ PRETRAINING PHASE COMPLETED")
        print("="*70)
    else:
        print("No models found with pretraining configuration. Proceeding with original models.")
    
    # Track scoring progress for delta calculations
    last_score = 0.0
    last_solved = 0
    progress_log = []  # Store progress for summary table
    
    # Initialize error tracking
    error_tracker = {
        'training_errors': [],
        'inference_errors': [],
        'total_training_attempts': 0,
        'total_inference_attempts': 0,
        'current_run_errors': []
    }
    
    print(f"Starting main execution loop with {len(MODEL_PATHS)} model(s).")
    print(f"Total tasks loaded: {len(all_task_keys_loaded)}. Test mode: {TEST_MODE}.")
    
    # Process each model
    for model_idx, model_path_current in enumerate(MODEL_PATHS):
        # Check remaining time
        if (time.time() - start_time + BUFFER_TIME) >= TOTAL_TIME:
            print(f"Time limit approaching before processing model {model_idx+1}. Stopping model iteration.", file=sys.stderr)
            break
        
        model_basename = os.path.basename(model_path_current)
        current_model_settings = MODEL_SETTINGS.get(model_path_current, {})
        
        # Log model start
        logged_model_idx = current_run_logger.log_model_start(model_path_current, current_model_settings)
        
        # Log model usage in session logger
        session_logger.log_model_usage(model_basename, current_model_settings)
        
        # Helper function to get nested config values with fallback to top level
        def get_nested_setting(setting_name, section=None, default=None):
            """Get setting from nested config structure with fallback"""
            if section and section in current_model_settings:
                section_settings = current_model_settings[section]
                if setting_name in section_settings:
                    return section_settings[setting_name]
            if setting_name in current_model_settings:
                return current_model_settings[setting_name]
            
            # Use global helper function that handles causal LM mappings
            from .modules.config import get_nested_setting as global_get_nested_setting
            return global_get_nested_setting(setting_name, section, default, model_path_current)
        
        # Get model type from config
        model_type = get_nested_setting('model_type', 'general', 'seq2seq')
        is_causal_model = (model_type == 'causal_lm')
        
        is_ttt_enabled_for_model = get_nested_setting('ttt_enabled', 'general', True) and GLOBAL_TTT_ENABLED
        is_airv_enabled_for_model = get_nested_setting('airv_enabled', 'general', True) # Default to True
        num_ensemble_runs = get_nested_setting('self_ensemble_count', 'training', 1)
        task_group_size = get_nested_setting('task_group_size', 'training', None)
        model_averaging_enabled = get_nested_setting('model_averaging', 'training', False)
        
        # Get ensemble control settings for this model
        ensemble_settings = get_ensemble_settings(model_path_current)
        enable_self_ensemble = ensemble_settings['enable_self_ensemble']
        enable_model_ensemble = ensemble_settings['enable_model_ensemble']
        enable_run_tracking = ensemble_settings['enable_run_tracking']
        iterative_ensemble_mode = ensemble_settings.get('iterative_ensemble_mode', False)
        
        print(f"\n{'='*70}")
        print(f"🚀 {RUN_TITLE}")
        print(f"📍 Processing Model {model_idx+1}/{len(MODEL_PATHS)}: {model_basename}")
        print(f"  Model Type: {model_type.upper()} ({'Causal LM (decoder-only)' if is_causal_model else 'Seq2Seq (encoder-decoder)'})")
        print(f"  TTT Enabled: {is_ttt_enabled_for_model}, AIRV Enabled: {is_airv_enabled_for_model}, Ensemble Runs: {num_ensemble_runs}")
        if task_group_size is not None:
            print(f"  Task Group Size (per self-ensemble run): {task_group_size}")
        print(f"  Model Averaging: {model_averaging_enabled}")
        print(f"  Ensemble Control - Self: {enable_self_ensemble}, Model: {enable_model_ensemble}, Run Tracking: {enable_run_tracking}")
        if iterative_ensemble_mode:
            print(f"  Iterative Ensemble Mode: ENABLED (subsequent self-ensemble runs start from fine-tuned model at {RELOAD_PATH})")
        
        # Initialize tracking structures for this model
        model_paths_for_tracking.append(model_path_current)
        per_run_predictions[model_idx] = {}
        per_model_predictions[model_idx] = {key: [] for key in all_task_keys_for_submission}

        # Pre-compute task groups if grouping enabled
        model_task_groups = None
        model_grouping_total_tasks = None
        # Track alternating base model usage for iterative ensemble with task grouping
        iterative_alternation_state = {
            'next_use_original': True  # start from original for first grouped cycle
        }
        if isinstance(task_group_size, int) and task_group_size > 0:
            snapshot_active_tasks = list(active_task_keys)
            if not snapshot_active_tasks:
                model_task_groups = []
            else:
                if task_group_size == 1:
                    model_task_groups = [[t] for t in snapshot_active_tasks]
                else:
                    model_task_groups = [snapshot_active_tasks[i:i+task_group_size] for i in range(0, len(snapshot_active_tasks), task_group_size)]
            model_grouping_total_tasks = len(snapshot_active_tasks)
            print(f"  Created {len(model_task_groups)} task group(s) from {model_grouping_total_tasks} tasks for self-ensemble runs")
        elif task_group_size is not None:
            print(f"  ⚠️ task_group_size must be positive int or None. Got {task_group_size}; ignoring.")
            task_group_size = None
        
        # Show different length parameters for causal LM vs seq2seq
        if is_causal_model:
            max_length = get_nested_setting('max_length', 'general', 4096)
            print(f"  Max Length: {max_length}")
        else:
            max_input_length = get_nested_setting('max_input_length', 'general', 2048)
            max_target_length = get_nested_setting('max_target_length', 'general', 512)
            print(f"  Max Input Length: {max_input_length}, Max Target Length: {max_target_length}")
        
        print(f"{'='*70}")
        
        # Model averaging workflow: TTT multiple times -> average -> inference once
        # Note: Model averaging only makes sense when TTT is enabled (to create different models to average)
        if model_averaging_enabled and is_ttt_enabled_for_model and num_ensemble_runs > 1 and not model_basename.startswith('local-dummy'):
            # Model Averaging Mode: Separate TTT and Inference phases
            print(f"\n🔄 Model Averaging Mode: Running {num_ensemble_runs} TTT iterations followed by single inference")
            
            # Prepare ensemble model paths
            ensemble_model_paths = get_model_ensemble_paths(RELOAD_PATH, num_ensemble_runs)
            successful_ensemble_paths = []
            
            # Phase 1: TTT Training (multiple runs)
            print(f"\n=== TTT Training Phase: {num_ensemble_runs} iterations ===")
            
            for run_num in range(num_ensemble_runs):
                # Check time limit
                if (time.time() - start_time + BUFFER_TIME) >= TOTAL_TIME:
                    print(f"Time limit approaching during TTT run {run_num+1}. Stopping TTT phase.", file=sys.stderr)
                    break

                # Determine task subset for this run if grouping
                current_run_task_keys = active_task_keys
                if model_task_groups:
                    # If more ensemble runs than groups, reuse the first (or cycle)
                    if run_num >= len(model_task_groups):
                        # Reuse first group (stable) to get multiple stochastic passes
                        current_run_task_keys = model_task_groups[0]
                        print(f"  Reusing task group 1/{len(model_task_groups)} with {len(current_run_task_keys)} task(s) for TTT run {run_num+1}")
                    else:
                        current_run_task_keys = model_task_groups[run_num]
                        print(f"  Using task group {run_num+1}/{len(model_task_groups)} with {len(current_run_task_keys)} task(s) for this TTT run")
                
                # Check early termination condition
                scaling_config = get_nested_setting('augmentation_scaling', 'training', {})
                low_threshold = scaling_config.get('low_item_threshold', 10)
                if len(active_task_keys) <= low_threshold:
                    print(f"🎯 Early termination: Active tasks ({len(active_task_keys)}) at or below threshold ({low_threshold})")
                    break
                
                current_ensemble_path = ensemble_model_paths[run_num]
                print(f"\n--- TTT Run {run_num+1}/{num_ensemble_runs} (Path: {current_ensemble_path}) ---")
                
                # Check if TTT is enabled for this model
                if not is_ttt_enabled_for_model:
                    print(f"  TTT disabled for this model. Checking for independent TTRL...")
                    
                    # TTRL phase for ensemble (when TTT is disabled)
                    final_model_path = model_path_current  # Use original model as base
                    if is_ttrl_enabled(model_path_current) and not model_basename.startswith('local-dummy'):
                        print(f"  🎯 Starting independent TTRL phase for ensemble {run_num+1} (TTT disabled)...")
                        try:
                            # TTRL needs a CSV dataset file for beam search generation
                            ttrl_work_dir = os.path.join(os.path.dirname(RELOAD_PATH), f"ttrl_work_ensemble_{run_num+1}")
                            os.makedirs(ttrl_work_dir, exist_ok=True)
                            
                            # Save TTT dataset as CSV for TTRL beam search
                            ttrl_dataset_path = os.path.join(ttrl_work_dir, "ttrl_training_data.csv")
                            
                            # Convert TTT dataset to CSV format for TTRL
                            # Get TTRL configuration for proper dataset generation
                            from src.modules.config import get_ttrl_config
                            ttrl_config = get_ttrl_config(model_path_current)
                            if ttrl_config:
                                beam_config = ttrl_config.get('beam_search', {})
                                ttrl_samples_per_task = beam_config.get('samples_per_task', 2)
                                selection_strategy = beam_config.get('selection_strategy', 'max_diff')
                                
                                print(f"      Creating dedicated TTRL dataset with {ttrl_samples_per_task} samples per task using '{selection_strategy}' strategy...")
                                
                                # Create proper TTRL dataset using make_datasets with actual task IDs
                                ttt_df = create_ttrl_dataset(
                                    active_task_keys=active_task_keys,
                                    all_task_data=all_task_data,
                                    samples_per_task=ttrl_samples_per_task,
                                    model_path_current=model_path_current
                                )
                                
                                if ttt_df is not None and len(ttt_df) > 0 and 'prompt' in ttt_df.columns and 'correct_answer' in ttt_df.columns:
                                    
                                    # Create task_id column for per-task sampling (same logic as above)
                                    import src.modules.config as config_module
                                    
                                    # Check TEST_MODE dynamically (it might be updated via environment variable)
                                    test_mode = getattr(config_module, 'TEST_MODE', False) or os.getenv('TEST_MODE', '').lower() in ('true', '1', 'yes')
                                    
                                    # Create task_id based on actual dataset size and realistic task groupings
                                    actual_dataset_size = len(ttt_df)
                                    print(f"      Actual TTT dataset size: {actual_dataset_size} items")
                                    
                                    if test_mode:
                                        # In test mode, use the configured number of test tasks
                                        expected_tasks = getattr(config_module, 'TEST_MODE_NUM_TASKS', 10)
                                        expected_ttt_items = getattr(config_module, 'TEST_MODE_TTT_ITEMS', 1000)
                                        
                                        # Use the smaller of: actual dataset size or expected test items
                                        effective_items = min(actual_dataset_size, expected_ttt_items)
                                        samples_per_task = max(1, effective_items // expected_tasks)
                                        actual_tasks = effective_items // samples_per_task
                                        
                                        print(f"      Test mode: {actual_tasks} tasks from {effective_items} items ({samples_per_task} samples per task)")
                                    else:
                                        # In production mode, aim for reasonable task groupings
                                        if actual_dataset_size <= 1000:
                                            samples_per_task = max(1, actual_dataset_size // 20)  # ~20 tasks max for small datasets
                                        elif actual_dataset_size <= 10000:
                                            samples_per_task = 50  # ~50 samples per task for medium datasets
                                        else:
                                            samples_per_task = 100  # ~100 samples per task for large datasets
                                        
                                        actual_tasks = actual_dataset_size // samples_per_task
                                        print(f"      Production mode: {actual_tasks} tasks from {actual_dataset_size} items ({samples_per_task} samples per task)")
                                    
                                    # Create task_id column ensuring we don't exceed the dataset size
                                    ttt_df['task_id'] = ttt_df.index // samples_per_task
                                    ttt_df['task_id'] = ttt_df['task_id'].apply(lambda x: f"task_{x:04d}")
                                    
                                    # Verify task_id creation
                                    unique_tasks = ttt_df['task_id'].nunique()
                                    avg_samples_per_task = len(ttt_df) / unique_tasks if unique_tasks > 0 else 0
                                    print(f"      Created {unique_tasks} unique task_ids for {len(ttt_df)} items")
                                    print(f"      TTT dataset: {unique_tasks} unique tasks, avg {avg_samples_per_task:.1f} TTT samples per task")
                                    
                                    # Get TTRL config to report sampling strategy
                                    from src.modules.config import get_ttrl_config
                                    ttrl_config = get_ttrl_config(model_path_current)
                                    if ttrl_config:
                                        beam_config = ttrl_config.get('beam_search', {})
                                        ttrl_samples_per_task = beam_config.get('samples_per_task', 0)
                                        selection_strategy = beam_config.get('selection_strategy', 'max_diff')
                                        print(f"      TTRL sampling: {ttrl_samples_per_task} samples per task using '{selection_strategy}' strategy")
                                        expected_ttrl_samples = unique_tasks * ttrl_samples_per_task
                                        print(f"      Expected TTRL beam search samples: {unique_tasks} tasks × {ttrl_samples_per_task} = {expected_ttrl_samples} samples")
                                    
                                    # Check for and remove duplicates in TTRL dataset
                                    initial_count = len(ttt_df)
                                    ttt_df_deduped = ttt_df.drop_duplicates(subset=['prompt', 'correct_answer'])
                                    duplicate_count = initial_count - len(ttt_df_deduped)
                                    if duplicate_count > 0:
                                        print(f"      Removed {duplicate_count} duplicate entries from TTRL dataset")
                                        ttt_df = ttt_df_deduped
                                    
                                    # Save dataset for beam search processing
                                    ttt_df.to_csv(ttrl_dataset_path, index=False)
                                    
                                    # Also save an inspectable copy in persistent location
                                    inspection_dir = os.path.join(os.getcwd(), "ttrl_datasets")
                                    os.makedirs(inspection_dir, exist_ok=True)
                                    
                                    # Include timestamp and model name for uniqueness
                                    from datetime import datetime
                                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    model_basename = os.path.basename(model_path_current)
                                    inspection_filename = f"ttrl_input_{model_basename}_disabled_ensemble_{run_num+1}_{timestamp}.csv"
                                    inspection_path = os.path.join(inspection_dir, inspection_filename)
                                    
                                    ttt_df.to_csv(inspection_path, index=False)
                                    print(f"      Saved TTT dataset for independent ensemble TTRL: {len(ttt_df)} items with task_id column")
                                    print(f"      Inspectable copy saved: {inspection_path}")
                                    
                                    # Generate visual inspection report
                                    try:
                                        import sys
                                        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
                                        from generate_ttrl_inspection import create_ttrl_inspection_report
                                        
                                        html_filename = f"ttrl_inspection_{model_basename}_disabled_ensemble_{run_num+1}_{timestamp}.html"
                                        html_path = os.path.join(inspection_dir, html_filename)
                                        
                                        create_ttrl_inspection_report(ttt_df, html_path, f"{model_basename}_disabled_ensemble_{run_num+1}")
                                        print(f"      📊 Visual inspection report: {html_path}")
                                    except Exception as e:
                                        print(f"      ⚠️  Could not generate visual inspection report: {e}")
                                    
                                    # Run TTRL workflow (using original model since TTT is disabled)
                                    ttrl_result = run_ttrl_for_model(
                                        model_path=model_path_current,
                                        ttt_model_path=model_path_current,  # Use original model as base
                                        training_dataset_path=ttrl_dataset_path,
                                        work_dir=ttrl_work_dir
                                    )
                                    
                                    if ttrl_result:
                                        final_model_path = ttrl_result
                                        print(f"  ✅ Independent TTRL ensemble {run_num+1} completed successfully (TTT disabled)")
                                        print(f"      TTRL model saved to: {ttrl_result}")
                                    else:
                                        print(f"  ⚠️  Independent TTRL ensemble {run_num+1} failed or was skipped, using original model")
                                else:
                                    print(f"  ⚠️  Independent TTRL skipped: Failed to create proper TTRL dataset")
                            else:
                                print(f"  ⚠️  Independent TTRL skipped: No TTRL configuration found")
                                
                        except Exception as e_ttrl:
                            print(f"  ❌ Independent TTRL ensemble {run_num+1} failed: {e_ttrl}")
                            traceback.print_exc(file=sys.stderr)
                            print(f"      Continuing with original model: {model_path_current}")
                    
                    # Add model to successful paths and continue to next run
                    successful_ensemble_paths.append(final_model_path)
                    continue
                
                # TTT training for this ensemble model
                success = False
                try:
                    # Prepare data for (possibly grouped) active tasks
                    data_for_active_tasks = {key: all_task_data[key] for key in current_run_task_keys if key in all_task_data}
                    
                    # Generate TTT dataset for this run
                    target_ttt_items_count = get_nested_setting('target_total_ttt_items', 'training', 0)
                    if isinstance(task_group_size, int) and task_group_size > 0 and target_ttt_items_count and model_task_groups:
                        # Proportional scaling: allocate share based on group size / total snapshot tasks
                        group_task_count = len(current_run_task_keys) if 'current_run_task_keys' in locals() else task_group_size
                        total_snapshot = model_grouping_total_tasks or (len(model_task_groups) * task_group_size)
                        share = group_task_count / max(1, total_snapshot)
                        adjusted = max(1, int(round(target_ttt_items_count * share)))
                        print(f"  Adjusting TTT target from {target_ttt_items_count} -> {adjusted} using proportional share {group_task_count}/{total_snapshot} ({share:.4f})")
                        target_ttt_items_count = adjusted
                    max_input_tokens = get_nested_setting('max_input_length', 'general', 2048)
                    max_target_tokens = get_nested_setting('max_target_length', 'general', 512)
                    enable_token_filtering = get_nested_setting('enable_token_filtering', 'general', True)
                    filter_tokens_early = get_nested_setting('filter_tokens_early', 'general', True)
                    
                    # Calculate augmentation caps
                    base_ttt_cap = scaling_config.get('max_ttt_augs_per_task', 100)
                    ttt_multiplier = scaling_config.get('ttt_aug_item_max_multiplier', 1.0)
                    current_ttt_cap = int(base_ttt_cap * (ttt_multiplier ** run_num))
                    
                    augmentation_limits = {
                        'max_ttt_augs_per_task': current_ttt_cap,
                        'max_inference_augs_per_task': 0  # No inference needed for TTT-only runs
                    }
                    
                    ttt_items_generated, _, _ = make_datasets(
                        data_for_active_tasks, list(data_for_active_tasks.keys()),
                        target_ttt_items_count, 0,  # No inference items needed
                        max_input_tokens, max_target_tokens, model_path_current,
                        airv_enabled_for_model=is_airv_enabled_for_model,
                        augmentation_limits=augmentation_limits,
                        filter_tokens_early=filter_tokens_early,
                        enable_token_filtering=enable_token_filtering
                    )
                    
                    if ttt_items_generated:
                        print(f"  Generated {len(ttt_items_generated)} TTT items for ensemble {run_num+1}")
                        train_hf_dataset, _ = prep_ttt_dataset(ttt_items_generated, TEST_SIZE)
                        
                        if len(train_hf_dataset) > 0:
                            # Prepare training arguments
                            training_arguments_for_script = {}
                            for k in ['learning_rate', 'weight_decay', 'num_train_epochs',
                                      'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 
                                      'trainable_layer_patterns']:
                                value = get_nested_setting(k, 'training')
                                if value is not None: 
                                    training_arguments_for_script[k] = value
                            
                            for k in ['max_input_length', 'max_target_length']:
                                value = get_nested_setting(k, 'general')
                                if value is not None: 
                                    training_arguments_for_script[k] = value
                            
                            use_bf16 = get_nested_setting('use_bf16', 'training', False)
                            use_fp16 = get_nested_setting('use_fp16', 'training', False)
                            train_batch_size = get_nested_setting('train_batch_size', 'training', 1)
                            
                            training_arguments_for_script.update({
                                'use_mixed_precision': use_bf16 or use_fp16, 
                                'use_bf16': use_bf16, 
                                'use_fp16': use_fp16,
                                'use_gradient_checkpointing': get_nested_setting('gradient_checkpointing', 'training', False),
                                'per_device_train_batch_size': train_batch_size,
                                'gradient_accumulation_steps': get_nested_setting('gradient_accumulation_steps', 'training', 16),
                                'use_torch_compile': get_nested_setting('use_torch_compile', 'training', False),
                                'seed': int(time.time() * 1000) % 100000 + run_num, # Unique seed per run
                                'warmup_ratio': 0.1,
                                'save_steps': 10000, 
                                'eval_steps': 10000,
                                'tokenizer_dropout_enabled': get_nested_setting('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                                'tokenizer_dropout_rate': get_nested_setting('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                                'enable_token_filtering': enable_token_filtering,
                                'filter_tokens_early': filter_tokens_early,
                            })
                            
                            print(f"  Starting TTT training for ensemble {run_num+1}...")
                            train_distributed(model_path_current, train_hf_dataset, current_ensemble_path, training_arguments_for_script)
                            
                            # Verify the model was saved successfully
                            # Check for multiple possible model file names
                            model_files_to_check = [
                                'pytorch_model.bin',
                                'model.safetensors', 
                                'pytorch_model.safetensors',
                                'model.bin',
                                'flax_model.msgpack',
                            ]
                            
                            model_file_found = False
                            for model_file in model_files_to_check:
                                model_path = os.path.join(current_ensemble_path, model_file)
                                if os.path.exists(model_path):
                                    print(f"  ✅ TTT ensemble {run_num+1} completed successfully (found {model_file})")
                                    model_file_found = True
                                    success = True
                                    break
                            
                            if not model_file_found:
                                # List what files are actually present for debugging
                                if os.path.exists(current_ensemble_path):
                                    files_present = os.listdir(current_ensemble_path)
                                    print(f"  ❌ TTT ensemble {run_num+1} failed: no model file found")
                                    print(f"      Files present: {files_present}")
                                else:
                                    print(f"  ❌ TTT ensemble {run_num+1} failed: output directory not found")
                        else:
                            print(f"  ⚠️  TTT dataset empty for ensemble {run_num+1}")
                    else:
                        print(f"  ⚠️  No TTT items generated for ensemble {run_num+1}")
                        
                except Exception as e:
                    print(f"  ❌ TTT ensemble {run_num+1} failed with exception: {e}")
                    traceback.print_exc(file=sys.stderr)
                
                if success:
                    # Run TTRL (Test-Time Reinforcement Learning) if enabled
                    final_model_path = current_ensemble_path
                    if is_ttrl_enabled(model_path_current):
                        print(f"  🎯 Starting TTRL phase for ensemble {run_num+1}...")
                        try:
                            # TTRL needs a CSV dataset file for beam search generation
                            # Convert the TTT dataset to CSV format for TTRL
                            ttrl_work_dir = os.path.join(current_ensemble_path, "ttrl_work")
                            os.makedirs(ttrl_work_dir, exist_ok=True)
                            
                            # Save TTT dataset as CSV for TTRL beam search
                            ttrl_dataset_path = os.path.join(ttrl_work_dir, "ttrl_training_data.csv")
                            if ttt_items_generated and hasattr(train_hf_dataset, 'to_pandas'):
                                ttt_df = train_hf_dataset.to_pandas()
                                # Ensure we have the required columns for TTRL
                                if 'prompt' in ttt_df.columns and 'correct_answer' in ttt_df.columns:
                                    # Convert correct_answer to string format if it's not already
                                    if ttt_df['correct_answer'].dtype == 'object':
                                        ttt_df['correct_answer'] = ttt_df['correct_answer'].apply(lambda x: str(x) if x is not None else '')
                                    
                                    # Ensure task_id column exists for per-task sampling
                                    if 'task_id' not in ttt_df.columns:
                                        print("    Adding task_id column from existing columns...")
                                        # Try to extract task_id from other columns
                                        if 'task' in ttt_df.columns:
                                            ttt_df['task_id'] = ttt_df['task']
                                        elif 'id' in ttt_df.columns:
                                            ttt_df['task_id'] = ttt_df['id']
                                        elif 'task_name' in ttt_df.columns:
                                            ttt_df['task_id'] = ttt_df['task_name']
                                        else:
                                            # Create task_id from index groups based on expected task count
                                            print("    No task identifier found, creating sequential task_ids...")
                                            import src.modules.config as config_module
                                            
                                            # Check TEST_MODE dynamically (it might be updated via environment variable)
                                            test_mode = getattr(config_module, 'TEST_MODE', False) or os.getenv('TEST_MODE', '').lower() in ('true', '1', 'yes')
                                            
                                            # Create task_id based on actual dataset size and realistic task groupings
                                            actual_dataset_size = len(ttt_df)
                                            print(f"    Actual TTT dataset size: {actual_dataset_size} items")
                                            
                                            if test_mode:
                                                # In test mode, use the configured number of test tasks
                                                expected_tasks = getattr(config_module, 'TEST_MODE_NUM_TASKS', 10)
                                                expected_ttt_items = getattr(config_module, 'TEST_MODE_TTT_ITEMS', 1000)
                                                
                                                # Use the smaller of: actual dataset size or expected test items
                                                effective_items = min(actual_dataset_size, expected_ttt_items)
                                                samples_per_task = max(1, effective_items // expected_tasks)
                                                actual_tasks = effective_items // samples_per_task
                                                
                                                print(f"    Test mode: {actual_tasks} tasks from {effective_items} items ({samples_per_task} samples per task)")
                                            else:
                                                # In production mode, aim for reasonable task groupings
                                                # For ARC, each task typically has ~50-200 training examples
                                                if actual_dataset_size <= 1000:
                                                    samples_per_task = max(1, actual_dataset_size // 20)  # ~20 tasks max for small datasets
                                                elif actual_dataset_size <= 10000:
                                                    samples_per_task = 50  # ~50 samples per task for medium datasets
                                                else:
                                                    samples_per_task = 100  # ~100 samples per task for large datasets
                                                
                                                actual_tasks = actual_dataset_size // samples_per_task
                                                print(f"    Production mode: {actual_tasks} tasks from {actual_dataset_size} items ({samples_per_task} samples per task)")
                                            
                                            # Create task_id column ensuring we don't exceed the dataset size
                                            ttt_df['task_id'] = ttt_df.index // samples_per_task
                                            ttt_df['task_id'] = ttt_df['task_id'].apply(lambda x: f"task_{x:04d}")
                                            
                                            # Verify task_id creation
                                            unique_tasks = ttt_df['task_id'].nunique()
                                            print(f"    Created {unique_tasks} unique task_ids for {len(ttt_df)} items")
                                    
                                    # Check for NaN values before saving
                                    nan_count = ttt_df['correct_answer'].isna().sum()
                                    if nan_count > 0:
                                        print(f"    WARNING: Found {nan_count} NaN values in correct_answer column before TTRL")
                                        ttt_df = ttt_df.dropna(subset=['correct_answer'])
                                        print(f"    Dropped NaN rows, remaining: {len(ttt_df)} items")
                                    
                                    # Report task statistics
                                    unique_tasks = ttt_df['task_id'].nunique()
                                    avg_samples_per_task = len(ttt_df) / unique_tasks if unique_tasks > 0 else 0
                                    print(f"    TTT dataset: {unique_tasks} unique tasks, avg {avg_samples_per_task:.1f} TTT samples per task")
                                    
                                    # Get TTRL config to report sampling strategy
                                    from src.modules.config import get_ttrl_config
                                    ttrl_config = get_ttrl_config(model_path_current)
                                    if ttrl_config:
                                        beam_config = ttrl_config.get('beam_search', {})
                                        ttrl_samples_per_task = beam_config.get('samples_per_task', 0)
                                        selection_strategy = beam_config.get('selection_strategy', 'max_diff')
                                        print(f"    TTRL sampling: {ttrl_samples_per_task} samples per task using '{selection_strategy}' strategy")
                                        expected_ttrl_samples = unique_tasks * ttrl_samples_per_task
                                        print(f"    Expected TTRL beam search samples: {unique_tasks} tasks × {ttrl_samples_per_task} = {expected_ttrl_samples} samples")
                                    
                                    # Check for and remove duplicates in TTRL dataset
                                    initial_count = len(ttt_df)
                                    ttt_df_deduped = ttt_df.drop_duplicates(subset=['prompt', 'correct_answer'])
                                    duplicate_count = initial_count - len(ttt_df_deduped)
                                    if duplicate_count > 0:
                                        print(f"    Removed {duplicate_count} duplicate entries from TTRL dataset")
                                        ttt_df = ttt_df_deduped
                                    
                                    # Save dataset for beam search processing
                                    ttt_df.to_csv(ttrl_dataset_path, index=False)
                                    
                                    # Also save an inspectable copy in persistent location
                                    inspection_dir = os.path.join(os.getcwd(), "ttrl_datasets")
                                    os.makedirs(inspection_dir, exist_ok=True)
                                    
                                    # Include timestamp and model name for uniqueness
                                    from datetime import datetime
                                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    model_basename = os.path.basename(model_path_current)
                                    inspection_filename = f"ttrl_input_{model_basename}_{timestamp}.csv"
                                    inspection_path = os.path.join(inspection_dir, inspection_filename)
                                    
                                    ttt_df.to_csv(inspection_path, index=False)
                                    print(f"    Saved TTT dataset for TTRL: {len(ttt_df)} items with task_id column")
                                    print(f"    Inspectable copy saved: {inspection_path}")
                                    
                                    # Run TTRL workflow
                                    ttrl_result = run_ttrl_for_model(
                                        model_path=model_path_current,
                                        ttt_model_path=current_ensemble_path,
                                        training_dataset_path=ttrl_dataset_path,
                                        work_dir=ttrl_work_dir
                                    )
                                    
                                    if ttrl_result:
                                        final_model_path = ttrl_result
                                        print(f"  ✅ TTRL ensemble {run_num+1} completed successfully")
                                        print(f"      TTRL model saved to: {ttrl_result}")
                                    else:
                                        print(f"  ⚠️  TTRL ensemble {run_num+1} failed or was skipped, using TTT model")
                                else:
                                    print(f"  ⚠️  TTRL skipped: TTT dataset missing required columns (prompt, correct_answer)")
                            else:
                                print(f"  ⚠️  TTRL skipped: Unable to convert TTT dataset to CSV format")
                                
                        except Exception as e_ttrl:
                            print(f"  ❌ TTRL ensemble {run_num+1} failed: {e_ttrl}")
                            traceback.print_exc(file=sys.stderr)
                            print(f"      Continuing with TTT model: {current_ensemble_path}")
                    
                    successful_ensemble_paths.append(final_model_path)
                else:
                    print(f"TTT run {run_num+1} failed, excluding from averaging")
                
                # TTRL phase for ensemble (independent of TTT success)
                # Run TTRL if enabled but TTT was not run or failed
                if not success and is_ttrl_enabled(model_path_current) and not model_basename.startswith('local-dummy'):
                    print(f"  🎯 Starting independent TTRL phase for ensemble {run_num+1}...")
                    final_model_path = model_path_current  # Use original model as base
                    try:
                        # TTRL needs a CSV dataset file for beam search generation
                        ttrl_work_dir = os.path.join(os.path.dirname(RELOAD_PATH), f"ttrl_work_ensemble_{run_num+1}")
                        os.makedirs(ttrl_work_dir, exist_ok=True)
                        
                        # Save TTT dataset as CSV for TTRL beam search
                        ttrl_dataset_path = os.path.join(ttrl_work_dir, "ttrl_training_data.csv")
                        
                        # Convert TTT dataset to CSV format for TTRL
                        if ttt_items_generated:
                            print("    Converting TTT dataset to CSV for independent TTRL...")
                            ttt_df = convert_ttt_items_to_dataframe(ttt_items_generated)
                            
                            if ttt_df is not None and 'prompt' in ttt_df.columns and 'correct_answer' in ttt_df.columns:
                                
                                # Create task_id column for per-task sampling (same logic as above)
                                import src.modules.config as config_module
                                
                                # Check TEST_MODE dynamically (it might be updated via environment variable)
                                test_mode = getattr(config_module, 'TEST_MODE', False) or os.getenv('TEST_MODE', '').lower() in ('true', '1', 'yes')
                                
                                # Create task_id based on actual dataset size and realistic task groupings
                                actual_dataset_size = len(ttt_df)
                                print(f"      Actual TTT dataset size: {actual_dataset_size} items")
                                
                                if test_mode:
                                    # In test mode, use the configured number of test tasks
                                    expected_tasks = getattr(config_module, 'TEST_MODE_NUM_TASKS', 10)
                                    expected_ttt_items = getattr(config_module, 'TEST_MODE_TTT_ITEMS', 1000)
                                    
                                    # Use the smaller of: actual dataset size or expected test items
                                    effective_items = min(actual_dataset_size, expected_ttt_items)
                                    samples_per_task = max(1, effective_items // expected_tasks)
                                    actual_tasks = effective_items // samples_per_task
                                    
                                    print(f"      Test mode: {actual_tasks} tasks from {effective_items} items ({samples_per_task} samples per task)")
                                else:
                                    # In production mode, aim for reasonable task groupings
                                    if actual_dataset_size <= 1000:
                                        samples_per_task = max(1, actual_dataset_size // 20)  # ~20 tasks max for small datasets
                                    elif actual_dataset_size <= 10000:
                                        samples_per_task = 50  # ~50 samples per task for medium datasets
                                    else:
                                        samples_per_task = 100  # ~100 samples per task for large datasets
                                    
                                    actual_tasks = actual_dataset_size // samples_per_task
                                    print(f"      Production mode: {actual_tasks} tasks from {actual_dataset_size} items ({samples_per_task} samples per task)")
                                
                                # Create task_id column ensuring we don't exceed the dataset size
                                ttt_df['task_id'] = ttt_df.index // samples_per_task
                                ttt_df['task_id'] = ttt_df['task_id'].apply(lambda x: f"task_{x:04d}")
                                
                                # Verify task_id creation
                                unique_tasks = ttt_df['task_id'].nunique()
                                avg_samples_per_task = len(ttt_df) / unique_tasks if unique_tasks > 0 else 0
                                print(f"      Created {unique_tasks} unique task_ids for {len(ttt_df)} items")
                                print(f"      TTT dataset: {unique_tasks} unique tasks, avg {avg_samples_per_task:.1f} TTT samples per task")
                                
                                # Get TTRL config to report sampling strategy
                                from src.modules.config import get_ttrl_config
                                ttrl_config = get_ttrl_config(model_path_current)
                                if ttrl_config:
                                    beam_config = ttrl_config.get('beam_search', {})
                                    ttrl_samples_per_task = beam_config.get('samples_per_task', 0)
                                    selection_strategy = beam_config.get('selection_strategy', 'max_diff')
                                    print(f"      TTRL sampling: {ttrl_samples_per_task} samples per task using '{selection_strategy}' strategy")
                                    expected_ttrl_samples = unique_tasks * ttrl_samples_per_task
                                    print(f"      Expected TTRL beam search samples: {unique_tasks} tasks × {ttrl_samples_per_task} = {expected_ttrl_samples} samples")
                                
                                # Check for and remove duplicates in TTRL dataset
                                initial_count = len(ttt_df)
                                ttt_df_deduped = ttt_df.drop_duplicates(subset=['prompt', 'correct_answer'])
                                duplicate_count = initial_count - len(ttt_df_deduped)
                                if duplicate_count > 0:
                                    print(f"      Removed {duplicate_count} duplicate entries from TTRL dataset")
                                    ttt_df = ttt_df_deduped
                                
                                # Save dataset for beam search processing
                                ttt_df.to_csv(ttrl_dataset_path, index=False)
                                
                                # Also save an inspectable copy in persistent location
                                inspection_dir = os.path.join(os.getcwd(), "ttrl_datasets")
                                os.makedirs(inspection_dir, exist_ok=True)
                                
                                # Include timestamp and model name for uniqueness
                                from datetime import datetime
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                model_basename = os.path.basename(model_path_current)
                                inspection_filename = f"ttrl_input_{model_basename}_nottt_ensemble_{run_num+1}_{timestamp}.csv"
                                inspection_path = os.path.join(inspection_dir, inspection_filename)
                                
                                ttt_df.to_csv(inspection_path, index=False)
                                print(f"      Saved TTT dataset for independent ensemble TTRL: {len(ttt_df)} items with task_id column")
                                print(f"      Inspectable copy saved: {inspection_path}")
                                
                                # Generate visual inspection report
                                try:
                                    import sys
                                    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
                                    from generate_ttrl_inspection import create_ttrl_inspection_report
                                    
                                    html_filename = f"ttrl_inspection_{model_basename}_ensemble_{run_num+1}_{timestamp}.html"
                                    html_path = os.path.join(inspection_dir, html_filename)
                                    
                                    create_ttrl_inspection_report(ttt_df, html_path, f"{model_basename}_ensemble_{run_num+1}")
                                    print(f"      📊 Visual inspection report: {html_path}")
                                except Exception as e:
                                    print(f"      ⚠️  Could not generate visual inspection report: {e}")
                                
                                # Run TTRL workflow (using original model since no TTT was performed)
                                ttrl_result = run_ttrl_for_model(
                                    model_path=model_path_current,
                                    ttt_model_path=model_path_current,  # Use original model as base
                                    training_dataset_path=ttrl_dataset_path,
                                    work_dir=ttrl_work_dir
                                )
                                
                                if ttrl_result:
                                    final_model_path = ttrl_result
                                    successful_ensemble_paths.append(final_model_path)
                                    print(f"  ✅ Independent TTRL ensemble {run_num+1} completed successfully")
                                    print(f"      TTRL model saved to: {ttrl_result}")
                                else:
                                    print(f"  ⚠️  Independent TTRL ensemble {run_num+1} failed or was skipped, using original model")
                                    successful_ensemble_paths.append(final_model_path)
                            else:
                                print(f"  ⚠️  Independent TTRL skipped: Failed to create proper TTRL dataset")
                                successful_ensemble_paths.append(final_model_path)
                        else:
                            print(f"  ⚠️  Independent TTRL skipped: No TTRL configuration found")
                            successful_ensemble_paths.append(final_model_path)
                            
                    except Exception as e_ttrl:
                        print(f"  ❌ Independent TTRL ensemble {run_num+1} failed: {e_ttrl}")
                        traceback.print_exc(file=sys.stderr)
                        print(f"      Continuing with original model: {model_path_current}")
                        successful_ensemble_paths.append(final_model_path)
                
                # Aggressive memory cleanup between TTT runs to prevent OOM
                import gc
                gc.collect()
                if torch and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    print(f"  🧹 GPU memory cleared after TTT run {run_num+1}")
            
            # Phase 2: Model Averaging
            averaging_success = False
            if len(successful_ensemble_paths) >= 2:
                print(f"\n=== Model Averaging Phase: Averaging {len(successful_ensemble_paths)} models ===")
                
                # Additional memory cleanup before averaging
                import gc
                gc.collect()
                if torch and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    print(f"  🧹 GPU memory cleared before model averaging")
                averaged_model_path = f"{RELOAD_PATH}_averaged"
                
                if validate_models_for_averaging(successful_ensemble_paths):
                    averaging_success = average_model_weights(
                        successful_ensemble_paths, 
                        averaged_model_path, 
                        device='cpu'  # Use CPU to avoid GPU memory issues
                    )
                    
                    if averaging_success:
                        model_path_for_inference = averaged_model_path
                        print(f"✅ Model averaging successful. Using averaged model: {averaged_model_path}")
                        
                        # Clean up individual ensemble models to save space
                        cleanup_ensemble_models(successful_ensemble_paths, keep_averaged=True)
                    else:
                        print(f"❌ Model averaging failed. Using first successful model: {successful_ensemble_paths[0]}")
                        model_path_for_inference = successful_ensemble_paths[0]
                else:
                    print(f"❌ Model validation failed. Using first successful model: {successful_ensemble_paths[0]}")
                    model_path_for_inference = successful_ensemble_paths[0]
            elif len(successful_ensemble_paths) == 1:
                print(f"⚠️  Only one successful TTT model. Using without averaging: {successful_ensemble_paths[0]}")
                model_path_for_inference = successful_ensemble_paths[0]
            else:
                print(f"❌ No successful TTT models. Using original model: {model_path_current}")
                model_path_for_inference = model_path_current
            
            # Phase 3: Single Inference Run
            print(f"\n=== Inference Phase: Single run with {'averaged' if averaging_success else 'best'} model ===")
            
            # Initialize run stats for the inference phase
            run_stats = {
                "start_time": time.time(),
                "ttt_items": sum(len(successful_ensemble_paths) for _ in successful_ensemble_paths),  # Total TTT items across all ensembles
                "inference_items": 0,
                "active_tasks_before": len(active_task_keys),
                "raw_outputs": 0,
                "parsed_outputs": 0,
                "valid_outputs": 0
            }
            
            # Generate inference dataset for the averaged model
            data_for_active_tasks = {key: all_task_data[key] for key in active_task_keys if key in all_task_data}
            target_inference_items_count = get_nested_setting('target_total_inference_items', 'inference', 0)
            max_input_tokens = get_nested_setting('max_input_length', 'general', 2048)
            max_target_tokens = get_nested_setting('max_target_length', 'general', 512)
            enable_token_filtering = get_nested_setting('enable_token_filtering', 'general', True)
            filter_tokens_early = get_nested_setting('filter_tokens_early', 'general', True)
            
            # Calculate augmentation caps for inference
            base_inference_cap = scaling_config.get('max_inference_augs_per_task', 50)
            augmentation_limits = {
                'max_ttt_augs_per_task': 0,  # No TTT needed for inference-only run
                'max_inference_augs_per_task': base_inference_cap
            }
            
            # Generate inference dataset
            _, inference_data_generated, dataset_augmentation_stats = make_datasets(
                data_for_active_tasks, list(data_for_active_tasks.keys()),
                0, target_inference_items_count,  # No TTT items needed
                max_input_tokens, max_target_tokens, model_path_current,
                airv_enabled_for_model=is_airv_enabled_for_model,
                augmentation_limits=augmentation_limits,
                filter_tokens_early=filter_tokens_early,
                enable_token_filtering=enable_token_filtering
            )
            
            # Update global augmentation statistics (same as TTT-enabled path)
            global_augmentation_stats['total_augmentations_generated'] += dataset_augmentation_stats.get('total_augmentations_generated', 0)
            global_augmentation_stats['successful_augmentations'] += dataset_augmentation_stats.get('successful_augmentations', 0)
            global_augmentation_stats['failed_augmentations'] += dataset_augmentation_stats.get('failed_augmentations', 0)
            
            # Update type breakdown with weighted averages
            for aug_type, type_stats in dataset_augmentation_stats.get('augmentation_type_breakdown', {}).items():
                if aug_type not in global_augmentation_stats['augmentation_type_breakdown']:
                    global_augmentation_stats['augmentation_type_breakdown'][aug_type] = {
                        'count': 0,
                        'success_rate': 0
                    }
                prev_count = global_augmentation_stats['augmentation_type_breakdown'][aug_type]['count']
                prev_rate = global_augmentation_stats['augmentation_type_breakdown'][aug_type]['success_rate']
                new_count = type_stats.get('count', 0)
                new_rate = type_stats.get('success_rate', 0)
                
                # Weighted average for success rate
                total_count = prev_count + new_count
                if total_count > 0:
                    global_augmentation_stats['augmentation_type_breakdown'][aug_type]['success_rate'] = \
                        (prev_rate * prev_count + new_rate * new_count) / total_count
                global_augmentation_stats['augmentation_type_breakdown'][aug_type]['count'] = total_count
            
            inference_data_for_active_tasks_current_run = {
                key: val for key, val in inference_data_generated.items()
                if key in active_task_keys and val.get('tasks')
            }
            
            if inference_data_for_active_tasks_current_run:
                total_inference_tasks = sum(len(data.get('tasks', [])) for data in inference_data_generated.values())
                run_stats["inference_items"] = total_inference_tasks
                
                print(f"Running inference on {len(inference_data_for_active_tasks_current_run)} active tasks with averaged model...")
                
                # Set up inference parameters
                prediction_script_settings = {}
                for k in ['eval_batch_size', 'num_beams', 'num_return_sequences',
                          'top_k', 'top_p', 'temperature', 'max_generation_length',
                          'use_mixed_precision_inference', 'use_dynamic_batching', 'max_tokens_per_batch',
                          'use_diverse_beam_search', 'diverse_num_groups', 'diverse_penalty']:
                    value = get_nested_setting(k, 'inference')
                    if value is not None: prediction_script_settings[k] = value
                
                max_input_length_inf = get_nested_setting('max_input_length', 'general')
                if max_input_length_inf is not None: prediction_script_settings['max_input_length'] = max_input_length_inf
                
                prediction_script_settings.update({
                    'use_torch_compile': get_nested_setting('use_torch_compile', 'training', False),
                    'expand_factor': EXPAND_FACTOR if is_airv_enabled_for_model else 0.0,
                    'prune_factor': PRUNE_FACTOR if is_airv_enabled_for_model else 0.0,
                    'filter_tokens_early': filter_tokens_early,
                })
                
                if prediction_script_settings.get('num_return_sequences', 1) > prediction_script_settings.get('num_beams', 1):
                    prediction_script_settings['num_return_sequences'] = prediction_script_settings['num_beams']
                
                raw_predictions_from_run_complex = predict_distributed(
                    model_path_for_inference, 
                    inference_data_for_active_tasks_current_run,
                    list(inference_data_for_active_tasks_current_run.keys()),
                    prediction_script_settings
                )
                
                # Post-process predictions (reuse existing logic)
                print(f"Post-processing {sum(len(v) for v in raw_predictions_from_run_complex.values())} predictions from averaged model...")
                
                # Apply full post-processing logic with decoder application (same as standard mode)
                for task_key, list_of_aug_results in raw_predictions_from_run_complex.items():
                    if task_key not in aggregated_predictions: 
                        aggregated_predictions[task_key] = []
                    
                    final_grids_for_task_key_this_run = []
                    for aug_idx, aug_result_item in enumerate(list_of_aug_results):
                        raw_texts_for_one_aug = aug_result_item.get('texts', [])
                        decoder_desc_for_one_aug = aug_result_item.get('decoder', {})
                        prompt_for_this_aug = aug_result_item.get('prompt', "PROMPT_NOT_AVAILABLE")
                        
                        for text_idx, raw_text_output in enumerate(raw_texts_for_one_aug):
                            total_raw_model_outputs_all_runs += 1
                            run_stats["raw_outputs"] += 1
                            
                            # Track mixed precision correlation
                            use_mixed_precision_inf = get_nested_setting('use_mixed_precision_inference', 'inference', False)
                            if use_mixed_precision_inf:
                                empty_output_stats['mixed_precision_correlation']['with_mp'] += 1
                            else:
                                empty_output_stats['mixed_precision_correlation']['without_mp'] += 1
                            
                            # Check for batch-level failure indicators
                            is_batch_failure = raw_text_output.strip() in ['', 'GPU_OOM_ERROR', 'MAX_RETRIES_EXCEEDED', 'ERROR_GENERATING']
                            is_zero_length = len(raw_text_output.strip()) == 0
                            
                            if is_zero_length:
                                empty_output_stats['zero_length_outputs'] += 1
                            
                            initial_parsed_grid = output_to_grid(raw_text_output)
                            
                            if initial_parsed_grid is None:
                                empty_output_stats['total_empty_outputs'] += 1
                                if not is_zero_length:
                                    empty_output_stats['parsing_failed_outputs'] += 1
                                
                                # Track per-task empty outputs
                                if task_key not in empty_output_stats['empty_outputs_by_task']:
                                    empty_output_stats['empty_outputs_by_task'][task_key] = 0
                                empty_output_stats['empty_outputs_by_task'][task_key] += 1
                                
                                # Track mixed precision correlation for empty outputs
                                if use_mixed_precision_inf:
                                    empty_output_stats['mixed_precision_correlation']['empty_with_mp'] += 1
                                else:
                                    empty_output_stats['mixed_precision_correlation']['empty_without_mp'] += 1
                                
                                # Log detailed info for first few empty outputs with batch failure analysis
                                if empty_output_samples_logged < MAX_EMPTY_OUTPUT_SAMPLES:
                                    # Check if this might be part of a batch failure
                                    total_outputs_this_aug = len(raw_texts_for_one_aug)
                                    empty_outputs_this_aug = sum(1 for text in raw_texts_for_one_aug if output_to_grid(text) is None)
                                    batch_failure_likely = (empty_outputs_this_aug == total_outputs_this_aug and total_outputs_this_aug > 1)
                                    
                                    print(f"\n=== EMPTY OUTPUT SAMPLE #{empty_output_samples_logged + 1} (MODEL AVERAGING) ===")
                                    print(f"Task: {task_key} (aug {aug_idx}, text {text_idx})")
                                    print(f"Model: {model_basename} (averaged)")
                                    print(f"Mixed precision inference: {use_mixed_precision_inf}")
                                    print(f"Raw output length: {len(raw_text_output)}")
                                    print(f"Raw output (full): '{raw_text_output}'")
                                    print(f"Batch failure indicators: {is_batch_failure}")
                                    print(f"Empty outputs in this aug: {empty_outputs_this_aug}/{total_outputs_this_aug}")
                                    print(f"Likely batch failure: {batch_failure_likely}")
                                    
                                    # Add distributed processing context
                                    if torch and torch.cuda.is_available():
                                        num_gpus = torch.cuda.device_count()
                                        is_distributed = num_gpus > 1
                                        print(f"GPU setup: {num_gpus} GPUs available, distributed: {is_distributed}")
                                    else:
                                        print(f"GPU setup: No CUDA available or torch not imported")
                                    
                                    if len(prompt_for_this_aug) > 500:
                                        print(f"Prompt length: {len(prompt_for_this_aug)} chars (showing first 500): {prompt_for_this_aug[:500]}...")
                                    else:
                                        print(f"Full prompt: {prompt_for_this_aug}")
                                    print("=" * 60)
                                    empty_output_samples_logged += 1
                                
                                if DEBUG_MODE or VERBOSE_LOGGING:
                                    debug_print(f"output_to_grid for task {task_key} (aug {aug_idx}, text {text_idx}) returned None (model averaging).")
                                    debug_print(f"  Prompt: {prompt_for_this_aug[:150]}... Raw: {raw_text_output[:150]}...")
                                continue
                            total_successfully_parsed_initial_all_runs += 1
                            run_stats["parsed_outputs"] += 1
                            
                            # CRITICAL FIX: Apply decoder description (was missing in model averaging mode)
                            final_decoded_grid = apply_decoder_description(initial_parsed_grid, decoder_desc_for_one_aug)
                            
                            if not is_valid_prediction(final_decoded_grid):
                                if DEBUG_MODE or VERBOSE_LOGGING:
                                    debug_print(f"Final decoded grid invalid for task {task_key} (aug {aug_idx}, text {text_idx}) (model averaging).")
                                    debug_print(f"  Prompt: {prompt_for_this_aug[:150]}... Raw: {raw_text_output[:150]}...")
                                    debug_print(f"  Initial Parsed: {str(initial_parsed_grid)[:100]}... Decoder: {decoder_desc_for_one_aug}")
                                    debug_print(f"  Final (Invalid): {str(final_decoded_grid)[:100]}...")
                            else:
                                total_successfully_decoded_final_all_runs += 1
                                run_stats["valid_outputs"] += 1
                                final_grids_for_task_key_this_run.append(final_decoded_grid)
                    
                    # For model averaging mode, treat as a single run (run_num = 0)
                    # Track predictions at different granularity levels
                    if 0 not in per_run_predictions[model_idx]:
                        per_run_predictions[model_idx][0] = {key: [] for key in all_task_keys_for_submission}
                    per_run_predictions[model_idx][0][task_key].extend(final_grids_for_task_key_this_run)
                    
                    # Add to model-level predictions based on ensemble settings
                    if enable_self_ensemble:
                        per_model_predictions[model_idx][task_key].extend(final_grids_for_task_key_this_run)
                    
                    # Add to global aggregated predictions based on ensemble settings
                    if enable_model_ensemble:
                        aggregated_predictions[task_key].extend(final_grids_for_task_key_this_run)
                
                print(f"Inference completed. Generated {run_stats['raw_outputs']} raw outputs, {run_stats['parsed_outputs']} parsed, {run_stats['valid_outputs']} valid")
                
                # Log the run stats
                current_run_logger.log_model_run(logged_model_idx, 0, run_stats)  # Use run 0 for averaged model
            
            else:
                print("No active tasks for inference with averaged model")
                
            # Apply confidence filtering and update active task keys
            if aggregated_predictions:
                print("🔍 Applying confidence-based filtering after averaged model inference...")
                active_task_keys, filter_stats = apply_confidence_filter(
                    aggregated_predictions, active_task_keys, current_model_settings, DATA_PATH
                )
                print(f"Confidence filtering completed. Active tasks remaining: {len(active_task_keys)}")
                run_stats["active_tasks_after"] = len(active_task_keys)
                
                # Collect filtering statistics - use final state instead of accumulating
                if filter_stats:
                    global_filtering_stats['total_filtering_calls'] += 1
                    global_filtering_stats['total_tasks_filtered'] = filter_stats['filtered_total']
                    global_filtering_stats['total_correct_filtered'] = filter_stats['filtered_correct']
                    global_filtering_stats['total_remaining_tasks'] = filter_stats['remaining_total']
                    global_filtering_stats['total_correct_remaining'] = filter_stats['remaining_correct']
                    global_filtering_stats['filtering_history'].append({
                        'model': model_basename,
                        'run': run_num + 1,
                        'stage': 'model_averaging',
                        'filtered_correct': filter_stats['filtered_correct'],
                        'filtered_total': filter_stats['filtered_total'],
                        'remaining_correct': filter_stats['remaining_correct'],
                        'remaining_total': filter_stats['remaining_total'],
                        'current_threshold': filter_stats['current_threshold'],
                        'optimal_threshold': filter_stats['optimal_threshold']
                    })
                
                # Update submission file
                make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
                print(f"✅ Submission updated. Active tasks remaining: {len(active_task_keys)}")
            
            # Log model completion
            current_run_logger.log_model_end(logged_model_idx)
            
            # Continue to next model (break out of the model averaging branch)
            
        else:
            # Standard Mode: Combined TTT+Inference for each run
            print(f"\n📝 Standard Mode: {num_ensemble_runs} combined TTT+Inference runs")
            
            # Perform multiple runs (original logic)
            # Build run schedule when grouping enabled so every group runs at least once
            if model_task_groups:
                group_count = len(model_task_groups)
                if num_ensemble_runs < group_count:
                    run_group_indices = list(range(group_count))  # expand to cover all groups
                else:
                    # Cover each group once, then reuse first group for remaining runs
                    run_group_indices = list(range(group_count)) + [0] * (num_ensemble_runs - group_count)
                planned_runs = len(run_group_indices)
            else:
                run_group_indices = list(range(num_ensemble_runs))
                planned_runs = num_ensemble_runs

            for schedule_idx, run_selector in enumerate(run_group_indices):
                run_num = schedule_idx  # preserve variable used later for logging
                # Check time limit
                if (time.time() - start_time + BUFFER_TIME) >= TOTAL_TIME:
                    print(f"Time limit approaching during run {run_num+1} (scheduled {planned_runs}) for model {model_basename}. Stopping runs.", file=sys.stderr)
                    break

                # AIRV gating rules:
                # 1. When iterative_ensemble_mode == False: always honor base airv_enabled every run (ignore airv_last_cycle_only)
                # 2. When iterative_ensemble_mode == True and airv_last_cycle_only == True: disable AIRV for all but final run
                # 3. When iterative_ensemble_mode == True and airv_last_cycle_only == False: enable AIRV every run
                base_airv_setting = get_nested_setting('airv_enabled', 'general', True)
                # Reset each run so prior run's disable can't leak
                is_airv_enabled_for_model = base_airv_setting
                airv_last_cycle_only = False
                if iterative_ensemble_mode:
                    try:
                        from .modules.config import get_ensemble_settings as _get_ens
                        ens_cfg = _get_ens(model_path_current)
                        airv_last_cycle_only = ens_cfg.get('airv_last_cycle_only', False)
                    except Exception:
                        airv_last_cycle_only = False
                    if airv_last_cycle_only:
                        if run_num != (planned_runs - 1):
                            # Disable for non-final runs
                            if base_airv_setting and is_airv_enabled_for_model:
                                print(f"🛑 AIRV disabled for run {run_num+1}/{planned_runs} (iterative mode; airv_last_cycle_only=True)")
                            is_airv_enabled_for_model = False
                        else:
                            # Final run uses base setting
                            is_airv_enabled_for_model = base_airv_setting
                            if is_airv_enabled_for_model:
                                print(f"✅ AIRV enabled for FINAL run {run_num+1}/{planned_runs} (iterative mode; airv_last_cycle_only=True)")
                    else:
                        # Iterative mode but not last-cycle-only: ensure enabled if base allows
                        is_airv_enabled_for_model = base_airv_setting
                        if run_num == 0:  # log once for clarity
                            if is_airv_enabled_for_model:
                                print(f"🔁 AIRV enabled for all {planned_runs} iterative runs (airv_last_cycle_only=False)")
                else:
                    # Non-iterative mode; ignore airv_last_cycle_only value
                    if run_num == 0 and not base_airv_setting:
                        print("ℹ️ AIRV globally disabled in base config (non-iterative mode)")
                
                # Check early termination condition based on low item threshold
                scaling_config = get_nested_setting('augmentation_scaling', 'training', {})
                low_threshold = scaling_config.get('low_item_threshold', 10)
                if len(active_task_keys) <= low_threshold:
                    # Defer early termination until all groups have been processed at least once
                    if not model_task_groups or schedule_idx >= (len(model_task_groups) - 1):
                        print(f"🎯 Early termination: Active tasks ({len(active_task_keys)}) at or below threshold ({low_threshold})")
                        print(f"   Ending ensemble runs for model {model_basename} and proceeding to submission.")
                        break
                
                run_start_time = time.time()
                # Determine task subset for this run if grouping
                current_run_task_keys = active_task_keys
                if model_task_groups:
                    group_idx = run_selector if run_selector < len(model_task_groups) else 0
                    current_run_task_keys = model_task_groups[group_idx]
                    reused = ' (reused)' if group_idx != schedule_idx and schedule_idx >= len(model_task_groups) else ''
                    print(f"Using task group {group_idx+1}/{len(model_task_groups)} with {len(current_run_task_keys)} task(s){reused}")
                print(f"\n--- Model '{model_basename}', Run {run_num+1}/{planned_runs} (requested self_ensemble_count={num_ensemble_runs}) ---")
                
                # Initialize per-run prediction tracking
                per_run_predictions[model_idx][run_num] = {key: [] for key in all_task_keys_for_submission}
                
                # Ensure submission file exists before this run (safety check)
                if not os.path.exists(SUBMISSION_PATH):
                    print("⚠️  Submission file missing, recreating...")
                    make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
                
                # Initialize run statistics
                run_stats = {
                    "start_time": run_start_time,
                    "ttt_items": 0,
                    "inference_items": 0,
                    "active_tasks_before": len(current_run_task_keys),
                    "raw_outputs": 0,
                    "parsed_outputs": 0,
                    "valid_outputs": 0
                }
                
                if not current_run_task_keys:
                    print("No active tasks remaining for this run. Skipping.", file=sys.stderr)
                    break
                
                # Prepare data for (possibly grouped) active tasks
                data_for_active_tasks = {key: all_task_data[key] for key in current_run_task_keys if key in all_task_data}
                
                    # Calculate dynamic targets and augmentation caps
                # Generate TTT dataset if TTT is enabled OR if TTRL is enabled (TTRL needs TTT data for beam search)
                need_ttt_dataset = is_ttt_enabled_for_model or is_ttrl_enabled(model_path_current)
                target_ttt_items_count = get_nested_setting('target_total_ttt_items', 'training', 0) if need_ttt_dataset else 0
                target_inference_items_count = get_nested_setting('target_total_inference_items', 'inference', 0)
                if isinstance(task_group_size, int) and task_group_size > 0 and model_task_groups:
                    group_task_count = len(current_run_task_keys)
                    total_snapshot = model_grouping_total_tasks or (len(model_task_groups) * task_group_size)
                    share = group_task_count / max(1, total_snapshot)
                    if target_ttt_items_count:
                        adjusted_ttt = max(1, int(round(target_ttt_items_count * share)))
                        print(f"  Adjusting TTT target from {target_ttt_items_count} -> {adjusted_ttt} using proportional share {group_task_count}/{total_snapshot} ({share:.4f})")
                        target_ttt_items_count = adjusted_ttt
                    if target_inference_items_count:
                        adjusted_inf = max(1, int(round(target_inference_items_count * share)))
                        print(f"  Adjusting Inference target from {target_inference_items_count} -> {adjusted_inf} using proportional share {group_task_count}/{total_snapshot} ({share:.4f})")
                        target_inference_items_count = adjusted_inf
                
                # Apply progressive multipliers for per-task caps
                ttt_multiplier = scaling_config.get('ttt_aug_item_max_multiplier', 1.0)
                inference_multiplier = scaling_config.get('inference_aug_item_max_multiplier', 1.0)
                
                # Calculate progressive caps (run_num is 0-indexed)
                base_ttt_cap = scaling_config.get('max_ttt_augs_per_task', 100)
                base_inference_cap = scaling_config.get('max_inference_augs_per_task', 50)
                
                current_ttt_cap = int(base_ttt_cap * (ttt_multiplier ** run_num))
                current_inference_cap = int(base_inference_cap * (inference_multiplier ** run_num))
                
                print(f"Run {run_num+1} augmentation caps: TTT={current_ttt_cap}, Inference={current_inference_cap}")
                
                # Scale down targets if configured and not first run
                if run_num > 0 and scaling_config.get('scale_targets_with_tasks', True):
                    task_ratio = len(active_task_keys) / len(all_task_keys_loaded)
                    scaling_factor = scaling_config.get('target_scaling_factor', 0.7)
                    
                    target_ttt_items_count = max(
                        scaling_config.get('min_total_targets', 1000),
                        int(target_ttt_items_count * task_ratio * scaling_factor)
                    )
                    target_inference_items_count = max(
                        scaling_config.get('min_total_targets', 1000),
                        int(target_inference_items_count * task_ratio * scaling_factor)
                    )
                    
                    print(f"Scaled targets for run {run_num+1}: TTT={target_ttt_items_count}, Inference={target_inference_items_count}")
                
                print(f"Generating TTT/Inference datasets for {len(data_for_active_tasks)} active tasks...")
                active_keys = list(data_for_active_tasks.keys())
                
                max_input_tokens = get_nested_setting('max_input_length', 'general', 2048)
                max_target_tokens = get_nested_setting('max_target_length', 'general', 512)
                enable_token_filtering = get_nested_setting('enable_token_filtering', 'general', True)
                filter_tokens_early = get_nested_setting('filter_tokens_early', 'general', True)
                
                # Pass augmentation limits to dataset generator
                augmentation_limits = {
                    'max_ttt_augs_per_task': current_ttt_cap,
                    'max_inference_augs_per_task': current_inference_cap
                }
                
                ttt_items_generated, inference_data_generated, dataset_augmentation_stats = make_datasets(
                    data_for_active_tasks, active_keys,
                    target_ttt_items_count, target_inference_items_count,
                    max_input_tokens, max_target_tokens, model_path_current,
                    airv_enabled_for_model=is_airv_enabled_for_model, # Pass AIRV setting
                    augmentation_limits=augmentation_limits, # New parameter
                    filter_tokens_early=filter_tokens_early, # Pass token filtering timing setting
                    enable_token_filtering=enable_token_filtering # Pass token filtering enable/disable setting
                )
                
                # Update run stats
                run_stats["ttt_items"] = len(ttt_items_generated) if ttt_items_generated else 0
                total_inference_tasks = sum(len(data.get('tasks', [])) for data in inference_data_generated.values())
                run_stats["inference_items"] = total_inference_tasks
                
                # Update global augmentation statistics
                global_augmentation_stats['total_augmentations_generated'] += dataset_augmentation_stats.get('total_augmentations_generated', 0)
                global_augmentation_stats['successful_augmentations'] += dataset_augmentation_stats.get('successful_augmentations', 0)
                global_augmentation_stats['failed_augmentations'] += dataset_augmentation_stats.get('failed_augmentations', 0)
                
                # Update type breakdown with weighted averages
                for aug_type, type_stats in dataset_augmentation_stats.get('augmentation_type_breakdown', {}).items():
                    if aug_type not in global_augmentation_stats['augmentation_type_breakdown']:
                        global_augmentation_stats['augmentation_type_breakdown'][aug_type] = {
                            'count': 0,
                            'success_rate': 0
                        }
                    prev_count = global_augmentation_stats['augmentation_type_breakdown'][aug_type]['count']
                    prev_rate = global_augmentation_stats['augmentation_type_breakdown'][aug_type]['success_rate']
                    new_count = type_stats.get('count', 0)
                    new_rate = type_stats.get('success_rate', 0)
                    
                    # Weighted average for success rate
                    total_count = prev_count + new_count
                    if total_count > 0:
                        global_augmentation_stats['augmentation_type_breakdown'][aug_type]['success_rate'] = \
                            (prev_rate * prev_count + new_rate * new_count) / total_count
                    global_augmentation_stats['augmentation_type_breakdown'][aug_type]['count'] = total_count
                
                if ttt_items_generated and DEBUG_MODE:
                    print(f"[DEBUG] TTT Dataset Sample (first 2 items):")
                    for i, ttt_item in enumerate(ttt_items_generated[:2]):
                        if isinstance(ttt_item, dict):
                            prompt = ttt_item.get('prompt', 'N/A')
                            answer = ttt_item.get('target', 'N/A')
                            task_key = ttt_item.get('task_key', 'N/A')
                            print(f"  TTT Item {i+1} (task: {task_key}): Prompt: {prompt[:150]}... Answer: {answer}")
                        else:
                            # Fallback for old format (shouldn't happen)
                            prompt, answer = ttt_item
                            print(f"  TTT Item {i+1}: Prompt: {prompt[:150]}... Answer: {answer}")
                elif DEBUG_MODE:
                    print(f"[DEBUG] TTT Dataset is empty!")
                
                # Determine starting model for this run.
                if iterative_ensemble_mode:
                    if isinstance(task_group_size, int) and task_group_size > 0:
                        # Alternate between original and fine-tuned regardless of run number
                        if iterative_alternation_state['next_use_original'] or not os.path.exists(RELOAD_PATH):
                            start_model_path = model_path_current
                            iterative_alternation_state['next_use_original'] = False
                            print(f"🔁 Iterative (grouped) mode: Using ORIGINAL base for run {run_num+1}: {start_model_path}")
                            # Ensure a clean fine-tuned directory before creating new weights
                            try:
                                from .modules import config as _config_mod
                                if os.path.exists(RELOAD_PATH) and not getattr(_config_mod, 'PRESERVE_FINETUNED_MODEL', False):
                                    print(f"🔧 Cleaning stale fine-tuned directory before fresh training: {RELOAD_PATH}")
                                    cleanup_directories([RELOAD_PATH])
                                elif os.path.exists(RELOAD_PATH):
                                    print(f"🔒 Skipping cleanup of fine-tuned dir before run (PRESERVE_FINETUNED_MODEL=True): {RELOAD_PATH}")
                                os.makedirs(RELOAD_PATH, exist_ok=True)
                                # Drop a marker file showing the true original base used this run
                                try:
                                    from datetime import datetime as _dt
                                    marker_path = os.path.join(RELOAD_PATH, 'BASE_MODEL_SOURCE.txt')
                                    with open(marker_path, 'w') as _mf:
                                        _mf.write(f"run={run_num+1}\nbase_model_path={start_model_path}\ntimestamp={_dt.utcnow().isoformat()}Z\n")
                                    print(f"🧾 Wrote base model marker: {marker_path}")
                                except Exception as _me:
                                    print(f"⚠️ Could not write base model marker file: {_me}")
                            except Exception as e:
                                print(f"⚠️ Could not fully clean fine-tuned dir prior to run {run_num+1}: {e}")
                        else:
                            start_model_path = RELOAD_PATH
                            iterative_alternation_state['next_use_original'] = True
                            print(f"🔁 Iterative (grouped) mode: Using FINE-TUNED base for run {run_num+1}: {start_model_path}")
                    else:
                        # Legacy behavior (sequential refinement) when no grouping
                        if run_num == 0:
                            start_model_path = model_path_current
                            print(f"🔁 Iterative mode: First run starts from original model: {start_model_path}")
                        else:
                            start_model_path = RELOAD_PATH if os.path.exists(RELOAD_PATH) else model_path_current
                            print(f"🔁 Iterative mode: Starting run {run_num+1} from fine-tuned model: {start_model_path}")
                else:
                    start_model_path = model_path_current

                model_path_for_this_run = start_model_path
                
                # Test-Time Training phase
                if is_ttt_enabled_for_model and ttt_items_generated and not model_basename.startswith('local-dummy'):
                    print("Preparing TTT dataset for training...")
                    train_hf_dataset, _ = prep_ttt_dataset(ttt_items_generated, TEST_SIZE)
                    
                    if len(train_hf_dataset) > 0:
                        print(f"Starting TTT (fine-tuning) with {len(train_hf_dataset)} examples...")
                        
                        training_arguments_for_script = {}
                        for k in ['learning_rate', 'weight_decay', 'num_train_epochs',
                                  'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 
                                  'trainable_layer_patterns']:
                            value = get_nested_setting(k, 'training')
                            if value is not None: training_arguments_for_script[k] = value
                        
                        for k in ['max_input_length', 'max_target_length']:
                            value = get_nested_setting(k, 'general')
                            if value is not None: training_arguments_for_script[k] = value
                        
                        use_bf16 = get_nested_setting('use_bf16', 'training', False)
                        use_fp16 = get_nested_setting('use_fp16', 'training', False)
                        train_batch_size = get_nested_setting('train_batch_size', 'training', 1)
                        
                        training_arguments_for_script.update({
                            'use_mixed_precision': use_bf16 or use_fp16, 'use_bf16': use_bf16, 'use_fp16': use_fp16,
                            'use_gradient_checkpointing': get_nested_setting('gradient_checkpointing', 'training', False),
                            'per_device_train_batch_size': train_batch_size,
                            'use_torch_compile': get_nested_setting('use_torch_compile', 'training', False),
                            'seed': int(time.time() * 1000) % 100000, 'warmup_ratio': 0.1,
                            'save_steps': 10000, 'eval_steps': 10000,
                            'tokenizer_dropout_enabled': get_nested_setting('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                            'tokenizer_dropout_rate': get_nested_setting('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                            'enable_token_filtering': enable_token_filtering,  # Pass the token filtering enable/disable setting
                            'filter_tokens_early': filter_tokens_early,  # Pass the token filtering timing setting
                        })
                        
                        try:
                            error_tracker['total_training_attempts'] += 1
                            # In iterative mode, fine-tune from start_model_path (could be previously fine-tuned model)
                            # Add explicit log clarifying base vs output directory
                            if start_model_path != RELOAD_PATH:
                                print(f"[TRAIN_DISPATCH] Run {run_num+1}: base_model={start_model_path} -> output_dir={RELOAD_PATH}")
                            else:
                                print(f"[TRAIN_DISPATCH] Run {run_num+1}: continuing training in-place at {RELOAD_PATH}")
                            train_distributed(start_model_path, train_hf_dataset, RELOAD_PATH, training_arguments_for_script)
                            model_path_for_this_run = RELOAD_PATH
                            print("TTT successful. Using fine-tuned model from:", RELOAD_PATH)
                            
                            # Run TTRL (Test-Time Reinforcement Learning) if enabled
                            if is_ttrl_enabled(model_path_current):
                                print(f"🎯 Starting TTRL phase for model {model_basename}...")
                                try:
                                    # TTRL needs a CSV dataset file for beam search generation
                                    # Use a sibling work directory to avoid nesting inside model_fine_tuned
                                    ttrl_work_dir = os.path.join(os.path.dirname(RELOAD_PATH), "ttrl_work")
                                    os.makedirs(ttrl_work_dir, exist_ok=True)
                                    
                                    # Save TTT dataset as CSV for TTRL beam search
                                    ttrl_dataset_path = os.path.join(ttrl_work_dir, "ttrl_training_data.csv")
                                    if train_hf_dataset and hasattr(train_hf_dataset, 'to_pandas'):
                                        ttt_df = train_hf_dataset.to_pandas()
                                        # Ensure we have the required columns for TTRL
                                        if 'prompt' in ttt_df.columns and 'correct_answer' in ttt_df.columns:
                                            # Convert correct_answer to string format if it's not already
                                            if ttt_df['correct_answer'].dtype == 'object':
                                                ttt_df['correct_answer'] = ttt_df['correct_answer'].apply(lambda x: str(x) if x is not None else '')
                                            
                                            # Ensure task_id column exists for per-task sampling
                                            if 'task_id' not in ttt_df.columns:
                                                print("  Adding task_id column from existing columns...")
                                                # Try to extract task_id from other columns
                                                if 'task' in ttt_df.columns:
                                                    ttt_df['task_id'] = ttt_df['task']
                                                elif 'id' in ttt_df.columns:
                                                    ttt_df['task_id'] = ttt_df['id']
                                                elif 'task_name' in ttt_df.columns:
                                                    ttt_df['task_id'] = ttt_df['task_name']
                                                else:
                                                    # Create task_id from index groups based on expected task count
                                                    print("  No task identifier found, creating sequential task_ids...")
                                                    import src.modules.config as config_module
                                                    
                                                    # Check TEST_MODE dynamically (it might be updated via environment variable)
                                                    test_mode = getattr(config_module, 'TEST_MODE', False) or os.getenv('TEST_MODE', '').lower() in ('true', '1', 'yes')
                                                    
                                                    if test_mode:
                                                        # In test mode, use the group size if grouping active; else global test tasks
                                                        configured_test_tasks = getattr(config_module, 'TEST_MODE_NUM_TASKS', 10)
                                                        if 'current_run_task_keys' in locals() and isinstance(task_group_size, int) and task_group_size > 0:
                                                            expected_tasks = len(current_run_task_keys)
                                                        else:
                                                            expected_tasks = configured_test_tasks
                                                        expected_tasks = max(1, expected_tasks)
                                                        samples_per_task = max(1, len(ttt_df) // expected_tasks)
                                                        print(f"  Test mode: {expected_tasks} tasks for TTT dataset (averaging {samples_per_task} TTT samples per task)")
                                                    else:
                                                        # In production mode, assume ~100 samples per task
                                                        samples_per_task = 100
                                                        expected_tasks = len(ttt_df) // samples_per_task
                                                        print(f"  Production mode: ~{expected_tasks} tasks for TTT dataset (averaging {samples_per_task} TTT samples per task)")
                                                    
                                                    ttt_df['task_id'] = ttt_df.index // samples_per_task
                                                    ttt_df['task_id'] = ttt_df['task_id'].apply(lambda x: f"task_{x:04d}")
                                            
                                            # Check for NaN values before saving
                                            nan_count = ttt_df['correct_answer'].isna().sum()
                                            if nan_count > 0:
                                                print(f"  WARNING: Found {nan_count} NaN values in correct_answer column before TTRL")
                                                ttt_df = ttt_df.dropna(subset=['correct_answer'])
                                                print(f"  Dropped NaN rows, remaining: {len(ttt_df)} items")
                                            
                                            # Report task statistics
                                            unique_tasks = ttt_df['task_id'].nunique()
                                            avg_samples_per_task = len(ttt_df) / unique_tasks if unique_tasks > 0 else 0
                                            print(f"  TTT dataset: {unique_tasks} unique tasks, avg {avg_samples_per_task:.1f} TTT samples per task")
                                            
                                            # Get TTRL config to report sampling strategy
                                            from src.modules.config import get_ttrl_config
                                            ttrl_config = get_ttrl_config(model_path_current)
                                            if ttrl_config:
                                                beam_config = ttrl_config.get('beam_search', {})
                                                ttrl_samples_per_task = beam_config.get('samples_per_task', 0)
                                                selection_strategy = beam_config.get('selection_strategy', 'max_diff')
                                                print(f"  TTRL sampling: {ttrl_samples_per_task} samples per task using '{selection_strategy}' strategy")
                                                expected_ttrl_samples = unique_tasks * ttrl_samples_per_task
                                                print(f"  Expected TTRL beam search samples: {unique_tasks} tasks × {ttrl_samples_per_task} = {expected_ttrl_samples} samples")
                                            
                                            # Check for and remove duplicates in TTRL dataset
                                            initial_count = len(ttt_df)
                                            ttt_df_deduped = ttt_df.drop_duplicates(subset=['prompt', 'correct_answer'])
                                            duplicate_count = initial_count - len(ttt_df_deduped)
                                            if duplicate_count > 0:
                                                print(f"  Removed {duplicate_count} duplicate entries from TTRL dataset")
                                                ttt_df = ttt_df_deduped
                                            
                                            # Save dataset for beam search processing
                                            ttt_df.to_csv(ttrl_dataset_path, index=False)
                                            
                                            # Also save an inspectable copy in persistent location
                                            inspection_dir = os.path.join(os.getcwd(), "ttrl_datasets")
                                            os.makedirs(inspection_dir, exist_ok=True)
                                            
                                            # Include timestamp and model name for uniqueness
                                            from datetime import datetime
                                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                            model_basename = os.path.basename(model_path_current)
                                            inspection_filename = f"ttrl_input_{model_basename}_{timestamp}.csv"
                                            inspection_path = os.path.join(inspection_dir, inspection_filename)
                                            
                                            ttt_df.to_csv(inspection_path, index=False)
                                            print(f"  Saved TTT dataset for TTRL: {len(ttt_df)} items with task_id column")
                                            print(f"  Inspectable copy saved: {inspection_path}")
                                            
                                            # Run TTRL workflow
                                            # For TTRL we still reference the original configured model path for config lookup,
                                            # but source weights should come from the freshly fine-tuned model path.
                                            ttrl_result = run_ttrl_for_model(
                                                model_path=start_model_path,
                                                ttt_model_path=RELOAD_PATH,
                                                training_dataset_path=ttrl_dataset_path,
                                                work_dir=ttrl_work_dir
                                            )
                                            
                                            if ttrl_result:
                                                model_path_for_this_run = ttrl_result
                                                print(f"✅ TTRL completed successfully for model {model_basename}")
                                                print(f"   TTRL model saved to: {ttrl_result}")
                                            else:
                                                print(f"⚠️  TTRL failed or was skipped for model {model_basename}, using TTT model")
                                        else:
                                            print(f"⚠️  TTRL skipped: TTT dataset missing required columns (prompt, correct_answer)")
                                    else:
                                        print(f"⚠️  TTRL skipped: Unable to convert TTT dataset to CSV format")
                                        
                                except Exception as e_ttrl:
                                    print(f"❌ TTRL failed for model {model_basename}: {e_ttrl}")
                                    traceback.print_exc(file=sys.stderr)
                                    print(f"   Continuing with TTT model: {RELOAD_PATH}")
                        except Exception as e_train:
                            error_msg = f"TTT failed for {model_basename}: {str(e_train)}"
                            try:
                                print(f"TTT (fine-tuning) failed for model {model_basename}: {e_train}", file=sys.stderr)
                            except Exception:
                                print(f"TTT (fine-tuning) failed for model {model_basename}: {e_train}")
                            traceback.print_exc(file=sys.stderr)
                            error_tracker['training_errors'].append({
                                'model': model_basename,
                                'run': run_num+1,
                                'error': error_msg,
                                'timestamp': time.time()
                            })
                            error_tracker['current_run_errors'].append(f"Training: {error_msg}")
                            model_path_for_this_run = model_path_current
                    else:
                        print("TTT dataset is empty. Skipping fine-tuning phase.", file=sys.stderr)
                elif model_basename.startswith('local-dummy'):
                    print("Skipping TTT for local dummy model.")
                
                # TTRL phase (independent of TTT)
                # Run TTRL if enabled but TTT was not run or failed
                if (not is_ttt_enabled_for_model or model_path_for_this_run == start_model_path) and is_ttrl_enabled(model_path_current) and not model_basename.startswith('local-dummy'):
                    print(f"🎯 Starting independent TTRL phase for model {model_basename}...")
                    try:
                        # TTRL needs a CSV dataset file for beam search generation
                        # Ensure work directory is sibling of model_fine_tuned
                        ttrl_work_dir = os.path.join(os.path.dirname(RELOAD_PATH), "ttrl_work")
                        os.makedirs(ttrl_work_dir, exist_ok=True)
                        
                        # Create dataset for TTRL from generated training data
                        ttrl_dataset_path = os.path.join(ttrl_work_dir, "ttrl_input_dataset.csv")
                        
                        # Get TTRL configuration for proper dataset generation
                        from src.modules.config import get_ttrl_config
                        ttrl_config = get_ttrl_config(model_path_current)
                        if ttrl_config:
                            beam_config = ttrl_config.get('beam_search', {})
                            ttrl_samples_per_task = beam_config.get('samples_per_task', 2)
                            selection_strategy = beam_config.get('selection_strategy', 'max_diff')
                            
                            print(f"  Creating dedicated TTRL dataset with {ttrl_samples_per_task} samples per task using '{selection_strategy}' strategy...")
                            
                            # Create proper TTRL dataset using make_datasets with actual task IDs
                            ttt_df = create_ttrl_dataset(
                                active_task_keys=active_task_keys,
                                all_task_data=all_task_data,
                                samples_per_task=ttrl_samples_per_task,
                                model_path_current=start_model_path
                            )
                            
                            if ttt_df is not None and len(ttt_df) > 0:
                                # Check for and remove duplicates in TTRL dataset
                                initial_count = len(ttt_df)
                                ttt_df_deduped = ttt_df.drop_duplicates(subset=['prompt', 'correct_answer'])
                                duplicate_count = initial_count - len(ttt_df_deduped)
                                if duplicate_count > 0:
                                    print(f"    Removed {duplicate_count} duplicate entries from TTRL dataset")
                                    ttt_df = ttt_df_deduped
                                
                                print(f"    ✅ Final TTRL dataset: {len(ttt_df)} items with proper task_id mapping")
                                
                                # Save dataset for beam search processing
                                ttt_df.to_csv(ttrl_dataset_path, index=False)
                                
                                # Also save an inspectable copy in persistent location
                                inspection_dir = os.path.join(os.getcwd(), "ttrl_datasets")
                                os.makedirs(inspection_dir, exist_ok=True)
                                
                                # Include timestamp and model name for uniqueness
                                from datetime import datetime
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                model_basename = os.path.basename(model_path_current)
                                inspection_filename = f"ttrl_input_{model_basename}_nottt_{timestamp}.csv"
                                inspection_path = os.path.join(inspection_dir, inspection_filename)
                                
                                ttt_df.to_csv(inspection_path, index=False)
                                print(f"    Saved TTT dataset for independent TTRL: {len(ttt_df)} items with task_id column")
                                print(f"    Inspectable copy saved: {inspection_path}")
                                
                                # Generate visual inspection report
                                try:
                                    import sys
                                    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
                                    from generate_ttrl_inspection import create_ttrl_inspection_report
                                    
                                    html_filename = f"ttrl_inspection_{model_basename}_nottt_{timestamp}.html"
                                    html_path = os.path.join(inspection_dir, html_filename)
                                    
                                    create_ttrl_inspection_report(ttt_df, html_path, model_basename)
                                    print(f"    📊 Visual inspection report: {html_path}")
                                except Exception as e:
                                    print(f"    ⚠️  Could not generate visual inspection report: {e}")
                                
                                # Run TTRL workflow (using original model since no TTT was performed)
                                ttrl_result = run_ttrl_for_model(
                                    model_path=model_path_current,
                                    ttt_model_path=model_path_current,  # Use original model as base
                                    training_dataset_path=ttrl_dataset_path,
                                    work_dir=ttrl_work_dir
                                )
                                
                                if ttrl_result:
                                    model_path_for_this_run = ttrl_result
                                    print(f"✅ Independent TTRL completed successfully for model {model_basename}")
                                    print(f"   TTRL model saved to: {ttrl_result}")
                                else:
                                    print(f"⚠️  Independent TTRL failed or was skipped for model {model_basename}, using original model")
                            else:
                                print(f"⚠️  Independent TTRL skipped: TTT dataset missing required columns (prompt, correct_answer)")
                        else:
                            print(f"⚠️  Independent TTRL skipped: No TTRL configuration found")
                            
                    except Exception as e_ttrl:
                        print(f"❌ Independent TTRL failed for model {model_basename}: {e_ttrl}")
                        traceback.print_exc(file=sys.stderr)
                        print(f"   Continuing with original model: {model_path_current}")
                
                # Inference phase
                inference_data_for_active_tasks_current_run = {
                    key: val for key, val in inference_data_generated.items()
                    if key in active_task_keys and val.get('tasks')
                }
                
                if inference_data_for_active_tasks_current_run and DEBUG_MODE:
                    first_key = list(inference_data_for_active_tasks_current_run.keys())[0]
                    first_data = inference_data_for_active_tasks_current_run[first_key]
                    tasks = first_data.get('tasks', [])
                    print(f"[DEBUG] Inference Dataset Sample (first task):")
                    from .modules.grid_utils import makeprompt
                    if tasks: print(f"  Task {first_key}: Inference Prompt: {makeprompt(tasks[0])[:150]}...")
                    else: print(f"  Task {first_key}: NO TASKS FOUND!")
                    print(f"    Total inference tasks for this key: {len(tasks)}")                
                
                if inference_data_for_active_tasks_current_run:
                    if model_basename.startswith('local-dummy'):
                        print(f"Skipping inference for local dummy model. Generating mock predictions...")
                        mock_raw_predictions_complex = {}
                        for task_key_dummy in inference_data_for_active_tasks_current_run.keys():
                            mock_raw_predictions_complex[task_key_dummy] = [
                                {'texts': ["5 2 2 01 01 10", "5 2 2 01 10 01"], 'decoder': {'geom_name': 'identity', 'colmap_inv': {0:0, 1:1}}},
                                {'texts': ["5 2 2 01 01 10", "5 2 2 01 10 01"], 'decoder': {'geom_name': 'rot180', 'colmap_inv': {0:0, 1:1}}}
                            ]
                        raw_predictions_from_run_complex = mock_raw_predictions_complex
                    else: # Actual model inference
                        print(f"Running inference on {len(inference_data_for_active_tasks_current_run)} active tasks...")
                        prediction_script_settings = {}
                        for k in ['eval_batch_size', 'num_beams', 'num_return_sequences',
                                  'top_k', 'top_p', 'temperature', 'max_generation_length',
                                  'use_mixed_precision_inference', 'use_dynamic_batching', 'max_tokens_per_batch',
                                  'use_diverse_beam_search', 'diverse_num_groups', 'diverse_penalty']:
                            value = get_nested_setting(k, 'inference')
                            if value is not None: prediction_script_settings[k] = value
                        
                        max_input_length_inf = get_nested_setting('max_input_length', 'general')
                        if max_input_length_inf is not None: prediction_script_settings['max_input_length'] = max_input_length_inf
                        
                        prediction_script_settings.update({
                            'use_torch_compile': get_nested_setting('use_torch_compile', 'training', False),
                            'expand_factor': EXPAND_FACTOR if is_airv_enabled_for_model else 0.0,
                            'prune_factor': PRUNE_FACTOR if is_airv_enabled_for_model else 0.0,
                            'filter_tokens_early': filter_tokens_early,  # Pass the token filtering setting
                        })
                        
                        if prediction_script_settings.get('num_return_sequences', 1) > prediction_script_settings.get('num_beams', 1):
                            prediction_script_settings['num_return_sequences'] = prediction_script_settings['num_beams']
                        
                        try:
                            error_tracker['total_inference_attempts'] += 1
                            raw_predictions_from_run_complex = predict_distributed(
                                model_path_for_this_run, 
                                inference_data_for_active_tasks_current_run,
                                list(inference_data_for_active_tasks_current_run.keys()),
                                prediction_script_settings
                            )
                        except Exception as e_inference:
                            error_msg = f"Inference failed for {model_basename}: {str(e_inference)}"
                            print(f"🔴 Inference failed for model {model_basename}: {e_inference}", file=sys.stderr)
                            traceback.print_exc(file=sys.stderr)
                            error_tracker['inference_errors'].append({
                                'model': model_basename,
                                'run': run_num+1,
                                'error': error_msg,
                                'timestamp': time.time()
                            })
                            error_tracker['current_run_errors'].append(f"Inference: {error_msg}")
                            raw_predictions_from_run_complex = {}  # Empty results on failure

                    # Post-processing logic for both mock and real inference
                    print(f"Post-processing {sum(len(v) for v in raw_predictions_from_run_complex.values())} augmented predictions from run...")
                    for task_key, list_of_aug_results in raw_predictions_from_run_complex.items():
                        if task_key not in aggregated_predictions: aggregated_predictions[task_key] = []
                        
                        final_grids_for_task_key_this_run = [] 
                        for aug_idx, aug_result_item in enumerate(list_of_aug_results):
                            raw_texts_for_one_aug = aug_result_item.get('texts', [])
                            decoder_desc_for_one_aug = aug_result_item.get('decoder', {})
                            prompt_for_this_aug = aug_result_item.get('prompt', "PROMPT_NOT_AVAILABLE")
                            
                            for text_idx, raw_text_output in enumerate(raw_texts_for_one_aug):
                                total_raw_model_outputs_all_runs += 1
                                run_stats["raw_outputs"] += 1
                                
                                # Track mixed precision correlation
                                use_mixed_precision_inf = get_nested_setting('use_mixed_precision_inference', 'inference', False)
                                if use_mixed_precision_inf:
                                    empty_output_stats['mixed_precision_correlation']['with_mp'] += 1
                                else:
                                    empty_output_stats['mixed_precision_correlation']['without_mp'] += 1
                                
                                # Check for batch-level failure indicators
                                is_batch_failure = raw_text_output.strip() in ['', 'GPU_OOM_ERROR', 'MAX_RETRIES_EXCEEDED', 'ERROR_GENERATING']
                                is_zero_length = len(raw_text_output.strip()) == 0
                                
                                if is_zero_length:
                                    empty_output_stats['zero_length_outputs'] += 1
                                
                                initial_parsed_grid = output_to_grid(raw_text_output)
                                
                                if initial_parsed_grid is None:
                                    empty_output_stats['total_empty_outputs'] += 1
                                    if not is_zero_length:
                                        empty_output_stats['parsing_failed_outputs'] += 1
                                    
                                    # Track per-task empty outputs
                                    if task_key not in empty_output_stats['empty_outputs_by_task']:
                                        empty_output_stats['empty_outputs_by_task'][task_key] = 0
                                    empty_output_stats['empty_outputs_by_task'][task_key] += 1
                                    
                                    # Track mixed precision correlation for empty outputs
                                    if use_mixed_precision_inf:
                                        empty_output_stats['mixed_precision_correlation']['empty_with_mp'] += 1
                                    else:
                                        empty_output_stats['mixed_precision_correlation']['empty_without_mp'] += 1
                                    
                                    # Log detailed info for first few empty outputs with batch failure analysis
                                    if empty_output_samples_logged < MAX_EMPTY_OUTPUT_SAMPLES:
                                        # Check if this might be part of a batch failure
                                        total_outputs_this_aug = len(raw_texts_for_one_aug)
                                        empty_outputs_this_aug = sum(1 for text in raw_texts_for_one_aug if output_to_grid(text) is None)
                                        batch_failure_likely = (empty_outputs_this_aug == total_outputs_this_aug and total_outputs_this_aug > 1)
                                        
                                        print(f"\n=== EMPTY OUTPUT SAMPLE #{empty_output_samples_logged + 1} ===")
                                        print(f"Task: {task_key} (aug {aug_idx}, text {text_idx})")
                                        print(f"Model: {model_basename}")
                                        print(f"Mixed precision inference: {use_mixed_precision_inf}")
                                        print(f"Raw output length: {len(raw_text_output)}")
                                        print(f"Raw output (full): '{raw_text_output}'")
                                        print(f"Batch failure indicators: {is_batch_failure}")
                                        print(f"Empty outputs in this aug: {empty_outputs_this_aug}/{total_outputs_this_aug}")
                                        print(f"Likely batch failure: {batch_failure_likely}")
                                        
                                        # Add distributed processing context
                                        if torch and torch.cuda.is_available():
                                            num_gpus = torch.cuda.device_count()
                                            is_distributed = num_gpus > 1
                                            print(f"GPU setup: {num_gpus} GPUs available, distributed: {is_distributed}")
                                        else:
                                            print(f"GPU setup: No CUDA available or torch not imported")
                                        
                                        if len(prompt_for_this_aug) > 500:
                                            print(f"Prompt length: {len(prompt_for_this_aug)} chars (showing first 500): {prompt_for_this_aug[:500]}...")
                                        else:
                                            print(f"Full prompt: {prompt_for_this_aug}")
                                        print("=" * 60)
                                        empty_output_samples_logged += 1
                                    
                                    if DEBUG_MODE or VERBOSE_LOGGING:
                                        debug_print(f"output_to_grid for task {task_key} (aug {aug_idx}, text {text_idx}) returned None.")
                                        debug_print(f"  Prompt: {prompt_for_this_aug[:150]}... Raw: {raw_text_output[:150]}...")
                                    continue
                                total_successfully_parsed_initial_all_runs += 1
                                run_stats["parsed_outputs"] += 1
                                
                                final_decoded_grid = apply_decoder_description(initial_parsed_grid, decoder_desc_for_one_aug)
                                
                                if not is_valid_prediction(final_decoded_grid):
                                    if DEBUG_MODE or VERBOSE_LOGGING:
                                        debug_print(f"Final decoded grid invalid for task {task_key} (aug {aug_idx}, text {text_idx}).")
                                        debug_print(f"  Prompt: {prompt_for_this_aug[:150]}... Raw: {raw_text_output[:150]}...")
                                        debug_print(f"  Initial Parsed: {str(initial_parsed_grid)[:100]}... Decoder: {decoder_desc_for_one_aug}")
                                        debug_print(f"  Final (Invalid): {str(final_decoded_grid)[:100]}...")
                                else:
                                    total_successfully_decoded_final_all_runs += 1
                                    run_stats["valid_outputs"] += 1
                                    final_grids_for_task_key_this_run.append(final_decoded_grid)
                        
                        # Track predictions at different granularity levels
                        per_run_predictions[model_idx][run_num][task_key].extend(final_grids_for_task_key_this_run)
                        
                        # Add to model-level predictions based on ensemble settings
                        if enable_self_ensemble:
                            per_model_predictions[model_idx][task_key].extend(final_grids_for_task_key_this_run)
                        
                        # Add to global aggregated predictions based on ensemble settings
                        if enable_model_ensemble:
                            aggregated_predictions[task_key].extend(final_grids_for_task_key_this_run)
                    
                    print(f"Inference and post-processing complete for {len(raw_predictions_from_run_complex)} tasks in this run.")
                    
                    if DEBUG_MODE and not model_basename.startswith('local-dummy'): # Avoid for mock
                        import pandas as pd
                        from .modules.grid_utils import format_grid_display
                        from .modules.scoring import get_solutions_path, load_solutions
                        solutions_path_debug = get_solutions_path(DATA_PATH)
                        solutions_debug = load_solutions(solutions_path_debug) if solutions_path_debug else None
                        inference_results_data_debug = []
                        for task_key, list_of_aug_results in raw_predictions_from_run_complex.items():
                            task_solution = None
                            if solutions_debug:
                                base_task_key = task_key.split('_')[0] if '_' in task_key else task_key
                                if base_task_key in solutions_debug:
                                    task_solution = solutions_debug[base_task_key]
                                    if isinstance(task_solution, list) and task_solution: task_solution = task_solution[0]
                            
                            for aug_idx, aug_result_item in enumerate(list_of_aug_results):
                                raw_texts_for_one_aug = aug_result_item.get('texts', [])
                                decoder_desc_for_one_aug = aug_result_item.get('decoder', {})
                                prompt_for_this_aug = aug_result_item.get('prompt', "PROMPT_NOT_AVAILABLE")
                                
                                for text_idx, raw_text_output in enumerate(raw_texts_for_one_aug):
                                    initial_parsed_grid = output_to_grid(raw_text_output)
                                    if initial_parsed_grid is not None:
                                        final_decoded_grid = apply_decoder_description(initial_parsed_grid, decoder_desc_for_one_aug)
                                        is_valid = is_valid_prediction(final_decoded_grid)
                                        decoded_result = str(final_decoded_grid) if is_valid else "INVALID_GRID"
                                        formatted_grid = format_grid_display(final_decoded_grid) if is_valid else "INVALID_GRID"
                                    else:
                                        decoded_result = "PARSING_FAILED"; formatted_grid = "PARSING_FAILED"; is_valid = False
                                    formatted_solution = format_grid_display(task_solution) if task_solution else ""
                                    inference_results_data_debug.append({
                                        'task_key': task_key, 'aug_idx': aug_idx, 'text_idx': text_idx,
                                        'prompt': prompt_for_this_aug, 'decoder': str(decoder_desc_for_one_aug),
                                        'raw_model_output': raw_text_output, 'decoded_result': decoded_result,
                                        'formatted_grid': formatted_grid, 'formatted_solution': formatted_solution,
                                        'is_valid': is_valid, 'model': model_basename, 'run': run_num + 1
                                    })
                        if inference_results_data_debug:
                            results_df = pd.DataFrame(inference_results_data_debug)
                            csv_path = f'/kaggle/working/debug_inference_results_{model_basename}_run{run_num+1}.csv' \
                                       if is_kaggle else f'debug_inference_results_{model_basename}_run{run_num+1}.csv'
                            results_df.to_csv(csv_path, index=False)
                            print(f"[DEBUG] Enhanced inference results written to {csv_path}")

                else:
                    print("No inference data generated or no active tasks for inference in this run. Skipping inference.", file=sys.stderr)

                # Cleanup: In grouped iterative mode we keep fine-tuned dir for alternating runs.
                if not (iterative_ensemble_mode and isinstance(task_group_size, int) and task_group_size > 0):
                    if model_path_for_this_run == RELOAD_PATH and os.path.exists(RELOAD_PATH):
                        from .modules import config as _config_mod
                        if not getattr(_config_mod, 'PRESERVE_FINETUNED_MODEL', False):
                            print(f"Cleaning up fine-tuned model directory: {RELOAD_PATH}")
                            cleanup_directories([RELOAD_PATH])
                        else:
                            print(f"🔒 Skipping cleanup of fine-tuned model directory (PRESERVE_FINETUNED_MODEL=True): {RELOAD_PATH}")
                
                print("Updating submission file with aggregated predictions...")
                make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
                
                # Score intermediate submission to track progress
                print(f"\n📊 Scoring progress after Run {run_num+1}...")
                run_augmentation_metadata = {
                    "total_model_outputs": total_raw_model_outputs_all_runs,
                    "unparseable_outputs": total_raw_model_outputs_all_runs - total_successfully_parsed_initial_all_runs,
                    "run_info": f"Model {model_basename}, Run {run_num+1}/{num_ensemble_runs}"
                }
                
                # Get current run log data for intermediate scoring
                run_log_data = None
                if current_run_logger:
                    run_log_data = current_run_logger.run_data
                
                intermediate_scoring_results = score_if_solutions_available(
                    SUBMISSION_PATH, DATA_PATH, all_task_keys_loaded, run_augmentation_metadata, run_log_data, aggregated_predictions
                )
                
                # Print brief score summary with progress delta
                if intermediate_scoring_results:
                    overall_stats = intermediate_scoring_results.get('overall_stats', {})
                    overall_score = overall_stats.get('overall_top2_score', 0)
                    # Calculate solved tasks from task results (tasks with score > 0)
                    task_results = intermediate_scoring_results.get('task_results', [])
                    solved_tasks = sum(1 for task in task_results if task.get('task_score', 0) > 0)
                    total_tasks = overall_stats.get('total_tasks', len(all_task_keys_loaded))
                    
                    # Calculate progress deltas
                    score_delta = overall_score - last_score
                    solved_delta = solved_tasks - last_solved
                    
                    # Format delta indicators
                    score_indicator = f"(+{score_delta:.3f})" if score_delta > 0 else f"({score_delta:.3f})" if score_delta < 0 else "(+0.000)"
                    solved_indicator = f"(+{solved_delta})" if solved_delta > 0 else f"({solved_delta})" if solved_delta < 0 else "(+0)"
                    
                    print(f"🎯 Current Score: {overall_score:.3f} {score_indicator} | Solved: {solved_tasks}/{total_tasks} {solved_indicator} tasks ({solved_tasks/total_tasks*100:.1f}%)")
                    
                    # Log progress for summary
                    run_errors = error_tracker['current_run_errors'].copy()
                    error_tracker['current_run_errors'].clear()  # Reset for next run
                    
                    progress_log.append({
                        'checkpoint': f"Model {model_basename} Run {run_num+1}",
                        'score': overall_score,
                        'score_delta': score_delta,
                        'solved': solved_tasks,
                        'solved_delta': solved_delta,
                        'total': total_tasks,
                        'active_remaining': len(active_task_keys),
                        'time_elapsed': time.time() - start_time,
                        'errors': run_errors,
                        'has_errors': len(run_errors) > 0
                    })
                    
                    # Update tracking variables
                    last_score = overall_score
                    last_solved = solved_tasks
                else:
                    print("📝 No scoring available (no solutions file)")
                
                if active_task_keys:
                    active_task_keys, filter_stats = apply_confidence_filter(
                        aggregated_predictions, active_task_keys, current_model_settings, DATA_PATH
                    )
                    
                    # Collect filtering statistics - use final state instead of accumulating
                    if filter_stats:
                        global_filtering_stats['total_filtering_calls'] += 1
                        global_filtering_stats['total_tasks_filtered'] = filter_stats['filtered_total']
                        global_filtering_stats['total_correct_filtered'] = filter_stats['filtered_correct']
                        global_filtering_stats['total_remaining_tasks'] = filter_stats['remaining_total']
                        global_filtering_stats['total_correct_remaining'] = filter_stats['remaining_correct']
                        filtering_entry = {
                            'model': model_basename,
                            'run': run_num + 1,
                            'stage': 'post_scoring',
                            'filtered_correct': filter_stats['filtered_correct'],
                            'filtered_total': filter_stats['filtered_total'],
                            'remaining_correct': filter_stats['remaining_correct'],
                            'remaining_total': filter_stats['remaining_total'],
                            'current_threshold': filter_stats['current_threshold'],
                            'optimal_threshold': filter_stats['optimal_threshold']
                        }
                        
                        # Add vote count information if available
                        if 'vote_counts' in filter_stats:
                            filtering_entry['vote_counts'] = filter_stats['vote_counts']
                            
                        global_filtering_stats['filtering_history'].append(filtering_entry)
                
                run_duration = time.time() - run_start_time
                total_elapsed_time = time.time() - start_time
                
                # Complete run statistics
                run_stats["duration"] = run_duration
                run_stats["active_tasks_after"] = len(active_task_keys)
                
                # Add scoring results to run stats if available
                if intermediate_scoring_results:
                    overall_stats = intermediate_scoring_results.get('overall_stats', {})
                    task_results = intermediate_scoring_results.get('task_results', [])
                    run_stats["score"] = overall_stats.get('overall_top2_score', 0)
                    run_stats["solved_tasks"] = sum(1 for task in task_results if task.get('task_score', 0) > 0)
                    run_stats["total_tasks"] = overall_stats.get('total_tasks', 0)
                
                # Log the run
                current_run_logger.log_model_run(logged_model_idx, run_num + 1, run_stats)
                
                # Log run completion in session logger
                run_score = run_stats.get("score", 0)
                session_logger.log_run_completion(run_score, {
                    'model': model_basename,
                    'run_number': run_num + 1,
                    'duration': run_duration,
                    'solved_tasks': run_stats.get("solved_tasks", 0),
                    'total_tasks': run_stats.get("total_tasks", 0),
                    'active_tasks_remaining': len(active_task_keys)
                })
                
                print(f"\nRun {run_num+1} for model '{model_basename}' completed in {run_duration:.1f}s.")
                print(f"Total elapsed time: {total_elapsed_time:.1f}s. Active tasks remaining: {len(active_task_keys)}.")

        # Log model end
        current_run_logger.log_model_end(logged_model_idx)
        
        # Score progress after completing all runs for this model
        print(f"\n🎯 SCORING SUMMARY AFTER MODEL {model_idx+1}/{len(MODEL_PATHS)}: {model_basename}")
        print("=" * 60)
        model_augmentation_metadata = {
            "total_model_outputs": total_raw_model_outputs_all_runs,
            "unparseable_outputs": total_raw_model_outputs_all_runs - total_successfully_parsed_initial_all_runs,
            "model_info": f"After completing all runs for {model_basename}"
        }
        
        # Get current run log data for model completion scoring
        run_log_data = None
        if current_run_logger:
            run_log_data = current_run_logger.run_data
        
        model_scoring_results = score_if_solutions_available(
            SUBMISSION_PATH, DATA_PATH, all_task_keys_loaded, model_augmentation_metadata, run_log_data, aggregated_predictions
        )
        
        if model_scoring_results:
            overall_stats = model_scoring_results.get('overall_stats', {})
            overall_score = overall_stats.get('overall_top2_score', 0)
            # Calculate solved tasks from task results (tasks with score > 0)
            task_results = model_scoring_results.get('task_results', [])
            solved_tasks = sum(1 for task in task_results if task.get('task_score', 0) > 0)
            total_tasks = overall_stats.get('total_tasks', len(all_task_keys_loaded))
            print(f"🏆 Model {model_basename} Final Score: {overall_score:.3f}")
            print(f"✅ Tasks Solved: {solved_tasks}/{total_tasks} ({solved_tasks/total_tasks*100:.1f}%)")
            print(f"🔄 Active Tasks Remaining: {len(active_task_keys)}")
        else:
            print(f"📝 No scoring available for model {model_basename}")
        print("=" * 60)

    # Final submission
    print("\n" + "="*70 + "\nALL MODEL PROCESSING COMPLETE\n" + "="*70)
    final_total_time = time.time() - start_time
    print(f"Total execution time: {final_total_time:.1f}s.")
    print(f"Number of active tasks remaining at end: {len(active_task_keys)}.")
    print(f"Generating final submission file at: {SUBMISSION_PATH}")
    make_submission(aggregated_predictions, all_task_keys_for_submission, SUBMISSION_PATH)
    print("Submission generation process finished.")
    
    print(f"\n--- Final Post-processing Stats (All Runs) ---")
    print(f"Total raw model outputs processed: {total_raw_model_outputs_all_runs}")
    
    if total_raw_model_outputs_all_runs > 0:
        parse_perc = (total_successfully_parsed_initial_all_runs / total_raw_model_outputs_all_runs * 100)
        print(f"Successfully parsed by output_to_grid: {total_successfully_parsed_initial_all_runs} ({parse_perc:.2f}%)")
        if total_successfully_parsed_initial_all_runs > 0:
            decode_perc_parsed = (total_successfully_decoded_final_all_runs / total_successfully_parsed_initial_all_runs * 100)
            print(f"Successfully decoded & validated (of parsed): {total_successfully_decoded_final_all_runs} ({decode_perc_parsed:.2f}%)")
        else:
            print(f"Successfully decoded & validated (of parsed): {total_successfully_decoded_final_all_runs}")
        decode_perc_total = (total_successfully_decoded_final_all_runs / total_raw_model_outputs_all_runs * 100)
        print(f"Successfully decoded & validated (of total raw): {total_successfully_decoded_final_all_runs} ({decode_perc_total:.2f}%)")
    else:
        print(f"Successfully parsed by output_to_grid: {total_successfully_parsed_initial_all_runs}")
        print(f"Successfully decoded & validated (of parsed): {total_successfully_decoded_final_all_runs}")
        print(f"Successfully decoded & validated (of total raw): {total_successfully_decoded_final_all_runs}")
    
    # Empty output statistics
    print(f"\n--- Empty Output Analysis ---")
    print(f"Total empty outputs (failed to parse): {empty_output_stats['total_empty_outputs']}")
    print(f"Zero-length outputs: {empty_output_stats['zero_length_outputs']}")
    print(f"Non-zero but parsing failed: {empty_output_stats['parsing_failed_outputs']}")
    
    if total_raw_model_outputs_all_runs > 0:
        empty_perc = (empty_output_stats['total_empty_outputs'] / total_raw_model_outputs_all_runs * 100)
        zero_perc = (empty_output_stats['zero_length_outputs'] / total_raw_model_outputs_all_runs * 100)
        print(f"Empty output rate: {empty_perc:.2f}%")
        print(f"Zero-length output rate: {zero_perc:.2f}%")
        
        # Add context about multi-GPU setup
        if torch and torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            if num_gpus > 1:
                print(f"🖥️  Multi-GPU setup detected: {num_gpus} GPUs")
                if empty_output_stats['total_empty_outputs'] > 0:
                    print(f"💡 High empty output rate with multi-GPU may indicate distributed worker failures")
                    print(f"💡 Check logs above for worker failure details and consider reducing batch sizes")
        else:
            print(f"🖥️  No CUDA GPUs detected or torch not available")
    
    # Mixed precision correlation
    mp_corr = empty_output_stats['mixed_precision_correlation']
    print(f"\n--- Mixed Precision Correlation ---")
    print(f"Total outputs with mixed precision: {mp_corr['with_mp']}")
    print(f"Total outputs without mixed precision: {mp_corr['without_mp']}")
    print(f"Empty outputs with mixed precision: {mp_corr['empty_with_mp']}")
    print(f"Empty outputs without mixed precision: {mp_corr['empty_without_mp']}")
    
    if mp_corr['with_mp'] > 0:
        mp_empty_rate = (mp_corr['empty_with_mp'] / mp_corr['with_mp'] * 100)
        print(f"Empty rate with mixed precision: {mp_empty_rate:.2f}%")
    if mp_corr['without_mp'] > 0:
        no_mp_empty_rate = (mp_corr['empty_without_mp'] / mp_corr['without_mp'] * 100)
        print(f"Empty rate without mixed precision: {no_mp_empty_rate:.2f}%")
    
    # Per-task empty output breakdown with batch failure analysis
    if empty_output_stats['empty_outputs_by_task']:
        print(f"\n--- Empty Outputs Per Task (Top 10) ---")
        sorted_tasks = sorted(empty_output_stats['empty_outputs_by_task'].items(), 
                             key=lambda x: x[1], reverse=True)
        
        # Analyze potential batch failures
        likely_batch_failures = 0
        for task_key, count in sorted_tasks:
            # Check if this task had complete augmentation set failures
            if task_key in aggregated_predictions:
                total_predictions = len(aggregated_predictions[task_key])
                # If no successful predictions but had empty outputs, likely batch failure
                if total_predictions == 0 and count > 0:
                    likely_batch_failures += 1
        
        print(f"Tasks with likely batch failures: {likely_batch_failures}/{len(sorted_tasks)}")
        for i, (task_key, count) in enumerate(sorted_tasks[:10]):
            total_preds = len(aggregated_predictions.get(task_key, []))
            batch_failure_indicator = " (likely batch failure)" if total_preds == 0 and count > 0 else ""
            print(f"{task_key}: {count} empty outputs, {total_preds} successful predictions{batch_failure_indicator}")
        if len(sorted_tasks) > 10:
            print(f"... and {len(sorted_tasks) - 10} more tasks with empty outputs")
    
    # Log overall statistics
    overall_stats = {
        "total_raw_outputs": total_raw_model_outputs_all_runs,
        "total_parsed_outputs": total_successfully_parsed_initial_all_runs,
        "total_valid_outputs": total_successfully_decoded_final_all_runs,
        "total_empty_outputs": empty_output_stats['total_empty_outputs'],
        "total_zero_length_outputs": empty_output_stats['zero_length_outputs'],
        "parsing_success_rate": parse_perc if total_raw_model_outputs_all_runs > 0 else 0,
        "validation_success_rate": decode_perc_total if total_raw_model_outputs_all_runs > 0 else 0,
        "empty_output_rate": (empty_output_stats['total_empty_outputs'] / total_raw_model_outputs_all_runs * 100) if total_raw_model_outputs_all_runs > 0 else 0,
        "zero_length_rate": (empty_output_stats['zero_length_outputs'] / total_raw_model_outputs_all_runs * 100) if total_raw_model_outputs_all_runs > 0 else 0
    }
    current_run_logger.log_overall_stats(overall_stats)
    
    # Log task statistics
    task_stats = {
        "total_tasks_loaded": len(all_task_keys_loaded),
        "active_tasks_remaining": len(active_task_keys),
        "tasks_processed": len(all_task_keys_loaded) - len(active_task_keys)
    }
    current_run_logger.log_task_stats(task_stats)
    
    # Prepare augmentation metadata for scoring
    augmentation_metadata = {
        "total_model_outputs": total_raw_model_outputs_all_runs,
        "unparseable_outputs": total_raw_model_outputs_all_runs - total_successfully_parsed_initial_all_runs,
        "total_augmentations_generated": global_augmentation_stats['total_augmentations_generated'],
        "successful_augmentations": global_augmentation_stats['successful_augmentations'],
        "failed_augmentations": global_augmentation_stats['failed_augmentations'],
        "augmentation_type_breakdown": global_augmentation_stats['augmentation_type_breakdown'],
        "parsing_error_breakdown": {
            "empty_output": total_raw_model_outputs_all_runs - total_successfully_parsed_initial_all_runs,
            "invalid_format": 0,  # Would need to be tracked separately
            "grid_validation_failed": total_successfully_parsed_initial_all_runs - total_successfully_decoded_final_all_runs
        },
        "filtering_stats": global_filtering_stats
    }
    
    # Get current run log data for HTML report
    run_log_data = None
    if current_run_logger:
        run_log_data = current_run_logger.run_data
    
    # Prepare granular scoring data
    granular_scoring_data = {
        'per_run_predictions': per_run_predictions,
        'per_model_predictions': per_model_predictions,
        'model_paths_for_tracking': model_paths_for_tracking,
        'ensemble_settings_per_model': []
    }
    
    # Collect ensemble settings for each model for scoring reference
    for model_path in model_paths_for_tracking:
        ensemble_settings = get_ensemble_settings(model_path)
        granular_scoring_data['ensemble_settings_per_model'].append(ensemble_settings)
    
    scoring_results = score_if_solutions_available(SUBMISSION_PATH, DATA_PATH, all_task_keys_loaded, augmentation_metadata, run_log_data, aggregated_predictions, granular_scoring_data)
    
    # Log scoring results if available
    if scoring_results:
        current_run_logger.log_scoring_results(scoring_results)
    
    # Print progress summary table
    if progress_log:
        print(f"\n{'='*90}")
        print(f"📊 PROGRESS SUMMARY TABLE")
        print(f"{'='*90}")
        print(f"{'Checkpoint':<25} {'Score':<8} {'Delta':<8} {'Solved':<8} {'Delta':<6} {'Active':<7} {'Time(s)':<8} {'Status':<9}")
        print(f"{'-'*90}")
        
        # ANSI color codes
        RED = '\033[91m'
        GREEN = '\033[92m'
        YELLOW = '\033[93m'
        RESET = '\033[0m'
        
        total_errors = 0
        for entry in progress_log:
            checkpoint = entry['checkpoint'][:24]  # Truncate if too long
            score = f"{entry['score']:.3f}"
            score_delta = f"{entry['score_delta']:+.3f}" if entry['score_delta'] != 0 else "+0.000"
            solved = f"{entry['solved']}/{entry['total']}"
            solved_delta = f"{entry['solved_delta']:+d}" if entry['solved_delta'] != 0 else "+0"
            active = str(entry['active_remaining'])
            time_elapsed = f"{entry['time_elapsed']:.1f}"
            
            # Determine status and color
            has_errors = entry.get('has_errors', False)
            if has_errors:
                status = f"{RED}❌ ERROR{RESET}"
                total_errors += 1
                # Apply red color to the entire row if there are errors
                row_color = RED
                reset_color = RESET
            else:
                status = f"{GREEN}✅ OK{RESET}"
                row_color = ""
                reset_color = ""
            
            print(f"{row_color}{checkpoint:<25} {score:<8} {score_delta:<8} {solved:<8} {solved_delta:<6} {active:<7} {time_elapsed:<8} {reset_color}{status}")
        
        print(f"{'='*90}")
        
        # Summary statistics
        if len(progress_log) > 1:
            total_score_gain = progress_log[-1]['score'] - progress_log[0]['score']
            total_solved_gain = progress_log[-1]['solved'] - progress_log[0]['solved']
            success_rate = ((len(progress_log) - total_errors) / len(progress_log)) * 100 if progress_log else 0
            
            print(f"🚀 Total Progress: Score +{total_score_gain:.3f} | Tasks +{total_solved_gain} | Time {progress_log[-1]['time_elapsed']:.1f}s")
            print(f"📈 Success Rate: {success_rate:.1f}% ({len(progress_log) - total_errors}/{len(progress_log)} runs) | Errors: {total_errors}")
            
            # Show error summary if there are errors
            if total_errors > 0:
                print(f"\n{YELLOW}⚠️  ERROR SUMMARY:{RESET}")
                training_errors = len(error_tracker['training_errors'])
                inference_errors = len(error_tracker['inference_errors'])
                print(f"   Training Errors: {training_errors}")
                print(f"   Inference Errors: {inference_errors}")
                
                # Show recent errors (last 3)
                all_errors = []
                for entry in progress_log:
                    if entry.get('has_errors', False):
                        for error in entry.get('errors', []):
                            all_errors.append(f"{entry['checkpoint']}: {error}")
                
                if all_errors:
                    print(f"   Recent Errors:")
                    for error in all_errors[-3:]:  # Show last 3 errors
                        print(f"     • {error}")
        
        print(f"{'='*90}")
    
    # Finalize the run
    current_run_logger.finalize_run("completed")
    
    # Print run summary and web server commands
    print(f"\n{'='*70}")
    print(f"✅ COMPLETED: {RUN_TITLE}")
    print(f"🆔 Run ID: {current_run_logger.run_id}")
    print(f"📁 Run logs saved to: {current_run_logger.run_log_file}")
    
    # Print web server command if scoring visualizations exist
    scoring_vis_dir = "scoring_visualizations"
    if IS_KAGGLE:
        scoring_vis_dir = "/kaggle/working/scoring_visualizations"
    
    if os.path.exists(os.path.join(scoring_vis_dir, "scoring_report.html")):
        port = 8000
        print(f"\n🌐 START WEB SERVER FOR SCORING VISUALIZATIONS:")
        print(f"   cd {scoring_vis_dir}")
        print(f"   python -m http.server {port}")
        print(f"   Then open: http://localhost:{port}/scoring_report.html")
        print(f"\n📝 Or use: make serve PORT={port}")
    
    # Finalize session logger and create comprehensive archive
    session_logger.log_custom_event("session_end", "Finalizing session and creating archive")
    session_zip_path = finalize_session_logger()
    if session_zip_path:
        print(f"\n📦 Session archive created: {session_zip_path}")
    else:
        print(f"\n⚠️  Failed to create session archive")
    
    print(f"{'='*70}")

if __name__ == "__main__":
    main()