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
from .modules.data_loader import load_data
from .modules.dataset_generator import make_datasets, prep_ttt_dataset
from .modules.distributed_executor import train_distributed, predict_distributed
from .modules.submission_handler import make_submission
from .modules.confidence_filter import apply_confidence_filter
from .modules.utils import setup_multiprocessing, cleanup_directories
from .modules.scoring import score_if_solutions_available

# Ensure these are available for the new post-processing logic
from .modules.grid_utils import output_to_grid, is_valid_prediction # is_valid_prediction for filtering
from .modules.transformations import apply_decoder_description

def main():
    """Main execution function."""
    start_time = time.time()
    
    # Initialize global statistics counters
    total_raw_model_outputs_all_runs = 0
    total_successfully_parsed_initial_all_runs = 0
    total_successfully_decoded_final_all_runs = 0
    
    # Detect environment
    is_kaggle = os.path.exists('/kaggle')
    is_local = not is_kaggle
    
    print(f"🌍 Environment: {'Kaggle' if is_kaggle else 'Local'}")
    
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
    
    # Load initial task data
    task_limit_for_load = TEST_MODE_NUM_TASKS if TEST_MODE else None
    all_task_data = load_data(DATA_PATH, limit=task_limit_for_load)
    
    if not all_task_data:
        print("Critical Error: No data loaded. Submission cannot be generated. Exiting.", file=sys.stderr)
        make_submission({}, [], SUBMISSION_PATH)
        return
    
    all_task_keys_loaded = list(all_task_data.keys())
    active_task_keys = list(all_task_keys_loaded)
    # aggregated_predictions will store the final, processed grids for each original task key
    aggregated_predictions = {key: [] for key in all_task_keys_loaded} 
    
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
        
        # Helper function to get nested config values with fallback to top level
        def get_nested_setting(setting_name, section=None, default=None):
            """Get setting from nested config structure with fallback"""
            # First try the nested structure
            if section and section in current_model_settings:
                section_settings = current_model_settings[section]
                if setting_name in section_settings:
                    return section_settings[setting_name]
            
            # Fallback to top level
            if setting_name in current_model_settings:
                return current_model_settings[setting_name]
                
            # Return default
            return default
        
        is_ttt_enabled_for_model = get_nested_setting('ttt_enabled', 'general', True) and GLOBAL_TTT_ENABLED
        num_ensemble_runs = get_nested_setting('self_ensemble_count', 'training', 1)
        
        print(f"\n{'='*70}")
        print(f"Processing Model {model_idx+1}/{len(MODEL_PATHS)}: {model_basename}")
        print(f"  TTT Enabled: {is_ttt_enabled_for_model}, Ensemble Runs: {num_ensemble_runs}")
        print(f"{'='*70}")
        
        # Perform multiple runs
        for run_num in range(num_ensemble_runs):
            # Check time limit
            if (time.time() - start_time + BUFFER_TIME) >= TOTAL_TIME:
                print(f"Time limit approaching during run {run_num+1} for model {model_basename}. Stopping runs.", file=sys.stderr)
                break
            
            run_start_time = time.time()
            print(f"\n--- Model '{model_basename}', Run {run_num+1}/{num_ensemble_runs} ---")
            
            if not active_task_keys:
                print("No active tasks remaining for this run. Skipping.", file=sys.stderr)
                break
            
            # Prepare data for active tasks
            data_for_active_tasks = {key: all_task_data[key] for key in active_task_keys if key in all_task_data}
            
            # Generate datasets
            target_ttt_items_count = get_nested_setting('target_total_ttt_items', 'training', 0) if is_ttt_enabled_for_model else 0
            target_inference_items_count = get_nested_setting('target_total_inference_items', 'inference', 0)
            
            print(f"Generating TTT/Inference datasets for {len(data_for_active_tasks)} active tasks...")
            active_keys = list(data_for_active_tasks.keys())
            # print(f"[DEBUG] Active task keys: {active_keys}") # Can be very long, moved to verbose_logging
            
            # Get token limits from model settings
            max_input_tokens = get_nested_setting('max_input_length', 'general', 2048)
            max_target_tokens = get_nested_setting('max_target_length', 'general', 512)
            
            ttt_items_generated, inference_data_generated = make_datasets(
                data_for_active_tasks, active_keys,
                target_ttt_items_count, target_inference_items_count,
                max_input_tokens, max_target_tokens, model_path_current
            )
            
            # print(f"[DEBUG] Inference data keys after generation: {list(inference_data_generated.keys())}") # Moved to verbose_logging
            # for key, data in list(inference_data_generated.items())[:3]: # Moved to verbose_logging
            #     print(f"[DEBUG] Task {key}: {len(data.get('tasks', []))} augmentations, {len(data.get('decs', []))} decoders")
            
            # Debug: Show sample TTT items
            if ttt_items_generated:
                print(f"[DEBUG] TTT Dataset Sample (first 2 items):")
                for i, (prompt, answer) in enumerate(ttt_items_generated[:2]):
                    print(f"  TTT Item {i+1}:")
                    print(f"    Prompt: {prompt[:150]}...")
                    print(f"    Answer: {answer}")
            else:
                print(f"[DEBUG] TTT Dataset is empty!")
            
            model_path_for_this_run = model_path_current
            
            # Test-Time Training phase
            if is_ttt_enabled_for_model and ttt_items_generated and not model_basename.startswith('local-dummy'):
                print("Preparing TTT dataset for training...")
                train_hf_dataset, _ = prep_ttt_dataset(ttt_items_generated, TEST_SIZE)
                
                if len(train_hf_dataset) > 0:
                    print(f"Starting TTT (fine-tuning) with {len(train_hf_dataset)} examples...")
                    
                    training_arguments_for_script = {}
                    # Get training settings from nested structure
                    for k in ['learning_rate', 'weight_decay', 'num_train_epochs',
                              'gradient_accumulation_steps', 'logging_steps', 'dataloader_num_workers', 
                              'trainable_layer_patterns']:
                        value = get_nested_setting(k, 'training')
                        if value is not None:
                            training_arguments_for_script[k] = value
                    
                    # Get general settings that are used in training
                    for k in ['max_input_length', 'max_target_length']:
                        value = get_nested_setting(k, 'general')
                        if value is not None:
                            training_arguments_for_script[k] = value
                    
                    # Map model settings to training worker parameter names
                    use_bf16 = get_nested_setting('use_bf16', 'training', False)
                    use_fp16 = get_nested_setting('use_fp16', 'training', False)
                    train_batch_size = get_nested_setting('train_batch_size', 'training', 1)
                    
                    training_arguments_for_script.update({
                        # Mixed precision settings
                        'use_mixed_precision': use_bf16 or use_fp16,
                        'use_bf16': use_bf16,
                        'use_fp16': use_fp16,
                        
                        # Gradient checkpointing
                        'use_gradient_checkpointing': get_nested_setting('gradient_checkpointing', 'training', False),
                        
                        # Batch size
                        'per_device_train_batch_size': train_batch_size,
                        # 'per_device_eval_batch_size': min(train_batch_size * 2, 8),  # Not directly passed to TPU
                        
                        # Other settings
                        'use_torch_compile': get_nested_setting('use_torch_compile', 'training', False),
                        'seed': int(time.time() * 1000) % 100000,
                        
                        # Training control settings for large models
                        'warmup_ratio': 0.1,
                        'save_steps': 10000,  # Don't save intermediate checkpoints
                        'eval_steps': 10000,  # Don't eval during training (for speed)

                        # Tokenizer dropout settings
                        'tokenizer_dropout_enabled': get_nested_setting('tokenizer_dropout', 'general', {}).get('train', {}).get('enabled', False),
                        'tokenizer_dropout_rate': get_nested_setting('tokenizer_dropout', 'general', {}).get('train', {}).get('rate', 0.1),
                    })
                    
                    try:
                        train_distributed(model_path_current, train_hf_dataset, RELOAD_PATH, training_arguments_for_script)
                        model_path_for_this_run = RELOAD_PATH
                        print("TTT successful. Using fine-tuned model from:", RELOAD_PATH)
                    except Exception as e_train:
                        print(f"TTT (fine-tuning) failed for model {model_basename}: {e_train}", file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
                        model_path_for_this_run = model_path_current
                else:
                    print("TTT dataset is empty. Skipping fine-tuning phase.", file=sys.stderr)
            elif model_basename.startswith('local-dummy'):
                print("Skipping TTT for local dummy model.")
            
            # Inference phase
            # Filter inference_data_generated to only include active_task_keys
            inference_data_for_active_tasks_current_run = {
                key: val for key, val in inference_data_generated.items()
                if key in active_task_keys and val.get('tasks') # Ensure there are augmentations
            }
            
            # Debug: Show sample inference prompts
            if inference_data_for_active_tasks_current_run:
                # Show first task's inference prompt
                first_key = list(inference_data_for_active_tasks_current_run.keys())[0]
                first_data = inference_data_for_active_tasks_current_run[first_key]
                tasks = first_data.get('tasks', [])
                print(f"[DEBUG] Inference Dataset Sample (first task):")
                from .modules.grid_utils import makeprompt # Re-importing locally to ensure this file's version
                if tasks:
                    print(f"  Task {first_key}:")
                    print(f"    Inference Prompt: {makeprompt(tasks[0])[:150]}...")
                else:
                    print(f"  Task {first_key}: NO TASKS FOUND!")
                print(f"    Total inference tasks for this key: {len(tasks)}")                
            
            if inference_data_for_active_tasks_current_run:
                if model_basename.startswith('local-dummy'):
                    print(f"Skipping inference for local dummy model. Generating mock predictions for {len(inference_data_for_active_tasks_current_run)} tasks...")
                    # Generate dummy predictions for local testing
                    # This mock logic needs to be updated to produce raw_predictions_from_run_complex structure.
                    # For now, it bypasses the new structure.
                    mock_raw_predictions_complex = {}
                    for task_key_dummy in inference_data_for_active_tasks_current_run.keys():
                        # Simulate 2 raw text predictions for 2 augmented versions of the task
                        mock_raw_predictions_complex[task_key_dummy] = [
                            {'texts': ["4 2 2 01 10 01", "4 2 2 01 01 10"], 'decoder': {'geom_name': 'identity', 'colmap_inv': {0:0, 1:1}}},
                            {'texts': ["4 2 2 01 10 01", "4 2 2 01 01 10"], 'decoder': {'geom_name': 'rot180', 'colmap_inv': {0:0, 1:1}}}
                        ]
                    
                    # Process mock_raw_predictions_complex through the new post-processing
                    print(f"Post-processing {sum(len(v) for v in mock_raw_predictions_complex.values())} augmented predictions from mock run...")
                    for task_key, list_of_aug_results in mock_raw_predictions_complex.items():
                        if task_key not in aggregated_predictions:
                            aggregated_predictions[task_key] = []
                        
                        final_grids_for_task_key_this_run = []
                        for aug_result_item in list_of_aug_results:
                            raw_texts_for_one_aug = aug_result_item.get('texts', [])
                            decoder_desc_for_one_aug = aug_result_item.get('decoder', {})
                            
                            for raw_text_output in raw_texts_for_one_aug:
                                initial_parsed_grid = output_to_grid(raw_text_output)
                                if initial_parsed_grid is not None:
                                    final_decoded_grid = apply_decoder_description(initial_parsed_grid, decoder_desc_for_one_aug)
                                    if is_valid_prediction(final_decoded_grid):
                                        final_grids_for_task_key_this_run.append(final_decoded_grid)
                        aggregated_predictions[task_key].extend(final_grids_for_task_key_this_run)
                    print(f"Mock inference and post-processing complete for {len(mock_raw_predictions_complex)} tasks in this run.")

                else: # Actual model inference
                    print(f"Running inference on {len(inference_data_for_active_tasks_current_run)} active tasks...")
                    
                    # Debug: Trace what gets serialized to workers
                    print(f"[DEBUG] About to pass data to inference workers:")
                    print(f"  Data type: {type(inference_data_for_active_tasks_current_run)}")
                    print(f"  Data size: {len(inference_data_for_active_tasks_current_run)} keys")
                    total_tasks = sum(len(data.get('tasks', [])) for data in inference_data_for_active_tasks_current_run.values())
                    total_decoders = sum(len(data.get('decs', [])) for data in inference_data_for_active_tasks_current_run.values())
                    print(f"  Total tasks across all keys: {total_tasks}")
                    print(f"  Total decoders across all keys: {total_decoders}")
                    
                    prediction_script_settings = {}
                    # Get inference settings from nested structure
                    for k in ['eval_batch_size', 'num_beams', 'num_return_sequences',
                              'top_k', 'top_p', 'temperature', 'max_generation_length',
                              'use_mixed_precision_inference', 'use_dynamic_batching', 'max_tokens_per_batch']:
                        value = get_nested_setting(k, 'inference')
                        if value is not None:
                            prediction_script_settings[k] = value
                    
                    # Get general settings that are used in inference
                    max_input_length = get_nested_setting('max_input_length', 'general')
                    if max_input_length is not None:
                        prediction_script_settings['max_input_length'] = max_input_length
                    prediction_script_settings.update({
                        'use_torch_compile': get_nested_setting('use_torch_compile', 'training', False),
                        'expand_factor': EXPAND_FACTOR, # Passed to inference worker's mix_augs
                        'prune_factor': PRUNE_FACTOR    # Passed to inference worker's mix_augs
                    })
                    
                    # Ensure num_return_sequences <= num_beams
                    if prediction_script_settings.get('num_return_sequences', 1) > prediction_script_settings.get('num_beams', 1):
                        prediction_script_settings['num_return_sequences'] = prediction_script_settings['num_beams']
                    
                    try:
                        # predict_distributed returns:
                        # task_key -> list of {'texts': [raw_text_for_seq1, ...], 'decoder': decoder_desc_for_this_aug}
                        raw_predictions_from_run_complex = predict_distributed(
                            model_path_for_this_run, 
                            inference_data_for_active_tasks_current_run, # Pass filtered data
                            list(inference_data_for_active_tasks_current_run.keys()), # Pass filtered keys
                            prediction_script_settings
                        )
                        
                        # **** NEW POST-PROCESSING LOGIC ****
                        print(f"Post-processing {sum(len(v) for v in raw_predictions_from_run_complex.values())} augmented predictions from run...")
                        for task_key, list_of_aug_results in raw_predictions_from_run_complex.items():
                            if task_key not in aggregated_predictions: # Should be pre-initialized
                                aggregated_predictions[task_key] = []
                            
                            # Accumulate final grids for THIS task_key from THIS run's predictions
                            final_grids_for_task_key_this_run = [] 
                            for aug_idx, aug_result_item in enumerate(list_of_aug_results): # aug_result_item is {'texts': [...], 'decoder': ...}
                                raw_texts_for_one_aug = aug_result_item.get('texts', [])
                                decoder_desc_for_one_aug = aug_result_item.get('decoder', {})
                                prompt_for_this_aug = aug_result_item.get('prompt', "PROMPT_NOT_AVAILABLE_IN_AUG_RESULT")
                                
                                for text_idx, raw_text_output in enumerate(raw_texts_for_one_aug):
                                    total_raw_model_outputs_all_runs += 1  # STATS
                                    
                                    # 1. Convert raw text to grid
                                    initial_parsed_grid = output_to_grid(raw_text_output) # Returns None if invalid
                                    
                                    if initial_parsed_grid is None:
                                        debug_print(f"output_to_grid for task {task_key} (aug {aug_idx}, text {text_idx}) returned None.")
                                        debug_print(f"  Associated Prompt: {prompt_for_this_aug[:250]}...")
                                        debug_print(f"  Raw Model Output: {raw_text_output[:300]}...")
                                        continue  # Skip to next raw_text_output
                                    
                                    total_successfully_parsed_initial_all_runs += 1  # STATS
                                    
                                    # 2. Apply decoder transformation
                                    final_decoded_grid = apply_decoder_description(initial_parsed_grid, decoder_desc_for_one_aug)
                                    
                                    # Validate final_decoded_grid before adding
                                    if not is_valid_prediction(final_decoded_grid):  # is_valid_prediction also checks against [[0]]
                                        debug_print(f"Final decoded grid invalid for task {task_key} (aug {aug_idx}, text {text_idx}).")
                                        debug_print(f"  Associated Prompt: {prompt_for_this_aug[:250]}...")
                                        debug_print(f"  Raw Model Output: {raw_text_output[:300]}...")
                                        debug_print(f"  Initial Parsed Grid (before decode): {str(initial_parsed_grid)[:200]}...")
                                        debug_print(f"  Decoder Description: {decoder_desc_for_one_aug}")
                                        debug_print(f"  Final (Invalid) Decoded Grid: {str(final_decoded_grid)[:200]}...")
                                    else:
                                        total_successfully_decoded_final_all_runs += 1  # STATS
                                        # Only add valid, decoded grids
                                        final_grids_for_task_key_this_run.append(final_decoded_grid)
                            
                            # Extend the global aggregated_predictions with results from this run
                            aggregated_predictions[task_key].extend(final_grids_for_task_key_this_run)
                        
                        print(f"Inference and post-processing complete for {len(raw_predictions_from_run_complex)} tasks in this run.")
                        
                        # Write inference results to CSV when DEBUG_MODE is True
                        if DEBUG_MODE:
                            import pandas as pd
                            from .modules.grid_utils import format_grid_display
                            from .modules.scoring import get_solutions_path, load_solutions
                            
                            # Load solutions if available
                            solutions_path = get_solutions_path(DATA_PATH)
                            solutions = load_solutions(solutions_path) if solutions_path else None
                            
                            inference_results_data = []
                            for task_key, list_of_aug_results in raw_predictions_from_run_complex.items():
                                # Get solution for this task if available
                                task_solution = None
                                if solutions:
                                    # Handle both task_id and task_id_0 format
                                    base_task_key = task_key.split('_')[0] if '_' in task_key else task_key
                                    if base_task_key in solutions:
                                        task_solution = solutions[base_task_key]
                                        # If it's a list, take the first test case solution
                                        if isinstance(task_solution, list) and task_solution:
                                            task_solution = task_solution[0]
                                
                                for aug_idx, aug_result_item in enumerate(list_of_aug_results):
                                    raw_texts_for_one_aug = aug_result_item.get('texts', [])
                                    decoder_desc_for_one_aug = aug_result_item.get('decoder', {})
                                    prompt_for_this_aug = aug_result_item.get('prompt', "PROMPT_NOT_AVAILABLE")
                                    
                                    for text_idx, raw_text_output in enumerate(raw_texts_for_one_aug):
                                        # Parse and decode the raw output
                                        initial_parsed_grid = output_to_grid(raw_text_output)
                                        if initial_parsed_grid is not None:
                                            final_decoded_grid = apply_decoder_description(initial_parsed_grid, decoder_desc_for_one_aug)
                                            is_valid = is_valid_prediction(final_decoded_grid)
                                            decoded_result = str(final_decoded_grid) if is_valid else "INVALID_GRID"
                                            formatted_grid = format_grid_display(final_decoded_grid) if is_valid else "INVALID_GRID"
                                        else:
                                            decoded_result = "PARSING_FAILED"
                                            formatted_grid = "PARSING_FAILED"
                                            is_valid = False
                                        
                                        # Format solution if available
                                        formatted_solution = ""
                                        if task_solution:
                                            formatted_solution = format_grid_display(task_solution)
                                        
                                        inference_results_data.append({
                                            'task_key': task_key,
                                            'aug_idx': aug_idx,
                                            'text_idx': text_idx,
                                            'prompt': prompt_for_this_aug,
                                            'decoder': str(decoder_desc_for_one_aug),
                                            'raw_model_output': raw_text_output,
                                            'decoded_result': decoded_result,
                                            'formatted_grid': formatted_grid,
                                            'formatted_solution': formatted_solution,
                                            'is_valid': is_valid,
                                            'model': model_basename,
                                            'run': run_num + 1
                                        })
                            
                            if inference_results_data:
                                results_df = pd.DataFrame(inference_results_data)
                                results_csv_path = f'/kaggle/working/debug_inference_results_{model_basename}_run{run_num+1}.csv' if os.path.exists('/kaggle') else f'debug_inference_results_{model_basename}_run{run_num+1}.csv'
                                results_df.to_csv(results_csv_path, index=False)
                                print(f"[DEBUG] Enhanced inference results written to {results_csv_path} ({len(inference_results_data)} items)")
                                if solutions:
                                    print(f"[DEBUG] Solutions included for available tasks")
                        
                    except Exception as e_infer_main:
                        print(f"Inference or main post-processing failed for model {model_basename}, run {run_num+1}: {e_infer_main}", file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
            else:
                print("No inference data generated or no active tasks for inference in this run. Skipping inference.", file=sys.stderr)

            # Cleanup
            if model_path_for_this_run != RELOAD_PATH:
                cleanup_directories([RELOAD_PATH])
            else:
                print(f"Skipping cleanup of {RELOAD_PATH} as it contains the model used for the current run.")
            
            # Update submission
            print("Updating submission file with aggregated predictions...")
            make_submission(aggregated_predictions, all_task_keys_loaded, SUBMISSION_PATH)
            
            # Apply confidence filtering
            if active_task_keys:
                active_task_keys = apply_confidence_filter(
                    aggregated_predictions, active_task_keys, current_model_settings
                )
            
            # Report timing
            run_duration = time.time() - run_start_time
            total_elapsed_time = time.time() - start_time
            print(f"\nRun {run_num+1} for model '{model_basename}' completed in {run_duration:.1f}s.")
            print(f"Total elapsed time: {total_elapsed_time:.1f}s. Active tasks remaining: {len(active_task_keys)}.")

    # Final submission
    print("\n" + "="*70)
    print("ALL MODEL PROCESSING COMPLETE")
    print("="*70)
    final_total_time = time.time() - start_time
    print(f"Total execution time: {final_total_time:.1f}s.")
    print(f"Number of active tasks remaining at end: {len(active_task_keys)}.")
    print(f"Generating final submission file at: {SUBMISSION_PATH}")
    
    make_submission(aggregated_predictions, all_task_keys_loaded, SUBMISSION_PATH)
    print("Submission generation process finished.")
    
    # Print final post-processing statistics
    print(f"\n--- Final Post-processing Stats (All Runs) ---")
    print(f"Total raw model outputs processed: {total_raw_model_outputs_all_runs}")
    if total_raw_model_outputs_all_runs > 0:
        parse_perc = (total_successfully_parsed_initial_all_runs / total_raw_model_outputs_all_runs * 100)
        print(f"Successfully parsed by output_to_grid: {total_successfully_parsed_initial_all_runs} ({parse_perc:.2f}%)")
    else:
        print(f"Successfully parsed by output_to_grid: {total_successfully_parsed_initial_all_runs}")

    if total_successfully_parsed_initial_all_runs > 0:
        decode_perc_of_parsed = (total_successfully_decoded_final_all_runs / total_successfully_parsed_initial_all_runs * 100)
        print(f"Successfully decoded & validated (of parsed): {total_successfully_decoded_final_all_runs} ({decode_perc_of_parsed:.2f}%)")
    else:
        print(f"Successfully decoded & validated (of parsed): {total_successfully_decoded_final_all_runs}")
        
    if total_raw_model_outputs_all_runs > 0:
        decode_perc_of_total = (total_successfully_decoded_final_all_runs / total_raw_model_outputs_all_runs * 100)
        print(f"Successfully decoded & validated (of total raw): {total_successfully_decoded_final_all_runs} ({decode_perc_of_total:.2f}%)")
    else:
        print(f"Successfully decoded & validated (of total raw): {total_successfully_decoded_final_all_runs}")
    
    # Score the results if solutions are available
    score_if_solutions_available(SUBMISSION_PATH, DATA_PATH, all_task_keys_loaded)

if __name__ == "__main__":
    main()