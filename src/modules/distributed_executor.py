"""
Distributed execution module for ARC Prize 2025 solution
Handles distributed training and inference
"""

import os
import sys
import subprocess
import shutil
import time
import torch
import torch.multiprocessing as mp
from datasets import Dataset
from typing import Dict, List, Any
import json
import pandas as pd # For TPU CSV processing
import ast # For parsing decoder string from CSV

from .config import (START_TIME, TOTAL_TIME, BUFFER_TIME, TRAIN_DATA_DISK_PATH)
from . import config
from .grid_utils import makeprompt # For TPU input prep
import traceback

def train_distributed(model_path: str, dataset: Dataset, reload_path: str, 
                     train_args: Dict) -> None:
    """Launches distributed training using accelerate or JAX/Flax TPU."""
    if config.USE_TPU:
        return train_distributed_tpu(model_path, dataset, reload_path, train_args)
    else:
        return train_distributed_gpu(model_path, dataset, reload_path, train_args)


def train_distributed_tpu(model_path: str, dataset: Dataset, reload_path: str, 
                         train_args: Dict) -> None:
    """Launches TPU training using JAX/Flax."""
    print(f"Launching TPU training for {os.path.basename(model_path)}...")
    
    elapsed_time = time.time() - START_TIME
    subprocess_timeout = max(300, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)
    
    # Convert HuggingFace dataset to CSV format required by flax_trainer
    import pandas as pd
    
    # Create temporary CSV file path
    train_csv_path = os.path.join('/kaggle/working', 'tpu_train_data.csv')
    
    try:
        # Convert dataset to pandas DataFrame
        df = dataset.to_pandas()
        
        # Ensure we have the required columns for flax_trainer
        if 'prompt' not in df.columns or 'correct_answer' not in df.columns:
            print(f"Dataset columns: {list(df.columns)}")
            raise ValueError("Dataset must have 'prompt' and 'correct_answer' columns for TPU training")
        
        # Save as CSV
        df[['prompt', 'correct_answer']].to_csv(train_csv_path, index=False)
        print(f"Converted {len(df)} training examples to CSV format: {train_csv_path}")
        
    except Exception as e:
        print(f"Failed to convert dataset to CSV: {e}", file=sys.stderr)
        raise RuntimeError(f"Dataset conversion failed: {e}") from e
    
    # Prepare output directory
    if os.path.exists(reload_path):
        try:
            shutil.rmtree(reload_path)
        except OSError as e:
            print(f"Warning: Could not remove existing reload path {reload_path}: {e}", file=sys.stderr)
    os.makedirs(reload_path, exist_ok=True)
    
    # Debug: Print train_args to see what's being passed
    print(f"[DEBUG] TPU train_args received:")
    for key, value in train_args.items():
        print(f"  {key}: {value}")
    
    # Create JSON config for flax_trainer.py
    config = {
        "model_args": {
            "model_name_or_path": model_path,
            "config_name": model_path,
            "tokenizer_name": model_path,
            "cache_dir": None,
            "dtype": "bfloat16" if train_args.get('use_bf16', False) else "float32",
        },
        "data_args": {
            "train_file": train_csv_path,
            "max_source_length": train_args.get('max_input_length', 2200),
            "max_target_length": train_args.get('max_target_length', 600),
            "preprocessing_num_workers": None,
            "overwrite_cache": False,
        },
        "training_args": {
            "output_dir": reload_path,
            "per_device_train_batch_size": train_args.get('per_device_train_batch_size', 8),
            "gradient_accumulation_steps": 1,
            "learning_rate": train_args.get('learning_rate', 3e-5),
            "weight_decay": train_args.get('weight_decay', 0.0),
            "num_train_epochs": train_args.get('num_train_epochs', 1),
            "warmup_steps": int(train_args.get('warmup_ratio', 0.1) * len(dataset)),
            "logging_steps": train_args.get('logging_steps', 10),
            "save_steps": train_args.get('save_steps', 500),
            "gradient_checkpointing": train_args.get('use_gradient_checkpointing', False),
            "filter_datasets_for_max_tokens": True,
            "shuffle_training_data": True,
        }
    }
    
    print(f"[DEBUG] Generated TPU config:")
    print(f"  dtype: {config['model_args']['dtype']}")
    print(f"  batch_size: {config['training_args']['per_device_train_batch_size']}")
    print(f"  gradient_checkpointing: {config['training_args']['gradient_checkpointing']}")
    
    # Save config to temporary file
    config_path = os.path.join(reload_path, "flax_config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Use local path for flax training script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    training_script = os.path.join(current_dir, "flax_trainer.py")
    
    cmd = [sys.executable, training_script, config_path]
    
    # Execute command
    print(f"Executing TPU training command: {' '.join(cmd)}")
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        
        process = subprocess.run(cmd, text=True, cwd='/kaggle/working', env=env_vars,
                                timeout=subprocess_timeout, check=True, capture_output=True)
        print("TPU training script stdout:\n", process.stdout)
        if process.stderr:
            print("TPU training script stderr:\n", process.stderr)
        
        print("TPU training completed successfully!")
        
    except subprocess.TimeoutExpired:
        print(f"TPU training subprocess timed out after {subprocess_timeout}s. Terminating.")
        raise RuntimeError(f"TPU training timed out after {subprocess_timeout}s.")
    except subprocess.CalledProcessError as e:
        print(f"TPU training failed with return code {e.returncode}.")
        print(f"Command: {' '.join(e.cmd)}")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
        raise RuntimeError(f"TPU training failed. Command: {' '.join(e.cmd)}") from e
    finally:
        # Cleanup files
        for temp_file in [train_csv_path, config_path]:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError as e:
                    print(f"Warning: Failed to remove temp file {temp_file}: {e}", file=sys.stderr)


def train_distributed_gpu(model_path: str, dataset: Dataset, reload_path: str,
                         train_args: Dict) -> None:
    """Launches distributed training using accelerate."""
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("Warning: No CUDA GPUs detected by torch.cuda.device_count(). Training might fail or run on CPU.")

    num_processes_to_launch = train_args.get("num_processes", world_size if world_size > 0 else 1)

    print(f"Launching distributed training for {os.path.basename(model_path)} on {num_processes_to_launch} process(es)...")

    elapsed_time = time.time() - START_TIME
    subprocess_timeout_seconds = max(300, TOTAL_TIME - elapsed_time - BUFFER_TIME - 120)
    train_args['timeout'] = int(max(240, subprocess_timeout_seconds - 60))

    if os.path.exists(TRAIN_DATA_DISK_PATH):
        try:
            shutil.rmtree(TRAIN_DATA_DISK_PATH)
        except OSError as e:
            print(f"Warning: Could not remove existing dataset path {TRAIN_DATA_DISK_PATH}: {e}", file=sys.stderr)
    dataset.save_to_disk(TRAIN_DATA_DISK_PATH)

    if os.path.exists(reload_path):
        try:
            shutil.rmtree(reload_path)
        except OSError as e:
            print(f"Warning: Could not remove existing reload path {reload_path}: {e}", file=sys.stderr)
    os.makedirs(reload_path, exist_ok=True)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    training_script = os.path.join(current_dir, "training_worker.py")

    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_processes", str(num_processes_to_launch),
        "--num_machines", "1",
        "--machine_rank", "0",
    ]

    mixed_precision_setting = "no"
    if train_args.get('use_mixed_precision'):
        if train_args.get('use_bf16') and torch.cuda.is_bf16_supported():
            mixed_precision_setting = "bf16"
        elif torch.cuda.is_bf16_supported():
            mixed_precision_setting = "bf16"
            if not train_args.get('use_bf16'):
                 print("Note: --use_mixed_precision is True and bfloat16 is supported, using 'bf16'. Explicitly pass --use_bf16 to confirm or --use_fp16 for float16.")
        else:
            mixed_precision_setting = "fp16"
    cmd.extend(["--mixed_precision", mixed_precision_setting])

    cmd.append(training_script)

    cmd.extend(["--model_path", model_path])
    cmd.extend(["--train_data_path", TRAIN_DATA_DISK_PATH])
    cmd.extend(["--reload_path", reload_path])

    for arg_key, arg_value in train_args.items():
        if arg_key in ['use_gradient_checkpointing', 'use_mixed_precision', 'use_bf16', 'use_fp16', 'use_torch_compile', 'tokenizer_dropout_enabled']:
            if arg_value:
                cmd.append(f"--{arg_key}")
        elif arg_key in ['timeout', 'num_train_epochs', 'per_device_train_batch_size',
                        'per_device_eval_batch_size', 'gradient_accumulation_steps',
                        'learning_rate', 'weight_decay', 'warmup_ratio', 'save_steps',
                        'eval_steps', 'logging_steps', 'max_input_length', 'max_target_length',
                        'dataloader_num_workers', 'seed', 'tokenizer_dropout_rate']:
            if arg_value is not None:
                cmd.extend([f"--{arg_key}", str(arg_value)])
        elif arg_key == 'trainable_layer_patterns' and arg_value is not None:
            for pattern in arg_value:
                cmd.extend([f"--trainable_layer_patterns", pattern])

    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["NCCL_DEBUG"] = "INFO" 
        env_vars["PYTHONUNBUFFERED"] = "1"
        env_vars["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL" # Enable detailed DDP debugging

        print(f"Executing training command (with subprocess.run): {' '.join(cmd)}", flush=True)
        print(f"Environment for subprocess will include: TORCH_DISTRIBUTED_DEBUG={env_vars['TORCH_DISTRIBUTED_DEBUG']}", flush=True)

        completed_process = subprocess.run(
            cmd,
            text=True,
            cwd=os.getcwd(),
            env=env_vars,
            timeout=subprocess_timeout_seconds,
            capture_output=True
        )

        if completed_process.stdout:
            print(f"--- Training Worker STDOUT ---\n{completed_process.stdout}\n------------------------------", flush=True)
        if completed_process.stderr:
            print(f"--- Training Worker STDERR ---\n{completed_process.stderr}\n------------------------------", flush=True)

        if completed_process.returncode != 0:
            raise subprocess.CalledProcessError(
                completed_process.returncode,
                completed_process.args,
                output=completed_process.stdout,
                stderr=completed_process.stderr
            )

        print("Training process completed successfully via subprocess.run.", flush=True)

    except subprocess.TimeoutExpired as e_timeout:
        print(f"Distributed training subprocess timed out after {e_timeout.timeout}s.")
        if e_timeout.stdout:
            print(f"--- Training Worker STDOUT (Timeout) ---\n{e_timeout.stdout.decode(errors='ignore') if isinstance(e_timeout.stdout, bytes) else e_timeout.stdout}\n------------------------------", flush=True)
        if e_timeout.stderr:
            print(f"--- Training Worker STDERR (Timeout) ---\n{e_timeout.stderr.decode(errors='ignore') if isinstance(e_timeout.stderr, bytes) else e_timeout.stderr}\n------------------------------", flush=True)
        raise RuntimeError(f"Distributed training timed out after {e_timeout.timeout}s.") from e_timeout

    except subprocess.CalledProcessError as e:
        print(f"Distributed training failed with return code {e.returncode}.")
        print(f"Command: {' '.join(e.cmd)}")
        raise RuntimeError(f"Distributed training failed. Command: {' '.join(e.cmd)}") from e

    except Exception as e_generic:
        print(f"An unexpected error occurred in train_distributed_gpu: {e_generic}")
        traceback.print_exc(file=sys.stderr)
        raise RuntimeError(f"Unexpected error during distributed training setup/execution: {e_generic}") from e_generic

    finally:
        if os.path.exists(TRAIN_DATA_DISK_PATH):
            try:
                shutil.rmtree(TRAIN_DATA_DISK_PATH)
            except OSError as e:
                print(f"Warning: Failed to remove temp dataset {TRAIN_DATA_DISK_PATH}: {e}", file=sys.stderr)

def predict_distributed(model_path: str, infer_data: Dict, keys: List[str], 
                       settings: Dict) -> Dict[str, List[Dict[str, Any]]]: # Return type updated
    """Launches distributed inference across GPUs or TPUs."""
    if config.USE_TPU:
        return predict_distributed_tpu(model_path, infer_data, keys, settings)
    else:
        return predict_distributed_gpu(model_path, infer_data, keys, settings)


def predict_distributed_tpu(model_path: str, infer_data: Dict, keys: List[str], 
                           settings: Dict) -> Dict[str, List[Dict[str, Any]]]:
    """Launches TPU inference using JAX/Flax."""
    print(f"Launching TPU inference for model: {os.path.basename(model_path)}...")
    print(f"Total original task keys to process: {len(keys)}")
    
    elapsed_time = time.time() - START_TIME
    remaining_script_time = max(120, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)
    
    temp_csv_path = "/kaggle/working/tpu_inference_input.csv"
    temp_output_path = "/kaggle/working/tpu_inference_output.csv"
    
    try:
        inference_prompts_data = [] # List of dicts for DataFrame
        
        for key in keys: # Iterate over original task keys
            if key in infer_data:
                data_for_one_original_task = infer_data[key] # {'tasks': [aug_task1,...], 'decs': [dec1,...]}
                augmented_tasks_list = data_for_one_original_task.get('tasks', [])
                decoders_list = data_for_one_original_task.get('decs', [])
                
                for i, aug_task_dict in enumerate(augmented_tasks_list):
                    prompt = makeprompt(aug_task_dict)
                    decoder_desc_for_aug = decoders_list[i] if i < len(decoders_list) else {}
                    inference_prompts_data.append({
                        'prompt': prompt,
                        'task_key': key, # Original task key
                        'decoder': str(decoder_desc_for_aug) # Store decoder as string
                    })
        
        if not inference_prompts_data:
            print("No valid inference prompts generated for TPU. Returning empty results.")
            return {key: [] for key in keys}

        df_input = pd.DataFrame(inference_prompts_data)
        df_input.to_csv(temp_csv_path, index=False)
        print(f"Converted {len(df_input)} augmented inference items to CSV for TPU: {temp_csv_path}")
        
    except Exception as e:
        print(f"Failed to convert inference data to CSV for TPU: {e}", file=sys.stderr)
        raise RuntimeError(f"TPU Inference data conversion failed: {e}") from e
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    inference_script = os.path.join(current_dir, "flax_tpu_inference.py")
    
    cmd = [
        sys.executable, inference_script,
        "--model_path", model_path,
        "--input_file", temp_csv_path,
        "--output_file", temp_output_path,
        "--batch_size", str(settings.get('eval_batch_size', 32)), # Per-device batch size
        "--num_generations", str(settings.get('num_return_sequences', 2)),
        "--num_beams", str(settings.get('num_beams', 2)),
        "--temperature", str(settings.get('temperature', 0.1)),
        "--max_input_length", str(settings.get('max_input_length', 3000)),
        "--max_output_length", str(settings.get('max_generation_length', 600)),
        "--grid_starting_index", str(settings.get('grid_starting_index', 4)), # Model-specific text trimming
    ]
    
    print(f"Executing TPU inference command: {' '.join(cmd)}")
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1" # Often good for performance with JAX/XLA
        
        process = subprocess.run(cmd, text=True, cwd='/kaggle/working', env=env_vars,
                                timeout=remaining_script_time, check=True, capture_output=True)
        print("TPU inference script stdout:\n", process.stdout)
        if process.stderr:
            print("TPU inference script stderr:\n", process.stderr)

        # Load and process results from temp_output_path
        # Expected CSV columns: task_key, decoder, raw_prediction_text_1, raw_prediction_text_2, ...
        results_df = pd.read_csv(temp_output_path)
            
        aggregated_results_complex = {key: [] for key in keys} # task_key -> list_of_aug_results
        
        if 'task_key' in results_df.columns and 'decoder' in results_df.columns:
            pred_text_columns = [col for col in results_df.columns if col.startswith('raw_prediction_text_')]
                
            for _, row in results_df.iterrows():
                original_task_key = row['task_key']
                decoder_str = row['decoder']
                
                try:
                    decoder_desc = ast.literal_eval(decoder_str) if decoder_str and decoder_str not in ['[]', '{}'] else {}
                    if not isinstance(decoder_desc, dict): decoder_desc = {}
                except (ValueError, SyntaxError) as e_ast:
                    print(f"Warning: Failed to parse decoder string '{decoder_str}': {e_ast}. Using empty decoder.")
                    decoder_desc = {}

                raw_texts_for_this_aug = []
                for col in pred_text_columns:
                    text_val = str(row.get(col, "")).strip()
                    if text_val and text_val.lower() != 'nan':
                        raw_texts_for_this_aug.append(text_val)
                
                if original_task_key in aggregated_results_complex: # Should always be true due to pre-initialization
                    aggregated_results_complex[original_task_key].append({
                        'texts': raw_texts_for_this_aug,
                        'decoder': decoder_desc
                    })
            
        total_aug_results = sum(len(augs) for augs in aggregated_results_complex.values())
        print(f"TPU inference post-processing complete. Total augmented results: {total_aug_results} across {len(keys)} original tasks")
        return aggregated_results_complex
            
    except subprocess.TimeoutExpired:
        print(f"TPU inference subprocess timed out after {remaining_script_time}s. Terminating.")
        raise RuntimeError(f"TPU inference timed out after {remaining_script_time}s.")
    except subprocess.CalledProcessError as e:
        print(f"TPU inference script failed with return code {e.returncode}.")
        print(f"Command: {' '.join(e.cmd)}")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
        raise RuntimeError(f"TPU inference script failed.") from e
    except FileNotFoundError:
        print(f"TPU inference output file not found: {temp_output_path}. Assuming empty results.")
        return {key: [] for key in keys}
    except Exception as e_proc:
        print(f"Failed to process TPU inference results: {e_proc}", file=sys.stderr)
        return {key: [] for key in keys}
    finally:
        for temp_file in [temp_csv_path, temp_output_path]:
            if os.path.exists(temp_file):
                try: os.remove(temp_file)
                except OSError as e_rm: print(f"Warning: Failed to remove temp file {temp_file}: {e_rm}", file=sys.stderr)


def predict_distributed_gpu(model_path: str, infer_data: Dict, keys: List[str], 
                           settings: Dict) -> Dict[str, List[Dict[str, Any]]]:
    """Launches distributed inference across GPUs."""
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("Warning: No CUDA GPUs available for distributed inference. Running on CPU (if model supports).")
        # This path might be slow or not work if CPU is not intended.
        # For now, let's assume it proceeds but user should be aware.
        # world_size = 1 # Effectively run on CPU if no GPUs
    
    # If no GPUs, should ideally not use mp.spawn with nprocs > 1 targeting CUDA devices.
    # However, the worker script's get_model already falls back to CPU.
    # For simplicity, if world_size is 0 from torch.cuda.device_count(), we might run a single process.
    # Let's stick to mp.spawn for now assuming it can handle device="cpu" if no CUDA.

    print(f"Launching {world_size if world_size > 0 else 1} GPU/CPU inference worker(s) for model: {os.path.basename(model_path)}...")
    print(f"Total original task keys to process: {len(keys)}")
    
    elapsed_time = time.time() - START_TIME
    remaining_script_time = max(120, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)
    # Ensure 'timeout' is in settings for the worker, if not, add a default
    settings['timeout'] = settings.get('timeout', int(remaining_script_time))

    
    # Distribute keys among workers (even if world_size is 0, implies 1 worker for CPU)
    num_workers_to_spawn = max(1, world_size) # Spawn at least one worker (for CPU if no GPUs)
    keys_for_each_rank = [[] for _ in range(num_workers_to_spawn)]
    for i, key_item in enumerate(keys):
        keys_for_each_rank[i % num_workers_to_spawn].append(key_item)
    
    for rank_idx in range(num_workers_to_spawn):
        print(f"  Rank {rank_idx} (Worker {rank_idx+1}/{num_workers_to_spawn}): {len(keys_for_each_rank[rank_idx])} tasks assigned")
    
    data_subsets_for_spawn = {} # rank_id -> data_for_this_rank
    for rank_id in range(num_workers_to_spawn):
        subset_for_this_rank = {} # task_key -> {'tasks': [...], 'decs': [...]}
        for task_key_assigned in keys_for_each_rank[rank_id]:
            if task_key_assigned in infer_data: # infer_data is the full set for all keys
                subset_for_this_rank[task_key_assigned] = infer_data[task_key_assigned]
        data_subsets_for_spawn[rank_id] = subset_for_this_rank
        
        # ... (debug print for data prepared for each rank)
        
    try:
        from . import inference_worker # This should be the updated worker
        
        with mp.Manager() as manager:
            # shared_return_dict stores: rank_id -> rank_results_dict
            # rank_results_dict stores: task_key -> list_of_aug_results
            # where aug_result is {'texts': [...], 'decoder': ...}
            shared_return_dict = manager.dict()
            
            print("Starting distributed GPU/CPU inference...")
            if num_workers_to_spawn > 0 :
                 mp.spawn(
                    inference_worker.predict_worker,
                    args=(num_workers_to_spawn, data_subsets_for_spawn, model_path, settings, shared_return_dict),
                    nprocs=num_workers_to_spawn,
                    join=True,
                    daemon=False # Important for processes that might create sub-processes or use CUDA
                )
            else: # Should not happen due to num_workers_to_spawn = max(1, ...)
                print("Warning: No workers to spawn.")


            print("Distributed GPU/CPU inference completed. Collecting results...")
            
            aggregated_results_complex = {} # task_key -> list_of_aug_results
            
            for rank_id_processed in range(num_workers_to_spawn): # Iterate over expected ranks
                rank_specific_output = shared_return_dict.get(rank_id_processed, {}) 
                if isinstance(rank_specific_output, dict):
                    for task_key, aug_results_list_from_worker in rank_specific_output.items():
                        if task_key not in aggregated_results_complex:
                            aggregated_results_complex[task_key] = []
                        if isinstance(aug_results_list_from_worker, list): # Ensure it's a list
                             aggregated_results_complex[task_key].extend(aug_results_list_from_worker)
                        else:
                            print(f"Warning: Expected list of aug results for task {task_key} from rank {rank_id_processed}, got {type(aug_results_list_from_worker)}")
                else:
                     print(f"Warning: Expected dict of results from rank {rank_id_processed}, got {type(rank_specific_output)}")

            # Ensure all original keys (from input `keys` list) have entries in the final result
            for key_item in keys:
                if key_item not in aggregated_results_complex:
                    aggregated_results_complex[key_item] = [] # Empty list of augmentations if no results found
            
            total_aug_results_count = sum(len(augs) for augs in aggregated_results_complex.values())
            print(f"GPU/CPU Inference aggregation complete. Total augmented results: {total_aug_results_count} across {len(aggregated_results_complex)} task keys.")
            return aggregated_results_complex
            
    except ImportError as e_import:
        raise RuntimeError(f"Failed to import inference_worker module: {e_import}") from e_import
    except Exception as e_spawn: # Catch errors from mp.spawn or during result aggregation
        print(f"Error during distributed GPU/CPU inference execution: {e_spawn}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        # Return empty structure on major error
        return {key_item: [] for key_item in keys}