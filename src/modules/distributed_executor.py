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
from typing import Dict, List
import json
from .config import (START_TIME, TOTAL_TIME, BUFFER_TIME, TRAIN_DATA_DISK_PATH)
from . import config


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
                                timeout=subprocess_timeout, check=True)
        
        print("TPU training completed successfully!")
        
    except subprocess.TimeoutExpired:
        print(f"TPU training subprocess timed out after {subprocess_timeout}s. Terminating.")
        raise RuntimeError(f"TPU training timed out after {subprocess_timeout}s.")
    except subprocess.CalledProcessError as e:
        print(f"TPU training failed with return code {e.returncode}.")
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
        raise RuntimeError("No CUDA GPUs available for distributed training.")
    
    print(f"Launching distributed training for {os.path.basename(model_path)} on {world_size} GPU(s)...")
    
    elapsed_time = time.time() - START_TIME
    subprocess_timeout = max(300, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)
    train_args['timeout'] = int(max(240, subprocess_timeout - 120))

    # Save dataset to disk
    if os.path.exists(TRAIN_DATA_DISK_PATH):
        try:
            shutil.rmtree(TRAIN_DATA_DISK_PATH)
        except OSError as e:
            print(f"Warning: Could not remove existing dataset path {TRAIN_DATA_DISK_PATH}: {e}", file=sys.stderr)
    dataset.save_to_disk(TRAIN_DATA_DISK_PATH)
    
    # Prepare output directory
    if os.path.exists(reload_path):
        try:
            shutil.rmtree(reload_path)
        except OSError as e:
            print(f"Warning: Could not remove existing reload path {reload_path}: {e}", file=sys.stderr)
    os.makedirs(reload_path, exist_ok=True)
    
    # Construct accelerate command with static training worker
    # Use local path for training worker
    current_dir = os.path.dirname(os.path.abspath(__file__))
    training_script = os.path.join(current_dir, "training_worker.py")
    
    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_processes", str(world_size),
        "--num_machines", "1",
        "--machine_rank", "0",
    ]
    
    # Add mixed precision
    if train_args.get('use_mixed_precision'):
        if torch.cuda.is_bf16_supported():
            cmd.extend(["--mixed_precision", "bf16"])
        else:
            cmd.extend(["--mixed_precision", "fp16"])
    else:
        cmd.extend(["--mixed_precision", "no"])
    
    cmd.append(training_script)
    
    # Add script arguments
    cmd.extend(["--model_path", model_path])
    cmd.extend(["--dataset_path", TRAIN_DATA_DISK_PATH])
    cmd.extend(["--output_dir", reload_path])
    
    # Convert train_args to command line flags
    for arg_key, arg_value in train_args.items():
        if arg_key in ['use_gradient_checkpointing', 'use_mixed_precision']:
            if arg_value:
                cmd.append(f"--{arg_key}")
        elif arg_key in ['timeout', 'num_train_epochs', 'per_device_train_batch_size', 
                        'per_device_eval_batch_size', 'gradient_accumulation_steps',
                        'learning_rate', 'weight_decay', 'warmup_ratio', 'save_steps',
                        'eval_steps', 'logging_steps', 'max_input_length', 'max_target_length']:
            if arg_value is not None:
                cmd.extend([f"--{arg_key}", str(arg_value)])
            
    # Execute command
    print(f"Executing training command: {' '.join(cmd)}")
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        
        # Run with real-time output
        process = subprocess.run(cmd, text=True, cwd='/kaggle/working', env=env_vars,
                                timeout=subprocess_timeout, check=True)
            
    except subprocess.TimeoutExpired:
        print(f"Training subprocess timed out after {subprocess_timeout}s. Terminating.")
        raise RuntimeError(f"Distributed training timed out after {subprocess_timeout}s.")
    except subprocess.CalledProcessError as e:
        print(f"Distributed training failed with return code {e.returncode}.")
        raise RuntimeError(f"Distributed training failed. Command: {' '.join(e.cmd)}") from e
    finally:
        # Cleanup
        if os.path.exists(TRAIN_DATA_DISK_PATH):
            try:
                shutil.rmtree(TRAIN_DATA_DISK_PATH)
            except OSError as e:
                print(f"Warning: Failed to remove temp dataset {TRAIN_DATA_DISK_PATH}: {e}", file=sys.stderr)

def predict_distributed(model_path: str, infer_data: Dict, keys: List[str], 
                       settings: Dict) -> Dict[str, List]:
    """Launches distributed inference across GPUs or TPUs."""
    if config.USE_TPU:
        return predict_distributed_tpu(model_path, infer_data, keys, settings)
    else:
        return predict_distributed_gpu(model_path, infer_data, keys, settings)


def predict_distributed_tpu(model_path: str, infer_data: Dict, keys: List[str], 
                           settings: Dict) -> Dict[str, List]:
    """Launches TPU inference using JAX/Flax."""
    print(f"Launching TPU inference for model: {os.path.basename(model_path)}...")
    print(f"Total tasks to process: {len(keys)}")
    
    elapsed_time = time.time() - START_TIME
    remaining_script_time = max(120, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)
    
    # Convert inference data to CSV format required by flax_tpu_inference
    import pandas as pd
    from .grid_utils import makeprompt
    
    # Create temporary CSV file for TPU inference
    temp_csv_path = "/kaggle/working/tpu_inference_input.csv"
    temp_output_path = "/kaggle/working/tpu_inference_output.csv"
    
    try:
        # Convert inference data to list of prompts
        inference_prompts = []
        task_key_mapping = []  # Keep track of which prompt belongs to which task
        decoder_mapping = []   # Keep track of decoder for each prompt
        
        for key in keys:
            if key in infer_data:
                data = infer_data[key]
                tasks = data.get('tasks', [])
                decoders = data.get('decs', [])
                
                for i, task in enumerate(tasks):
                    prompt = makeprompt(task)
                    inference_prompts.append(prompt)
                    task_key_mapping.append(key)
                    # Get corresponding decoder, or default empty list if not enough decoders
                    decoder = decoders[i] if i < len(decoders) else []
                    decoder_mapping.append(str(decoder))  # Convert to string for CSV
        
        # Create DataFrame for CSV
        df = pd.DataFrame({
            'prompt': inference_prompts,
            'task_key': task_key_mapping,  # Include task key for mapping results back
            'decoder': decoder_mapping     # Include decoder for reversal step
        })
        
        # Save as CSV
        df.to_csv(temp_csv_path, index=False)
        print(f"Converted {len(inference_prompts)} inference prompts to CSV format: {temp_csv_path}")
        
        if len(inference_prompts) == 0:
            print("No inference prompts generated. Returning empty results.")
            return {key: [] for key in keys}
        
    except Exception as e:
        print(f"Failed to convert inference data to CSV: {e}", file=sys.stderr)
        raise RuntimeError(f"Inference data conversion failed: {e}") from e
    
    # Use local path for flax inference script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    inference_script = os.path.join(current_dir, "flax_tpu_inference.py")
    
    cmd = [
        sys.executable, inference_script,
        "--model_path", model_path,
        "--input_file", temp_csv_path,
        "--output_file", temp_output_path,
        "--batch_size", str(settings.get('eval_batch_size', 32)),
        "--num_generations", str(settings.get('num_return_sequences', 2)),
        "--num_beams", str(settings.get('num_beams', 2)),
        "--temperature", str(settings.get('temperature', 0.1)),
        "--max_input_length", str(settings.get('max_input_length', 3000)),
        "--max_output_length", str(settings.get('max_generation_length', 600)),
        # since we remove first 4 downstream, we need to leave them at this point
        "--grid_starting_index", str(settings.get('grid_starting_index', 0)),
    ]
    
    # Execute command
    print(f"Executing TPU inference command: {' '.join(cmd)}")
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        
        process = subprocess.run(cmd, text=True, cwd='/kaggle/working', env=env_vars,
                                timeout=remaining_script_time, check=True)
        
        # Load and process results
        try:
            results_df = pd.read_csv(temp_output_path)
            
            # Group predictions by task_key
            aggregated_results = {key: [] for key in keys}
            
            if 'task_key' in results_df.columns:
                # Get prediction columns (predictions1, predictions2, etc.)
                pred_columns = [col for col in results_df.columns if col.startswith('predictions')]
                
                for _, row in results_df.iterrows():
                    task_key = row['task_key']
                    if task_key in aggregated_results:
                        # Collect all non-empty predictions for this row
                        predictions = []
                        for col in pred_columns:
                            pred_text = str(row[col]).strip()
                            if pred_text and pred_text != 'nan':
                                # Parse the prediction text into grid format
                                try:
                                    from .grid_utils import output_to_grid
                                    print(f"Processing prediction: {pred_text}")
                                    grid = output_to_grid(pred_text)
                                    if grid is not None:
                                        predictions.append(grid)
                                except Exception as parse_e:
                                    print(f"Failed to parse prediction '{pred_text}': {parse_e}")
                        
                        aggregated_results[task_key].extend(predictions)
            
            # Ensure all keys have entries
            for key_item in keys:
                if key_item not in aggregated_results:
                    aggregated_results[key_item] = []
            
            total_predictions = sum(len(preds) for preds in aggregated_results.values())
            print(f"TPU inference complete. Total predictions: {total_predictions} across {len(keys)} tasks")
            return aggregated_results
            
        except Exception as e:
            print(f"Failed to process TPU inference results: {e}", file=sys.stderr)
            # Return empty results rather than failing completely
            return {key: [] for key in keys}
            
    except subprocess.TimeoutExpired:
        print(f"TPU inference subprocess timed out after {remaining_script_time}s. Terminating.")
        raise RuntimeError(f"TPU inference timed out after {remaining_script_time}s.")
    except subprocess.CalledProcessError as e:
        print(f"TPU inference failed with return code {e.returncode}.")
        raise RuntimeError(f"TPU inference failed. Command: {' '.join(e.cmd)}") from e
    # finally:
    #     # Cleanup
    #     for temp_file in [temp_csv_path, temp_output_path]:
    #         if os.path.exists(temp_file):
    #             try:
    #                 os.remove(temp_file)
    #             except OSError as e:
    #                 print(f"Warning: Failed to remove temp file {temp_file}: {e}", file=sys.stderr)


def predict_distributed_gpu(model_path: str, infer_data: Dict, keys: List[str], 
                           settings: Dict) -> Dict[str, List]:
    """Launches distributed inference across GPUs."""
    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("No CUDA GPUs available for distributed inference.")
    
    print(f"Launching {world_size} inference worker(s) for model: {os.path.basename(model_path)}...")
    print(f"Total tasks to process: {len(keys)}")
    
    elapsed_time = time.time() - START_TIME
    remaining_script_time = max(120, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)
    settings['timeout'] = int(remaining_script_time)
    
    # Distribute keys among workers
    keys_for_each_rank = [[] for _ in range(world_size)]
    for i, key_item in enumerate(keys):
        keys_for_each_rank[i % world_size].append(key_item)
    
    # Show task distribution
    for rank_idx in range(world_size):
        print(f"  Rank {rank_idx}: {len(keys_for_each_rank[rank_idx])} tasks")
    
    # Create data subsets for each worker
    data_subsets_for_spawn = {}
    for rank_id in range(world_size):
        subset_for_this_rank = {}
        for task_key_assigned in keys_for_each_rank[rank_id]:
            if task_key_assigned in infer_data:
                subset_for_this_rank[task_key_assigned] = infer_data[task_key_assigned]
        data_subsets_for_spawn[rank_id] = subset_for_this_rank
        
        # Debug: Show what data gets assigned to each worker
        total_tasks_for_rank = sum(len(data.get('tasks', [])) for data in subset_for_this_rank.values())
        total_decoders_for_rank = sum(len(data.get('decs', [])) for data in subset_for_this_rank.values())
        print(f"[DEBUG] Rank {rank_id} data prepared: {len(subset_for_this_rank)} keys, {total_tasks_for_rank} tasks, {total_decoders_for_rank} decoders")
        
    try:
        from . import inference_worker
        
        with mp.Manager() as manager:
            shared_return_dict = manager.dict()
            
            print("Starting distributed inference...")
            mp.spawn(
                inference_worker.predict_worker,
                args=(world_size, data_subsets_for_spawn, model_path, settings, shared_return_dict),
                nprocs=world_size,
                join=True,
                daemon=False
            )
            print("Distributed inference completed. Collecting results...")
            
            # Collect results
            aggregated_results = {}
            total_results_collected = 0
            for rank_id in range(world_size):
                rank_specific_results = shared_return_dict.get(rank_id, {}) 
                if isinstance(rank_specific_results, dict):
                    aggregated_results.update(rank_specific_results)
                    total_results_collected += len(rank_specific_results)
                    print(f"  Collected {len(rank_specific_results)} results from rank {rank_id}")
            
            # Ensure all keys have entries
            for key_item in keys:
                if key_item not in aggregated_results:
                    aggregated_results[key_item] = []
            
            print(f"Inference complete. Total results: {total_results_collected}/{len(keys)} tasks")
            return aggregated_results
            
    except ImportError as e_import:
        raise RuntimeError(f"Failed to import inference_worker module: {e_import}") from e_import
    except Exception as e_spawn:
        raise RuntimeError(f"Error during distributed inference execution: {e_spawn}") from e_spawn