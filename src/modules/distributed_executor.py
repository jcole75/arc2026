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
from .config import (START_TIME, TOTAL_TIME, BUFFER_TIME, TRAIN_DATA_DISK_PATH)


def train_distributed(model_path: str, dataset: Dataset, reload_path: str, 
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