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
    
    # Create JSON config for flax_trainer
    config = {
        "model_args": {
            "model_name_or_path": model_path,
            "cache_dir": None,
            "use_fast_tokenizer": True,
            "model_revision": "main",
            "use_auth_token": False
        },
        "data_args": {
            "dataset_path": TRAIN_DATA_DISK_PATH,
            "max_source_length": train_args.get('max_input_length', 2200),
            "max_target_length": train_args.get('max_target_length', 600),
            "val_max_target_length": train_args.get('max_target_length', 600),
            "preprocessing_num_workers": 4,
            "overwrite_cache": False
        },
        "training_args": {
            "output_dir": reload_path,
            "num_train_epochs": train_args.get('num_train_epochs', 1),
            "per_device_train_batch_size": train_args.get('per_device_train_batch_size', 8),
            "per_device_eval_batch_size": train_args.get('per_device_eval_batch_size', 8),
            "learning_rate": train_args.get('learning_rate', 3e-5),
            "weight_decay": train_args.get('weight_decay', 0.0),
            "warmup_ratio": train_args.get('warmup_ratio', 0.1),
            "logging_steps": train_args.get('logging_steps', 10),
            "save_steps": train_args.get('save_steps', 500),
            "eval_steps": train_args.get('eval_steps', 500),
            "seed": 42
        }
    }
    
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
            
    except subprocess.TimeoutExpired:
        print(f"TPU training subprocess timed out after {subprocess_timeout}s. Terminating.")
        raise RuntimeError(f"TPU training timed out after {subprocess_timeout}s.")
    except subprocess.CalledProcessError as e:
        print(f"TPU training failed with return code {e.returncode}.")
        raise RuntimeError(f"TPU training failed. Command: {' '.join(e.cmd)}") from e
    finally:
        # Cleanup
        if os.path.exists(TRAIN_DATA_DISK_PATH):
            try:
                shutil.rmtree(TRAIN_DATA_DISK_PATH)
            except OSError as e:
                print(f"Warning: Failed to remove temp dataset {TRAIN_DATA_DISK_PATH}: {e}", file=sys.stderr)
        if os.path.exists(config_path):
            try:
                os.remove(config_path)
            except OSError as e:
                print(f"Warning: Failed to remove temp config {config_path}: {e}", file=sys.stderr)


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
    
    # Create temporary input file for TPU inference
    temp_input_path = "/kaggle/working/tpu_inference_input.json"
    temp_output_path = "/kaggle/working/tpu_inference_output.json"
    
    # Convert inference data to format expected by flax_tpu_inference
    inference_input = {}
    for key in keys:
        if key in infer_data:
            inference_input[key] = infer_data[key]
    
    with open(temp_input_path, 'w') as f:
        json.dump(inference_input, f)
    
    # Use local path for flax inference script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    inference_script = os.path.join(current_dir, "flax_tpu_inference.py")
    
    cmd = [
        sys.executable, inference_script,
        "--model_path", model_path,
        "--input_file", temp_input_path,
        "--output_file", temp_output_path,
        "--batch_size", str(settings.get('eval_batch_size', 32)),
        "--num_generations", str(settings.get('num_return_sequences', 2)),
        "--max_length", str(settings.get('max_generation_length', 600)),
        "--num_beams", str(settings.get('num_beams', 2)),
        "--temperature", str(settings.get('temperature', 0.1)),
        "--top_p", str(settings.get('top_p', 0.95)),
        "--top_k", str(settings.get('top_k', 50))
    ]
    
    # Execute command
    print(f"Executing TPU inference command: {' '.join(cmd)}")
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        
        process = subprocess.run(cmd, text=True, cwd='/kaggle/working', env=env_vars,
                                timeout=remaining_script_time, check=True)
        
        # Load results
        with open(temp_output_path, 'r') as f:
            results = json.load(f)
        
        # Ensure all keys have entries
        aggregated_results = {}
        for key_item in keys:
            aggregated_results[key_item] = results.get(key_item, [])
        
        print(f"TPU inference complete. Total results: {len(results)}/{len(keys)} tasks")
        return aggregated_results
            
    except subprocess.TimeoutExpired:
        print(f"TPU inference subprocess timed out after {remaining_script_time}s. Terminating.")
        raise RuntimeError(f"TPU inference timed out after {remaining_script_time}s.")
    except subprocess.CalledProcessError as e:
        print(f"TPU inference failed with return code {e.returncode}.")
        raise RuntimeError(f"TPU inference failed. Command: {' '.join(e.cmd)}") from e
    finally:
        # Cleanup
        for temp_file in [temp_input_path, temp_output_path]:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError as e:
                    print(f"Warning: Failed to remove temp file {temp_file}: {e}", file=sys.stderr)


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