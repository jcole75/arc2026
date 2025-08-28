### File: ./src/modules/distributed_executor.py ###
import os
import sys
import subprocess
import shutil
import time
from typing import Dict, List, Any
import json
import pandas as pd # For TPU CSV processing
import ast # For parsing decoder string from CSV

from .config import (START_TIME, TOTAL_TIME, BUFFER_TIME, TRAIN_DATA_DISK_PATH)
from . import config

# Conditional imports based on TPU setting to avoid JAX initialization conflicts
if not config.USE_TPU:
    try:
        import torch
        import torch.multiprocessing as mp
        # Import datasets here to avoid JAX initialization when USE_TPU=True
        from datasets import Dataset
    except ImportError:
        torch = None
        mp = None
        Dataset = None
else:
    torch = None
    mp = None
    # Import datasets only when needed for TPU (in functions)
    Dataset = None
from .grid_utils import makeprompt # For TPU input prep
import traceback

def train_distributed(model_path: str, dataset, reload_path: str, 
                     train_args: Dict) -> None:
    """Launches distributed training using accelerate or JAX/Flax TPU."""
    # Detect model type and set appropriate training parameters
    model_type = config.get_model_type(model_path)
    if model_type == 'causal_lm':
        # Add causal LM specific training parameters
        train_args['model_type'] = 'causal_lm'
        train_args['is_causal_lm'] = True
        
        # Map seq2seq parameters to causal LM equivalents
        if 'max_input_length' in train_args and 'max_length' not in train_args:
            train_args['max_length'] = train_args.get('max_input_length', 4096)
        
        print(f"Detected causal LM model: {model_path}")
        print(f"Using max_length: {train_args.get('max_length', 4096)}")
    else:
        train_args['model_type'] = 'seq2seq'
        train_args['is_causal_lm'] = False
        print(f"Detected seq2seq model: {model_path}")
    
    # Add optimized attention settings from model configuration (applies to both model types)
    try:
        model_specific_settings = config.MODEL_SETTINGS.get(model_path)
        if model_specific_settings:
            # Flash Attention settings
            flash_attention_config = model_specific_settings.get('general', {}).get('flash_attention', {})
            train_args['flash_attention_enabled'] = flash_attention_config.get('enabled', False)
            train_args['flash_attention_require_fp16_bf16'] = flash_attention_config.get('require_fp16_bf16', True)
            train_args['flash_attention_fallback_on_error'] = flash_attention_config.get('fallback_on_error', True)
            
            
            # Log enabled backends
            if train_args['flash_attention_enabled']:
                print(f"Flash Attention enabled for training {model_path}")
            else:
                print(f"Standard attention enabled for training: {model_path}")
        else:
            print(f"Warning: No model settings found for {model_path}, using default attention settings")
            train_args['flash_attention_enabled'] = False
            train_args['flash_attention_require_fp16_bf16'] = True
            train_args['flash_attention_fallback_on_error'] = True
            train_args['sdpa_attention_enabled'] = True  # Default enable SDPA as fallback
            train_args['sdpa_attention_fallback_on_error'] = True
    except Exception as e:
        print(f"Warning: Could not load optimized attention settings for training {model_path}: {e}")
        train_args['flash_attention_enabled'] = False
        train_args['flash_attention_require_fp16_bf16'] = True
        train_args['flash_attention_fallback_on_error'] = True
    
    if config.USE_TPU:
        return train_distributed_tpu(model_path, dataset, reload_path, train_args)
    else:
        return train_distributed_gpu(model_path, dataset, reload_path, train_args)


# Old pretrain_distributed function removed - now using simple pretraining system


def train_distributed_tpu(model_path: str, dataset, reload_path: str, 
                         train_args: Dict) -> None:
    """Launches TPU training using JAX/Flax."""
    # Import Dataset locally to avoid JAX initialization at module level
    from datasets import Dataset
    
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
    original_reload_path = reload_path
    print(f"[PRESERVE_DEBUG][TPU] PRESERVE_FINETUNED_MODEL={getattr(config,'PRESERVE_FINETUNED_MODEL', None)} model_path={model_path} reload_path={reload_path}")
    if config.PRESERVE_FINETUNED_MODEL and os.path.exists(reload_path):
        # If we're fine-tuning "in place" on the preserved directory, write to a timestamped subdir instead
        if os.path.abspath(model_path) == os.path.abspath(reload_path):
            from datetime import datetime
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_subdir = os.path.join(reload_path, f"preserved_run_{ts}")
            print(f"Preservation enabled and model_path == reload_path; writing new artifacts to {run_subdir} instead of overwriting preserved directory")
            reload_path = run_subdir
            try:
                with open(os.path.join(original_reload_path, '_LATEST_OUTPUT'), 'w') as f_latest:
                    f_latest.write(run_subdir + '\n')
            except Exception as e:
                print(f"Warning: Could not write _LATEST_OUTPUT file: {e}")
        else:
            print(f"Preserving existing fine-tuned model directory: {reload_path}")
    else:
        # Not preserving or directory missing -> clean for fresh run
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
    flax_config_dict = { # Renamed to avoid conflict with global config
        "model_args": {
            "model_name_or_path": model_path,
            "config_name": model_path,
            "tokenizer_name": model_path,
            "cache_dir": None,
            "dtype": "bfloat16" if train_args.get('use_bf16', False) else "float32",
            # Add tokenizer dropout settings to fix TPU training
            "tokenizer_dropout_enabled": train_args.get('tokenizer_dropout_enabled', False),
            "tokenizer_dropout_rate": train_args.get('tokenizer_dropout_rate', 0.1),
            # Add model type information
            "model_type": train_args.get('model_type', 'seq2seq'),
            "is_causal_lm": train_args.get('is_causal_lm', False),
            # Add gradient noise settings
            "add_gradient_noise": train_args.get('add_gradient_noise', False),
            "gradient_noise_scale": train_args.get('gradient_noise_scale', 0.001),
            
            # CFPR arguments
            "use_cfpr": train_args.get('use_cfpr', False),
            "cfpr_num_cycles_train": train_args.get('cfpr_num_cycles_train', 3),
            "cfpr_controller_hidden_size": train_args.get('cfpr_controller_hidden_size', 512),
            "cfpr_show_visualization": train_args.get('cfpr_show_visualization', False),
            "cfpr_learning_rate": train_args.get('cfpr_learning_rate', None),
            # CFPR parameter persistence
            "cfpr_params_load_dir": train_args.get('cfpr_params_load_dir', None),
            "cfpr_params_save_dir": train_args.get('cfpr_params_save_dir', None),
        },
        "data_args": {
            "train_file": train_csv_path,
            # Handle different length parameters for causal LM vs seq2seq
            "max_source_length": train_args.get('max_input_length', 2200) if not train_args.get('is_causal_lm') else train_args.get('max_length', 4096),
            "max_target_length": train_args.get('max_target_length', 600) if not train_args.get('is_causal_lm') else train_args.get('max_length', 4096),
            "max_length": train_args.get('max_length', 4096) if train_args.get('is_causal_lm') else None,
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
            "warmup_steps": int(train_args.get('warmup_ratio', 0.1) * len(dataset)), # Ensure dataset is the HF Dataset object
            "logging_steps": train_args.get('logging_steps', 10),
            "save_steps": train_args.get('save_steps', 500),
            "gradient_checkpointing": train_args.get('use_gradient_checkpointing', False),
            "filter_datasets_for_max_tokens": True,
            "shuffle_training_data": True,
        }
    }
    
    print(f"[DEBUG] Generated TPU config:")
    print(f"  dtype: {flax_config_dict['model_args']['dtype']}")
    print(f"  batch_size: {flax_config_dict['training_args']['per_device_train_batch_size']}")
    print(f"  gradient_checkpointing: {flax_config_dict['training_args']['gradient_checkpointing']}")
    print(f"  tokenizer_dropout_enabled: {flax_config_dict['model_args']['tokenizer_dropout_enabled']}")
    print(f"  tokenizer_dropout_rate: {flax_config_dict['model_args']['tokenizer_dropout_rate']}")
    
    # Save config to temporary file
    config_path_tpu = os.path.join(reload_path, "flax_config.json") # Renamed variable
    with open(config_path_tpu, 'w') as f:
        json.dump(flax_config_dict, f, indent=2)
    
    # Use local path for flax training script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    training_script = os.path.join(current_dir, "flax_trainer.py")
    
    cmd = [sys.executable, training_script, config_path_tpu]
    
    # Execute command
    print(f"Executing TPU training command: {' '.join(cmd)}")
    process = None
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["PYTHONUNBUFFERED"] = "1" # Ensure Python output is unbuffered
        env_vars["JAX_PLATFORMS"] = "" # Allow JAX to detect TPU
        env_vars["TF_CPP_MIN_LOG_LEVEL"] = "0" # Show detailed TensorFlow logs
        env_vars["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false" # Prevent XLA memory preallocation
        # Remove torch_xla paths to prevent interference with JAX TPU detection
        if 'LD_LIBRARY_PATH' in env_vars:
            lib_paths = env_vars['LD_LIBRARY_PATH'].split(':')
            lib_paths = [p for p in lib_paths if 'torch_xla' not in p]
            env_vars['LD_LIBRARY_PATH'] = ':'.join(lib_paths)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, # Combine stdout and stderr
            text=True,
            cwd='/kaggle/working',
            env=env_vars,
            bufsize=1, # Line buffering
            universal_newlines=True # For text mode
        )

        if process.stdout:
            for line in iter(process.stdout.readline, ''):
                print(line, end='', flush=True) # Print line by line
            process.stdout.close()

        process.wait(timeout=subprocess_timeout) # Wait with timeout

        if process.returncode != 0:
            raise RuntimeError(f"TPU training script failed with return code {process.returncode}.")
        
        print("TPU training completed successfully!")
        
    except subprocess.TimeoutExpired:
        print(f"TPU training subprocess timed out after {subprocess_timeout}s. Terminating.")
        if process:
            process.kill()
            process.wait()
        raise RuntimeError(f"TPU training timed out after {subprocess_timeout}s.")
    except Exception as e: # Catch other errors like CalledProcessError or general exceptions
        print(f"TPU training failed: {e}.")
        if process and process.returncode is None: # If process is still running
            process.kill()
            process.wait()
        # If it was a CalledProcessError, e.cmd, e.stdout, e.stderr would be available if captured_output=True
        # With Popen and manual readline, we've already printed stdout/stderr
        raise RuntimeError(f"TPU training failed. Error: {e}") from e
    finally:
        # Cleanup files
        for temp_file in [train_csv_path, config_path_tpu]:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError as e_rm: # Renamed variable
                    print(f"Warning: Failed to remove temp file {temp_file}: {e_rm}", file=sys.stderr)
        # If we wrote to a subdir due to preservation, optionally update a latest pointer
        if config.PRESERVE_FINETUNED_MODEL and os.path.abspath(original_reload_path) != os.path.abspath(reload_path):
            latest_symlink = os.path.join(original_reload_path, 'latest')
            try:
                if os.path.islink(latest_symlink) or os.path.exists(latest_symlink):
                    os.remove(latest_symlink)
                os.symlink(os.path.basename(reload_path), latest_symlink)
                print(f"Updated latest symlink to {latest_symlink} -> {reload_path}")
            except OSError as e:
                print(f"Warning: Could not update latest symlink: {e}")


def train_distributed_gpu(model_path: str, dataset, reload_path: str,
                         train_args: Dict) -> None:
    """Launches distributed training using accelerate."""
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("Warning: No CUDA GPUs detected by torch.cuda.device_count(). Training might fail or run on CPU.")

    num_processes_to_launch = train_args.get("num_processes", world_size if world_size > 0 else 1)

    print(f"Launching distributed training for {os.path.basename(model_path)} on {num_processes_to_launch} process(es)...")

    elapsed_time = time.time() - START_TIME
    subprocess_timeout_seconds = max(300, TOTAL_TIME - elapsed_time - BUFFER_TIME - 120)
    # Pass the script-internal timeout to the worker script
    train_args['timeout'] = int(max(240, subprocess_timeout_seconds - 60))


    if os.path.exists(TRAIN_DATA_DISK_PATH):
        try:
            shutil.rmtree(TRAIN_DATA_DISK_PATH)
        except OSError as e:
            print(f"Warning: Could not remove existing dataset path {TRAIN_DATA_DISK_PATH}: {e}", file=sys.stderr)
    dataset.save_to_disk(TRAIN_DATA_DISK_PATH)

    original_reload_path = reload_path
    print(f"[PRESERVE_DEBUG][GPU] PRESERVE_FINETUNED_MODEL={getattr(config,'PRESERVE_FINETUNED_MODEL', None)} model_path={model_path} reload_path={reload_path}")
    if config.PRESERVE_FINETUNED_MODEL and os.path.exists(reload_path):
        if os.path.abspath(model_path) == os.path.abspath(reload_path):
            from datetime import datetime
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_subdir = os.path.join(reload_path, f"preserved_run_{ts}")
            print(f"Preservation enabled and model_path == reload_path; writing new artifacts to {run_subdir} instead of overwriting preserved directory")
            reload_path = run_subdir
            try:
                with open(os.path.join(original_reload_path, '_LATEST_OUTPUT'), 'w') as f_latest:
                    f_latest.write(run_subdir + '\n')
            except Exception as e:
                print(f"Warning: Could not write _LATEST_OUTPUT file: {e}")
        else:
            print(f"Preserving existing fine-tuned model directory: {reload_path}")
    else:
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
        elif torch.cuda.is_bf16_supported(): # Default to bf16 if supported and mixed precision is on
            mixed_precision_setting = "bf16"
            if not train_args.get('use_bf16'): # Only print if it wasn't explicitly bf16
                 print("Note: --use_mixed_precision is True and bfloat16 is supported, using 'bf16'. Explicitly pass --use_bf16 to confirm or --use_fp16 for float16.")
        else: # Fallback to fp16 if bf16 not supported
            mixed_precision_setting = "fp16"
    cmd.extend(["--mixed_precision", mixed_precision_setting])

    cmd.append(training_script)

    cmd.extend(["--model_path", model_path])
    cmd.extend(["--train_data_path", TRAIN_DATA_DISK_PATH])
    cmd.extend(["--reload_path", reload_path])

    for arg_key, arg_value in train_args.items():
        if arg_key in ['use_gradient_checkpointing', 'use_mixed_precision', 'use_bf16', 'use_fp16', 'use_torch_compile', 'tokenizer_dropout_enabled', 'enable_token_filtering', 'filter_tokens_early', 'is_causal_lm', 'add_gradient_noise', 'flash_attention_enabled', 'flash_attention_require_fp16_bf16', 'flash_attention_fallback_on_error']:
            if arg_value: # If True, add the flag
                cmd.append(f"--{arg_key}")
        elif arg_key in ['timeout', 'num_train_epochs', 'per_device_train_batch_size',
                        'per_device_eval_batch_size', 'gradient_accumulation_steps',
                        'learning_rate', 'weight_decay', 'warmup_ratio', 'save_steps',
                        'eval_steps', 'logging_steps', 'max_input_length', 'max_target_length',
                        'max_length', 'dataloader_num_workers', 'seed', 'tokenizer_dropout_rate',
                        'model_type', 'gradient_noise_scale']:
            if arg_value is not None: # Only add if value is provided
                cmd.extend([f"--{arg_key}", str(arg_value)])
        elif arg_key == 'trainable_layer_patterns' and arg_value is not None:
            for pattern in arg_value: # Add multiple times if it's a list
                cmd.extend([f"--trainable_layer_patterns", pattern])
        # Other args are ignored or handled by `num_processes_to_launch` etc.
    
    process = None
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["NCCL_DEBUG"] = "INFO" 
        env_vars["PYTHONUNBUFFERED"] = "1" # Crucial for accelerate to not buffer child output
        env_vars["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"

        print(f"Executing training command: {' '.join(cmd)}", flush=True)
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, # Combine stdout and stderr
            text=True,
            cwd=os.getcwd(),
            env=env_vars,
            bufsize=1, # Line buffering
            universal_newlines=True # For text mode
        )

        if process.stdout:
            for line in iter(process.stdout.readline, ''):
                print(line, end='', flush=True) # Print line by line
            process.stdout.close()
        
        process.wait(timeout=subprocess_timeout_seconds)

        if process.returncode != 0:
            # Output has already been streamed.
            raise RuntimeError(f"Distributed training script failed with return code {process.returncode}.")

        print("Training process completed successfully.", flush=True)

    except subprocess.TimeoutExpired:
        print(f"Distributed training subprocess timed out after {subprocess_timeout_seconds}s. Terminating.")
        if process:
            process.kill()
            process.wait()
        raise RuntimeError(f"Distributed training timed out after {subprocess_timeout_seconds}s.")
    except Exception as e: # Catch other errors like CalledProcessError or general exceptions
        print(f"Distributed training failed: {e}.")
        if process and process.returncode is None:
            process.kill()
            process.wait()
        # Detailed error already printed by streaming output
        raise RuntimeError(f"Distributed training failed. Error: {e}") from e
    finally:
        if os.path.exists(TRAIN_DATA_DISK_PATH):
            try:
                shutil.rmtree(TRAIN_DATA_DISK_PATH)
            except OSError as e_rm_ds: # Renamed variable
                print(f"Warning: Failed to remove temp dataset {TRAIN_DATA_DISK_PATH}: {e_rm_ds}", file=sys.stderr)


def predict_distributed(model_path: str, infer_data: Dict, keys: List[str], 
                       settings: Dict) -> Dict[str, List[Dict[str, Any]]]: # Return type updated
    """Launches distributed inference across GPUs or TPUs."""
    # Detect model type and set appropriate inference parameters
    model_type = config.get_model_type(model_path)
    if model_type == 'causal_lm':
        settings['model_type'] = 'causal_lm'
        settings['is_causal_lm'] = True
        
        # Map seq2seq parameters to causal LM equivalents
        if 'max_input_length' in settings and 'max_length' not in settings:
            settings['max_length'] = settings.get('max_input_length', 4096)
        
        # Adjust generation parameters for causal LM
        if 'num_beams' not in settings or settings.get('num_beams', 1) > 1:
            print(f"Note: Setting num_beams=1 for causal LM model (was {settings.get('num_beams', 1)})")
            settings['num_beams'] = 1  # Causal LMs typically use sampling
        
        print(f"Detected causal LM model for inference: {model_path}")
        print(f"Using max_length: {settings.get('max_length', 4096)}")
    else:
        settings['model_type'] = 'seq2seq'
        settings['is_causal_lm'] = False
        print(f"Detected seq2seq model for inference: {model_path}")
    
    # Add optimized attention settings from model configuration
    try:
        model_specific_settings = config.MODEL_SETTINGS.get(model_path)
        if model_specific_settings:
            # Flash Attention settings
            flash_attention_config = model_specific_settings.get('general', {}).get('flash_attention', {})
            settings['flash_attention_enabled'] = flash_attention_config.get('enabled', False)
            settings['flash_attention_require_fp16_bf16'] = flash_attention_config.get('require_fp16_bf16', True)
            settings['flash_attention_fallback_on_error'] = flash_attention_config.get('fallback_on_error', True)
            
            
            # Log enabled backends
            if settings['flash_attention_enabled']:
                print(f"Flash Attention enabled for inference {model_path}")
            else:
                print(f"Standard attention enabled for inference: {model_path}")
    except Exception as e:
        print(f"Warning: Could not load optimized attention settings for {model_path}: {e}")
        settings['flash_attention_enabled'] = False
        settings['flash_attention_require_fp16_bf16'] = True
        settings['flash_attention_fallback_on_error'] = True
    
    if config.USE_TPU:
        return predict_distributed_tpu(model_path, infer_data, keys, settings)
    else:
        return predict_distributed_gpu(model_path, infer_data, keys, settings)


# in src/modules/distributed_executor.py

# ... (other functions and imports) ...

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
        inference_prompts_data = []
        
        for key in keys:
            if key in infer_data:
                data_for_one_original_task = infer_data[key]
                augmented_tasks_list = data_for_one_original_task.get('tasks', [])
                decoders_list = data_for_one_original_task.get('decs', [])
                
                for i, aug_task_dict in enumerate(augmented_tasks_list):
                    prompt = makeprompt(aug_task_dict).rstrip() + ' '
                    decoder_desc_for_aug = decoders_list[i] if i < len(decoders_list) else {}
                    inference_prompts_data.append({
                        'prompt': prompt,
                        'task_key': key,
                        'decoder': str(decoder_desc_for_aug)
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
    
    # Default to bfloat16 for TPU if not specified, as it's the most performant.
    model_train_settings = config.MODEL_SETTINGS.get(model_path, {}).get('training', {})
    if model_train_settings.get('use_bf16', False):
        dtype_for_inference = 'bfloat16'
    elif model_train_settings.get('use_fp16', False):
        dtype_for_inference = 'float16'
    else:
        # Fallback to a sensible default for TPUs
        dtype_for_inference = 'bfloat16' 
        print(f"INFO: No explicit training precision found for {os.path.basename(model_path)}. Defaulting to bfloat16 for TPU inference.")

    print(f"Using dtype '{dtype_for_inference}' for TPU inference.")

    current_dir = os.path.dirname(os.path.abspath(__file__))
    inference_script = os.path.join(current_dir, "flax_tpu_inference.py")
    
    cmd = [
        sys.executable, inference_script,
        "--model_path", model_path,
        "--input_file", temp_csv_path,
        "--output_file", temp_output_path,
        "--batch_size", str(settings.get('eval_batch_size', 32)),
        # <--- KEY FIX: Add the dtype command line argument --->
        "--dtype", dtype_for_inference,
        # <--------------------------------------------------->
        "--num_return_sequences", str(settings.get('num_return_sequences', 2)),
        "--num_beams", str(settings.get('num_beams', 2)),
        "--temperature", str(settings.get('temperature', 1.0)),
        "--max_input_length", str(settings.get('max_input_length', 3000) if not settings.get('is_causal_lm') else settings.get('max_length', 4096)),
        "--max_output_length", str(settings.get('max_generation_length', 600)),
        "--model_type", str(settings.get('model_type', 'seq2seq')),
    ]
    
    # Add causal LM flag if needed
    if settings.get('is_causal_lm', False):
        cmd.append("--is_causal_lm")
    
    # Add max_length for causal LM models
    if settings.get('is_causal_lm', False) and 'max_length' in settings:
        cmd.extend(["--max_length", str(settings['max_length'])])
    use_dbs = settings.get('use_diverse_beam_search', False)
    num_beams = settings.get('num_beams', 1)
    if use_dbs and num_beams > 1:
        num_groups = settings.get('diverse_num_groups', 2)
        penalty = settings.get('diverse_penalty', 0.5)
        print(f"INFO: Enabling Diverse Beam Search for TPU with {num_groups} groups, penalty {penalty}.")
        cmd.append("--use_diverse_beam_search")
        cmd.extend(["--num_beam_groups", str(num_groups)])
        cmd.extend(["--diversity_penalty", str(penalty)])

    # Add CFPR parameter directory if specified
    if settings.get('cfpr_params_dir'):
        cmd.extend(["--cfpr_params_dir", str(settings['cfpr_params_dir'])])

    print(f"Executing TPU inference command: {' '.join(cmd)}")
    process = None
    try:
        env_vars = os.environ.copy()
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["PYTHONUNBUFFERED"] = "1"
        env_vars["JAX_PLATFORMS"] = "" # Allow JAX to detect TPU
        env_vars["TF_CPP_MIN_LOG_LEVEL"] = "0" # Show detailed TensorFlow logs
        env_vars["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false" # Prevent XLA memory preallocation
        # Remove torch_xla paths to prevent interference with JAX TPU detection
        if 'LD_LIBRARY_PATH' in env_vars:
            lib_paths = env_vars['LD_LIBRARY_PATH'].split(':')
            lib_paths = [p for p in lib_paths if 'torch_xla' not in p]
            env_vars['LD_LIBRARY_PATH'] = ':'.join(lib_paths)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd='/kaggle/working',
            env=env_vars,
            bufsize=1,
            universal_newlines=True
        )

        if process.stdout:
            for line in iter(process.stdout.readline, ''):
                print(line, end='', flush=True)
            process.stdout.close()
        
        process.wait(timeout=remaining_script_time)

        if process.returncode != 0:
            raise RuntimeError(f"TPU inference script failed with return code {process.returncode}.")

        results_df = pd.read_csv(temp_output_path)
            
        aggregated_results_complex = {key: [] for key in keys}
        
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

                raw_texts_for_this_aug = [str(row.get(col, "")).strip() for col in pred_text_columns if pd.notna(row.get(col))]
                
                if original_task_key in aggregated_results_complex:
                    prompt_str_from_csv = row.get('prompt', 'PROMPT_NOT_AVAILABLE_IN_CSV')
                    aggregated_results_complex[original_task_key].append({
                        'prompt': prompt_str_from_csv,
                        'texts': raw_texts_for_this_aug,
                        'decoder': decoder_desc
                    })
            
        total_aug_results = sum(len(augs) for augs in aggregated_results_complex.values())
        print(f"TPU inference post-processing complete. Total augmented results: {total_aug_results} across {len(keys)} original tasks")
        return aggregated_results_complex
            
    except subprocess.TimeoutExpired:
        print(f"TPU inference subprocess timed out after {remaining_script_time}s. Terminating.")
        if process:
            process.kill()
            process.wait()
        raise RuntimeError(f"TPU inference timed out after {remaining_script_time}s.")
    except Exception as e:
        if isinstance(e, FileNotFoundError) and str(e) == temp_output_path:
             print(f"TPU inference output file not found: {temp_output_path}. Assuming empty results.")
             return {key: [] for key in keys}
        if isinstance(e, RuntimeError) and "failed with return code" in str(e):
            raise
        raise RuntimeError(f"TPU inference script or post-processing failed. Error: {e}") from e
    finally:
        for temp_file in [temp_csv_path, temp_output_path]:
            if os.path.exists(temp_file):
                try: os.remove(temp_file)
                except OSError as e_rm_tpu: print(f"Warning: Failed to remove temp file {temp_file}: {e_rm_tpu}", file=sys.stderr)

def predict_distributed_gpu(model_path: str, infer_data: Dict, keys: List[str], 
                           settings: Dict) -> Dict[str, List[Dict[str, Any]]]:
    """Launches distributed inference across GPUs."""
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("Warning: No CUDA GPUs available for distributed inference. Running on CPU (if model supports).")
    
    num_workers_to_spawn = max(1, world_size) 

    print(f"Launching {num_workers_to_spawn} GPU/CPU inference worker(s) for model: {os.path.basename(model_path)}...")
    print(f"Total original task keys to process: {len(keys)}")
    
    elapsed_time = time.time() - START_TIME
    remaining_script_time = max(120, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)
    settings['timeout'] = settings.get('timeout', int(remaining_script_time))

    keys_for_each_rank = [[] for _ in range(num_workers_to_spawn)]
    for i, key_item in enumerate(keys):
        keys_for_each_rank[i % num_workers_to_spawn].append(key_item)
    
    for rank_idx in range(num_workers_to_spawn):
        print(f"  Rank {rank_idx} (Worker {rank_idx+1}/{num_workers_to_spawn}): {len(keys_for_each_rank[rank_idx])} tasks assigned")
    
    data_subsets_for_spawn = {} 
    for rank_id in range(num_workers_to_spawn):
        subset_for_this_rank = {} 
        for task_key_assigned in keys_for_each_rank[rank_id]:
            if task_key_assigned in infer_data: 
                subset_for_this_rank[task_key_assigned] = infer_data[task_key_assigned]
        data_subsets_for_spawn[rank_id] = subset_for_this_rank
        
    try:
        from . import inference_worker 
        
        with mp.Manager() as manager:
            shared_return_dict = manager.dict()
            
            print("Starting distributed GPU/CPU inference...")
            print(f"[DEBUG] GPU inference worker setup:")
            print(f"  Function: inference_worker.predict_worker")
            print(f"  Model path: {model_path}")
            print(f"  Number of processes: {num_workers_to_spawn}")
            print(f"  Settings: {settings}")
            print(f"  Data keys per rank: {[len(data_subsets_for_spawn[i]) for i in range(num_workers_to_spawn)]}")
            
            if num_workers_to_spawn > 0 :
                 mp.spawn(
                    inference_worker.predict_worker,
                    args=(num_workers_to_spawn, data_subsets_for_spawn, model_path, settings, shared_return_dict),
                    nprocs=num_workers_to_spawn,
                    join=True,
                    daemon=False 
                )
            else: 
                print("Warning: No workers to spawn.")

            print("Distributed GPU/CPU inference completed. Collecting results...")
            
            aggregated_results_complex = {} 
            
            # Enhanced distributed worker failure detection
            total_workers_failed = 0
            total_workers_empty = 0
            worker_failure_details = []
            
            for rank_id_processed in range(num_workers_to_spawn): 
                rank_specific_output = shared_return_dict.get(rank_id_processed, None)
                
                # Check for complete worker failure
                if rank_specific_output is None:
                    total_workers_failed += 1
                    worker_failure_details.append(f"Worker {rank_id_processed}: Complete failure (no output)")
                    print(f"🔴 CRITICAL: Worker {rank_id_processed} failed completely - no output in shared_return_dict")
                    continue
                    
                if not isinstance(rank_specific_output, dict):
                    total_workers_failed += 1
                    worker_failure_details.append(f"Worker {rank_id_processed}: Invalid output type ({type(rank_specific_output)})")
                    print(f"🔴 ERROR: Worker {rank_id_processed} returned invalid type: {type(rank_specific_output)} instead of dict")
                    continue
                
                # Check for worker failure markers
                if "__worker_failure__" in rank_specific_output:
                    total_workers_failed += 1
                    error_msg = rank_specific_output.get("__error_message__", "Unknown error")
                    error_type = rank_specific_output.get("__error_type__", "Unknown")
                    worker_failure_details.append(f"Worker {rank_id_processed}: {error_type} - {error_msg}")
                    print(f"🔴 CRITICAL: Worker {rank_id_processed} reported failure: {error_type} - {error_msg}")
                    continue
                
                # Check for empty worker output
                if len(rank_specific_output) == 0:
                    total_workers_empty += 1
                    worker_failure_details.append(f"Worker {rank_id_processed}: Empty results dict")
                    print(f"⚠️  WARNING: Worker {rank_id_processed} returned empty results dict")
                    continue
                
                # Process valid worker output
                worker_task_count = 0
                worker_empty_task_count = 0
                for task_key, aug_results_list_from_worker in rank_specific_output.items():
                    if task_key not in aggregated_results_complex:
                        aggregated_results_complex[task_key] = []
                    
                    if isinstance(aug_results_list_from_worker, list): 
                        aggregated_results_complex[task_key].extend(aug_results_list_from_worker)
                        worker_task_count += 1
                        if len(aug_results_list_from_worker) == 0:
                            worker_empty_task_count += 1
                    else:
                        print(f"🔴 ERROR: Worker {rank_id_processed} task {task_key}: Expected list, got {type(aug_results_list_from_worker)}")
                
                if worker_empty_task_count > 0:
                    worker_failure_details.append(f"Worker {rank_id_processed}: {worker_empty_task_count}/{worker_task_count} tasks returned empty results")
                    print(f"⚠️  Worker {rank_id_processed}: {worker_empty_task_count}/{worker_task_count} tasks returned empty results")
            
            # Report distributed processing health
            successful_workers = num_workers_to_spawn - total_workers_failed - total_workers_empty
            print(f"\n📊 DISTRIBUTED PROCESSING SUMMARY:")
            print(f"   Total workers spawned: {num_workers_to_spawn}")
            print(f"   Workers successful: {successful_workers}")
            print(f"   Workers failed: {total_workers_failed}")
            print(f"   Workers empty: {total_workers_empty}")
            
            if worker_failure_details:
                print(f"🔍 WORKER FAILURE DETAILS:")
                for detail in worker_failure_details:
                    print(f"   {detail}")
            
            # Critical failure check
            if total_workers_failed > 0 or total_workers_empty > num_workers_to_spawn // 2:
                print(f"🚨 CRITICAL: Distributed processing severely degraded!")
                print(f"   This may be causing silent empty outputs!")
                print(f"   Consider reducing batch sizes or using single-GPU fallback.")

            for key_item in keys:
                if key_item not in aggregated_results_complex:
                    aggregated_results_complex[key_item] = [] 
            
            total_aug_results_count = sum(len(augs) for augs in aggregated_results_complex.values())
            print(f"GPU/CPU Inference aggregation complete. Total augmented results: {total_aug_results_count} across {len(aggregated_results_complex)} task keys.")
            return aggregated_results_complex
            
    except ImportError as e_import:
        raise RuntimeError(f"Failed to import inference_worker module: {e_import}") from e_import
    except Exception as e_spawn: 
        print(f"Error during distributed GPU/CPU inference execution: {e_spawn}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return {key_item: [] for key_item in keys}