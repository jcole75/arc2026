#!/usr/bin/env python3
"""
Simple pretraining module that reads CSV files and uses existing training workers.
No complex augmentations - just reads prompt,correct_answer columns and trains.
"""

import os
import sys
import pandas as pd
import tempfile
import shutil
import logging
from pathlib import Path
from typing import Optional, Dict, Any

from datasets import Dataset
from .config import get_pretraining_config_for_model, has_pretraining_config, MODEL_SETTINGS, USE_TPU
from .utils import setup_multiprocessing

logger = logging.getLogger(__name__)

def load_pretraining_data_from_file(file_path: str) -> pd.DataFrame:
    """
    Load pretraining data from a single CSV/CSV.gz file.
    
    Args:
        file_path: Path to CSV or CSV.gz file with 'prompt' and 'correct_answer' columns
        
    Returns:
        DataFrame with 'prompt' and 'correct_answer' columns
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Pretraining file not found: {file_path}")
    
    logger.info(f"Loading pretraining data from: {file_path}")
    
    # Read CSV file (pandas handles .gz automatically)
    df = pd.read_csv(file_path)
    
    # Validate required columns
    if 'prompt' not in df.columns or 'correct_answer' not in df.columns:
        raise ValueError(f"CSV file must have 'prompt' and 'correct_answer' columns. Found: {df.columns.tolist()}")
    
    # Clean data
    df = df[['prompt', 'correct_answer']].dropna().reset_index(drop=True)
    
    logger.info(f"Loaded {len(df)} training examples from {os.path.basename(file_path)}")
    return df

def load_pretraining_data_from_directory(directory_path: str) -> pd.DataFrame:
    """
    Load pretraining data from all CSV/CSV.gz files in a directory.
    
    Args:
        directory_path: Path to directory containing CSV files
        
    Returns:
        DataFrame with 'prompt' and 'correct_answer' columns from all files combined
    """
    import glob
    
    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"Pretraining directory not found: {directory_path}")
    
    if not os.path.isdir(directory_path):
        raise ValueError(f"Path is not a directory: {directory_path}")
    
    logger.info(f"Loading pretraining data from directory: {directory_path}")
    
    # Find all CSV and CSV.gz files in the directory
    csv_files = []
    csv_files.extend(glob.glob(os.path.join(directory_path, "*.csv")))
    csv_files.extend(glob.glob(os.path.join(directory_path, "*.csv.gz")))
    
    if not csv_files:
        raise ValueError(f"No CSV files found in directory: {directory_path}")
    
    logger.info(f"Found {len(csv_files)} CSV files to process")
    
    # Load all CSV files and combine them
    all_dataframes = []
    total_examples = 0
    
    for csv_file in sorted(csv_files):  # Sort for consistent ordering
        try:
            df = load_pretraining_data_from_file(csv_file)
            all_dataframes.append(df)
            total_examples += len(df)
            logger.info(f"  - {os.path.basename(csv_file)}: {len(df)} examples")
        except Exception as e:
            logger.warning(f"Failed to load {csv_file}: {e}")
            continue
    
    if not all_dataframes:
        raise ValueError(f"No valid CSV files could be loaded from directory: {directory_path}")
    
    # Combine all dataframes
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    logger.info(f"Combined total: {len(combined_df)} training examples from {len(all_dataframes)} files")
    
    return combined_df

def load_pretraining_data_from_file_list(file_list: list) -> pd.DataFrame:
    """
    Load pretraining data from a list of CSV/CSV.gz files.
    
    Args:
        file_list: List of paths to CSV or CSV.gz files
        
    Returns:
        DataFrame with 'prompt' and 'correct_answer' columns from all files combined
    """
    if not file_list:
        raise ValueError("File list is empty")
    
    logger.info(f"Loading pretraining data from {len(file_list)} files")
    
    # Load all CSV files and combine them
    all_dataframes = []
    total_examples = 0
    
    for file_path in file_list:
        try:
            df = load_pretraining_data_from_file(file_path)
            all_dataframes.append(df)
            total_examples += len(df)
            logger.info(f"  - {os.path.basename(file_path)}: {len(df)} examples")
        except Exception as e:
            logger.warning(f"Failed to load {file_path}: {e}")
            continue
    
    if not all_dataframes:
        raise ValueError(f"No valid CSV files could be loaded from file list: {file_list}")
    
    # Combine all dataframes
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    logger.info(f"Combined total: {len(combined_df)} training examples from {len(all_dataframes)} files")
    
    return combined_df

def load_pretraining_data(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Load pretraining data based on configuration (file_name or dataset_directory).
    Handles shuffling and sampling as specified in config.
    
    Args:
        config: Pretraining configuration dictionary
        
    Returns:
        DataFrame with 'prompt' and 'correct_answer' columns
    """
    # Determine data source
    if 'file_name' in config:
        file_name = config['file_name']
        
        # Handle file_name as either string or list
        if isinstance(file_name, list):
            # List of files
            df = load_pretraining_data_from_file_list(file_name)
            data_source = f"files: {len(file_name)} files ({file_name})"
        elif isinstance(file_name, str):
            # Single file
            df = load_pretraining_data_from_file(file_name)
            data_source = f"file: {file_name}"
        else:
            raise ValueError(f"file_name must be a string or list of strings, got: {type(file_name)}")
            
    elif 'dataset_directory' in config:
        df = load_pretraining_data_from_directory(config['dataset_directory'])
        data_source = f"directory: {config['dataset_directory']}"
    else:
        raise ValueError("Pretraining config must specify either 'file_name' or 'dataset_directory'")
    
    logger.info(f"Loaded {len(df)} total examples from {data_source}")
    
    # Shuffle the data if we have multiple examples
    if len(df) > 1:
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        logger.info("Shuffled training examples")
    
    # Sample the required number of examples
    max_examples = config.get('train_examples')
    if max_examples and len(df) > max_examples:
        df = df.head(max_examples).reset_index(drop=True)
        logger.info(f"Sampled {max_examples} examples for training")
    
    return df

def create_training_dataset(df: pd.DataFrame, temp_dir: str) -> str:
    """
    Create a training dataset compatible with the existing training workers.
    
    Args:
        df: DataFrame with prompt,correct_answer columns
        temp_dir: Temporary directory to save dataset
        
    Returns:
        Path to saved dataset
    """
    # Convert to HuggingFace Dataset
    dataset = Dataset.from_pandas(df)
    
    # Save dataset in the format expected by training workers
    dataset_path = os.path.join(temp_dir, "train_dataset")
    
    # Create train split
    train_dataset = {"train": dataset}
    
    # Save to disk
    from datasets import DatasetDict
    DatasetDict(train_dataset).save_to_disk(dataset_path)
    
    logger.info(f"Saved training dataset to: {dataset_path}")
    return dataset_path

def run_gpu_pretraining(
    model_path: str,
    dataset_path: str, 
    output_dir: str,
    config: Dict[str, Any]
) -> bool:
    """
    Run pretraining using GPU training worker.
    
    Args:
        model_path: Path to base model
        dataset_path: Path to training dataset  
        output_dir: Output directory for pretrained model
        config: Pretraining configuration
        
    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info("Starting GPU pretraining...")
        
        # Import training worker
        from .training_worker import main as training_main
        
        # Get model settings for model type detection
        model_settings = MODEL_SETTINGS.get(model_path, {})
        model_type = model_settings.get('general', {}).get('model_type', 'seq2seq')
        is_causal = model_type == 'causal_lm'
        
        # Build arguments for training worker
        training_args = [
            '--model_path', model_path,
            '--train_data_path', dataset_path,
            '--reload_path', output_dir,
            '--num_train_epochs', str(config['num_epochs']),
            '--per_device_train_batch_size', str(config['batch_size']),
            '--gradient_accumulation_steps', str(config['gradient_accumulation_steps']),
            '--learning_rate', str(config['lr']),
            '--weight_decay', str(config['wd']),
            '--warmup_ratio', str(config['warmup_ratio']),
            '--save_steps', str(config['save_steps']),
            '--logging_steps', str(config['logging_steps']),
            '--max_input_length', str(config['input_context_size']),
            '--max_target_length', str(config['output_context_size']),
            '--seed', str(config['seed']),
            '--model_type', model_type,
        ]
        
        if is_causal:
            training_args.append('--is_causal_lm')
            training_args.extend(['--max_length', str(config.get('max_length', 4096))])
        
        if config.get('use_mixed_precision', True):
            training_args.append('--use_bf16')
        
        if config.get('use_gradient_checkpointing', True):
            training_args.append('--use_gradient_checkpointing')
        
        # Set arguments for training worker
        original_argv = sys.argv.copy()
        sys.argv = ['training_worker.py'] + training_args
        
        try:
            training_main()
            logger.info("GPU pretraining completed successfully")
            return True
        except Exception as e:
            logger.error(f"GPU pretraining failed: {e}")
            return False
        finally:
            sys.argv = original_argv
            
    except Exception as e:
        logger.error(f"Error setting up GPU pretraining: {e}")
        return False

def run_tpu_pretraining(
    model_path: str,
    dataset_path: str,
    output_dir: str, 
    config: Dict[str, Any]
) -> bool:
    """
    Run pretraining using TPU Flax trainer.
    
    Args:
        model_path: Path to base model
        dataset_path: Path to training dataset (contains CSV)
        output_dir: Output directory for pretrained model
        config: Pretraining configuration
        
    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info("Starting TPU pretraining...")
        
        # Import flax trainer
        from .flax_trainer import main as flax_main
        
        # Create temporary config file for flax trainer
        import json
        import tempfile
        
        # Find the CSV file in the dataset path
        csv_file = None
        if os.path.isdir(dataset_path):
            # Look for train.csv in the directory
            for file in os.listdir(dataset_path):
                if file.endswith('.csv'):
                    csv_file = os.path.join(dataset_path, file)
                    break
        elif dataset_path.endswith('.csv') or dataset_path.endswith('.csv.gz'):
            csv_file = dataset_path
        
        if not csv_file or not os.path.exists(csv_file):
            logger.error(f"Could not find CSV file for TPU training in: {dataset_path}")
            return False
        
        flax_config = {
            'model_args': {
                'model_name_or_path': model_path,
                'dtype': 'bfloat16' if config.get('use_mixed_precision', True) else 'float32',
                'model_type': 'seq2seq',  # TPU trainer currently only supports seq2seq
                'is_causal_lm': False,
            },
            'data_args': {
                'train_file': csv_file,
                'max_source_length': config['input_context_size'],
                'max_target_length': config['output_context_size'],
            },
            'training_args': {
                'output_dir': output_dir,
                'per_device_train_batch_size': config['batch_size'],
                'gradient_accumulation_steps': config['gradient_accumulation_steps'],
                'learning_rate': config['lr'],
                'weight_decay': config['wd'],
                'num_train_epochs': config['num_epochs'],
                'warmup_steps': int(config.get('train_examples', 1000) * config['warmup_ratio'] / config['batch_size']),
                'logging_steps': config['logging_steps'],
                'save_steps': config['save_steps'],
                'gradient_checkpointing': config.get('use_gradient_checkpointing', True),
            }
        }
        
        # Save config to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(flax_config, f, indent=2)
            config_file = f.name
        
        # Set arguments for flax trainer
        original_argv = sys.argv.copy()
        sys.argv = ['flax_trainer.py', config_file]
        
        try:
            flax_main()
            logger.info("TPU pretraining completed successfully")
            return True
        except Exception as e:
            logger.error(f"TPU pretraining failed: {e}")
            return False
        finally:
            sys.argv = original_argv
            # Clean up temp config file
            try:
                os.unlink(config_file)
            except:
                pass
            
    except Exception as e:
        logger.error(f"Error setting up TPU pretraining: {e}")
        return False

def run_pretraining_for_model(model_path: str, temp_dir: Optional[str] = None) -> bool:
    """
    Run pretraining for a specific model if it has pretraining configuration.
    
    Args:
        model_path: Path to the model 
        temp_dir: Optional temporary directory (will create one if not provided)
        
    Returns:
        True if pretraining completed successfully, False otherwise
    """
    if not has_pretraining_config(model_path):
        logger.info(f"No pretraining config found for model: {model_path}")
        return True  # Not an error - just no pretraining needed
    
    config = get_pretraining_config_for_model(model_path)
    if not config:
        logger.error(f"Invalid pretraining config for model: {model_path}")
        return False
    
    # Validate that either file_name or dataset_directory is specified
    if 'file_name' not in config and 'dataset_directory' not in config:
        logger.error(f"Pretraining config must specify either 'file_name' or 'dataset_directory' for model: {model_path}")
        return False
    
    # If file_name is specified, validate it's a string or list
    if 'file_name' in config:
        file_name = config['file_name']
        if not isinstance(file_name, (str, list)):
            logger.error(f"file_name must be a string or list of strings, got {type(file_name)} for model: {model_path}")
            return False
        if isinstance(file_name, list) and not file_name:
            logger.error(f"file_name list is empty for model: {model_path}")
            return False
    
    # Create temporary directory if not provided
    cleanup_temp = False
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix='pretraining_')
        cleanup_temp = True
        
    try:
        logger.info(f"Running pretraining for model: {model_path}")
        
        # Log data source
        if 'file_name' in config:
            file_name = config['file_name']
            if isinstance(file_name, list):
                logger.info(f"Data source: {len(file_name)} files {file_name}")
            else:
                logger.info(f"Data source: {file_name}")
        elif 'dataset_directory' in config:
            logger.info(f"Data directory: {config['dataset_directory']}")
        
        logger.info(f"Max examples: {config['train_examples']}")
        
        # Load training data using new function
        df = load_pretraining_data(config)
        
        # Create training dataset
        if USE_TPU:
            # For TPU, just save the CSV file
            csv_path = os.path.join(temp_dir, 'train.csv')
            df.to_csv(csv_path, index=False)
            dataset_path = csv_path
        else:
            # For GPU, create HuggingFace dataset
            dataset_path = create_training_dataset(df, temp_dir)
        
        # Determine output directory
        if 'output_directory' in config and config['output_directory']:
            # Use custom output directory
            final_output_dir = config['output_directory']
            logger.info(f"Using custom output directory: {final_output_dir}")
        else:
            # Use default: model_path + "_pretrained"
            final_output_dir = f"{model_path}_pretrained"
            logger.info(f"Using default output directory: {final_output_dir}")
        
        # Create temporary working directory for training
        model_name = os.path.basename(model_path.rstrip('/'))
        temp_output_dir = os.path.join(temp_dir, f"{model_name}_pretrained")
        os.makedirs(temp_output_dir, exist_ok=True)
        
        # Run training based on device type
        if USE_TPU:
            success = run_tpu_pretraining(model_path, dataset_path, temp_output_dir, config)
        else:
            success = run_gpu_pretraining(model_path, dataset_path, temp_output_dir, config)
        
        if success:
            # Move trained model to final location
            if os.path.exists(final_output_dir):
                shutil.rmtree(final_output_dir)
            shutil.move(temp_output_dir, final_output_dir)
            logger.info(f"Pretrained model saved to: {final_output_dir}")
            
            # Note: MODEL_PATHS will be updated by main.py after this function returns successfully
        
        return success
        
    except Exception as e:
        logger.error(f"Pretraining failed for model {model_path}: {e}")
        return False
    finally:
        # Clean up temporary directory if we created it
        if cleanup_temp and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception as e:
                logger.warning(f"Failed to clean up temp directory {temp_dir}: {e}")

def run_pretraining_for_all_models() -> bool:
    """
    Run pretraining for all models that have pretraining configuration.
    
    Returns:
        True if all pretraining completed successfully, False if any failed
    """
    setup_multiprocessing()
    
    # Find all models with pretraining config
    models_to_pretrain = []
    for model_path in MODEL_SETTINGS:
        if has_pretraining_config(model_path):
            models_to_pretrain.append(model_path)
    
    if not models_to_pretrain:
        logger.info("No models found with pretraining configuration")
        return True
    
    logger.info(f"Found {len(models_to_pretrain)} models to pretrain: {models_to_pretrain}")
    
    # Create shared temporary directory
    with tempfile.TemporaryDirectory(prefix='pretraining_all_') as temp_dir:
        all_success = True
        
        for model_path in models_to_pretrain:
            logger.info(f"\n{'='*60}")
            logger.info(f"PRETRAINING MODEL: {model_path}")
            logger.info(f"{'='*60}")
            
            success = run_pretraining_for_model(model_path, temp_dir)
            if not success:
                logger.error(f"Pretraining failed for model: {model_path}")
                all_success = False
            else:
                logger.info(f"Pretraining completed successfully for model: {model_path}")
        
        return all_success

# Example usage and testing
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Example configurations:
    
    # 1. Single file pretraining:
    # 'pretraining': {
    #     'file_name': '/path/to/data.csv.gz',
    #     'train_examples': 5000,
    #     'lr': 3e-5,
    #     'batch_size': 4,
    # }
    
    # 2. List of specific files:
    # 'pretraining': {
    #     'file_name': ['/path/to/data1.csv.gz', '/path/to/data2.csv', '/path/to/data3.csv.gz'],
    #     'train_examples': 8000,  # Will combine all files, shuffle, and sample 8k
    #     'lr': 4e-5,
    #     'batch_size': 6,
    # }
    
    # 3. Directory of CSV files with custom output:
    # 'pretraining': {
    #     'dataset_directory': '/path/to/csv/files/',
    #     'output_directory': '/custom/output/path/',
    #     'train_examples': 10000,  # Will shuffle and sample from all CSV files
    #     'lr': 5e-5,
    #     'batch_size': 8,
    # }
    
    # Test with a sample model (replace with actual model path)
    # success = run_pretraining_for_model("path/to/your/model")
    # print(f"Pretraining success: {success}")
    
    # Or run for all models
    success = run_pretraining_for_all_models()
    print(f"All pretraining success: {success}")