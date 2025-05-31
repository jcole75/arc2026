import subprocess
import sys
import os
import time
import json
from typing import Optional, Dict, Any
from src.modules.config import APP_CONFIG

def train_for_epochs_tpu(
    model_name: str,
    train_file: str,
    output_dir: str,
    epochs_to_train: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_source_length: int,
    max_target_length: int,
    gradient_checkpointing: bool,
    filter_datasets_for_max_tokens: bool,
    dtype: str = "float32",
    warmup_steps: int = 0,
    logging_steps: int = 500,
    save_steps: int = 500,
    shuffle_training_data: bool = True,
    preprocessing_num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Train a model on TPU using the updated Flax script.
    """
    print(f"Training {model_name} for {epochs_to_train} epochs on TPU.")

    # Retrieve tokenizer dropout settings
    model_settings_from_config = APP_CONFIG.get('MODEL_SETTINGS', {})
    model_specific_settings = None
    for key in model_settings_from_config:
        if model_name == key or model_name in key or key in model_name:
            model_specific_settings = model_settings_from_config[key]
            break

    tokenizer_dropout_train_config = model_specific_settings.get('tokenizer_dropout', {}).get('train', {'enabled': False, 'rate': 0.1}) if model_specific_settings else {'enabled': False, 'rate': 0.1}

    config = {
        "model_args": {
            "model_name_or_path": model_name,
            "tokenizer_dropout_enabled": tokenizer_dropout_train_config['enabled'],
            "tokenizer_dropout_rate": tokenizer_dropout_train_config['rate'],
            "config_name": model_name,
            "tokenizer_name": model_name,
            "cache_dir": None,
            "dtype": dtype,
        },
        "data_args": {
            "train_file": train_file,
            "max_source_length": max_source_length,
            "max_target_length": max_target_length,
            "preprocessing_num_workers": preprocessing_num_workers,
            "overwrite_cache": False,
        },
        "training_args": {
            "output_dir": output_dir,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": 1,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "num_train_epochs": epochs_to_train,
            "warmup_steps": warmup_steps,
            "logging_steps": logging_steps,
            "save_steps": save_steps,
            "gradient_checkpointing": gradient_checkpointing,
            "filter_datasets_for_max_tokens": filter_datasets_for_max_tokens,
            "shuffle_training_data": shuffle_training_data,
        }
    }

    config_file = "training_config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=4)

    training_script = [
        sys.executable, 
        "flax_trainer.py",
        config_file,
    ]

    print("Training script:", " ".join(training_script))

    try:
        process = subprocess.Popen(
            training_script,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )

        output = []
        for line in process.stdout:
            print(line, end='', flush=True)
            output.append(line)

        return_code = process.wait()

        if return_code != 0:
            error_message = f"Training script failed with return code {return_code}."
            print(error_message)
            return {"error": error_message, "output": "".join(output)}

        print("Training completed successfully.")
        return {"success": True, "output": "".join(output)}

    except subprocess.CalledProcessError as e:
        error_message = f"An error occurred while running the training script: {str(e)}"
        print(error_message)
        return {"error": error_message, "output": e.output if e.output else "No output captured"}

    except Exception as e:
        error_message = f"An unexpected error occurred: {str(e)}"
        print(error_message)
        return {"error": error_message}

# Example usage (you can adjust the parameters as needed)
# result = train_for_epochs_tpu(
#     model_name="t5-small",
#     train_file="train.csv",
#     output_dir="output",
#     epochs_to_train=3,
#     batch_size=8,
#     lr=5e-5,
#     weight_decay=0.0,
#     max_source_length=512,
#     max_target_length=128,
#     gradient_checkpointing=True,
#     filter_datasets_for_max_tokens=True,
#     dtype="bfloat16",
#     warmup_steps=100,
#     shuffle_training_data=True,
# )