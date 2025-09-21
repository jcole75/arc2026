#!/usr/bin/env python3
"""
flax_dpo_trainer.py - Direct Preference Optimization (DPO) trainer for TTRL

This module implements DPO training in Flax for Test-Time Reinforcement Learning.
It takes correct/incorrect answer pairs and trains the model to prefer correct answers
using the DPO algorithm.
"""

import os
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd
from functools import partial
import datasets
import optax
from datasets import Dataset
from flax import jax_utils, traverse_util
from flax.training import train_state
from flax.training.common_utils import shard
from transformers import (
    AutoConfig,
    FlaxAutoModelForSeq2SeqLM,
    HfArgumentParser,
)
from transformers import AutoTokenizer
from tqdm import tqdm
from flax.jax_utils import unreplicate

print("****************** flax_dpo_trainer.py -- DPO Training script for Flax.")

target_device = os.environ.get("FLAX_TARGET_DEVICE", "tpu").strip().lower()
if target_device not in {"tpu", "gpu"}:
    target_device = "tpu"

if target_device == "tpu":
    os.environ.setdefault("JAX_PLATFORMS", "tpu,cpu")
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    os.environ.setdefault("TPU_LIBRARY_PATH", '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so')
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
else:
    os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
    os.environ.pop("PJRT_DEVICE", None)
    os.environ.pop("TPU_LIBRARY_PATH", None)
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

if target_device == 'gpu':
    import importlib.util

    gpu_backend_spec = importlib.util.find_spec('jaxlib.xla_extension_gpu')
    if gpu_backend_spec is None:
        print("INFO: CUDA-enabled JAX not detected. Falling back to CPU execution for DPO training.")
        target_device = 'cpu'
        os.environ['FLAX_TARGET_DEVICE'] = 'cpu'
        os.environ.pop('JAX_PLATFORMS', None)
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

print(f"DEBUG: Target device: {target_device.upper()}")
print(f"DEBUG: JAX_PLATFORMS env var at start: {os.environ.get('JAX_PLATFORMS', 'NOT_SET')}")

# Block torch_xla to avoid backend conflicts
modules_to_remove = [key for key in sys.modules.keys() if key.startswith('torch_xla')]
for module in modules_to_remove:
    del sys.modules[module]

# Import JAX FIRST before anything else
import jax
print("DEBUG: JAX imported successfully")

try:
    devices = jax.devices()
    backend = jax.default_backend()
except RuntimeError as backend_err:
    if target_device == 'gpu':
        print(f"WARNING: Failed to initialize CUDA backend: {backend_err}")
        print("INFO: Falling back to CPU execution. Set USE_FLAX_GPU=false or install CUDA-enabled JAX for GPU acceleration.")
        target_device = 'cpu'
        os.environ['FLAX_TARGET_DEVICE'] = 'cpu'
        os.environ.pop('JAX_PLATFORMS', None)
        devices = jax.devices('cpu')
        backend = 'cpu'
    else:
        raise

print(f"DEBUG: JAX devices after import: {devices}")
print(f"DEBUG: JAX backend: {backend}")
expected_backend = 'tpu' if target_device == 'tpu' else ('gpu' if target_device == 'gpu' else 'cpu')
if backend != expected_backend:
    print(f"WARNING: JAX did not initialize with expected backend '{expected_backend}'. Using '{backend}' instead; performance may differ.")

try:
    from jax.experimental import compilation_cache

    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not cache_dir and target_device == 'gpu':
        cache_dir = "/kaggle/temp/jax_cache"
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_init = getattr(compilation_cache, "initialize_cache", None) or getattr(
            compilation_cache, "initialize_compilation_cache", None
        )
        if cache_init:
            cache_init(cache_dir)
            print(f"DEBUG: JAX compilation cache directory: {cache_dir}")
        else:
            print("WARNING: JAX compilation cache API not available on this version.")
except Exception as cache_exc:
    print(f"WARNING: Failed to initialize JAX compilation cache: {cache_exc}")
import jax.numpy as jnp

logger = logging.getLogger(__name__)


@dataclass
class DPOTrainingArguments:
    output_dir: str
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-6  # Lower learning rate for DPO
    weight_decay: float = 0.0
    num_train_epochs: float = 1.0
    warmup_steps: int = 0
    logging_steps: int = 100
    save_steps: int = 500
    gradient_checkpointing: bool = False
    beta: float = 0.1  # DPO temperature parameter
    reference_free: bool = False  # Whether to use reference-free DPO
    label_smoothing: float = 0.0  # Label smoothing for DPO loss


@dataclass
class DPOModelArguments:
    model_name_or_path: str
    config_name: Optional[str] = None
    tokenizer_name: Optional[str] = None
    cache_dir: Optional[str] = None
    dtype: str = "float32"
    model_type: str = "seq2seq"
    is_causal_lm: bool = False
    pass


@dataclass
class DPODataTrainingArguments:
    train_file: str
    max_source_length: int = 1024
    max_target_length: int = 128
    preprocessing_num_workers: Optional[int] = None
    overwrite_cache: bool = False


def setup_logging(log_level):
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", 
        datefmt="%m/%d/%Y %H:%M:%S", 
        level=log_level
    )


def load_and_process_dpo_dataset(file_name, tokenizer, data_args, config, shift_tokens_right_fn):
    """
    Load and process DPO dataset with correct/incorrect answer pairs.
    Expected CSV columns: prompt, correct_answer, incorrect_answer
    """
    def normalize_string(text):
        return ' '.join(str(text).strip().split())

    def preprocess_function(examples):
        # Process both correct and incorrect answers
        model_inputs = tokenizer(
            examples["prompt"], 
            max_length=data_args.max_source_length, 
            padding="max_length", 
            truncation=True
        )
        
        # Tokenize correct answers
        correct_labels = tokenizer(
            text_target=examples["correct_answer"], 
            max_length=data_args.max_target_length, 
            padding="max_length", 
            truncation=True
        )
        
        # Tokenize incorrect answers
        incorrect_labels = tokenizer(
            text_target=examples["incorrect_answer"], 
            max_length=data_args.max_target_length, 
            padding="max_length", 
            truncation=True
        )
        
        # Set up model inputs
        model_inputs["correct_labels"] = correct_labels["input_ids"]
        model_inputs["incorrect_labels"] = incorrect_labels["input_ids"]
        
        # Create decoder inputs for both correct and incorrect
        model_inputs["correct_decoder_input_ids"] = shift_tokens_right_fn(
            np.array(correct_labels["input_ids"]), config.pad_token_id, config.decoder_start_token_id
        )
        model_inputs["incorrect_decoder_input_ids"] = shift_tokens_right_fn(
            np.array(incorrect_labels["input_ids"]), config.pad_token_id, config.decoder_start_token_id
        )
        
        return model_inputs

    # Load DPO dataset
    df = pd.read_csv(file_name)
    required_cols = ['prompt', 'correct_answer', 'incorrect_answer']
    
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"DPO dataset must contain columns: {required_cols}")
    
    # Clean and normalize
    for col in required_cols:
        df[col] = df[col].apply(normalize_string)
    
    dataset = Dataset.from_pandas(df[required_cols])
    
    dataset = dataset.map(
        preprocess_function,
        batched=True,
        num_proc=1,
        remove_columns=dataset.column_names,
        load_from_cache_file=not data_args.overwrite_cache,
        desc="Running tokenizer on DPO dataset",
    )
    
    dataset.set_format(
        type="numpy", 
        columns=[
            "input_ids", "attention_mask", 
            "correct_labels", "incorrect_labels",
            "correct_decoder_input_ids", "incorrect_decoder_input_ids"
        ]
    )
    return dataset


def create_learning_rate_fn(train_ds_size, train_batch_size, num_train_epochs, num_warmup_steps, learning_rate):
    steps_per_epoch = train_ds_size // train_batch_size
    num_train_steps = steps_per_epoch * num_train_epochs
    warmup_fn = optax.linear_schedule(init_value=0.0, end_value=learning_rate, transition_steps=num_warmup_steps)
    decay_fn = optax.linear_schedule(init_value=learning_rate, end_value=0, transition_steps=num_train_steps - num_warmup_steps)
    return optax.join_schedules(schedules=[warmup_fn, decay_fn], boundaries=[num_warmup_steps])


def create_optimizer(learning_rate_fn, weight_decay):
    def decay_mask_fn(params):
        flat_params = traverse_util.flatten_dict(params)
        return traverse_util.unflatten_dict({path: (path[-1] != "bias") for path in flat_params})
    
    return optax.adamw(learning_rate=learning_rate_fn, weight_decay=weight_decay, mask=decay_mask_fn)


def compute_dpo_loss(correct_logits, incorrect_logits, correct_labels, incorrect_labels, 
                     correct_decoder_mask, incorrect_decoder_mask, beta=0.1, reference_free=False):
    """
    Compute DPO loss given logits for correct and incorrect answers.
    
    Args:
        correct_logits: Logits for correct answers [batch, seq_len, vocab]
        incorrect_logits: Logits for incorrect answers [batch, seq_len, vocab] 
        correct_labels: Target token ids for correct answers [batch, seq_len]
        incorrect_labels: Target token ids for incorrect answers [batch, seq_len]
        correct_decoder_mask: Attention mask for correct decoder [batch, seq_len]
        incorrect_decoder_mask: Attention mask for incorrect decoder [batch, seq_len]
        beta: DPO temperature parameter
        reference_free: Whether to use reference-free DPO (simplified)
        
    Returns:
        DPO loss scalar
    """
    
    # Compute log probabilities for correct answers
    correct_log_probs = jax.nn.log_softmax(correct_logits, axis=-1)
    correct_token_log_probs = jnp.take_along_axis(
        correct_log_probs, correct_labels[..., None], axis=-1
    ).squeeze(-1)
    correct_token_log_probs = correct_token_log_probs * correct_decoder_mask
    correct_sequence_log_prob = correct_token_log_probs.sum(axis=-1) / correct_decoder_mask.sum(axis=-1)
    
    # Compute log probabilities for incorrect answers  
    incorrect_log_probs = jax.nn.log_softmax(incorrect_logits, axis=-1)
    incorrect_token_log_probs = jnp.take_along_axis(
        incorrect_log_probs, incorrect_labels[..., None], axis=-1
    ).squeeze(-1)
    incorrect_token_log_probs = incorrect_token_log_probs * incorrect_decoder_mask
    incorrect_sequence_log_prob = incorrect_token_log_probs.sum(axis=-1) / incorrect_decoder_mask.sum(axis=-1)
    
    if reference_free:
        # Reference-free DPO: just maximize difference
        logits_diff = correct_sequence_log_prob - incorrect_sequence_log_prob
    else:
        # Standard DPO: assumes reference model would give equal probability
        # In practice, we can approximate reference as uniform or use a simpler baseline
        logits_diff = beta * (correct_sequence_log_prob - incorrect_sequence_log_prob)
    
    # DPO loss: -log(sigmoid(beta * (log_pi_correct - log_pi_incorrect)))
    loss = -jax.nn.log_sigmoid(logits_diff)
    
    return loss.mean()


def dpo_train_step(state, batch, apply_fn, learning_rate_fn, beta=0.1, reference_free=False):
    """DPO training step with both correct and incorrect answer processing."""
    step_rng, new_dropout_rng = jax.random.split(state.dropout_rng)
    dropout_rng, _ = jax.random.split(step_rng)
    
    def compute_loss(params):
        # Extract labels and decoder masks
        correct_labels = batch.pop("correct_labels")
        incorrect_labels = batch.pop("incorrect_labels")
        correct_decoder_input_ids = batch["correct_decoder_input_ids"]
        incorrect_decoder_input_ids = batch["incorrect_decoder_input_ids"]
        
        correct_decoder_mask = correct_decoder_input_ids > 0
        incorrect_decoder_mask = incorrect_decoder_input_ids > 0
        
        # Forward pass for correct answers
        correct_batch = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"], 
            "decoder_input_ids": correct_decoder_input_ids
        }
        
        correct_output = apply_fn(**correct_batch, params=params, dropout_rng=dropout_rng)
        
        # Forward pass for incorrect answers
        incorrect_batch = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "decoder_input_ids": incorrect_decoder_input_ids
        }
        
        incorrect_output = apply_fn(**incorrect_batch, params=params, dropout_rng=dropout_rng)
        
        # Extract logits
        if isinstance(correct_output, dict):
            correct_logits = correct_output["logits"] if "logits" in correct_output else correct_output[0]
            incorrect_logits = incorrect_output["logits"] if "logits" in incorrect_output else incorrect_output[0]
        else:
            correct_logits = correct_output[0] if isinstance(correct_output, tuple) else correct_output.logits
            incorrect_logits = incorrect_output[0] if isinstance(incorrect_output, tuple) else incorrect_output.logits
        
        # Compute DPO loss
        loss = compute_dpo_loss(
            correct_logits, incorrect_logits,
            correct_labels, incorrect_labels,
            correct_decoder_mask, incorrect_decoder_mask,
            beta=beta, reference_free=reference_free
        )
        
        return loss, {}

    grad_fn = jax.value_and_grad(compute_loss, has_aux=True)
    (loss, aux), grad = grad_fn(state.params)
    grad = jax.lax.psum(grad, "batch")
    
    new_state = state.apply_gradients(grads=grad, dropout_rng=new_dropout_rng)
    metrics = {"dpo_loss": jax.lax.psum(loss, "batch"), "learning_rate": learning_rate_fn(state.step)}
    return new_state, metrics


def data_loader(rng, dataset, batch_size, shuffle=False):
    steps_per_epoch = len(dataset) // batch_size
    if steps_per_epoch == 0:
        return
    indices = jax.random.permutation(rng, len(dataset)) if shuffle else np.arange(len(dataset))
    for i in range(0, steps_per_epoch * batch_size, batch_size):
        batch_indices = indices[i : i + batch_size]
        yield dataset[batch_indices]


def main():
    parser = HfArgumentParser((DPOModelArguments, DPODataTrainingArguments, DPOTrainingArguments))
    config_file = sys.argv[1]
    with open(config_file, 'r') as f:
        config_dict = json.load(f)
    
    model_args = DPOModelArguments(**config_dict.get('model_args', {}))
    data_args = DPODataTrainingArguments(**config_dict.get('data_args', {}))
    training_args = DPOTrainingArguments(**config_dict.get('training_args', {}))

    setup_logging(logging.INFO)
    logger.info(f"JAX devices: {jax.devices()}")

    config = AutoConfig.from_pretrained(
        model_args.config_name or model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name or model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    
    flax_model_path = os.path.join(model_args.model_name_or_path, "flax_model.msgpack")
    
    model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        seed=42,
        dtype=getattr(jnp, model_args.dtype),
        from_pt=not os.path.exists(flax_model_path),
        cache_dir=model_args.cache_dir
    )

    if training_args.gradient_checkpointing:
        model.enable_gradient_checkpointing()

    model_module = __import__(model.__module__, fromlist=["shift_tokens_right"])
    shift_tokens_right_fn = getattr(model_module, "shift_tokens_right")
    
    train_dataset = load_and_process_dpo_dataset(data_args.train_file, tokenizer, data_args, config, shift_tokens_right_fn)
    
    num_epochs = int(training_args.num_train_epochs)
    train_batch_size = int(training_args.per_device_train_batch_size) * jax.device_count()
    steps_per_epoch = len(train_dataset) // train_batch_size
    
    if steps_per_epoch == 0:
        logger.warning("DPO dataset too small. No training steps. Saving original model.")
        if jax.process_index() == 0:
            model.save_pretrained(training_args.output_dir, params=model.params)
            tokenizer.save_pretrained(training_args.output_dir)
        return

    learning_rate_fn = create_learning_rate_fn(len(train_dataset), train_batch_size, num_epochs, training_args.warmup_steps, training_args.learning_rate)
    
    optimizer = create_optimizer(learning_rate_fn, training_args.weight_decay)
    
    # Training state with dropout RNG
    class TrainStateWithRng(train_state.TrainState):
        dropout_rng: jax.random.PRNGKey
    
    rng_for_state = jax.random.PRNGKey(42)
    state = TrainStateWithRng.create(
        apply_fn=model.__call__, 
        params=model.params, 
        tx=optimizer, 
        dropout_rng=rng_for_state
    )
    
    p_train_step = jax.pmap(
        partial(
            dpo_train_step,
            apply_fn=model.__call__,
            learning_rate_fn=learning_rate_fn,
            beta=training_args.beta,
            reference_free=training_args.reference_free
        ), 
        axis_name="batch", 
        donate_argnums=(0,)
    )
    state = jax_utils.replicate(state)
    
    rng = jax.random.PRNGKey(42)
    
    # Enhanced DPO Training Logging
    logger.info("***** Running DPO Training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {num_epochs}")
    logger.info(f"  Batch size per device = {training_args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size = {train_batch_size}")
    logger.info(f"  Total optimization steps = {steps_per_epoch * num_epochs}")
    logger.info(f"  DPO Beta = {training_args.beta}")
    logger.info(f"  Reference-free DPO = {training_args.reference_free}")
    
    
    for epoch in tqdm(range(num_epochs), desc="DPO Epoch ...", position=0):
        rng, input_rng = jax.random.split(rng)
        train_loader = data_loader(input_rng, train_dataset, train_batch_size, shuffle=True)
        
        with tqdm(range(steps_per_epoch), desc="DPO Training...", position=1, leave=False) as train_progress:
            for step in train_progress:
                batch = next(train_loader)
                state, train_metric = p_train_step(state, shard(batch))
                train_metric = unreplicate(train_metric)
                
                loss_value = float(train_metric['dpo_loss'])
                train_progress.set_postfix(dpo_loss=f"{loss_value:.4f}")
                if step % training_args.logging_steps == 0:
                    logger.info(f"Step {step}: DPO Loss = {loss_value:.4f}")

        final_loss = float(train_metric['dpo_loss'])
        final_lr = float(train_metric['learning_rate'])
        logger.info(f"DPO Epoch {epoch + 1}/{num_epochs} | Loss: {final_loss:.4f}, LR: {final_lr:.6f}")
        if jax.process_index() == 0:
            params = jax.device_get(jax.tree_util.tree_map(lambda x: x[0], state.params))
            model.save_pretrained(training_args.output_dir, params=params)
            tokenizer.save_pretrained(training_args.output_dir)

    logger.info("✅ DPO Training completed successfully")


if __name__ == "__main__":
    main()
