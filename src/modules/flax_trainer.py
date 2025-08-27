print("****************** flax_trainer.py -- Training script for TPU using Flax.")
import os

print(f"DEBUG: JAX_PLATFORMS env var at start: {os.environ.get('JAX_PLATFORMS', 'NOT_SET')}")

print("DEBUG: About to import JAX FIRST")
# Block torch_xla from being loaded and force JAX to use correct libtpu
import sys
# Remove torch_xla from sys.modules if it's already loaded
modules_to_remove = [key for key in sys.modules.keys() if key.startswith('torch_xla')]
for module in modules_to_remove:
    del sys.modules[module]

# Set the correct TPU library path for JAX
os.environ['TPU_LIBRARY_PATH'] = '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so'
# Import JAX FIRST before anything else
import jax
print(f"DEBUG: JAX imported successfully")
print(f"DEBUG: JAX devices after import: {jax.devices()}")
print(f"DEBUG: JAX backend: {jax.default_backend()}")
import jax.numpy as jnp

print("DEBUG: Now importing other libraries")
# Now import other libraries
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
try:
    from .flax_cfpr_wrapper import FlaxCFPRIterativeT5
except ImportError:
    # Fallback for when script is run directly (e.g., TPU training)
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    try:
        from flax_cfpr_wrapper import FlaxCFPRIterativeT5
    except ImportError as e:
        print(f"Failed to import CFPR wrapper: {e}")
        print(f"Current directory: {current_dir}")
        print(f"Files in directory: {os.listdir(current_dir)}")
        # Define a dummy class as fallback
        FlaxCFPRIterativeT5 = None
from tqdm import tqdm
from flax.jax_utils import unreplicate

logger = logging.getLogger(__name__)

@dataclass
class TrainingArguments:
    output_dir: str
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.0
    num_train_epochs: float = 3.0
    warmup_steps: int = 0
    logging_steps: int = 500
    save_steps: int = 500
    gradient_checkpointing: bool = False
    filter_datasets_for_max_tokens: bool = False
    shuffle_training_data: bool = False

@dataclass
class ModelArguments:
    model_name_or_path: str
    config_name: Optional[str] = None
    tokenizer_name: Optional[str] = None
    cache_dir: Optional[str] = None
    dtype: str = "float32"
    tokenizer_dropout_enabled: bool = False
    tokenizer_dropout_rate: float = 0.1
    add_gradient_noise: bool = False
    gradient_noise_scale: float = 0.001
    model_type: str = "seq2seq"
    is_causal_lm: bool = False
    # CFPR parameters
    use_cfpr: bool = False
    cfpr_num_cycles_train: int = 3
    cfpr_controller_hidden_size: int = 512
    cfpr_show_visualization: bool = False
    cfpr_params_load_dir: Optional[str] = None  # Directory to load existing CFPR parameters from
    cfpr_params_save_dir: Optional[str] = None  # Directory to save CFPR parameters to (separate from model)
    # Separate learning rates
    cfpr_learning_rate: Optional[float] = None  # Learning rate for CFPR parameters (if None, uses main learning_rate)

@dataclass
class DataTrainingArguments:
    train_file: str
    max_source_length: int = 1024
    max_target_length: int = 128
    preprocessing_num_workers: Optional[int] = None
    overwrite_cache: bool = False
    max_length: Optional[int] = None

def setup_logging(log_level):
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S", level=log_level)

def load_and_process_dataset(file_name, tokenizer, data_args, config, shift_tokens_right_fn):
    def normalize_string(text):
        return ' '.join(str(text).strip().split())

    def preprocess_function(examples):
        model_inputs = tokenizer(examples["prompt"], max_length=data_args.max_source_length, padding="max_length", truncation=True)
        labels = tokenizer(text_target=examples["correct_answer"], max_length=data_args.max_target_length, padding="max_length", truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        model_inputs["decoder_input_ids"] = shift_tokens_right_fn(
            np.array(labels["input_ids"]), config.pad_token_id, config.decoder_start_token_id
        )
        return model_inputs

    df = pd.read_csv(file_name)
    df = df[['prompt', 'correct_answer']]
    df['prompt'] = df['prompt'].apply(normalize_string)
    df['correct_answer'] = df['correct_answer'].apply(normalize_string)
    dataset = Dataset.from_pandas(df)
    
    dataset = dataset.map(
        preprocess_function,
        batched=True,
        num_proc=1,
        remove_columns=dataset.column_names,
        load_from_cache_file=not data_args.overwrite_cache,
        desc="Running tokenizer on dataset",
    )
    dataset.set_format(type="numpy", columns=["input_ids", "attention_mask", "decoder_input_ids", "labels"])
    return dataset

def create_learning_rate_fn(train_ds_size, train_batch_size, num_train_epochs, num_warmup_steps, learning_rate):
    steps_per_epoch = train_ds_size // train_batch_size
    num_train_steps = steps_per_epoch * num_train_epochs
    warmup_fn = optax.linear_schedule(init_value=0.0, end_value=learning_rate, transition_steps=num_warmup_steps)
    decay_fn = optax.linear_schedule(init_value=learning_rate, end_value=0, transition_steps=num_train_steps - num_warmup_steps)
    return optax.join_schedules(schedules=[warmup_fn, decay_fn], boundaries=[num_warmup_steps])

def create_optimizer(learning_rate_fn, weight_decay, cfpr_learning_rate_fn=None):
    def decay_mask_fn(params):
        flat_params = traverse_util.flatten_dict(params)
        return traverse_util.unflatten_dict({path: (path[-1] != "bias") for path in flat_params})
    
    if cfpr_learning_rate_fn is not None:
        # Create separate optimizers for CFPR and T5 parameters using multi_transform
        def param_label_fn(params):
            flat_params = traverse_util.flatten_dict(params)
            # Label parameters as 'cfpr' or 't5'
            labels = {}
            for path in flat_params:
                # Check if this is a CFPR parameter (cfpr_controller, output_encoder, etc.)
                is_cfpr_param = any(cfpr_key in path for cfpr_key in ['cfpr_controller', 'output_encoder'])
                labels[path] = 'cfpr' if is_cfpr_param else 't5'
            return traverse_util.unflatten_dict(labels)
        
        transforms = {
            'cfpr': optax.adamw(learning_rate=cfpr_learning_rate_fn, weight_decay=weight_decay, mask=decay_mask_fn),
            't5': optax.adamw(learning_rate=learning_rate_fn, weight_decay=weight_decay, mask=decay_mask_fn)
        }
        
        return optax.multi_transform(transforms, param_label_fn)
    else:
        # Standard single learning rate optimizer
        return optax.adamw(learning_rate=learning_rate_fn, weight_decay=weight_decay, mask=decay_mask_fn)

def train_step(state, batch, apply_fn, learning_rate_fn, add_gradient_noise=False, gradient_noise_scale=0.0, use_cfpr=False):
    # Split the key from the state to get a new state key and a key for this step's random ops.
    step_rng, new_dropout_rng = jax.random.split(state.dropout_rng)
    # Split the step key for dropout and for noise.
    dropout_rng, noise_rng = jax.random.split(step_rng)
    
    def compute_loss(params):
        labels = batch.pop("labels")
        decoder_attention_mask = batch["decoder_input_ids"] > 0
        
        # Call the model - CFPR models will run multiple cycles internally when train=True
        if use_cfpr:
            # CFPR models accept additional parameters
            output = apply_fn(**batch, params=params, dropout_rng=dropout_rng, train=True, deterministic=False)
        else:
            # Standard T5 models don't accept deterministic parameter
            output = apply_fn(**batch, params=params, dropout_rng=dropout_rng)
        
        # Handle different output formats (standard T5 vs CFPR)
        if isinstance(output, dict):
            # CFPR model returns a dict with 'logits' and 'loss'
            if "loss" in output:
                # CFPR has already computed loss across all cycles - use it directly
                return output["loss"], True  # Return (loss, is_cfpr) tuple
            elif "logits" in output:
                # CFPR model with logits but no precomputed loss
                logits = output["logits"]
                loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
                loss = (loss * decoder_attention_mask).sum() / decoder_attention_mask.sum()
                return loss, True  # Still CFPR, just computed loss here
        else:
            # Standard T5 model returns tuple or FlaxSeq2SeqLMOutput
            logits = output[0] if isinstance(output, tuple) else output.logits
        
        # Compute loss for standard T5
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
        loss = (loss * decoder_attention_mask).sum() / decoder_attention_mask.sum()
        return loss, False  # Return (loss, is_cfpr) tuple

    grad_fn = jax.value_and_grad(compute_loss, has_aux=True)
    (loss, is_cfpr), grad = grad_fn(state.params)
    grad = jax.lax.psum(grad, "batch")
    
    # Add gradient noise if enabled
    if add_gradient_noise:
        # Flatten the gradients and create corresponding random keys
        grad_flat, grad_treedef = jax.tree_util.tree_flatten(grad)
        noise_keys = jax.random.split(noise_rng, len(grad_flat))
        noise_keys_tree = jax.tree_unflatten(grad_treedef, noise_keys)

        # Generate Gaussian noise for each gradient parameter
        noise = jax.tree_map(
            lambda g, key: gradient_noise_scale * jax.random.normal(key, g.shape, dtype=g.dtype),
            grad, noise_keys_tree
        )
        # Add the noise to the gradients
        grad = jax.tree_map(lambda g, n: g + n, grad, noise)
    
    new_state = state.apply_gradients(grads=grad, dropout_rng=new_dropout_rng)
    metrics = {
        "loss": jax.lax.psum(loss, "batch"), 
        "learning_rate": learning_rate_fn(state.step),
        "is_cfpr": jax.lax.psum(is_cfpr, "batch") > 0  # True if any device used CFPR
    }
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
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    config_file = sys.argv[1]
    with open(config_file, 'r') as f:
        config_dict = json.load(f)
    
    model_args = ModelArguments(**config_dict.get('model_args', {}))
    data_args = DataTrainingArguments(**config_dict.get('data_args', {}))
    training_args = TrainingArguments(**config_dict.get('training_args', {}))

    setup_logging(logging.INFO)
    logger.info(f"JAX devices: {jax.devices()}")

    config = AutoConfig.from_pretrained(
        model_args.config_name or model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    # Load tokenizer with optional dropout
    sp_model_kwargs = {}
    if model_args.tokenizer_dropout_enabled and model_args.tokenizer_dropout_rate > 0.0:
        sp_model_kwargs = {"enable_sampling": True, "alpha": model_args.tokenizer_dropout_rate}
        logger.info(f"Tokenizer BPE dropout enabled with rate (alpha): {model_args.tokenizer_dropout_rate}. Passing sp_model_kwargs: {sp_model_kwargs}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name or model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        **(sp_model_kwargs if sp_model_kwargs else {})
    )
    
    flax_model_path = os.path.join(model_args.model_name_or_path, "flax_model.msgpack")
    
    # Load model with CFPR wrapper if enabled
    if model_args.use_cfpr and FlaxCFPRIterativeT5 is not None:
        logger.info(f"🔄 Loading model with CFPR wrapper for TPU training...")
        cfpr_config = {
            'enabled': True,
            'num_cycles_train': model_args.cfpr_num_cycles_train,
            'num_cycles_inference': model_args.cfpr_num_cycles_train,  # Use same for training
            'adaptive_stopping_inference': False,  # Disable for training consistency
            'convergence_threshold': 0.98,
            'controller_hidden_size': model_args.cfpr_controller_hidden_size,
            'show_visualization': model_args.cfpr_show_visualization
        }
        model = FlaxCFPRIterativeT5.from_pretrained(
            model_args.model_name_or_path,
            cfpr_config,
            config_path=None,
            cfpr_params_dir=model_args.cfpr_params_load_dir,
            seed=42,
            dtype=getattr(jnp, model_args.dtype),
            from_pt=not os.path.exists(flax_model_path),
        )
        logger.info(f"✓ Loaded seq2seq model with CFPR ({model_args.cfpr_num_cycles_train} cycles) for TPU")
    else:
        if model_args.use_cfpr and FlaxCFPRIterativeT5 is None:
            logger.warning("⚠️ CFPR requested but FlaxCFPRIterativeT5 not available. Using standard model.")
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
    
    train_dataset = load_and_process_dataset(data_args.train_file, tokenizer, data_args, config, shift_tokens_right_fn)
    
    num_epochs = int(training_args.num_train_epochs)
    train_batch_size = int(training_args.per_device_train_batch_size) * jax.device_count()
    steps_per_epoch = len(train_dataset) // train_batch_size
    
    if steps_per_epoch == 0:
        logger.warning(f"Dataset too small. No training steps. Saving original model.")
        if jax.process_index() == 0:
            if model_args.use_cfpr and model_args.cfpr_params_save_dir:
                model.save_pretrained(training_args.output_dir, params=model.params, save_cfpr_params_to=model_args.cfpr_params_save_dir)
            else:
                model.save_pretrained(training_args.output_dir, params=model.params)
            tokenizer.save_pretrained(training_args.output_dir)
        return

    learning_rate_fn = create_learning_rate_fn(len(train_dataset), train_batch_size, num_epochs, training_args.warmup_steps, training_args.learning_rate)
    
    # Create separate CFPR learning rate schedule if specified
    cfpr_learning_rate_fn = None
    if model_args.use_cfpr and model_args.cfpr_learning_rate is not None:
        cfpr_learning_rate_fn = create_learning_rate_fn(len(train_dataset), train_batch_size, num_epochs, training_args.warmup_steps, model_args.cfpr_learning_rate)
        logger.info(f"Using separate CFPR learning rate: {model_args.cfpr_learning_rate} (T5 learning rate: {training_args.learning_rate})")
    elif model_args.use_cfpr:
        logger.info(f"Using same learning rate for both CFPR and T5 parameters: {training_args.learning_rate}")
    
    optimizer = create_optimizer(learning_rate_fn, training_args.weight_decay, cfpr_learning_rate_fn)
    
    # Add dropout_rng to state for gradient noise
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
            train_step, 
            apply_fn=model.__call__, 
            learning_rate_fn=learning_rate_fn,
            add_gradient_noise=model_args.add_gradient_noise,
            gradient_noise_scale=model_args.gradient_noise_scale,
            use_cfpr=model_args.use_cfpr
        ), 
        axis_name="batch", 
        donate_argnums=(0,)
    )
    state = jax_utils.replicate(state)
    
    rng = jax.random.PRNGKey(42)
    
    # <--- Enhanced Training Logging Block --->
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {num_epochs}")
    logger.info(f"  Batch size per device = {training_args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size = {train_batch_size}")
    logger.info(f"  Total optimization steps = {steps_per_epoch * num_epochs}")
    
    # CFPR-specific logging
    if model_args.use_cfpr and FlaxCFPRIterativeT5 is not None:
        logger.info("***** CFPR Training Configuration *****")
        logger.info(f"  CFPR Enabled: {model_args.use_cfpr}")
        logger.info(f"  CFPR Training Cycles: {model_args.cfpr_num_cycles_train}")
        logger.info(f"  CFPR Controller Hidden Size: {model_args.cfpr_controller_hidden_size}")
        logger.info(f"  CFPR Visualization: {model_args.cfpr_show_visualization}")
        logger.info("  Expected: Each training step will run multiple CFPR cycles")
        logger.info(f"  Expected: ~{model_args.cfpr_num_cycles_train}x computational overhead per step")
    else:
        logger.info("  CFPR: Disabled (standard T5 training)")
    # <------------------------------>
    
    for epoch in tqdm(range(num_epochs), desc="Epoch ...", position=0):
        rng, input_rng = jax.random.split(rng)
        train_loader = data_loader(input_rng, train_dataset, train_batch_size, shuffle=True)
        
        with tqdm(range(steps_per_epoch), desc="Training...", position=1, leave=False) as train_progress:
            for _ in train_progress:
                batch = next(train_loader)
                state, train_metric = p_train_step(state, shard(batch))
                train_metric = unreplicate(train_metric)
                loss_value = float(train_metric['loss'])
                is_cfpr = bool(train_metric.get('is_cfpr', False))
                
                # Enhanced progress display with CFPR information
                if is_cfpr:
                    train_progress.set_postfix(loss=f"{loss_value:.4f}", mode="CFPR")
                else:
                    train_progress.set_postfix(loss=f"{loss_value:.4f}", mode="STD")

        final_loss = float(train_metric['loss'])
        final_lr = float(train_metric['learning_rate'])
        final_is_cfpr = bool(train_metric.get('is_cfpr', False))
        
        # Enhanced epoch summary with CFPR information
        if final_is_cfpr:
            logger.info(f"Epoch {epoch + 1}/{num_epochs} | Loss: {final_loss:.4f}, LR: {final_lr:.6f} | Mode: CFPR ({model_args.cfpr_num_cycles_train} cycles)")
        else:
            logger.info(f"Epoch {epoch + 1}/{num_epochs} | Loss: {final_loss:.4f}, LR: {final_lr:.6f} | Mode: Standard T5")
        if jax.process_index() == 0:
            params = jax.device_get(jax.tree_util.tree_map(lambda x: x[0], state.params))
            if model_args.use_cfpr and model_args.cfpr_params_save_dir:
                model.save_pretrained(training_args.output_dir, params=params, save_cfpr_params_to=model_args.cfpr_params_save_dir)
            else:
                model.save_pretrained(training_args.output_dir, params=params)
            tokenizer.save_pretrained(training_args.output_dir)

if __name__ == "__main__":
    main()