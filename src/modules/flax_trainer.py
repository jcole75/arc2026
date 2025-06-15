print("****************** flax_trainer.py -- Training script for TPU using Flax.")
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import datasets
import jax
# import jax.distributed
import jax.numpy as jnp
import numpy as np
import optax
import transformers
import pandas as pd
from datasets import Dataset, load_dataset
from flax import jax_utils, traverse_util
from flax.jax_utils import pad_shard_unpad
from flax.training import train_state
from flax.training.common_utils import get_metrics, onehot, shard, shard_prng_key
from transformers import (
    AutoConfig,
    FlaxAutoModelForSeq2SeqLM,
    HfArgumentParser,
)
try:
    from .tokenizer_utils import load_tokenizer
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.modules.tokenizer_utils import load_tokenizer
from transformers.utils import send_example_telemetry

import threading

# Check if we're in a TPU environment before clearing TPU variables
def check_tpu_environment():
    # Check environment variables
    tpu_env_vars = ['TPU_NAME', 'COLAB_TPU_ADDR', 'TPU_WORKER_ID']
    if any(os.environ.get(var) for var in tpu_env_vars):
        return True
    
    # Check for TPU device files
    import glob
    tpu_devices = glob.glob('/dev/accel*')
    if tpu_devices:
        print(f"Found TPU devices: {tpu_devices}")
        return True
    
    return False

# Set JAX to auto-detect available backends instead of forcing specific ones
print("Setting JAX to auto-detect available backends")
os.environ['JAX_PLATFORMS'] = ''  # Let JAX choose the best available backend

def cleanup_and_initialize_jax():
    """Clean up any existing JAX state and initialize fresh."""
    print("Cleaning up and initializing JAX...")
    
    # Check for TPU environment variables
    print("Checking TPU environment variables:")
    tpu_env_vars = ['TPU_NAME', 'COLAB_TPU_ADDR', 'TPU_WORKER_ID', 'TPU_WORKER_HOSTNAMES']
    for var in tpu_env_vars:
        value = os.environ.get(var)
        print(f"  {var}: {value}")
    
    try:
        # Clear any existing JAX backend state
        import jax._src.xla_bridge as xb
        if hasattr(xb, '_backends'):
            xb._backends = {}
        if hasattr(xb, '_backend_lock'):
            xb._backend_lock = threading.Lock()
        print("Cleared JAX backend state")
    except Exception as e:
        print(f"Warning: Could not clear JAX backend state: {e}")
    
    # Try to initialize TPU if available
    import glob
    tpu_devices = glob.glob('/dev/accel*')
    if tpu_devices:
        print(f"TPU devices detected: {tpu_devices}")
        try:
            print("Attempting TPU initialization...")
            # Try multiple TPU initialization methods
            try:
                import jax.tools.colab_tpu
                jax.tools.colab_tpu.setup_tpu()
                print("TPU setup via colab_tpu completed")
            except:
                # Alternative TPU initialization - try multiple approaches
                print("Trying alternative TPU initialization methods...")
                
                # First try: let JAX auto-detect
                os.environ['JAX_PLATFORMS'] = ''
                print("Set JAX_PLATFORMS='' for auto-detection")
                
                # Keep JAX_PLATFORMS empty to let JAX auto-detect
                print("Keeping JAX_PLATFORMS empty for auto-detection")
        except Exception as e:
            print(f"TPU setup failed: {e}")
    else:
        print("No TPU devices found")
    
    try:
        # Force JAX to initialize with available backends
        devices = jax.local_devices()
        print(f"JAX initialized successfully. Available devices: {devices}")
        print(f"JAX backend: {jax.default_backend()}")
        return True
    except Exception as e:
        print(f"JAX initialization error: {e}")
        
        # If TPU is busy, try to use it anyway by clearing the platform setting
        if "already in use" in str(e):
            print("TPU appears to be in use, trying to proceed anyway...")
            print("Note: TPU training may run slower if TPU is shared with another process")
        
        print("Falling back to CPU backend...")
        try:
            os.environ['JAX_PLATFORMS'] = 'cpu'
            devices = jax.local_devices()
            print(f"JAX CPU fallback successful. Available devices: {devices}")
            return True
        except Exception as e2:
            print(f"CPU fallback also failed: {e2}")
            raise

logger = logging.getLogger(__name__)

@dataclass
class TrainingArguments:
    output_dir: str = field(
        metadata={"help": "The output directory where the model predictions and checkpoints will be written."}
    )
    per_device_train_batch_size: int = field(
        default=8, metadata={"help": "Batch size per GPU/TPU core/CPU for training."}
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={
            "help": "Number of updates steps to accumulate before performing a backward/update pass."
        },
    )
    learning_rate: float = field(default=5e-5, metadata={"help": "The initial learning rate for AdamW."})
    weight_decay: float = field(default=0.0, metadata={"help": "Weight decay for AdamW."})
    num_train_epochs: float = field(default=3.0, metadata={"help": "Total number of training epochs to perform."})
    warmup_steps: int = field(default=0, metadata={"help": "Linear warmup over warmup_steps."})
    logging_steps: int = field(default=500, metadata={"help": "Log every X updates steps."})
    save_steps: int = field(default=500, metadata={"help": "Save checkpoint every X updates steps."})
    gradient_checkpointing: bool = field(
        default=False,
        metadata={
            "help": "Use gradient checkpointing to save memory at the expense of slower backward pass."
        },
    )
    filter_datasets_for_max_tokens: bool = field(default=False, metadata={"help": "Filters datasets for max tokens."})
    shuffle_training_data: bool = field(default=False, metadata={"help": "Shuffle the training data."})

    def __post_init__(self):
        self.output_dir = os.path.expanduser(self.output_dir)

@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        metadata={"help": "The model checkpoint for weights initialization."}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Where to store the pretrained models downloaded from s3"}
    )
    dtype: Optional[str] = field(
        default="float32",
        metadata={"help": "Floating-point format for model weights and training. Choose from [float32, float16, bfloat16]."}
    )
    tokenizer_dropout_enabled: Optional[bool] = field(
        default=None, metadata={"help": "Whether to enable tokenizer dropout."}
    )
    tokenizer_dropout_rate: Optional[float] = field(
        default=None, metadata={"help": "Tokenizer dropout rate."}
    )

@dataclass
class DataTrainingArguments:
    train_file: str = field(metadata={"help": "The input training data file (a text file)."})
    max_source_length: int = field(
        default=1024,
        metadata={"help": "The maximum total input sequence length after tokenization."}
    )
    max_target_length: int = field(
        default=128,
        metadata={"help": "The maximum total sequence length for target text after tokenization."}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."}
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )

class TrainState(train_state.TrainState):
    dropout_rng: jnp.ndarray

    def replicate(self):
        return jax_utils.replicate(self).replace(dropout_rng=shard_prng_key(self.dropout_rng))

def setup_logging(log_level):
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=log_level,
    )
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)

def load_and_process_dataset(file_name, tokenizer, data_args, training_args):
    def normalize_string(text):
        text = str(text) if not isinstance(text, str) else text
        text = text.replace('\\n', '\n').replace('\n', '\\n')
        text = text.replace('\\t', '\t').replace('\t', '\\t')
        text = text.replace('\\"', '"').replace('"', '\\"')
        text = text.replace("\\'", "'").replace("'", "\\'")
        text = text.replace('\x00', '')
        return ' '.join(text.split())

    def filter_df_for_max_tokens(df, prompt_max_tokens: int, correct_answer_max_tokens: int):
        return df[
            (df['prompt'].apply(lambda x: len(tokenizer.tokenize(x))) <= prompt_max_tokens) &
            (df['correct_answer'].apply(lambda x: len(tokenizer.tokenize(x))) <= correct_answer_max_tokens)
        ]

    def preprocess_function(examples):
        # Memory efficient: tokenize without padding first, pad only when batching
        model_inputs = tokenizer(
            examples["prompt"], 
            max_length=data_args.max_source_length, 
            padding=False,  # Don't pad here - do it at batch time
            truncation=True, 
            return_tensors=None  # Return Python lists, convert later
        )
        
        # Tokenize labels without creating separate dict
        label_inputs = tokenizer(
            text_target=examples["correct_answer"], 
            max_length=data_args.max_target_length, 
            padding=False,  # Don't pad here - do it at batch time
            truncation=True, 
            return_tensors=None  # Return Python lists, convert later
        )
        
        # Keep as lists for now - conversion to arrays happens during data loading
        
        # Directly assign without intermediate variables
        model_inputs["labels"] = label_inputs["input_ids"]
        
        # Process decoder_input_ids for each example in the batch
        if isinstance(label_inputs["input_ids"], list) and isinstance(label_inputs["input_ids"][0], list):
            # Batch processing - apply shift_tokens_right to each example
            model_inputs["decoder_input_ids"] = [
                shift_tokens_right_fn(
                    np.array([example], dtype=np.int32), config.pad_token_id, config.decoder_start_token_id
                )[0].tolist() for example in label_inputs["input_ids"]
            ]
        else:
            # Single example processing
            model_inputs["decoder_input_ids"] = shift_tokens_right_fn(
                np.array([label_inputs["input_ids"]], dtype=np.int32), config.pad_token_id, config.decoder_start_token_id
            )[0].tolist()
        
        model_inputs["decoder_attention_mask"] = label_inputs["attention_mask"]
        
        # Clean up intermediate dict to free memory
        del label_inputs
        return model_inputs

    df = pd.read_csv(file_name, compression='gzip') if file_name.endswith('.gz') else pd.read_csv(file_name)
    df = df[['prompt', 'correct_answer']]
    df['prompt'] = df['prompt'].apply(normalize_string)
    df['correct_answer'] = df['correct_answer'].apply(normalize_string)

    if training_args.filter_datasets_for_max_tokens:
        df = filter_df_for_max_tokens(df, data_args.max_source_length, data_args.max_target_length)

    dataset = Dataset.from_pandas(df)
    # Use remove_columns in map to get rid of original text columns and any lingering index columns
    dataset = dataset.map(
        preprocess_function,
        batched=True,
        num_proc=1, #data_args.preprocessing_num_workers, # hangs if use more than 1 for some reason
        remove_columns=dataset.column_names, # <--- Key change: remove ALL original columns
        load_from_cache_file=not data_args.overwrite_cache,
        desc="Running tokenizer on dataset",
    )    
    # dataset = dataset.map(preprocess_function, batched=True)
    return dataset #dataset.remove_columns(['prompt', 'correct_answer'])

def create_learning_rate_fn(train_ds_size, train_batch_size, num_train_epochs, num_warmup_steps, learning_rate):
    steps_per_epoch = train_ds_size // train_batch_size
    num_train_steps = steps_per_epoch * num_train_epochs
    warmup_fn = optax.linear_schedule(init_value=0.0, end_value=learning_rate, transition_steps=num_warmup_steps)
    decay_fn = optax.linear_schedule(
        init_value=learning_rate, end_value=0, transition_steps=num_train_steps - num_warmup_steps
    )
    return optax.join_schedules(schedules=[warmup_fn, decay_fn], boundaries=[num_warmup_steps])

def create_optimizer(learning_rate_fn, weight_decay):
    def decay_mask_fn(params):
        flat_params = traverse_util.flatten_dict(params)
        layer_norm_names = ["layernorm", "layer_norm", "ln"]
        layer_norm_params = {
            layer[-2:]
            for name in layer_norm_names
            for layer in flat_params.keys()
            if name in "".join(layer).lower()
        }
        return traverse_util.unflatten_dict(
            {path: (path[-1] != "bias" and path[-2:] not in layer_norm_params) for path in flat_params}
        )

    return optax.adamw(
        learning_rate=learning_rate_fn,
        b1=0.95,
        b2=0.95,
        eps=1e-8,
        weight_decay=weight_decay,
        mask=decay_mask_fn,
    )

def loss_fn(logits, labels, padding_mask, label_smoothing_factor=0.1):
    vocab_size = logits.shape[-1]
    confidence = 1.0 - label_smoothing_factor
    low_confidence = (1.0 - confidence) / (vocab_size - 1)
    normalizing_constant = -(
        confidence * jnp.log(confidence) + (vocab_size - 1) * low_confidence * jnp.log(low_confidence + 1e-20)
    )
    soft_labels = onehot(labels, vocab_size, on_value=confidence, off_value=low_confidence)
    loss = optax.softmax_cross_entropy(logits, soft_labels) - normalizing_constant
    return (loss * padding_mask).sum(), padding_mask.sum()

def train_step(state, batch, label_smoothing_factor, apply_fn, learning_rate_fn):
    dropout_rng, new_dropout_rng = jax.random.split(state.dropout_rng)

    def compute_loss(params):
        labels = batch.pop("labels")
        logits = apply_fn(**batch, params=params, dropout_rng=dropout_rng, train=True)[0]
        loss, num_labels = loss_fn(logits, labels, batch["decoder_attention_mask"], label_smoothing_factor)
        return loss, num_labels

    grad_fn = jax.value_and_grad(compute_loss, has_aux=True)
    (loss, num_labels), grad = grad_fn(state.params)
    num_labels, loss, grad = jax.lax.psum((num_labels, loss, grad), "batch")
    loss, grad = jax.tree_util.tree_map(lambda x: x / num_labels, (loss, grad))
    new_state = state.apply_gradients(grads=grad, dropout_rng=new_dropout_rng)
    metrics = {"loss": loss, "learning_rate": learning_rate_fn(state.step)}
    return new_state, metrics

def data_loader(rng: jax.random.PRNGKey, dataset: Dataset, batch_size: int, shuffle: bool = False, drop_last=True, collate_fn=None):
    batch_idx = jax.random.permutation(rng, len(dataset)) if shuffle else np.arange(len(dataset))
    if drop_last:
        steps_per_epoch = len(dataset) // batch_size
        batch_idx = batch_idx[:steps_per_epoch * batch_size]  # Keep only full batches
        batch_idx = batch_idx.reshape((steps_per_epoch, batch_size))
    else:
        batch_idx = np.array_split(batch_idx, math.ceil(len(dataset) / batch_size))
    
    for idx in batch_idx: # Iterate over pre-split batch indices
        batch_data = dataset[idx]  # Get raw batch data
        if collate_fn:
            # Convert to list of dicts for collator
            batch_list = [dict(zip(batch_data.keys(), values)) for values in zip(*batch_data.values())]
            yield collate_fn(batch_list)
        else:
            yield {k: np.array(v, dtype=np.int32) if k in ['input_ids', 'attention_mask', 'labels'] else np.array(v) for k, v in batch_data.items()}

from functools import partial
from tqdm import tqdm
from flax.jax_utils import unreplicate

config = None
data_args = None
training_args = None

def create_data_collator(tokenizer, max_source_length, max_target_length):
    """Memory-efficient data collator that pads to the maximum length in each batch"""
    def collate_fn(batch):
        # Find max lengths in this batch
        max_input_len = min(max_source_length, max(len(item["input_ids"]) for item in batch))
        max_label_len = min(max_target_length, max(len(item["labels"]) for item in batch))
        max_decoder_len = min(max_target_length, max(len(item["decoder_input_ids"]) for item in batch))
        
        # Pad each item to batch maximums
        collated = {}
        for key in batch[0].keys():
            sequences = [item[key] for item in batch]
            
            if key in ["input_ids", "attention_mask"]:
                pad_length = max_input_len
            elif key in ["labels", "decoder_input_ids", "decoder_attention_mask"]:
                pad_length = max_label_len if key == "labels" else max_decoder_len
            else:
                pad_length = max(len(seq) for seq in sequences)
            
            # Pad sequences
            padded_sequences = []
            for seq in sequences:
                padding_length = pad_length - len(seq)
                if padding_length > 0:
                    if key in ["input_ids", "decoder_input_ids", "labels"]:
                        padded = np.pad(seq, (0, padding_length), constant_values=tokenizer.pad_token_id)
                    else:  # attention masks
                        padded = np.pad(seq, (0, padding_length), constant_values=0)
                else:
                    padded = seq[:pad_length]  # Truncate if too long
                padded_sequences.append(padded)
            
            collated[key] = np.array(padded_sequences, dtype=np.int32)
        
        return collated
    
    return collate_fn

def main():
    # jax.distributed.initialize()
    global config, data_args, training_args
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    # Load configuration from the JSON file
    config_file = sys.argv[1]
    with open(config_file, 'r') as f:
        config_dict = json.load(f)

    # Parse arguments using only model_name_or_path for ModelArguments
    model_args = ModelArguments(**config_dict['model_args'])
    data_args = DataTrainingArguments(**config_dict['data_args'])
    training_args = TrainingArguments(**config_dict['training_args'])
    print(model_args)
    send_example_telemetry("run training", model_args, data_args, framework="flax")

    # Clean up and initialize JAX before using any JAX functions
    cleanup_and_initialize_jax()
    
    # Log detailed device information
    devices = jax.local_devices()
    print(f"JAX Backend: {jax.default_backend()}")
    print(f"Device count: {jax.device_count()}")
    print(f"Local device count: {jax.local_device_count()}")
    print(f"Available devices: {devices}")
    for i, device in enumerate(devices):
        print(f"  Device {i}: {device.device_kind} - {device}")
    
    setup_logging(logging.INFO if jax.process_index() == 0 else logging.ERROR)

    logger.info(f"Training parameters {training_args}")

    config = AutoConfig.from_pretrained(model_args.config_name)

    # Load tokenizer using centralized utility
    # Override dropout settings if provided via model args
    override_kwargs = {}
    if hasattr(model_args, 'tokenizer_dropout_enabled') and model_args.tokenizer_dropout_enabled and \
       hasattr(model_args, 'tokenizer_dropout_rate') and model_args.tokenizer_dropout_rate is not None:
        override_kwargs = {"enable_sampling": True, "alpha": model_args.tokenizer_dropout_rate}
        logger.info(f"Tokenizer BPE dropout enabled with rate: {model_args.tokenizer_dropout_rate}")

    tokenizer = load_tokenizer(model_args.tokenizer_name or model_args.model_name_or_path, mode='train', **override_kwargs)

    # Check if flax_model.msgpack exists
    flax_model_path = os.path.join(model_args.model_name_or_path, "flax_model.msgpack")
    use_from_pt = not os.path.exists(flax_model_path)

    model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
        model_args.model_name_or_path, seed=42, dtype=getattr(jnp, model_args.dtype), from_pt=use_from_pt
    )

    if training_args.gradient_checkpointing:
        model.enable_gradient_checkpointing()

    if model.config.decoder_start_token_id is None:
        raise ValueError("decoder_start_token_id must be defined")

    global shift_tokens_right_fn
    model_module = __import__(model.__module__, fromlist=["shift_tokens_right"])
    shift_tokens_right_fn = getattr(model_module, "shift_tokens_right")

    train_dataset = load_and_process_dataset(data_args.train_file, tokenizer, data_args, training_args)

    rng = jax.random.PRNGKey(42)
    rng, dropout_rng = jax.random.split(rng)

    num_epochs = int(training_args.num_train_epochs)
    train_batch_size = int(training_args.per_device_train_batch_size) * jax.device_count()
    steps_per_epoch = len(train_dataset) // train_batch_size

    learning_rate_fn = create_learning_rate_fn(
        len(train_dataset), train_batch_size, num_epochs, training_args.warmup_steps, training_args.learning_rate
    )
    optimizer = create_optimizer(learning_rate_fn, training_args.weight_decay)

    state = TrainState.create(apply_fn=model.__call__, params=model.params, tx=optimizer, dropout_rng=dropout_rng)
    p_train_step = jax.pmap(
        partial(train_step, label_smoothing_factor=0.1, apply_fn=model.__call__, learning_rate_fn=learning_rate_fn),
        axis_name="batch",
        donate_argnums=(0,),
    )
    state = state.replicate()

    # Create memory-efficient data collator
    data_collator = create_data_collator(tokenizer, data_args.max_source_length, data_args.max_target_length)

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {num_epochs}")
    logger.info(f"  Instantaneous batch size per device = {training_args.per_device_train_batch_size}")
    logger.info(f"  Total batch size (all devices) = {train_batch_size}")
    logger.info(f"  Gradient accumulation steps = {training_args.gradient_accumulation_steps}")
    logger.info(f"  Total effective batch size = {train_batch_size * training_args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {steps_per_epoch * num_epochs}")

    for epoch in tqdm(range(num_epochs), desc="Epoch ...", position=0):
        rng, input_rng = jax.random.split(rng)
        train_loader = data_loader(
            input_rng, 
            train_dataset, 
            train_batch_size, 
            shuffle=training_args.shuffle_training_data, 
            drop_last=True,
            collate_fn=data_collator  # Use memory-efficient collator
        )

        for _ in tqdm(range(steps_per_epoch), desc="Training...", position=1, leave=False):
            state, train_metric = p_train_step(state, shard(next(train_loader)))

        logger.info(f"Epoch... ({epoch + 1}/{num_epochs} | Loss: {unreplicate(train_metric)['loss']}, Learning Rate: {unreplicate(train_metric)['learning_rate']})")
        model.save_pretrained(training_args.output_dir, params=jax.device_get(jax.tree_util.tree_map(lambda x: x[0], state.params)))
        tokenizer.save_pretrained(training_args.output_dir)

if __name__ == "__main__":
    main()