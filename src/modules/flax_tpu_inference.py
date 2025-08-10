#!/usr/bin/env python3
"""
flax_tpu_inference.py - Run inference using Flax model on TPU (Optimized Version)
"""
import math
import argparse
import os
import pandas as pd
import numpy as np
import logging

# Set environment variables BEFORE importing JAX
os.environ['JAX_PLATFORMS'] = ''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings

# Block torch_xla from being loaded and force JAX to use correct libtpu
import sys
# Remove torch_xla from sys.modules if it's already loaded
modules_to_remove = [key for key in sys.modules.keys() if key.startswith('torch_xla')]
for module in modules_to_remove:
    del sys.modules[module]

# Set the correct TPU library path for JAX
os.environ['TPU_LIBRARY_PATH'] = '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so'

# Now import JAX and related libraries
import jax
import jax.numpy as jnp
from flax import jax_utils
from flax.training.common_utils import shard
from datasets import Dataset
from tqdm import tqdm
from transformers import FlaxAutoModelForSeq2SeqLM, AutoConfig, AutoTokenizer
try:
    from .flax_cfpr_wrapper import FlaxCFPRIterativeT5
except ImportError:
    # Fallback for when script is run directly
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    try:
        from flax_cfpr_wrapper import FlaxCFPRIterativeT5
    except ImportError as e:
        print(f"Failed to import CFPR wrapper: {e}")
        FlaxCFPRIterativeT5 = None

logger = logging.getLogger(__name__)

def data_loader(rng, dataset, batch_size):
    """A simple and fast data loader for a pre-formatted dataset."""
    steps_per_epoch = math.ceil(len(dataset) / batch_size)

    indices = np.arange(len(dataset))
    
    for i in range(steps_per_epoch):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        batch_indices = indices[start_idx:end_idx]
        yield dataset[batch_indices]


def run_inference(
    model,
    tokenizer,
    dataset_file,
    batch_size=8,
    num_return_sequences=3,
    num_beams=3,
    temperature=1.0,
    max_input_length=3000,
    max_output_length=600,
    use_diverse_beam_search=False,
    num_beam_groups=1,
    diversity_penalty=0.0
):
    def preprocess_function(examples):
        return tokenizer(
            examples["prompt"],
            max_length=max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="np"
        )

    original_df = pd.read_csv(dataset_file)
    dataset = Dataset.from_pandas(original_df)

    encoded_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=[col for col in dataset.column_names if col not in ['input_ids', 'attention_mask']]
    )
    encoded_dataset.set_format(type="numpy", columns=["input_ids", "attention_mask"])

    replicated_params = jax_utils.replicate(model.params)
    
    gen_kwargs = {
        "max_length": max_output_length,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
    }
    
    if use_diverse_beam_search and num_beams > 1:
        logger.info(f"Using Diverse Beam Search: groups={num_beam_groups}, penalty={diversity_penalty}")
        gen_kwargs.update({
            "num_beam_groups": num_beam_groups,
            "diversity_penalty": diversity_penalty,
            "do_sample": False
        })
    elif temperature > 0.0 and num_beams == 1:
        gen_kwargs.update({"do_sample": True, "temperature": temperature})
    else:
        gen_kwargs.update({"do_sample": False})

    def generate_step(params, batch):
        return model.generate(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            **gen_kwargs
        ).sequences

    p_generate_step = jax.pmap(generate_step, "batch")

    num_devices = jax.local_device_count()
    total_batch_size = batch_size * num_devices
    
    pred_loader = data_loader(jax.random.PRNGKey(0), encoded_dataset, total_batch_size)
    
    all_predictions = []
    pbar_total = math.ceil(len(encoded_dataset) / total_batch_size)
    pbar = tqdm(total=pbar_total, desc='TPU Predicting')

    for batch in pred_loader:
        batch_size_unpadded = batch["input_ids"].shape[0]
        pad_len = -batch_size_unpadded % num_devices
        
        if pad_len > 0:
            padded_batch = jax.tree_map(
                lambda x: np.pad(x, ((0, pad_len), (0, 0)), mode='constant', constant_values=tokenizer.pad_token_id if x.dtype==np.int32 else 0),
                batch
            )
        else:
            padded_batch = batch

        pred_ids = p_generate_step(replicated_params, shard(padded_batch))
        
        decoded_ids = pred_ids.reshape(-1, *pred_ids.shape[2:])
        if pad_len > 0:
            decoded_ids = decoded_ids[:-pad_len]
        
        decoded_texts = tokenizer.batch_decode(decoded_ids, skip_special_tokens=True)
        
        for i in range(0, len(decoded_texts), num_return_sequences):
            all_predictions.append(decoded_texts[i : i + num_return_sequences])
            
        pbar.update(1)
    pbar.close()

    pred_cols = [f"raw_prediction_text_{i+1}" for i in range(num_return_sequences)]
    predictions_df = pd.DataFrame(all_predictions, columns=pred_cols)
    
    final_df = pd.concat([original_df.iloc[:len(predictions_df)], predictions_df], axis=1)
    return final_df


def main():
    parser = argparse.ArgumentParser(description='Run inference using Flax model on TPU')
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--input_file', required=True)
    parser.add_argument('--output_file', required=True)
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size *per device*')
    # <--- KEY FIX: Add dtype argument --->
    parser.add_argument('--dtype', type=str, default='float32', help='Model dtype (e.g., bfloat16, float32)')
    parser.add_argument('--num_return_sequences', type=int, default=3)
    parser.add_argument('--num_beams', type=int, default=3)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--max_input_length', type=int, default=3000)
    parser.add_argument('--max_output_length', type=int, default=600)
    parser.add_argument('--use_diverse_beam_search', action='store_true')
    parser.add_argument('--num_beam_groups', type=int, default=1)
    parser.add_argument('--diversity_penalty', type=float, default=0.0)
    parser.add_argument('--model_type', type=str, default='seq2seq', help='Model type (seq2seq or causal_lm)')
    parser.add_argument('--tokenizer_dropout_enabled', action='store_true', help="Enable tokenizer BPE dropout.")
    parser.add_argument('--tokenizer_dropout_rate', type=float, default=0.1, help="Rate for tokenizer BPE dropout.")
    parser.add_argument('--cfpr_params_dir', type=str, help="Directory containing CFPR parameters to load (for incremental learning)")
    
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logger.info(f"JAX devices: {jax.devices()}")

    # <--- KEY FIX: Use the dtype argument when loading the model --->
    logger.info(f"Loading model from {args.model_path} with dtype: {args.dtype}")
    
    # Check if this is a CFPR model by looking for CFPR config file
    cfpr_config_path = os.path.join(args.model_path, "cfpr_config.json")
    use_cfpr = os.path.exists(cfpr_config_path) and FlaxCFPRIterativeT5 is not None
    
    if use_cfpr:
        import json
        with open(cfpr_config_path, 'r') as f:
            cfpr_config = json.load(f)
        
        logger.info(f"🔄 Loading CFPR model for inference with {cfpr_config.get('num_cycles_inference', 6)} cycles")
        model = FlaxCFPRIterativeT5.from_pretrained(
            args.model_path, 
            cfpr_config,
            config_path=None,
            cfpr_params_dir=args.cfpr_params_dir,
            seed=42,
            dtype=getattr(jnp, args.dtype),
            from_pt=False  # Should be Flax format
        )
        logger.info("✅ CFPR model loaded for inference")
    else:
        logger.info("Loading standard T5 model (no CFPR)")
        model = FlaxAutoModelForSeq2SeqLM.from_pretrained(args.model_path, dtype=getattr(jnp, args.dtype))
    
    # Load tokenizer with optional dropout
    sp_model_kwargs = {}
    if args.tokenizer_dropout_enabled and args.tokenizer_dropout_rate > 0.0:
        sp_model_kwargs = {"enable_sampling": True, "alpha": args.tokenizer_dropout_rate}
        logger.info(f"Tokenizer BPE dropout enabled with rate (alpha): {args.tokenizer_dropout_rate}. Passing sp_model_kwargs: {sp_model_kwargs}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, **(sp_model_kwargs if sp_model_kwargs else {}))
    
    results_df = run_inference(
        model=model,
        tokenizer=tokenizer,
        dataset_file=args.input_file,
        batch_size=args.batch_size,
        num_return_sequences=args.num_return_sequences,
        num_beams=args.num_beams,
        temperature=args.temperature,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        use_diverse_beam_search=args.use_diverse_beam_search,
        num_beam_groups=args.num_beam_groups,
        diversity_penalty=args.diversity_penalty,
    )

    logger.info(f"Saving {len(results_df)} results to {args.output_file}")
    results_df.to_csv(args.output_file, index=False)
    logger.info("Done!")

if __name__ == "__main__":
    main()