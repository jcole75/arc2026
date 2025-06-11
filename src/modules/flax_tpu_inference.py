### File: ./src/modules/flax_tpu_inference.py ###
#!/usr/bin/env python3
"""
flax_tpu_inference.py - Run inference using Flax model on TPU

CHANGELOG - OOM Handling Implementation:
- Added automatic Out-of-Memory (OOM) error detection and handling
- Implements adaptive batch sizing that automatically reduces batch size when OOM occurs
- Includes exponential backoff retry mechanism for failed batches
- Configurable OOM parameters: reduction_factor, min_batch_size, max_retries
- Comprehensive logging for OOM events and batch size adjustments
- Graceful fallback with error placeholders when retries exhausted

Key Features:
- is_oom_error(): Detects OOM-related errors from various backends
- calculate_reduced_batch_size(): Smart batch size reduction logic
- wait_with_exponential_backoff(): Prevents resource contention
- get_predictions_dataset_texts_with_adaptive_batching(): Main adaptive processing loop
"""
import math
import argparse
import os
import pandas as pd
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import jax_utils
from flax.jax_utils import pad_shard_unpad
from flax.training import train_state
from flax.training.common_utils import get_metrics, onehot, shard, shard_prng_key
from datasets import load_dataset, Dataset
from tqdm import tqdm
from transformers import FlaxAutoModelForSeq2SeqLM
import time
try:
    from .tokenizer_utils import load_tokenizer
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.modules.tokenizer_utils import load_tokenizer
import logging

logger = logging.getLogger(__name__)

os.environ['JAX_PLATFORMS'] = ''

# load_tokenizer function removed - now using centralized tokenizer_utils.load_tokenizer

def is_oom_error(error):
    """
    Detect if an error is related to Out of Memory (OOM).
    
    Args:
        error: Exception object to check
        
    Returns:
        bool: True if the error is likely an OOM error
    """
    error_str = str(error).lower()
    oom_keywords = [
        'out of memory',
        'oom',
        'memory allocation',
        'insufficient memory',
        'memory error',
        'cuda out of memory',
        'device memory',
        'xla::client_library_error',
        'resource exhausted',
        'failed to allocate',
        'memory limit exceeded'
    ]
    return any(keyword in error_str for keyword in oom_keywords)

def calculate_reduced_batch_size(current_batch_size, reduction_factor=0.5, min_batch_size=1):
    """
    Calculate a reduced batch size for retry after OOM.
    
    Args:
        current_batch_size: Current batch size that caused OOM
        reduction_factor: Factor to reduce batch size by (default 0.5 = 50% reduction)
        min_batch_size: Minimum allowable batch size
        
    Returns:
        int: New reduced batch size
    """
    new_batch_size = max(int(current_batch_size * reduction_factor), min_batch_size)
    return new_batch_size

def wait_with_exponential_backoff(attempt, base_wait=1.0, max_wait=30.0):
    """
    Wait with exponential backoff before retrying.
    
    Args:
        attempt: Current attempt number (0-indexed)
        base_wait: Base wait time in seconds
        max_wait: Maximum wait time in seconds
    """
    wait_time = min(base_wait * (2 ** attempt), max_wait)
    logger.info(f"Waiting {wait_time:.1f}s before retry (attempt {attempt + 1})")
    time.sleep(wait_time)

def run_inference_df_flax(
    df, # Not used directly, dataset_file is used to load
    dataset_file,
    model,
    tokenizer,
    total_items=None, # Not used
    batch_size=2,
    num_return_sequences=3,
    num_beams=3,
    temperature=1,
    max_input_length=3000,
    max_output_length=600,
    grid_starting_index=4, # This is for initial text cleanup, can stay
    verbose=False, # Not used
    arc_challenge=True, # Used for grid_starting_index
    release_tpu=True,
    return_generation_probs=True, # For model.generate options
    use_diverse_beam_search=False,
    num_beam_groups=1,
    diversity_penalty=0.0,
    # OOM handling parameters
    oom_reduction_factor=0.5,
    min_batch_size=1,
    max_oom_retries=3
):
    class TrainState(train_state.TrainState):
        dropout_rng: jnp.ndarray

        def replicate(self):
            return jax_utils.replicate(self).replace(dropout_rng=shard_prng_key(self.dropout_rng))

    def data_loader(rng: jax.random.PRNGKey, dataset: Dataset, batch_size: int, shuffle: bool = False, drop_last=False):
        if shuffle:
            batch_idx = jax.random.permutation(rng, len(dataset))
            batch_idx = np.asarray(batch_idx)
        else:
            batch_idx = np.arange(len(dataset))

        total_size = len(dataset)
        # Corrected steps_per_epoch calculation for drop_last=False
        if drop_last:
            steps_per_epoch = total_size // batch_size
            # Slice batch_idx only if drop_last is True and there's a remainder
            if total_size % batch_size != 0:
                 batch_idx = batch_idx[:steps_per_epoch * batch_size]
        else:
            steps_per_epoch = (total_size + batch_size - 1) // batch_size


        # Reshape or split batch_idx
        if drop_last and total_size % batch_size == 0 : # or steps_per_epoch * batch_size == total_size: # if it's perfectly divisible
            batch_idx_chunks = [batch_idx[i:i+batch_size] for i in range(0, total_size, batch_size)]
        elif drop_last and total_size % batch_size != 0: # if drop_last and not perfectly divisible
             batch_idx_chunks = [batch_idx[i:i+batch_size] for i in range(0, steps_per_epoch * batch_size, batch_size)]
        else: # Not drop_last
            batch_idx_chunks = np.array_split(batch_idx, steps_per_epoch)


        for idx_chunk in batch_idx_chunks:
            batch = dataset[idx_chunk] # Use the chunk directly
            batch = {k: np.array(v) for k, v in batch.items()}
            yield batch


    def generate_step(params, batch):
        model.params = params
        outputs = model.generate(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_dict_in_generate=return_generation_probs,
            output_scores=return_generation_probs,
            **gen_kwargs # Use the constructed gen_kwargs
        )
        return outputs

    def custom_pad_shard_unpad(params, batch, num_devices, min_device_batch):
        total_batch_size = batch['input_ids'].shape[0]
        
        pad_size = 0
        if total_batch_size % num_devices != 0:
            pad_size = num_devices - (total_batch_size % num_devices)
            batch = jax.tree_map(
                lambda x: np.pad(x, ((0, pad_size),) + ((0, 0),) * (len(x.shape) - 1)), 
                batch
            )
        
        device_batch_size = (total_batch_size + pad_size) // num_devices
        
        device_batches = jax.tree_map(
            lambda x: x.reshape(num_devices, device_batch_size, *x.shape[1:]), 
            batch
        )
        
        device_outputs = p_generate_step(params, device_batches)
        
        # Consolidate outputs back from devices
        if isinstance(device_outputs, dict) and 'sequences' in device_outputs: # Common case for generate
            combined_sequences = device_outputs['sequences'].reshape(-1, gen_kwargs["num_return_sequences"], device_outputs['sequences'].shape[-1])

            if pad_size > 0:
                outputs = {'sequences': combined_sequences[:-(pad_size)]}
            else:
                outputs = {'sequences': combined_sequences}

        elif not isinstance(device_outputs, dict): # If generate returns tensor directly
            combined_tensor = device_outputs.reshape(-1, *device_outputs.shape[2:])
            if pad_size > 0:
                 outputs = combined_tensor[:-(pad_size)]
            else:
                outputs = combined_tensor
        else: # Other dict structures, less common for .generate()
            outputs = jax.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), device_outputs)
            if pad_size > 0:
                 outputs = jax.tree_map(lambda x: x[:-pad_size], outputs)

        return outputs


    def preprocess_function(examples):
        inputs = examples[prompt_field]
        model_inputs = tokenizer(
            inputs,
            max_length=max_input_length,
            padding="max_length", # Pad to max_length for static shapes on TPU
            truncation=True,
            return_tensors="np" # JAX needs NumPy arrays
        )
        return model_inputs

    prompt_field = "prompt" # Assuming the input CSV has a "prompt" column
    num_devices = jax.local_device_count()

    # Ensure batch_size is per device for TPU
    per_device_eval_batch_size = batch_size 
    # Total batch size across all devices for data loading
    eval_batch_size_for_loader = per_device_eval_batch_size * num_devices 

    dataframe = pd.read_csv(dataset_file, compression='gzip' if dataset_file.endswith('.gz') else None)
    dataset = Dataset.from_pandas(dataframe)

    # Keep original columns for final output, remove them after tokenization for model input
    # The columns_to_keep_for_output are used later for reconstructing the output CSV,
    # they should not be part of the dataset fed to the model.
    # columns_to_keep_for_output = ['task_key', 'decoder'] # This definition is fine for later.

    # The preprocess_function returns {'input_ids': ..., 'attention_mask': ...}
    # We want the encoded_dataset to *only* contain these.
    # So, we remove all columns from the original `dataset`.
    encoded_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset.column_names
    )

    optimizer = optax.adam(learning_rate=0.001) # Dummy optimizer, not used for inference
    dropout_rng = jax.random.PRNGKey(0) # Dummy RNG
    state = TrainState.create(
        apply_fn=model.__call__,
        params=model.params,
        tx=optimizer,
        dropout_rng=dropout_rng
    )
    state = state.replicate() # Replicate model state for all devices

    # Initialize gen_kwargs with common parameters
    gen_kwargs = {
        "max_length": max_output_length,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
    }
    
    # Check for diverse beam search configuration
    if use_diverse_beam_search and num_beams > 1:
        logger.info(f"✅ Using Diverse Beam Search on TPU with {num_beam_groups} groups and penalty {diversity_penalty}.")
        if num_beams % num_beam_groups != 0:
            raise ValueError(f"For diverse beam search, num_beams ({num_beams}) must be divisible by num_beam_groups ({num_beam_groups}).")
        
        # In diverse beam search, num_return_sequences must equal num_beams.
        if num_return_sequences != num_beams:
            logger.warning(f"⚠️ For diverse beam search, num_return_sequences ({num_return_sequences}) must be equal to num_beams ({num_beams}). Adjusting.")
            gen_kwargs["num_return_sequences"] = num_beams

        gen_kwargs["num_beam_groups"] = num_beam_groups
        gen_kwargs["diversity_penalty"] = diversity_penalty
        gen_kwargs["do_sample"] = False  # Diverse beam search is not compatible with sampling
    else:
        # Standard beam search or sampling logic
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            is_sampling_params_set = (temperature is not None and temperature > 0.0)
            if num_beams == 1 and is_sampling_params_set:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
            else:  # Beam search or greedy
                gen_kwargs["do_sample"] = False

    # p_generate_step needs to be defined after gen_kwargs are constructed
    p_generate_step = jax.pmap(generate_step, axis_name="batch")

    def get_predictions_dataset_texts_with_adaptive_batching(pred_dataset_tokenized, original_input_df, initial_batch_size):
        """
        Run inference with adaptive batch sizing to handle OOM errors.
        Automatically reduces batch size and retries when OOM occurs.
        """
        current_batch_size = initial_batch_size
        min_batch_size_param = min_batch_size
        max_retries = max_oom_retries
        all_raw_text_predictions_grouped = []
        
        # Process data in chunks with current batch size
        total_samples = len(pred_dataset_tokenized)
        processed_samples = 0
        
        logger.info(f"Starting inference with initial batch size: {current_batch_size}")
        
        while processed_samples < total_samples:
            remaining_samples = total_samples - processed_samples
            actual_batch_size = min(current_batch_size, remaining_samples)
            
            # Create batch slice
            batch_start = processed_samples
            batch_end = processed_samples + actual_batch_size
            batch_dataset = pred_dataset_tokenized.select(range(batch_start, batch_end))
            
            # Create data loader for this batch
            input_rng = jax.random.PRNGKey(0)
            batch_loader = data_loader(input_rng, batch_dataset, actual_batch_size, drop_last=False)
            
            retry_count = 0
            batch_success = False
            
            while retry_count <= max_retries and not batch_success:
                try:
                    logger.info(f"Processing batch {batch_start}-{batch_end-1} (size: {actual_batch_size})")
                    
                    # Get the batch data
                    batch = next(batch_loader)
                    
                    # Run inference with OOM protection
                    outputs_dict = custom_pad_shard_unpad(state.params, batch, num_devices, min_device_batch=1)
                    
                    # Process the results
                    generated_ids_padded = outputs_dict['sequences']
                    num_prompts_in_this_batch_output = generated_ids_padded.shape[0]

                    for i in range(num_prompts_in_this_batch_output):
                        raw_texts_for_this_input = []
                        for seq_idx in range(gen_kwargs["num_return_sequences"]):
                            pred_ids_one_sequence = generated_ids_padded[i, seq_idx]
                            decoded_text = tokenizer.decode(pred_ids_one_sequence, skip_special_tokens=True)
                            raw_texts_for_this_input.append(decoded_text)
                        all_raw_text_predictions_grouped.append(raw_texts_for_this_input)
                    
                    # Success! Move to next batch
                    processed_samples += actual_batch_size
                    batch_success = True
                    logger.info(f"✅ Batch completed successfully. Progress: {processed_samples}/{total_samples}")
                    
                except Exception as e:
                    if is_oom_error(e):
                        logger.warning(f"🔴 OOM error detected on batch {batch_start}-{batch_end-1}: {e}")
                        
                        if current_batch_size <= min_batch_size_param:
                            logger.error(f"❌ Cannot reduce batch size below {min_batch_size_param}. Failing batch.")
                            # Add error placeholders for this batch
                            empty_preds_for_one_input = ["OOM_ERROR"] * gen_kwargs["num_return_sequences"]
                            for _ in range(actual_batch_size):
                                all_raw_text_predictions_grouped.append(empty_preds_for_one_input)
                            processed_samples += actual_batch_size
                            batch_success = True
                        else:
                            # Reduce batch size and retry
                            old_batch_size = current_batch_size
                            current_batch_size = calculate_reduced_batch_size(current_batch_size, oom_reduction_factor, min_batch_size_param)
                            logger.info(f"🔄 Reducing batch size from {old_batch_size} to {current_batch_size}")
                            
                            # Recalculate actual batch size and recreate loader
                            actual_batch_size = min(current_batch_size, remaining_samples)
                            batch_end = processed_samples + actual_batch_size
                            batch_dataset = pred_dataset_tokenized.select(range(batch_start, batch_end))
                            batch_loader = data_loader(input_rng, batch_dataset, actual_batch_size, drop_last=False)
                            
                            retry_count += 1
                            if retry_count <= max_retries:
                                wait_with_exponential_backoff(retry_count - 1)
                    else:
                        logger.error(f"❌ Non-OOM error in batch {batch_start}-{batch_end-1}: {e}", exc_info=True)
                        retry_count += 1
                        if retry_count <= max_retries:
                            logger.info(f"Retrying batch due to error (attempt {retry_count}/{max_retries})")
                            wait_with_exponential_backoff(retry_count - 1)
                        else:
                            logger.error(f"Max retries exceeded for batch {batch_start}-{batch_end-1}")
                            # Add error placeholders for this batch
                            empty_preds_for_one_input = ["ERROR_GENERATING"] * gen_kwargs["num_return_sequences"]
                            for _ in range(actual_batch_size):
                                all_raw_text_predictions_grouped.append(empty_preds_for_one_input)
                            processed_samples += actual_batch_size
                            batch_success = True

        # Align predictions with original_input_df
        if len(all_raw_text_predictions_grouped) != len(original_input_df):
            logger.warning(f"Output length mismatch: {len(all_raw_text_predictions_grouped)} predictions for {len(original_input_df)} inputs. Padding/truncating.")
            if len(all_raw_text_predictions_grouped) > len(original_input_df):
                all_raw_text_predictions_grouped = all_raw_text_predictions_grouped[:len(original_input_df)]
            else:
                missing_count = len(original_input_df) - len(all_raw_text_predictions_grouped)
                empty_preds_for_one_input = [""] * gen_kwargs["num_return_sequences"]
                all_raw_text_predictions_grouped.extend([empty_preds_for_one_input] * missing_count)

        # Create DataFrame for raw text predictions
        max_preds_per_input = gen_kwargs["num_return_sequences"]
        pred_text_cols = [f"raw_prediction_text_{j+1}" for j in range(max_preds_per_input)]
        
        output_rows = []
        for i in range(len(original_input_df)):
            task_key = original_input_df.iloc[i]['task_key']
            decoder_str = original_input_df.iloc[i]['decoder']
            prompt_str = original_input_df.iloc[i].get('prompt', 'PROMPT_NOT_AVAILABLE')  # Get prompt from input
            
            row_data = {'task_key': task_key, 'decoder': decoder_str, 'prompt': prompt_str}
            raw_texts = all_raw_text_predictions_grouped[i]
            for j in range(max_preds_per_input):
                row_data[pred_text_cols[j]] = raw_texts[j] if j < len(raw_texts) else ""
            output_rows.append(row_data)
            
        results_df = pd.DataFrame(output_rows)
        return results_df

    # Call the adaptive batching prediction function
    # Pass original dataframe (`dataframe`) to get 'task_key' and 'decoder'
    results_df = get_predictions_dataset_texts_with_adaptive_batching(encoded_dataset, dataframe, eval_batch_size_for_loader)

    if release_tpu:
        print("Releasing TPU resources...")
        del model, state, p_generate_step, tokenizer # p_generate_step was defined inside run_inference_df_flax
        import gc
        gc.collect()
        # jax.clear_backends() # May not be necessary / could be too aggressive

    return results_df

def main():
    parser = argparse.ArgumentParser(description='Run inference using Flax model on TPU')
    parser.add_argument('--model_path', required=True, help='Path to the model checkpoint')
    parser.add_argument('--input_file', required=True, help='Input CSV file with prompts')
    parser.add_argument('--output_file', required=True, help='Output file to save results (raw texts)')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size per device')
    parser.add_argument('--num_return_sequences', type=int, default=3, help='Number of sequences to generate per input')
    parser.add_argument('--num_beams', type=int, default=3, help='Number of beams for beam search')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for generation')
    parser.add_argument('--max_input_length', type=int, default=3000, help='Maximum input sequence length')
    parser.add_argument('--max_output_length', type=int, default=600, help='Maximum output sequence length')
    parser.add_argument('--grid_starting_index', type=int, default=4, help='Starting index for trimming raw text output (model specific)')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output (currently unused)')
    parser.add_argument('--no_arc_challenge', action='store_true', help='Disable ARC challenge mode for grid_starting_index')
    parser.add_argument('--keep_tpu', action='store_true', help='Keep TPU resources after completion')
    parser.add_argument('--use_diverse_beam_search', action='store_true', help='Enable diverse beam search for Flax/TPU inference')
    parser.add_argument('--num_beam_groups', type=int, default=1, help='Number of groups for diverse beam search')
    parser.add_argument('--diversity_penalty', type=float, default=0.0, help='Diversity penalty for diverse beam search')
    # OOM handling arguments
    parser.add_argument('--oom_reduction_factor', type=float, default=0.5, help='Factor to reduce batch size by when OOM occurs (default: 0.5)')
    parser.add_argument('--min_batch_size', type=int, default=1, help='Minimum batch size before giving up (default: 1)')
    parser.add_argument('--max_oom_retries', type=int, default=3, help='Maximum number of retries for OOM errors (default: 3)')
    
    args = parser.parse_args()

    print(f"Loading model from {args.model_path}")
    flax_model_path = os.path.join(args.model_path, "flax_model.msgpack")
    pytorch_model_path = os.path.join(args.model_path, "pytorch_model.bin")
    
    use_from_pt = not os.path.exists(flax_model_path)
    if use_from_pt and not os.path.exists(pytorch_model_path):
        # If neither flax_model.msgpack nor pytorch_model.bin exists, this will likely fail.
        # Add a check or rely on from_pretrained to handle this.
        print(f"Warning: Neither flax_model.msgpack nor pytorch_model.bin found in {args.model_path}. Load might fail.")

    model = FlaxAutoModelForSeq2SeqLM.from_pretrained(args.model_path, from_pt=use_from_pt)
    tokenizer = load_tokenizer(args.model_path, mode='inference')  # Use centralized utility

    print(f"Reading input file: {args.input_file}")
    # df is passed but not directly used by run_inference_df_flax; dataset_file is used instead.
    # This is okay as run_inference_df_flax re-reads it.
    df_unused = pd.read_csv(args.input_file) 

    results_df = run_inference_df_flax(
        df=df_unused, 
        dataset_file=args.input_file,
        model=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_return_sequences=args.num_return_sequences,
        num_beams=args.num_beams,
        temperature=args.temperature,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        grid_starting_index=args.grid_starting_index,
        arc_challenge=not args.no_arc_challenge,
        release_tpu=not args.keep_tpu,
        use_diverse_beam_search=args.use_diverse_beam_search,
        num_beam_groups=args.num_beam_groups,
        diversity_penalty=args.diversity_penalty,
        oom_reduction_factor=args.oom_reduction_factor,
        min_batch_size=args.min_batch_size,
        max_oom_retries=args.max_oom_retries
    )

    print(f"Saving raw text results to {args.output_file}")
    results_df.to_csv(args.output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()