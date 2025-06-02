#!/usr/bin/env python3
"""
flax_tpu_inference.py - Run inference using Flax model on TPU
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
from transformers import (
    FlaxAutoModelForSeq2SeqLM,
    AutoTokenizer,
    T5Tokenizer,
    T5TokenizerFast
)
try:
    from src.modules.config import MODEL_SETTINGS
    # Output_to_grid and apply_decoder_description are no longer used here directly for final output.
    # Grid_utils might still be needed if grid_starting_index logic depends on specific parsing rules.
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.modules.config import MODEL_SETTINGS
import logging

logger = logging.getLogger(__name__)

os.environ['JAX_PLATFORMS'] = ''

def load_tokenizer(model_path):
    """Attempt to load tokenizer with fallbacks and apply dropout if configured."""
    model_settings_from_config = MODEL_SETTINGS
    model_specific_settings = None
    for key in model_settings_from_config:
        if model_path == key or model_path in key or key in model_path:
            model_specific_settings = model_settings_from_config[key]
            break

    dropout_inference_config = model_specific_settings.get('tokenizer_dropout', {}).get('inference', {'enabled': False, 'rate': 0.1}) if model_specific_settings else {'enabled': False, 'rate': 0.1}

    sp_model_kwargs = {}
    if dropout_inference_config.get('enabled', False) and dropout_inference_config.get('rate') is not None:
        sp_model_kwargs = {"enable_sampling": True, "alpha": dropout_inference_config['rate']}
        logger.info(f"Tokenizer BPE dropout enabled for {model_path} with rate: {dropout_inference_config['rate']}")
        print(f"Tokenizer BPE dropout enabled for {model_path} with rate: {dropout_inference_config['rate']}")


    try:
        return AutoTokenizer.from_pretrained(model_path, **sp_model_kwargs)
    except Exception as e:
        print(f"Error loading AutoTokenizer: {e}")
        try:
            return T5Tokenizer.from_pretrained(model_path, **sp_model_kwargs)
        except Exception as e:
            print(f"Error loading T5Tokenizer: {e}")
            try:
                return T5TokenizerFast.from_pretrained(model_path, **sp_model_kwargs)
            except Exception as e:
                print(f"Error loading T5TokenizerFast: {e}")
                raise ValueError("Failed to load any tokenizer.")

def run_inference_df_flax(
    df, # Not used directly, dataset_file is used to load
    dataset_file,
    model,
    tokenizer,
    total_items=None, # Not used
    batch_size=2,
    num_generations=3,
    num_beams=3,
    temperature=1,
    max_input_length=3000,
    max_output_length=600,
    grid_starting_index=4, # This is for initial text cleanup, can stay
    verbose=False, # Not used
    arc_challenge=True, # Used for grid_starting_index
    release_tpu=True,
    return_generation_probs=True # For model.generate options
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
    num_return_sequences = num_generations # For clarity
    num_devices = jax.local_device_count()

    # Ensure batch_size is per device for TPU
    per_device_eval_batch_size = batch_size 
    # Total batch size across all devices for data loading
    eval_batch_size_for_loader = per_device_eval_batch_size * num_devices 

    dataframe = pd.read_csv(dataset_file, compression='gzip' if dataset_file.endswith('.gz') else None)
    dataset = Dataset.from_pandas(dataframe)
    
    # Keep original columns for final output, remove them after tokenization for model input
    columns_to_keep_for_output = ['task_key', 'decoder'] 
    columns_for_model = [col for col in dataset.column_names if col not in columns_to_keep_for_output]
    
    encoded_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=columns_for_model # Remove text columns, keep only tokenized fields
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

    # Determine if sampling should be enabled based on num_beams, and (top_k/top_p)
    # If temperature is non-positive, force greedy decoding (do_sample=False)
    should_try_sampling = bool((num_beams == 1) and ((num_generations > 1) or \
                               (temperature > 0.0) or \
                               (top_k is not None and top_k > 0) or \
                               (top_p is not None and 0.0 < top_p < 1.0)))

    # Initialize gen_kwargs with common parameters
    gen_kwargs = {
        "max_length": max_output_length,
        "num_beams": num_beams,
        "num_return_sequences": num_generations,
    }

    # Explicitly handle temperature and do_sample interaction
    if temperature <= 0.0:
        gen_kwargs["do_sample"] = False
        # Do NOT set `temperature` in gen_kwargs if it's 0.0 as it's not a valid parameter for greedy decoding
    else:
        gen_kwargs["do_sample"] = should_try_sampling
        gen_kwargs["temperature"] = float(temperature)
        
        # If do_sample is False (e.g., only num_beams > 1 for beam search, or simple greedy),
        # then temperature is not used for `generate` method, so it can be omitted.
        if not gen_kwargs["do_sample"]:
            gen_kwargs.pop("temperature", None) # Remove temperature if not sampling

    # p_generate_step needs to be defined after gen_kwargs are constructed
    p_generate_step = jax.pmap(generate_step, axis_name="batch")

    def get_predictions_dataset_texts(pred_dataset_tokenized, original_input_df, eval_batch_size_total):
        input_rng = jax.random.PRNGKey(0) # RNG for data loader if shuffling (not used here)
        # Use eval_batch_size_total for the data_loader, as it expects total batch size
        pred_loader = data_loader(input_rng, pred_dataset_tokenized, eval_batch_size_total, drop_last=False)
        pred_steps = math.ceil(len(pred_dataset_tokenized) / eval_batch_size_total)

        all_raw_text_predictions_grouped = [] # List of lists: [[texts_for_prompt1], [texts_for_prompt2], ...]
        
        pbar = tqdm(total=pred_steps, desc=f'TPU Predicting for {dataset_file}')

        for batch_num in range(pred_steps):
            try:
                batch = next(pred_loader) # batch contains 'input_ids', 'attention_mask'
                # custom_pad_shard_unpad expects model.params, batch, num_devices, min_device_batch
                outputs_dict = custom_pad_shard_unpad(state.params, batch, num_devices, min_device_batch=1)
                
                generated_ids_padded = outputs_dict['sequences'] # Shape: (batch_size_in_step, num_return_sequences, seq_len)
                                                              # batch_size_in_step is the actual number of prompts processed (after padding removal)
                
                # Reshape generated_ids for easier decoding if it's flat
                # Assuming generated_ids_padded is (num_prompts_in_batch * num_return_sequences, seq_len)
                # This should be (num_prompts_in_batch, num_return_sequences, seq_len)
                # The custom_pad_shard_unpad should ensure this shape.

                num_prompts_in_this_batch_output = generated_ids_padded.shape[0]

                for i in range(num_prompts_in_this_batch_output):
                    raw_texts_for_this_input = []
                    for seq_idx in range(gen_kwargs["num_return_sequences"]):
                        pred_ids_one_sequence = generated_ids_padded[i, seq_idx]
                        decoded_text = tokenizer.decode(pred_ids_one_sequence, skip_special_tokens=True)
                        # Don't trim here - let output_to_grid handle prefix removal
                        raw_texts_for_this_input.append(decoded_text)
                    all_raw_text_predictions_grouped.append(raw_texts_for_this_input)
                
                pbar.update(1)

            except StopIteration:
                logger.warning("StopIteration encountered in pred_loader. This might mean dataset size issues.")
                break # Should not happen if pred_steps is correct
            except Exception as e:
                logger.error(f"Error processing batch {batch_num + 1}: {e}", exc_info=True)
                # Add placeholders for failed batch to maintain length alignment
                # Determine how many items were expected in this batch
                start_idx = batch_num * eval_batch_size_total
                end_idx = min((batch_num + 1) * eval_batch_size_total, len(pred_dataset_tokenized))
                num_items_in_failed_batch = end_idx - start_idx
                empty_preds_for_one_input = ["ERROR_GENERATING"] * gen_kwargs["num_return_sequences"]
                for _ in range(num_items_in_failed_batch):
                    all_raw_text_predictions_grouped.append(empty_preds_for_one_input)
                continue
        pbar.close()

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
        pred_text_cols = [f"raw_prediction_text_{j+1}" for j in range(1, max_preds_per_input + 1)]
        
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

    # Call the modified prediction function
    # Pass original dataframe (`dataframe`) to get 'task_key' and 'decoder'
    results_df = get_predictions_dataset_texts(encoded_dataset, dataframe, eval_batch_size_for_loader)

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
    parser.add_argument('--num_generations', type=int, default=3, help='Number of sequences to generate per input')
    parser.add_argument('--num_beams', type=int, default=3, help='Number of beams for beam search')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for generation')
    parser.add_argument('--max_input_length', type=int, default=3000, help='Maximum input sequence length')
    parser.add_argument('--max_output_length', type=int, default=600, help='Maximum output sequence length')
    parser.add_argument('--grid_starting_index', type=int, default=4, help='Starting index for trimming raw text output (model specific)')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output (currently unused)')
    parser.add_argument('--no_arc_challenge', action='store_true', help='Disable ARC challenge mode for grid_starting_index')
    parser.add_argument('--keep_tpu', action='store_true', help='Keep TPU resources after completion')
    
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
    tokenizer = load_tokenizer(args.model_path)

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
        num_generations=args.num_generations,
        num_beams=args.num_beams,
        temperature=args.temperature,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        grid_starting_index=args.grid_starting_index,
        arc_challenge=not args.no_arc_challenge,
        release_tpu=not args.keep_tpu
    )

    print(f"Saving raw text results to {args.output_file}")
    results_df.to_csv(args.output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()