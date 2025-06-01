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
    from src.modules.grid_utils import output_to_grid
    from src.modules.transformations import apply_decoder_description
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.modules.config import MODEL_SETTINGS
    from src.modules.grid_utils import output_to_grid
    from src.modules.transformations import apply_decoder_description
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
    df,
    dataset_file,
    model,
    tokenizer,
    total_items=None,
    batch_size=2,
    num_generations=3,
    num_beams=3,
    temperature=1,
    max_input_length=3000,
    max_output_length=600,
    grid_starting_index=4,
    verbose=False,
    arc_challenge=True,
    release_tpu=True,
    return_generation_probs=True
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
        steps_per_epoch = (total_size + batch_size - 1) // batch_size
        if drop_last and total_size % batch_size != 0:
            total_size = steps_per_epoch * batch_size

        batch_idx = [batch_idx[i:i+batch_size] for i in range(0, total_size, batch_size)]
        
        for idx in range(len(batch_idx)):
            batch = dataset[batch_idx[idx]]
            batch = {k: np.array(v) for k, v in batch.items()}
            yield batch

    def generate_step(params, batch):
        model.params = params
        outputs = model.generate(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_dict_in_generate=return_generation_probs,
            output_scores=return_generation_probs,
            **gen_kwargs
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
        
        if isinstance(device_outputs, dict):
            outputs = {
                k: jax.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), v)
                for k, v in device_outputs.items()
            }
            if pad_size > 0:
                outputs = {k: v[:-pad_size] for k, v in outputs.items()}
        else:
            outputs = jax.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), device_outputs)
            if pad_size > 0:
                outputs = outputs[:-pad_size]
        
        return outputs

    def preprocess_function(examples):
        inputs = examples[prompt_field]
        model_inputs = tokenizer(
            inputs,
            max_length=max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="np"
        )
        return model_inputs

    prompt_field = "prompt"
    num_return_sequences = num_generations
    num_devices = jax.local_device_count()

    per_device_eval_batch_size = batch_size
    eval_batch_size = per_device_eval_batch_size * num_devices

    # Load and process dataset
    dataframe = pd.read_csv(dataset_file, compression='gzip' if dataset_file.endswith('.gz') else None)
    dataset = Dataset.from_pandas(dataframe)
    encoded_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=[col for col in dataset.column_names if col not in ['input_ids', 'attention_mask']]
    )

    # Initialize optimizer and state
    optimizer = optax.adam(learning_rate=0.001)
    dropout_rng = jax.random.PRNGKey(0)
    state = TrainState.create(
        apply_fn=model.__call__,
        params=model.params,
        tx=optimizer,
        dropout_rng=dropout_rng
    )
    state = state.replicate()

    p_generate_step = jax.pmap(generate_step, axis_name="batch")

    gen_kwargs = {
        "max_length": max_output_length,
        "temperature": temperature,
        "num_return_sequences": num_return_sequences,
        "num_beams": num_beams,
    }

    def get_predictions_dataset(pred_dataset, dataset_file, prompt_field, eval_batch_size=8):
        input_rng = jax.random.PRNGKey(0)
        pred_loader = data_loader(input_rng, pred_dataset, eval_batch_size, drop_last=False)
        pred_steps = math.ceil(len(pred_dataset) / eval_batch_size)

        all_predictions = []  # Store all predictions for proper organization
        current_dataset_index = 0
        
        pbar = tqdm(total=pred_steps, desc=f'Predicting for {dataset_file}')

        for _ in range(pred_steps):
            try:
                batch = next(pred_loader)
                outputs = custom_pad_shard_unpad(state.params, batch, num_devices, min_device_batch=1)
                
                if isinstance(outputs, dict):
                    generated_ids = outputs['sequences']
                else:
                    generated_ids = outputs

                batch_size = generated_ids.shape[0] // gen_kwargs["num_return_sequences"]
                pred_generations = jax.device_get(generated_ids.reshape(batch_size, gen_kwargs["num_return_sequences"], gen_kwargs["max_length"]))

                for batch_idx in range(batch_size):
                    predictions_for_this_input = []
                    for seq_idx in range(gen_kwargs["num_return_sequences"]):
                        pred = pred_generations[batch_idx, seq_idx]
                        decoded_text = tokenizer.decode(pred, skip_special_tokens=True)
                        trimmed_text = ' '.join(decoded_text.strip().split(' ')[grid_starting_index if arc_challenge else 0:])
                        
                        # Convert text to grid
                        grid = output_to_grid(trimmed_text)
                        if grid is not None:
                            predictions_for_this_input.append(grid)
                    
                    all_predictions.append(predictions_for_this_input)
                    current_dataset_index += 1

                pbar.update(1)

            except Exception as e:
                print(f"Error processing batch: {e}")
                continue

        pbar.close()

        # Read original CSV to get decoder information
        original_df = pd.read_csv(dataset_file)
        
        # Apply decoder transformations and create final predictions
        final_predictions = []
        for i, predictions_for_input in enumerate(all_predictions):
            if i < len(original_df):
                # Get decoder for this input
                decoder_str = original_df.iloc[i].get('decoder', '[]')
                try:
                    import ast
                    decoder = ast.literal_eval(decoder_str) if decoder_str != '[]' else []
                except:
                    decoder = []
                
                # Apply decoder transformation to each prediction
                decoded_predictions = []
                for grid in predictions_for_input:
                    decoded_grid = apply_decoder_description(grid, decoder)
                    decoded_predictions.append(decoded_grid)
                
                final_predictions.append(decoded_predictions)
            else:
                final_predictions.append(predictions_for_input)

        # Create predictions DataFrame with proper column structure
        max_predictions = max(len(preds) for preds in final_predictions) if final_predictions else gen_kwargs["num_return_sequences"]
        column_names = [f"predictions{i}" for i in range(1, max_predictions + 1)]
        
        predictions_data = []
        for predictions_for_input in final_predictions:
            row = []
            for i in range(max_predictions):
                if i < len(predictions_for_input):
                    row.append(str(predictions_for_input[i]))
                else:
                    row.append("")  # Empty string for missing predictions
            predictions_data.append(row)
        
        predictions_df = pd.DataFrame(predictions_data, columns=column_names)
        
        # Combine with original data
        result_df = pd.concat([original_df, predictions_df], axis=1)
        result_df = result_df.reset_index(drop=True)

        return result_df

    results_df = get_predictions_dataset(encoded_dataset, dataset_file, prompt_field, eval_batch_size)

    if release_tpu:
        print("Releasing TPU resources...")
        del model, state, p_generate_step, tokenizer
        import gc
        gc.collect()

    return results_df

def main():
    parser = argparse.ArgumentParser(description='Run inference using Flax model on TPU')
    parser.add_argument('--model_path', required=True, help='Path to the model checkpoint')
    parser.add_argument('--input_file', required=True, help='Input CSV file with prompts')
    parser.add_argument('--output_file', required=True, help='Output file to save results')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size per device')
    parser.add_argument('--num_generations', type=int, default=3, help='Number of sequences to generate per input')
    parser.add_argument('--num_beams', type=int, default=3, help='Number of beams for beam search')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for generation')
    parser.add_argument('--max_input_length', type=int, default=3000, help='Maximum input sequence length')
    parser.add_argument('--max_output_length', type=int, default=600, help='Maximum output sequence length')
    parser.add_argument('--grid_starting_index', type=int, default=4, help='Starting index for grid')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    parser.add_argument('--no_arc_challenge', action='store_true', help='Disable ARC challenge mode')
    parser.add_argument('--keep_tpu', action='store_true', help='Keep TPU resources after completion')
    
    args = parser.parse_args()

    print(f"Loading model from {args.model_path}")
    # Check if flax_model.msgpack exists
    flax_model_path = os.path.join(args.model_path, "flax_model.msgpack")
    use_from_pt = not os.path.exists(flax_model_path)

    model = FlaxAutoModelForSeq2SeqLM.from_pretrained(args.model_path, from_pt=use_from_pt)
    tokenizer = load_tokenizer(args.model_path)

    print(f"Reading input file: {args.input_file}")
    df = pd.read_csv(args.input_file)

    results_df = run_inference_df_flax(
        df=df,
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
        verbose=args.verbose,
        arc_challenge=not args.no_arc_challenge,
        release_tpu=not args.keep_tpu,
        return_generation_probs=True
    )

    print(f"Saving results to {args.output_file}")
    results_df.to_csv(args.output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()