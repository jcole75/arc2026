#!/usr/bin/env python3
"""Static inference worker script for distributed processing."""

import os
import sys
import warnings
import torch
import signal
import time
import traceback
import tqdm
from random import randint

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers") 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, T5TokenizerFast, T5Tokenizer
from torch.cuda import empty_cache
from src.modules.config import MODEL_SETTINGS
import logging

# Import project modules
from .grid_utils import makeprompt, output_to_grid
from .transformations import apply_decoder_description, mix_augms

logger = logging.getLogger(__name__)

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Inference timeout reached, exiting...")
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

def load_tokenizer(model_path):
    model_specific_settings = None
    for key in MODEL_SETTINGS:
        if model_path == key or model_path in key or key in model_path:
            model_specific_settings = MODEL_SETTINGS[key]
            break

    dropout_config = model_specific_settings.get('tokenizer_dropout', {'enabled': False, 'rate': 0.1}) if model_specific_settings else {'enabled': False, 'rate': 0.1}

    sp_model_kwargs = {}
    if dropout_config.get('enabled', False) and dropout_config.get('rate') is not None:
        sp_model_kwargs = {"enable_sampling": True, "alpha": dropout_config['rate']}
        logger.info(f"Tokenizer BPE dropout enabled for {model_path} with rate: {dropout_config['rate']}")
        print(f"Tokenizer BPE dropout enabled for {model_path} with rate: {dropout_config['rate']}")

    for tokenizer_class in [AutoTokenizer, T5Tokenizer, T5TokenizerFast]:
        try:
            current_call_args = {**sp_model_kwargs} # Start with dropout args if any

            # Apply legacy=False and use_fast=True consistently, similar to inference_worker_old.py
            if tokenizer_class == AutoTokenizer:
                current_call_args['legacy'] = False
                current_call_args['use_fast'] = True
            elif tokenizer_class in [T5Tokenizer, T5TokenizerFast]:
                current_call_args['legacy'] = False
            
            tokenizer = tokenizer_class.from_pretrained(model_path, **current_call_args)
            logger.info(f"Successfully loaded tokenizer for {model_path} with {tokenizer_class.__name__} and args: {current_call_args}")
            return tokenizer
        except Exception as e:
            logger.debug(f"Failed to load tokenizer for {model_path} with {tokenizer_class.__name__} and args {current_call_args}: {e}")
            continue
    raise RuntimeError(f"Could not load tokenizer for {model_path}")

def get_model(model_path, rank, use_torch_compile=False):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    if use_torch_compile and hasattr(torch, 'compile'):
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"[Rank {rank}] Warning: torch.compile failed: {e}")
    
    return model, tokenizer, device

def dynamic_batch_worker(task_list, max_tokens_per_batch):
    batches = []
    current_batch_tasks = []
    current_batch_tokens = 0
    
    for task_item in task_list:
        task_prompt = makeprompt(task_item)
        if not task_prompt or "[prompt_error]" in task_prompt:
            continue
            
        estimated_tokens = len(task_prompt.split())
        
        if current_batch_tokens + estimated_tokens > max_tokens_per_batch and current_batch_tasks:
            batches.append(current_batch_tasks)
            current_batch_tasks = [task_item]
            current_batch_tokens = estimated_tokens
        else:
            current_batch_tasks.append(task_item)
            current_batch_tokens += estimated_tokens
    
    if current_batch_tasks:
        batches.append(current_batch_tasks)
        
    return batches

def multipredict(model, tokenizer, device, input_tasks, num_beams=1, num_return_sequences=1,
                 top_k=None, top_p=None, temperature=1.0, max_generation_length=600,
                 max_input_length=2048, use_mixed_precision=False):
    if not input_tasks:
        return []
        
    prompts_to_process = []
    valid_task_indices = []
    for i, task_dict in enumerate(input_tasks):
        prompt = makeprompt(task_dict)
        if prompt and "[prompt_error]" not in prompt and "[no_valid_train_examples]" not in prompt and "[missing_input]" not in prompt:
            prompts_to_process.append(prompt)
            valid_task_indices.append(i)
            # Debug: Show sample prompt
            if i == 0:
                print(f"[DEBUG] Sample prompt: {prompt[:300]}...")
        else:
            print(f"[DEBUG] Invalid prompt for task {i}: {prompt[:100]}...")

    default_grid_output = [[[0]] for _ in range(max(1, num_return_sequences))]
    
    if not prompts_to_process:
        return [list(default_grid_output) for _ in input_tasks] 
    
    try:
        tokenized_inputs = tokenizer(
            prompts_to_process, return_tensors="pt", padding=True, 
            truncation=True, max_length=max_input_length
        )
        input_ids = tokenized_inputs.input_ids.to(device)
        attention_mask = tokenized_inputs.attention_mask.to(device)
    except Exception as e:
        return [list(default_grid_output) for _ in input_tasks]

    actual_num_return_sequences = min(num_return_sequences, num_beams)
    
    use_sampling = bool((top_k is not None and top_k > 0) or 
                        (top_p is not None and 0.0 < top_p < 1.0))

    gen_kwargs = {
        "max_length": max_generation_length,
        "num_beams": num_beams,
        "num_return_sequences": actual_num_return_sequences,
        "do_sample": use_sampling,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "early_stopping": True, # Added to match old behavior more closely
    }
    
    if use_sampling:
        if top_k is not None and top_k > 0:
            gen_kwargs["top_k"] = top_k
        if top_p is not None and 0.0 < top_p < 1.0:
            gen_kwargs["top_p"] = top_p
        if temperature != 1.0:
            gen_kwargs["temperature"] = temperature

    generated_outputs_batched = []
    
    try:
        if use_mixed_precision:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                model_outputs = model.generate(input_ids, **gen_kwargs)
        else:
            model_outputs = model.generate(input_ids, **gen_kwargs)
        
        decoded_texts = tokenizer.batch_decode(model_outputs, skip_special_tokens=True)
        
        output_idx = 0
        for batch_idx in range(len(prompts_to_process)):
            texts_for_this_prompt = decoded_texts[output_idx : output_idx + actual_num_return_sequences]
            
            # Debug: Show sample raw model outputs
            if batch_idx == 0 and len(texts_for_this_prompt) > 0:
                print(f"[DEBUG] Sample raw model output: {texts_for_this_prompt[0][:200]}...")
            
            grids_for_this_prompt = [output_to_grid(txt) for txt in texts_for_this_prompt]
            # Filter out None values from failed parsing
            grids_for_this_prompt = [grid for grid in grids_for_this_prompt if grid is not None]
            generated_outputs_batched.append(grids_for_this_prompt)
            output_idx += actual_num_return_sequences
            
    except Exception as e:
        generated_outputs_batched = [list(default_grid_output) for _ in prompts_to_process]
    
    final_results_mapped = [list(default_grid_output) for _ in input_tasks]
    for i, original_task_idx in enumerate(valid_task_indices):
        if i < len(generated_outputs_batched):
            final_results_mapped[original_task_idx] = generated_outputs_batched[i]
            
    return final_results_mapped

def predict_worker(rank, world_size, data_subsets_for_spawn, model_path_for_worker, worker_settings, return_dict_mp):
    timeout_duration = worker_settings.get('timeout', 3600)
    setup_timeout(timeout_duration)
    
    try:
        use_torch_compile_setting = worker_settings.get('use_torch_compile', False)
        model, tokenizer, device = get_model(model_path_for_worker, rank, use_torch_compile_setting)
        
        eval_batch_size = worker_settings.get('eval_batch_size', 16)
        use_dynamic_batching_setting = worker_settings.get('use_dynamic_batching', False)
        max_tokens_batch = worker_settings.get('max_tokens_per_batch', 8192)
        
        worker_predictions_map = {}
        
        # Extract data for this rank
        infer_data_for_rank = data_subsets_for_spawn.get(rank, {})
        
        # Debug: Show what data was received by this worker
        print(f"[DEBUG Rank {rank}] Received data_subsets_for_spawn type: {type(data_subsets_for_spawn)}")
        print(f"[DEBUG Rank {rank}] Available ranks: {list(data_subsets_for_spawn.keys()) if isinstance(data_subsets_for_spawn, dict) else 'Not a dict'}")
        print(f"[DEBUG Rank {rank}] Data for rank {rank}: {type(infer_data_for_rank)}")
        print(f"[DEBUG Rank {rank}] Task keys for rank {rank}: {list(infer_data_for_rank.keys()) if isinstance(infer_data_for_rank, dict) else 'Not a dict'}")
        
        if isinstance(infer_data_for_rank, dict) and infer_data_for_rank:
            first_key = list(infer_data_for_rank.keys())[0]
            first_data = infer_data_for_rank[first_key]
            print(f"[DEBUG Rank {rank}] First task data structure: {type(first_data)}")
            if isinstance(first_data, dict):
                tasks = first_data.get('tasks', [])
                decs = first_data.get('decs', [])
                print(f"[DEBUG Rank {rank}] First task contents: {len(tasks)} tasks, {len(decs)} decoders")
        
        task_iterator = list(infer_data_for_rank.items())
        
        print(f"[Rank {rank}] Starting inference on {len(task_iterator)} tasks...")
        
        if rank == 0:
            task_iterator = tqdm.tqdm(task_iterator, desc=f"Rank {rank} Processing", unit="task")
        
        for task_idx, (task_key, data_for_task_key) in enumerate(task_iterator):
            if rank == 0 and task_idx % 5 == 0:  # Progress every 5 tasks for rank 0
                print(f"[Rank {rank}] Processing task {task_idx + 1}/{len(list(infer_data_for_rank.items()))}: {task_key}")
            elif rank != 0 and task_idx % 10 == 0:  # Less frequent for other ranks
                print(f"[Rank {rank}] Processing task {task_idx + 1}/{len(list(infer_data_for_rank.items()))}: {task_key}")
            try:
                task_augmentations = data_for_task_key.get('tasks', [])
                decoder_descriptions = data_for_task_key.get('decs', [])
                
                # Debug: Show data structure for first task on rank 0
                if rank == 0 and task_idx == 0:
                    print(f"[DEBUG Rank {rank}] Task data structure: tasks={len(task_augmentations)}, decoders={len(decoder_descriptions)}")
                    if task_augmentations:
                        print(f"[DEBUG Rank {rank}] Sample task keys: {list(task_augmentations[0].keys()) if task_augmentations[0] else 'empty'}")
                
                expand_f = worker_settings.get('expand_factor', 0.0)
                prune_f = worker_settings.get('prune_factor', 0.0)
                
                mixed_tasks_list, mixed_decoders_list = mix_augms(
                    task_augmentations, decoder_descriptions, expand_f, prune_f
                )
                
                if not mixed_tasks_list:
                    worker_predictions_map[task_key] = []
                    continue
                
                all_prediction_groups_for_key = []
                
                if use_dynamic_batching_setting:
                    task_batches = dynamic_batch_worker(mixed_tasks_list, max_tokens_batch)
                else:
                    task_batches = [mixed_tasks_list[i : i + eval_batch_size] 
                                    for i in range(0, len(mixed_tasks_list), eval_batch_size)]
                
                for current_task_batch in task_batches:
                    predictions_for_batch = multipredict(
                        model, tokenizer, device, current_task_batch,
                        num_beams=worker_settings.get('num_beams', 1),
                        num_return_sequences=worker_settings.get('num_return_sequences', 1),
                        top_k=worker_settings.get('top_k', 50),  # Changed default from None
                        top_p=worker_settings.get('top_p', 0.95),  # Changed default from None
                        temperature=worker_settings.get('temperature', 0.8),  # Changed default from 1.0
                        max_generation_length=worker_settings.get('max_generation_length', 600),
                        max_input_length=worker_settings.get('max_input_length', 2048),
                        use_mixed_precision=worker_settings.get('use_mixed_precision', False)
                    )
                    
                    # Post-process predictions for this batch
                    all_prediction_groups_for_key.extend(predictions_for_batch)
                
                flat_decoded_predictions_for_key = []
                for i, pred_group_for_one_aug_task in enumerate(all_prediction_groups_for_key):
                    if i < len(mixed_decoders_list):
                        current_decoder = mixed_decoders_list[i]
                        for single_predicted_grid in pred_group_for_one_aug_task:
                            decoded_grid = apply_decoder_description(single_predicted_grid, current_decoder)
                            flat_decoded_predictions_for_key.append(decoded_grid)

                worker_predictions_map[task_key] = flat_decoded_predictions_for_key
                
                # Debug: Show sample predictions for first few tasks on rank 0
                if rank == 0 and task_idx < 3:
                    sample_count = min(2, len(flat_decoded_predictions_for_key))
                    print(f"[Rank {rank}] Task {task_key}: {len(flat_decoded_predictions_for_key)} predictions, sample: {flat_decoded_predictions_for_key[:sample_count]}")
                
                # Show completion for certain tasks
                if rank == 0 and (task_idx + 1) % 5 == 0:
                    print(f"[Rank {rank}] Completed {task_idx + 1}/{len(task_iterator)} tasks")
                
            except Exception as e_task:
                print(f"[Worker Rank {rank}] Error processing task_key {task_key}: {e_task}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                worker_predictions_map[task_key] = []
            finally:
                if torch.cuda.is_available():
                    empty_cache()
        
        print(f"[Rank {rank}] Inference completed. Processed {len(worker_predictions_map)} tasks successfully.")
        return_dict_mp[rank] = worker_predictions_map
        
    except Exception as e_worker_main:
        print(f"[Worker Rank {rank}] General error in predict_worker: {e_worker_main}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return_dict_mp[rank] = {} 
    finally:
        signal.alarm(0)
        if torch.cuda.is_available():
            empty_cache()