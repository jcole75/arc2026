#!/usr/bin/env python3
"""Static inference worker script for distributed processing."""

import os
import sys
import warnings
import torch
import signal
import time
import traceback
import tqdm # Keep for rank 0 progress display
from random import randint

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers") 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

from transformers import AutoModelForSeq2SeqLM
from torch.cuda import empty_cache
try:
    from .tokenizer_utils import load_tokenizer
    from .diverse_beam_search import diverse_beam_search_generate, DiverseBeamSearchConfig, DiverseBeamSearch
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tokenizer_utils import load_tokenizer
    from diverse_beam_search import diverse_beam_search_generate, DiverseBeamSearchConfig, DiverseBeamSearch
import logging

# Import project modules - grid_utils for makeprompt, transformations for mix_augms
try:
    from .grid_utils import makeprompt 
    from .transformations import mix_augms
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import makeprompt
    from transformations import mix_augms 
# We need transformations.identity for the default if mix_augms or other parts expect it.
# However, mix_augms itself does not use geometric transformations.

logger = logging.getLogger(__name__)

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Inference timeout reached, exiting...")
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

# load_tokenizer function removed - now using centralized tokenizer_utils.load_tokenizer


def get_model(model_path, rank, use_torch_compile=False):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(model_path, mode='inference')  # Uses centralized utility
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.to(device)
    model.eval() # Set to evaluation mode
    
    if use_torch_compile and hasattr(torch, 'compile'):
        try:
            # Using mode="reduce-overhead" for inference if applicable, or default.
            model = torch.compile(model, mode="reduce-overhead")
            logger.info(f"[Rank {rank}] Model compiled with torch.compile(mode='reduce-overhead').")
        except Exception as e:
            logger.warning(f"[Rank {rank}] torch.compile failed: {e}. Proceeding without compilation.")
    
    return model, tokenizer, device

def dynamic_batch_worker(task_list_with_prompts, max_tokens_per_batch):
    """
    Batches tasks based on estimated prompt token lengths.
    task_list_with_prompts: list of (task_item_dict, prompt_string, original_index)
    Returns: list of batches, where each batch is [(task_item_dict, prompt_string, original_index), ...]
    """
    batches = []
    current_batch_items = []
    current_batch_tokens = 0
    
    # Sort by prompt length to potentially improve packing (shortest first)
    # This might interact with cache locality if prompts are very different.
    # For ARC, prompt structure is somewhat similar, so this might be okay.
    # sorted_tasks_with_prompts = sorted(task_list_with_prompts, key=lambda x: len(x[1])) # x[1] is prompt string

    # No sorting, process in given order:
    sorted_tasks_with_prompts = task_list_with_prompts

    for task_item_dict, prompt_str, original_idx in sorted_tasks_with_prompts:
        # Using actual token count would be better but slower. Split by space is a rough estimate.
        estimated_tokens = len(prompt_str.split()) 
        
        if current_batch_tokens + estimated_tokens > max_tokens_per_batch and current_batch_items:
            batches.append(current_batch_items)
            current_batch_items = [(task_item_dict, prompt_str, original_idx)]
            current_batch_tokens = estimated_tokens
        else:
            current_batch_items.append((task_item_dict, prompt_str, original_idx))
            current_batch_tokens += estimated_tokens
    
    if current_batch_items:
        batches.append(current_batch_items)
        
    return batches


def multipredict(model, tokenizer, device, prompts_for_batch, # Expects list of prompt strings
                 num_beams=1, num_return_sequences=1,
                 top_k=None, top_p=None, temperature=1.0, max_generation_length=600,
                 max_input_length=2048, use_mixed_precision=False,
                 use_diverse_beam_search=False, diverse_num_groups=2, diverse_penalty=0.5):
    
    if not prompts_for_batch:
        return [] # Return empty list if no prompts

    # Default output for each prompt if generation fails for it
    actual_num_return_sequences = min(num_return_sequences, num_beams)
    default_text_outputs_for_one_prompt = [""] * actual_num_return_sequences
    
    try:
        tokenized_inputs = tokenizer(
            prompts_for_batch, return_tensors="pt", padding=True, 
            truncation=True, max_length=max_input_length
        )
        input_ids = tokenized_inputs.input_ids.to(device)
        attention_mask = tokenized_inputs.attention_mask.to(device)
    except Exception as e:
        logger.error(f"Tokenization failed in multipredict: {e}")
        # Return default (empty strings) for all prompts in this batch
        return [list(default_text_outputs_for_one_prompt) for _ in prompts_for_batch]

    
    gen_kwargs = {
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "early_stopping": True,
        # attention_mask is passed directly to model.generate
    }

    # Determine if sampling should be performed
    # If temperature is explicitly 0 or less, it implies greedy/beam search, so do_sample should be False.
    if temperature is not None and temperature <= 0.0:
        gen_kwargs["do_sample"] = False
    else:
        # Sample if top_k/top_p are set, or if temperature is set for sampling (e.g., >0 and <1.0),
        # and typically when num_beams is 1.
        is_sampling_params_set = (top_k is not None and top_k > 0) or \
                                 (top_p is not None and 0.0 < top_p < 1.0)
        is_valid_sampling_temp = (temperature is not None and temperature > 0.0)

        if num_beams == 1 and (is_sampling_params_set or is_valid_sampling_temp):
            gen_kwargs["do_sample"] = True
        else: # Multi-beam search or no clear sampling intent / invalid sampling temperature
            gen_kwargs["do_sample"] = False

    gen_kwargs["max_length"] = max_generation_length
    gen_kwargs["num_beams"] = num_beams
    gen_kwargs["num_return_sequences"] = actual_num_return_sequences

    if gen_kwargs["do_sample"]:
        if temperature is not None and temperature > 0.0: # Temperature must be positive for sampling
             gen_kwargs["temperature"] = float(temperature)
        if top_k is not None and top_k > 0:
            gen_kwargs["top_k"] = top_k
        if top_p is not None and 0.0 < top_p < 1.0:
            gen_kwargs["top_p"] = top_p


    raw_text_outputs_for_batch = [] # List of lists: [[texts_for_prompt1], [texts_for_prompt2], ...]
    
    try:
        with torch.no_grad(): 
            if use_diverse_beam_search and num_beams > 1:
                # Use diverse beam search
                if use_mixed_precision and torch.cuda.is_available(): 
                    compute_dtype = torch.float16
                    if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
                        compute_dtype = torch.bfloat16
                    with torch.amp.autocast(device_type="cuda", dtype=compute_dtype):
                        model_outputs = diverse_beam_search_generate(
                            model=model,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            num_groups=diverse_num_groups,
                            num_return_sequences=actual_num_return_sequences,
                            diversity_penalty=diverse_penalty,
                            max_length=max_generation_length,
                            min_length=gen_kwargs.get('min_length', 1),
                            early_stopping=gen_kwargs.get('early_stopping', True),
                            length_penalty=gen_kwargs.get('length_penalty', 1.0),
                            no_repeat_ngram_size=gen_kwargs.get('no_repeat_ngram_size', 0)
                        )
                else:
                    model_outputs = diverse_beam_search_generate(
                        model=model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        num_groups=diverse_num_groups,
                        num_return_sequences=actual_num_return_sequences,
                        diversity_penalty=diverse_penalty,
                        max_length=max_generation_length,
                        min_length=gen_kwargs.get('min_length', 1),
                        early_stopping=gen_kwargs.get('early_stopping', True),
                        length_penalty=gen_kwargs.get('length_penalty', 1.0),
                        no_repeat_ngram_size=gen_kwargs.get('no_repeat_ngram_size', 0)
                    )
                
                # Reshape output to match expected format
                batch_size, beam_size, seq_len = model_outputs.shape
                model_outputs = model_outputs.view(-1, seq_len)  # (batch_size * beam_size, seq_len)
                
            else:
                # Use standard generation
                if use_mixed_precision and torch.cuda.is_available(): 
                    compute_dtype = torch.float16
                    if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
                        compute_dtype = torch.bfloat16
                    with torch.amp.autocast(device_type="cuda", dtype=compute_dtype):
                        model_outputs = model.generate(input_ids, attention_mask=attention_mask, **gen_kwargs)
                else:
                    model_outputs = model.generate(input_ids, attention_mask=attention_mask, **gen_kwargs)
        
        # model_outputs shape: (batch_size * num_return_sequences, seq_len)
        decoded_texts_flat = tokenizer.batch_decode(model_outputs, skip_special_tokens=True)
        
        # Group decoded texts by original prompt
        num_prompts_in_batch = len(prompts_for_batch)
        for i in range(num_prompts_in_batch):
            start_idx = i * actual_num_return_sequences
            end_idx = start_idx + actual_num_return_sequences
            texts_for_this_prompt = decoded_texts_flat[start_idx:end_idx]
            raw_text_outputs_for_batch.append(texts_for_this_prompt)
            
            if i == 0 and os.getenv('LOCAL_RANK', '0') == '0': # Debug for rank 0
                if texts_for_this_prompt:
                     logger.debug(f"Sample raw model output text (rank 0): {texts_for_this_prompt[0][:200]}...")
            
    except Exception as e:
        logger.error(f"model.generate failed in multipredict: {e}", exc_info=True)
        raw_text_outputs_for_batch = [list(default_text_outputs_for_one_prompt) for _ in prompts_for_batch]
            
    return raw_text_outputs_for_batch


def predict_worker(rank, world_size, data_subsets_for_spawn, model_path_for_worker, worker_settings, return_dict_mp):
    timeout_duration = worker_settings.get('timeout', 3600)
    setup_timeout(timeout_duration)
    
    try:
        use_torch_compile_setting = worker_settings.get('use_torch_compile', False)
        model, tokenizer, device = get_model(model_path_for_worker, rank, use_torch_compile_setting)
        
        eval_batch_size = worker_settings.get('eval_batch_size', 16) # This is max batch size for fixed batching
        use_dynamic_batching_setting = worker_settings.get('use_dynamic_batching', False)
        max_tokens_batch = worker_settings.get('max_tokens_per_batch', 8192) # For dynamic batching
        
        worker_predictions_map = {} 
        
        infer_data_for_rank = data_subsets_for_spawn.get(rank, {})
        
        # ... (debug logging for data_subsets_for_spawn and infer_data_for_rank)

        task_iterator = list(infer_data_for_rank.items())
        
        if rank == 0:
            logger.info(f"[Rank 0] Starting inference on {len(task_iterator)} tasks...")
            task_iterator_progress = tqdm.tqdm(task_iterator, desc=f"Rank 0 Processing", unit="task", disable=not (rank==0))
        else:
            logger.info(f"[Rank {rank}] Starting inference on {len(task_iterator)} tasks...")
            task_iterator_progress = task_iterator # No tqdm for other ranks to reduce noise

        for task_idx, (task_key, data_for_task_key) in enumerate(task_iterator_progress):
            # ... (progress logging)
            try:
                task_augmentations_from_data = data_for_task_key.get('tasks', []) # List of aug_task_dicts
                decoder_descriptions_from_data = data_for_task_key.get('decs', []) # List of decoder_dicts
                
                # ... (debug logging for specific task structure)
                
                expand_f = worker_settings.get('expand_factor', 0.0)
                prune_f = worker_settings.get('prune_factor', 0.0)
                
                # mixed_tasks_list: list of aug_task_dicts
                # mixed_decoders_list: list of corresponding decoder_dicts
                mixed_tasks_list, mixed_decoders_list = mix_augms(
                    task_augmentations_from_data, decoder_descriptions_from_data, expand_f, prune_f
                )
                
                if not mixed_tasks_list:
                    worker_predictions_map[task_key] = [] 
                    continue
                
                results_for_this_task_key = [] # To store {'texts': [...], 'decoder': ...} for each aug
                
                # Prepare data for batching: (aug_task_dict, prompt_string, original_aug_index)
                # This helps re-associate decoders after batching if order changes.
                # Also store prompts for later inclusion in results
                items_to_batch = []
                prompts_by_index = {}  # Store prompts by original aug index
                for i, aug_task_dict in enumerate(mixed_tasks_list):
                    prompt = makeprompt(aug_task_dict).rstrip() + ' '  # Ensure prompt ends with space
                    prompts_by_index[i] = prompt  # Store regardless of validity for debug purposes
                    if prompt and "[prompt_error]" not in prompt: # Filter invalid prompts early
                        items_to_batch.append((aug_task_dict, prompt, i)) # i is original index in mixed_tasks_list
                    else:
                        logger.warning(f"[Rank {rank}] Invalid prompt for task {task_key}, aug {i}. Skipping this aug.")
                        # Need to handle this skipped aug if we want to keep decoder list aligned.
                        # For now, if prompt is bad, that aug is skipped.
                
                if not items_to_batch:
                    worker_predictions_map[task_key] = []
                    continue

                task_batches_for_inference_with_indices = []
                if use_dynamic_batching_setting:
                    # dynamic_batch_worker input: list of (task_item_dict, prompt_string, original_index)
                    task_batches_for_inference_with_indices = dynamic_batch_worker(items_to_batch, max_tokens_batch)
                else: # Fixed batching
                    for i in range(0, len(items_to_batch), eval_batch_size):
                        task_batches_for_inference_with_indices.append(items_to_batch[i : i + eval_batch_size])

                # Process batches
                # This will store raw_text_lists, ordered according to items_to_batch
                all_raw_text_groups_ordered = [None] * len(mixed_tasks_list) # Initialize with None for all augs

                for batch_with_indices in task_batches_for_inference_with_indices:
                    if not batch_with_indices: continue
                    
                    # Extract only prompts for the model
                    prompts_in_current_batch = [item[1] for item in batch_with_indices] # item[1] is prompt_str
                    original_indices_in_current_batch = [item[2] for item in batch_with_indices] # item[2] is original_aug_index

                    # multipredict returns list of [texts_for_task1_in_batch], [texts_for_task2_in_batch], ...
                    raw_text_predictions_for_batch = multipredict(
                        model, tokenizer, device, prompts_in_current_batch,
                        num_beams=worker_settings.get('num_beams', 1),
                        num_return_sequences=worker_settings.get('num_return_sequences', 1),
                        top_k=worker_settings.get('top_k', 50),
                        top_p=worker_settings.get('top_p', 0.95),
                        temperature=worker_settings.get('temperature', 0.1),
                        max_generation_length=worker_settings.get('max_generation_length', 600),
                        max_input_length=worker_settings.get('max_input_length', 2048),
                        use_mixed_precision=worker_settings.get('use_mixed_precision_inference', False),
                        use_diverse_beam_search=worker_settings.get('use_diverse_beam_search', False),
                        diverse_num_groups=worker_settings.get('diverse_num_groups', 2),
                        diverse_penalty=worker_settings.get('diverse_penalty', 0.5)
                    )
                    
                    # Place results back into all_raw_text_groups_ordered using original_indices
                    for i_batch, orig_idx in enumerate(original_indices_in_current_batch):
                        if i_batch < len(raw_text_predictions_for_batch):
                             all_raw_text_groups_ordered[orig_idx] = raw_text_predictions_for_batch[i_batch]
                        else: # Should not happen if multipredict returns result for every prompt
                             all_raw_text_groups_ordered[orig_idx] = [""] * min(worker_settings.get('num_return_sequences', 1), worker_settings.get('num_beams', 1))


                # Combine raw texts with their decoders
                # Iterate based on the original mixed_tasks_list order
                for i in range(len(mixed_tasks_list)): # i is original_aug_index
                    # Check if this aug (index i) was processed and has results
                    raw_texts_for_one_aug = all_raw_text_groups_ordered[i]
                    if raw_texts_for_one_aug is None: # This aug was skipped due to bad prompt
                        continue

                    current_decoder = mixed_decoders_list[i]
                    prompt_for_this_aug = prompts_by_index.get(i, "PROMPT_NOT_AVAILABLE")
                    results_for_this_task_key.append({
                        'prompt': prompt_for_this_aug,
                        'texts': raw_texts_for_one_aug, 
                        'decoder': current_decoder
                    })

                worker_predictions_map[task_key] = results_for_this_task_key
                
                # ... (debug prints for sample predictions)
                
            except Exception as e_task:
                logger.error(f"[Worker Rank {rank}] Error processing task_key {task_key}: {e_task}", exc_info=True)
                worker_predictions_map[task_key] = [] 
            finally:
                if torch.cuda.is_available():
                    empty_cache()
        
        logger.info(f"[Rank {rank}] Inference completed. Processed {len(worker_predictions_map)} task keys successfully.")
        return_dict_mp[rank] = worker_predictions_map
        
    except Exception as e_worker_main:
        logger.error(f"[Worker Rank {rank}] General error in predict_worker: {e_worker_main}", exc_info=True)
        return_dict_mp[rank] = {} 
    finally:
        signal.alarm(0)
        if torch.cuda.is_available():
            empty_cache()