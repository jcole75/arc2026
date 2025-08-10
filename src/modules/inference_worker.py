#!/usr/bin/env python3
"""
Static inference worker script for distributed processing.

CHANGELOG - GPU OOM Handling Implementation:
- Added automatic GPU Out-of-Memory (OOM) error detection and handling
- Implements adaptive batch sizing that automatically reduces batch size when GPU OOM occurs
- Includes exponential backoff retry mechanism with GPU memory clearing
- Configurable OOM parameters: reduction_factor, min_batch_size, max_retries
- Comprehensive logging for OOM events and batch size adjustments
- Graceful fallback with error placeholders when retries exhausted

Key Features:
- is_gpu_oom_error(): Detects GPU OOM-related errors from CUDA/PyTorch
- calculate_reduced_batch_size_gpu(): Smart batch size reduction logic
- wait_and_clear_gpu_memory(): Clears GPU cache and waits with exponential backoff
- multipredict_adaptive(): Main adaptive processing function that replaces multipredict
"""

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

from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer
from torch.cuda import empty_cache
try:
    from .diverse_beam_search import diverse_beam_search_generate, DiverseBeamSearchConfig, DiverseBeamSearch
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from diverse_beam_search import diverse_beam_search_generate, DiverseBeamSearchConfig, DiverseBeamSearch
import logging

# Import project modules - grid_utils for makeprompt, transformations for mix_augms
try:
    from .grid_utils import makeprompt 
    from .transformations import mix_augms
    from . import config
    # Only import JAX/Flax wrapper if TPU is enabled
    if config.USE_TPU:
        from .flax_cfpr_wrapper import FlaxCFPRIterativeT5
    else:
        FlaxCFPRIterativeT5 = None
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import makeprompt
    from transformations import mix_augms
    import config
    # Only import JAX/Flax wrapper if TPU is enabled
    if config.USE_TPU:
        from flax_cfpr_wrapper import FlaxCFPRIterativeT5
    else:
        FlaxCFPRIterativeT5 = None 
# We need transformations.identity for the default if mix_augms or other parts expect it.
# However, mix_augms itself does not use geometric transformations.

logger = logging.getLogger(__name__)

# =============================================================================
# OOM HANDLING UTILITIES
# =============================================================================

def is_gpu_oom_error(error):
    """
    Detect if an error is related to GPU Out of Memory (OOM).
    
    Args:
        error: Exception object to check
        
    Returns:
        bool: True if the error is likely a GPU OOM error
    """
    error_str = str(error).lower()
    oom_keywords = [
        'out of memory',
        'oom',
        'cuda out of memory',
        'cuda error: out of memory',
        'memory allocation',
        'insufficient memory',
        'memory error',
        'device memory',
        'gpu memory',
        'failed to allocate',
        'memory limit exceeded',
        'torch.cuda.outofmemoryerror',
        'resource exhausted'
    ]
    return any(keyword in error_str for keyword in oom_keywords)

def calculate_reduced_batch_size_gpu(current_batch_size, reduction_factor=0.5, min_batch_size=1):
    """
    Calculate a reduced batch size for GPU retry after OOM.
    
    Args:
        current_batch_size: Current batch size that caused OOM
        reduction_factor: Factor to reduce batch size by (default 0.5 = 50% reduction)
        min_batch_size: Minimum allowable batch size
        
    Returns:
        int: New reduced batch size
    """
    new_batch_size = max(int(current_batch_size * reduction_factor), min_batch_size)
    return new_batch_size

def wait_and_clear_gpu_memory(attempt, base_wait=1.0, max_wait=30.0):
    """
    Wait with exponential backoff and clear GPU memory before retrying.
    
    Args:
        attempt: Current attempt number (0-indexed)
        base_wait: Base wait time in seconds
        max_wait: Maximum wait time in seconds
    """
    wait_time = min(base_wait * (2 ** attempt), max_wait)
    logger.info(f"Clearing GPU memory and waiting {wait_time:.1f}s before retry (attempt {attempt + 1})")
    
    # Clear GPU cache to free memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    time.sleep(wait_time)

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Inference timeout reached, exiting...")
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

# Using AutoTokenizer.from_pretrained directly


def get_model(model_path, rank, use_torch_compile=False, model_type='seq2seq', is_causal_lm=False, tokenizer_dropout_enabled=False, tokenizer_dropout_rate=0.1, use_cfpr=False, cfpr_config=None, flash_attention_enabled=False, flash_attention_require_fp16_bf16=True, flash_attention_fallback_on_error=True):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    
    # Load tokenizer with optional dropout
    sp_model_kwargs = {}
    if tokenizer_dropout_enabled and tokenizer_dropout_rate > 0.0:
        sp_model_kwargs = {"enable_sampling": True, "alpha": tokenizer_dropout_rate}
        logger.info(f"[Rank {rank}] Tokenizer BPE dropout enabled with rate (alpha): {tokenizer_dropout_rate}. Passing sp_model_kwargs: {sp_model_kwargs}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, **(sp_model_kwargs if sp_model_kwargs else {}))
    
    # Load appropriate model type
    if is_causal_lm or model_type == 'causal_lm':
        if use_cfpr:
            logger.warning(f"[Rank {rank}] CFPR wrapper not yet implemented for causal LM models")
            model = AutoModelForCausalLM.from_pretrained(model_path)
            logger.info(f"[Rank {rank}] Loaded causal LM (decoder-only) model")
        else:
            model = AutoModelForCausalLM.from_pretrained(model_path)
            logger.info(f"[Rank {rank}] Loaded causal LM (decoder-only) model")
        
        # Fix padding token for causal LM models
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info(f"[Rank {rank}] Set pad_token to eos_token for causal LM: {tokenizer.pad_token}")
    else:
        if use_cfpr:
            logger.info(f"[Rank {rank}] Loading model with CFPR wrapper for inference...")
            if cfpr_config is None:
                cfpr_config = {
                    'num_cycles_train': 3,
                    'num_cycles_inference': 3,
                    'adaptive_stopping_inference': True,
                    'convergence_threshold': 0.98,
                    'controller_hidden_size': 512,
                    'show_visualization': False
                }
            model = FlaxCFPRIterativeT5.from_pretrained(model_path, cfpr_config=cfpr_config)
            logger.info(f"[Rank {rank}] ✓ Loaded seq2seq model with CFPR ({cfpr_config.get('num_cycles_inference', 3)} cycles)")
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
            logger.info(f"[Rank {rank}] Loaded seq2seq (encoder-decoder) model")
    
    logger.info(f"[Rank {rank}] Tokenizer pad token ID: {tokenizer.pad_token_id}")
    logger.info(f"[Rank {rank}] Tokenizer EOS token ID: {tokenizer.eos_token_id}")
    
    # Apply Flash Attention if enabled and supported
    if flash_attention_enabled:
        logger.info(f"[Rank {rank}] Attempting to enable Flash Attention...")
        
        try:
            # Try multiple import strategies for different execution contexts
            try:
                from modules.flash_attention_patch import enable_flash_attention_for_model
            except ImportError:
                try:
                    from src.modules.flash_attention_patch import enable_flash_attention_for_model
                except ImportError:
                    import sys
                    import os
                    # Add the src directory to path if not already there
                    src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'modules')
                    if src_path not in sys.path:
                        sys.path.insert(0, src_path)
                    from flash_attention_patch import enable_flash_attention_for_model
            
            optimized_config = {
                'flash_attention': {
                    'enabled': flash_attention_enabled,
                    'require_fp16_bf16': flash_attention_require_fp16_bf16,
                    'fallback_on_error': flash_attention_fallback_on_error,
                },
                'model_type': model_type
            }
            success = enable_flash_attention_for_model(model, optimized_config)
            if success:
                logger.info(f"[Rank {rank}] ✓ Optimized attention ENABLED for inference - will use best available backend")
            else:
                logger.info(f"[Rank {rank}] ⚠ Optimized attention could NOT be enabled - using standard attention")
        except Exception as e:
            logger.warning(f"[Rank {rank}] ⚠ Optimized attention setup failed: {e}")
    else:
        logger.info(f"[Rank {rank}] Optimized attention disabled in configuration - using standard attention")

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


def multipredict_causal_lm(model, tokenizer, device, prompts_for_batch,
                          num_beams=1, num_return_sequences=1,
                          top_k=None, top_p=None, temperature=1.0, max_generation_length=600,
                          max_length=4096, use_mixed_precision=False):
    """
    Multipredict function specifically for causal LM (decoder-only) models.
    """
    if not prompts_for_batch:
        return []

    actual_num_return_sequences = num_return_sequences  # For causal LM, we can generate multiple sequences
    default_text_outputs_for_one_prompt = [""] * actual_num_return_sequences
    
    try:
        # For causal LM, we just tokenize the prompt and generate continuation
        # Calculate maximum input length, ensuring it's positive
        max_input_length = max(1, max_length - max_generation_length) if max_generation_length < max_length else max_length // 2
        
        tokenized_inputs = tokenizer(
            prompts_for_batch, return_tensors="pt", padding=True, 
            truncation=True, max_length=max_input_length
        )
        input_ids = tokenized_inputs.input_ids.to(device)
        attention_mask = tokenized_inputs.attention_mask.to(device)
    except Exception as e:
        logger.error(f"Tokenization failed in multipredict_causal_lm: {e}")
        return [list(default_text_outputs_for_one_prompt) for _ in prompts_for_batch]

    gen_kwargs = {
        "max_new_tokens": max_generation_length,  # Use max_new_tokens instead of max_length for causal LM
        "pad_token_id": tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": True,  # Causal LMs typically use sampling
        "num_return_sequences": actual_num_return_sequences,
        "early_stopping": True,
    }

    # Set generation parameters
    if temperature is not None and temperature > 0.0:
        gen_kwargs["temperature"] = float(temperature)
    if top_k is not None and top_k > 0:
        gen_kwargs["top_k"] = top_k
    if top_p is not None and 0.0 < top_p < 1.0:
        gen_kwargs["top_p"] = top_p

    # Force sampling mode for better diversity with causal LMs
    if num_beams > 1:
        gen_kwargs["num_beams"] = num_beams
        gen_kwargs["do_sample"] = False  # Use beam search if num_beams > 1
    
    raw_text_outputs_for_batch = []
    
    try:
        with torch.no_grad():
            if use_mixed_precision and torch.cuda.is_available():
                compute_dtype = torch.float16
                if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
                    compute_dtype = torch.bfloat16
                with torch.amp.autocast(device_type="cuda", dtype=compute_dtype):
                    model_outputs = model.generate(input_ids, attention_mask=attention_mask, **gen_kwargs)
            else:
                model_outputs = model.generate(input_ids, attention_mask=attention_mask, **gen_kwargs)
        
        # For causal LM, we need to extract only the generated part (after the input)
        generated_sequences = []
        batch_size = input_ids.shape[0]
        input_length = input_ids.shape[1]
        
        for i in range(model_outputs.shape[0]):
            # Extract only the newly generated tokens (skip the input prompt)
            generated_part = model_outputs[i][input_length:]
            generated_sequences.append(generated_part)
        
        # Decode the generated sequences
        decoded_texts_flat = tokenizer.batch_decode(generated_sequences, skip_special_tokens=True)
        
        # Group decoded texts by original prompt
        num_prompts_in_batch = len(prompts_for_batch)
        for i in range(num_prompts_in_batch):
            start_idx = i * actual_num_return_sequences
            end_idx = start_idx + actual_num_return_sequences
            texts_for_this_prompt = decoded_texts_flat[start_idx:end_idx]
            raw_text_outputs_for_batch.append(texts_for_this_prompt)
            
    except Exception as e:
        logger.error(f"model.generate failed in multipredict_causal_lm: {e}", exc_info=True)
        raw_text_outputs_for_batch = [list(default_text_outputs_for_one_prompt) for _ in prompts_for_batch]
            
    return raw_text_outputs_for_batch


def multipredict(model, tokenizer, device, prompts_for_batch, # Expects list of prompt strings
                 num_beams=1, num_return_sequences=1,
                 top_k=None, top_p=None, temperature=1.0, max_generation_length=600,
                 max_input_length=2048, use_mixed_precision=False,
                 use_diverse_beam_search=False, diverse_num_groups=2, diverse_penalty=0.5,
                 # Causal LM specific parameters
                 model_type='seq2seq', is_causal_lm=False, max_length=4096):
    
    if not prompts_for_batch:
        return [] # Return empty list if no prompts

    # Route to appropriate function based on model type
    if is_causal_lm or model_type == 'causal_lm':
        return multipredict_causal_lm(
            model, tokenizer, device, prompts_for_batch,
            num_beams=num_beams, num_return_sequences=num_return_sequences,
            top_k=top_k, top_p=top_p, temperature=temperature,
            max_generation_length=max_generation_length,
            max_length=max_length, use_mixed_precision=use_mixed_precision
        )

    # Default output for each prompt if generation fails for it (seq2seq models)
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
            diverse_beam_failed = False
            if use_diverse_beam_search and num_beams > 1:
                try:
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
                    
                    # Check if diverse beam search produced valid outputs
                    if (model_outputs == 0).all() or model_outputs.shape[-1] <= 1:
                        diverse_beam_failed = True
                        rank = os.getenv('LOCAL_RANK', 'N/A')
                        logger.warning(f"[Rank {rank}] Diverse beam search produced empty/invalid outputs, falling back to standard generation")
                
                except Exception as e:
                    diverse_beam_failed = True
                    rank = os.getenv('LOCAL_RANK', 'N/A')
                    logger.error(f"[Rank {rank}] Diverse beam search failed: {e}, falling back to standard generation")
            
            # Use standard generation if diverse beam search is disabled, failed, or produced empty outputs
            if not use_diverse_beam_search or num_beams <= 1 or diverse_beam_failed:
                # Use standard generation
                if use_mixed_precision and torch.cuda.is_available(): 
                    compute_dtype = torch.float16
                    if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
                        compute_dtype = torch.bfloat16
                    with torch.amp.autocast(device_type="cuda", dtype=compute_dtype):
                        model_outputs = model.generate(input_ids, attention_mask=attention_mask, **gen_kwargs)
                        # Debug: Log when using mixed precision
                        rank = os.getenv('LOCAL_RANK', 'N/A')
                        logger.debug(f"[Rank {rank}] Generated with mixed precision (dtype: {compute_dtype})")
                else:
                    model_outputs = model.generate(input_ids, attention_mask=attention_mask, **gen_kwargs)
        
        # model_outputs shape: (batch_size * num_return_sequences, seq_len)
        decoded_texts_flat = tokenizer.batch_decode(model_outputs, skip_special_tokens=True)
        
        # Track empty outputs and potential issues
        empty_count = sum(1 for text in decoded_texts_flat if len(text.strip()) == 0)
        if empty_count > 0:
            rank = os.getenv('LOCAL_RANK', 'N/A')
            total_outputs = len(decoded_texts_flat)
            if empty_count == total_outputs:
                logger.error(f"[Rank {rank}] ALL {total_outputs} outputs are empty! Generation likely failed. Check model parameters, tokenizer, or diverse beam search.")
            elif empty_count > total_outputs * 0.5:
                logger.warning(f"[Rank {rank}] {empty_count}/{total_outputs} outputs empty (>{50}%). Potential generation issue.")
            
            # Debug generation parameters when there are many empty outputs
            if empty_count > total_outputs * 0.3:
                logger.debug(f"[Rank {rank}] Generation params: use_diverse_beam_search={use_diverse_beam_search}, mixed_precision={use_mixed_precision}")
                logger.debug(f"[Rank {rank}] Model output tensor shape: {model_outputs.shape}, non-zero elements: {(model_outputs != 0).sum().item()}")
        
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


def multipredict_adaptive(model, tokenizer, device, prompts_for_batch,
                         num_beams=1, num_return_sequences=1,
                         top_k=None, top_p=None, temperature=1.0, max_generation_length=600,
                         max_input_length=2048, use_mixed_precision=False,
                         use_diverse_beam_search=False, diverse_num_groups=2, diverse_penalty=0.5,
                         # OOM handling parameters
                         oom_reduction_factor=0.5, min_batch_size=1, max_oom_retries=3,
                         # Causal LM specific parameters
                         model_type='seq2seq', is_causal_lm=False, max_length=4096):
    """
    Adaptive version of multipredict that handles OOM by splitting batches.
    Automatically reduces batch size and retries when GPU OOM occurs.
    """
    if not prompts_for_batch:
        return []
    
    current_batch_size = len(prompts_for_batch)
    actual_num_return_sequences = min(num_return_sequences, num_beams)
    default_text_outputs_for_one_prompt = [""] * actual_num_return_sequences
    
    # If batch size is already at minimum, use regular multipredict
    if current_batch_size <= min_batch_size:
        return multipredict(
            model, tokenizer, device, prompts_for_batch,
            num_beams=num_beams, num_return_sequences=num_return_sequences,
            top_k=top_k, top_p=top_p, temperature=temperature,
            max_generation_length=max_generation_length,
            max_input_length=max_input_length,
            use_mixed_precision=use_mixed_precision,
            use_diverse_beam_search=use_diverse_beam_search,
            diverse_num_groups=diverse_num_groups,
            diverse_penalty=diverse_penalty,
            model_type=model_type, is_causal_lm=is_causal_lm, max_length=max_length
        )
    
    all_results = []
    processed_prompts = 0
    retry_count = 0
    
    while processed_prompts < len(prompts_for_batch):
        remaining_prompts = len(prompts_for_batch) - processed_prompts
        actual_batch_size = min(current_batch_size, remaining_prompts)
        
        # Get current batch slice
        batch_start = processed_prompts
        batch_end = processed_prompts + actual_batch_size
        current_prompts = prompts_for_batch[batch_start:batch_end]
        
        try:
            logger.debug(f"Processing GPU batch {batch_start}-{batch_end-1} (size: {actual_batch_size})")
            
            # Try processing this batch
            batch_results = multipredict(
                model, tokenizer, device, current_prompts,
                num_beams=num_beams, num_return_sequences=num_return_sequences,
                top_k=top_k, top_p=top_p, temperature=temperature,
                max_generation_length=max_generation_length,
                max_input_length=max_input_length,
                use_mixed_precision=use_mixed_precision,
                use_diverse_beam_search=use_diverse_beam_search,
                diverse_num_groups=diverse_num_groups,
                diverse_penalty=diverse_penalty,
                model_type=model_type, is_causal_lm=is_causal_lm, max_length=max_length
            )
            
            # Success! Add results and move to next batch
            all_results.extend(batch_results)
            processed_prompts += actual_batch_size
            retry_count = 0  # Reset retry count on success
            logger.debug(f"✅ GPU batch completed successfully. Progress: {processed_prompts}/{len(prompts_for_batch)}")
            
        except Exception as e:
            if is_gpu_oom_error(e):
                logger.warning(f"🔴 GPU OOM error detected on batch {batch_start}-{batch_end-1}: {e}")
                
                if current_batch_size <= min_batch_size:
                    logger.error(f"❌ Cannot reduce batch size below {min_batch_size}. Failing batch.")
                    # Add error placeholders for this batch
                    for _ in range(actual_batch_size):
                        all_results.append(["GPU_OOM_ERROR"] * actual_num_return_sequences)
                    processed_prompts += actual_batch_size
                    retry_count = 0
                else:
                    # Reduce batch size and retry
                    old_batch_size = current_batch_size
                    current_batch_size = calculate_reduced_batch_size_gpu(
                        current_batch_size, oom_reduction_factor, min_batch_size
                    )
                    logger.info(f"🔄 Reducing GPU batch size from {old_batch_size} to {current_batch_size}")
                    
                    retry_count += 1
                    if retry_count <= max_oom_retries:
                        wait_and_clear_gpu_memory(retry_count - 1)
                    else:
                        logger.error(f"Max OOM retries exceeded for batch {batch_start}-{batch_end-1}")
                        # Add error placeholders and move on
                        for _ in range(actual_batch_size):
                            all_results.append(["MAX_RETRIES_EXCEEDED"] * actual_num_return_sequences)
                        processed_prompts += actual_batch_size
                        retry_count = 0
            else:
                logger.error(f"❌ Non-OOM error in GPU batch {batch_start}-{batch_end-1}: {e}", exc_info=True)
                retry_count += 1
                if retry_count <= max_oom_retries:
                    logger.info(f"Retrying GPU batch due to error (attempt {retry_count}/{max_oom_retries})")
                    wait_and_clear_gpu_memory(retry_count - 1)
                else:
                    logger.error(f"Max retries exceeded for batch {batch_start}-{batch_end-1}")
                    # Add error placeholders
                    for _ in range(actual_batch_size):
                        all_results.append(["ERROR_GENERATING"] * actual_num_return_sequences)
                    processed_prompts += actual_batch_size
                    retry_count = 0
    
    return all_results


def predict_worker(rank, world_size, data_subsets_for_spawn, model_path_for_worker, worker_settings, return_dict_mp):
    timeout_duration = worker_settings.get('timeout', 3600)
    setup_timeout(timeout_duration)
    
    try:
        use_torch_compile_setting = worker_settings.get('use_torch_compile', False)
        model_type = worker_settings.get('model_type', 'seq2seq')
        is_causal_lm = worker_settings.get('is_causal_lm', False)
        tokenizer_dropout_enabled = worker_settings.get('tokenizer_dropout_enabled', False)
        tokenizer_dropout_rate = worker_settings.get('tokenizer_dropout_rate', 0.1)
        flash_attention_enabled = worker_settings.get('flash_attention_enabled', False)
        flash_attention_require_fp16_bf16 = worker_settings.get('flash_attention_require_fp16_bf16', True)
        flash_attention_fallback_on_error = worker_settings.get('flash_attention_fallback_on_error', True)
        use_cfpr = worker_settings.get('use_cfpr', False)
        cfpr_config = worker_settings.get('cfpr_config', None)
        model, tokenizer, device = get_model(model_path_for_worker, rank, use_torch_compile_setting, model_type, is_causal_lm, tokenizer_dropout_enabled, tokenizer_dropout_rate, flash_attention_enabled, flash_attention_require_fp16_bf16, flash_attention_fallback_on_error, use_cfpr, cfpr_config)
        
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
                
                # Get token filtering settings
                enable_token_filtering = worker_settings.get('enable_token_filtering', True)
                filter_tokens_early = worker_settings.get('filter_tokens_early', True)
                max_input_length = worker_settings.get('max_input_length', 2048)
                
                for i, aug_task_dict in enumerate(mixed_tasks_list):
                    prompt = makeprompt(aug_task_dict).rstrip() + ' '  # Ensure prompt ends with space
                    prompts_by_index[i] = prompt  # Store regardless of validity for debug purposes
                    
                    # Check for basic prompt validity
                    if not prompt or "[prompt_error]" in prompt:
                        logger.warning(f"[Rank {rank}] Invalid prompt for task {task_key}, aug {i}. Skipping this aug.")
                        continue
                        
                    # Additional token length filtering if token filtering is enabled and early filtering is disabled
                    if enable_token_filtering and not filter_tokens_early:
                        try:
                            # Tokenize without truncation to get actual length
                            test_inputs = tokenizer(prompt, truncation=False, padding=False)
                            prompt_length = len(test_inputs["input_ids"])
                            
                            if prompt_length > max_input_length:
                                logger.warning(f"[Rank {rank}] Prompt too long ({prompt_length} > {max_input_length}) for task {task_key}, aug {i}. Skipping this aug.")
                                continue
                        except Exception as e:
                            logger.warning(f"[Rank {rank}] Failed to check prompt length for task {task_key}, aug {i}: {e}. Including anyway.")
                            # Continue processing if tokenization fails
                    
                    items_to_batch.append((aug_task_dict, prompt, i))  # i is original index in mixed_tasks_list
                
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

                    # Use adaptive multipredict with OOM handling
                    raw_text_predictions_for_batch = multipredict_adaptive(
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
                        diverse_penalty=worker_settings.get('diverse_penalty', 0.5),
                        # OOM handling parameters
                        oom_reduction_factor=worker_settings.get('oom_reduction_factor', 0.5),
                        min_batch_size=worker_settings.get('min_batch_size', 1),
                        max_oom_retries=worker_settings.get('max_oom_retries', 3),
                        # Causal LM specific parameters
                        model_type=model_type,
                        is_causal_lm=is_causal_lm,
                        max_length=worker_settings.get('max_length', 4096)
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
        error_type = type(e_worker_main).__name__
        error_msg = str(e_worker_main)
        
        logger.error(f"🔴 [Worker Rank {rank}] CRITICAL FAILURE in predict_worker: {e_worker_main}", exc_info=True)
        logger.error(f"🔴 [Worker Rank {rank}] Worker failed completely - will return empty results")
        logger.error(f"🔴 [Worker Rank {rank}] This causes SILENT EMPTY OUTPUTS for assigned tasks")
        
        # Identify specific error types that commonly cause multi-GPU issues
        if "CUDA" in error_msg or "out of memory" in error_msg.lower():
            logger.error(f"🔴 [Worker Rank {rank}] GPU/CUDA ERROR detected - likely multi-GPU coordination issue")
        elif "NCCL" in error_msg or "distributed" in error_msg.lower():
            logger.error(f"🔴 [Worker Rank {rank}] DISTRIBUTED PROCESSING ERROR - multi-GPU communication failure")
        elif "timeout" in error_msg.lower() or "signal" in error_msg.lower():
            logger.error(f"🔴 [Worker Rank {rank}] TIMEOUT ERROR - worker process hung or killed")
        elif "spawn" in error_msg.lower() or "process" in error_msg.lower():
            logger.error(f"🔴 [Worker Rank {rank}] PROCESS ERROR - multi-processing coordination failure")
        
        # Still return empty dict but log it as a critical failure
        return_dict_mp[rank] = {
            "__worker_failure__": True,
            "__error_message__": error_msg,
            "__error_type__": error_type,
            "__rank__": rank,
            "__gpu_count__": torch.cuda.device_count() if torch.cuda.is_available() else 0
        } 
    finally:
        signal.alarm(0)
        if torch.cuda.is_available():
            empty_cache()