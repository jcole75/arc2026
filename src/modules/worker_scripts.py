"""
Worker script generation module for ARC Prize 2025 solution
Creates training and inference worker scripts
"""

import inspect
from .config import MAX_GRID_SIZE, MAX_SYMBOLS

def create_inference_worker_script() -> str:
    """Returns the inference worker script content."""
    
    # Import the grid utility functions to embed them
    from .grid_utils import (shape, is_grid, grid_to_string, output_prefix, 
                           makeprompt, output_to_string, output_to_grid)
    from .transformations import (identity, rot90, rot180, rot270, hmirror, 
                                vmirror, dmirror, cmirror)
    
    preamble = f'''
# Inference Worker Script
import os
import sys
import warnings
import torch
import signal
import time
import traceback
import tqdm
import json
from random import randint, sample, shuffle, choice
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from torch.cuda import empty_cache

# Constants from main script (embedded)
MAX_GRID_SIZE = {MAX_GRID_SIZE}
MAX_SYMBOLS = {MAX_SYMBOLS}
'''

    function_definitions = f'''
# Grid Utilities (embedded from main script)
{inspect.getsource(shape)}
{inspect.getsource(is_grid)}
{inspect.getsource(grid_to_string)}
{inspect.getsource(output_prefix)}
{inspect.getsource(makeprompt)}
{inspect.getsource(output_to_string)}
{inspect.getsource(output_to_grid)}

# Geometric Transformations (embedded from main script)
{inspect.getsource(identity)}
{inspect.getsource(rot90)}
{inspect.getsource(rot180)}
{inspect.getsource(rot270)}
{inspect.getsource(hmirror)}
{inspect.getsource(vmirror)}
{inspect.getsource(dmirror)}
{inspect.getsource(cmirror)}
'''

    worker_logic = '''
GEOM_FUNCTIONS = {
    'identity': identity, 'rot90': rot90, 'rot180': rot180, 'rot270': rot270,
    'hmirror': hmirror, 'vmirror': vmirror, 'dmirror': dmirror, 'cmirror': cmirror
}

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Timeout reached in worker, exiting...", file=sys.stderr)
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

def load_tokenizer_worker(model_path_worker):
    try:
        return AutoTokenizer.from_pretrained(model_path_worker, legacy=False, use_fast=True)
    except Exception:
        try:
            return AutoTokenizer.from_pretrained(model_path_worker, legacy=False, use_fast=False)
        except Exception as e:
            raise RuntimeError(f"[Worker] Could not load tokenizer for {model_path_worker}") from e

def get_model(model_path, device_idx, use_torch_compile=False):
    device = torch.device(f"cuda:{device_idx}")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device).eval()
    
    if use_torch_compile and hasattr(torch, 'compile') and torch.__version__ >= "2.0.0":
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            pass
    
    tokenizer = load_tokenizer_worker(model_path)
    return model, tokenizer, device

def apply_decoder_description(grid_to_decode, decoder_desc):
    if not is_grid(grid_to_decode):
        return [[0]]
    
    try:
        geom_name = decoder_desc.get('geom_name')
        colmap_inv = decoder_desc.get('colmap_inv', {})
        
        if not geom_name or not isinstance(colmap_inv, dict):
            return grid_to_decode
        
        geom_dec_func = GEOM_FUNCTIONS.get(geom_name, identity)
        
        grid_color_mapped = [[colmap_inv.get(symbol, symbol) for symbol in r] for r in grid_to_decode]
        
        decoded_grid = geom_dec_func(grid_color_mapped)
        
        return decoded_grid if is_grid(decoded_grid) else [[0]]
    except Exception as e:
        return [[0]]

def mix_augms(items1_list, items2_list, expansion_factor, pruning_factor):
    expansion_factor = float(expansion_factor)
    pruning_factor = float(pruning_factor)

    paired_items = list(zip(items1_list, items2_list))
    if len(items1_list) > len(items2_list):
        paired_items += [(t, items2_list[-1]) for t in items1_list[len(items2_list):]]
    elif len(items2_list) > len(items1_list):
        paired_items += [(items1_list[-1], d) for d in items2_list[len(items1_list):]]
    
    initial_paired_len = min(len(items1_list), len(items2_list))
    num_to_expand = 0
    if initial_paired_len > 0:
        num_to_expand = min(int(initial_paired_len * expansion_factor), initial_paired_len)
    
    expanded_duplicates = []
    if num_to_expand > 0 and paired_items:
        expansion_indices = sample(range(initial_paired_len), num_to_expand)
        expanded_duplicates = [paired_items[i] for i in expansion_indices]
    
    combined_items = paired_items + expanded_duplicates
    
    num_to_keep = len(combined_items)
    if 0.0 <= pruning_factor < 1.0:
         num_to_keep = max(0, int(len(combined_items) * (1.0 - pruning_factor)))

    final_items_selected = []
    if num_to_keep > 0 and combined_items:
        kept_indices = sorted(sample(range(len(combined_items)), num_to_keep))
        final_items_selected = [combined_items[i] for i in kept_indices]
    
    return tuple(zip(*final_items_selected)) if final_items_selected else ([], [])

def dynamic_batch_worker(task_examples, max_tokens_per_batch=8192):
    batches = []
    current_batch_tasks = []
    current_token_sum = 0
    
    try:
        sorted_task_examples = sorted(task_examples, key=lambda task: len(makeprompt(task)))
    except Exception as e:
        sorted_task_examples = list(task_examples)

    for task_item in sorted_task_examples:
        prompt_length = len(makeprompt(task_item))
        
        if current_batch_tasks and (current_token_sum + prompt_length > max_tokens_per_batch):
            batches.append(current_batch_tasks)
            current_batch_tasks = [task_item]
            current_token_sum = prompt_length
        else:
            current_batch_tasks.append(task_item)
            current_token_sum += prompt_length
            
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
    
    use_sampling = bool((top_k is not None and top_k > 0) or \\
                        (top_p is not None and 0.0 < top_p < 1.0))

    gen_kwargs = {
        "max_length": max_generation_length,
        "num_beams": num_beams,
        "num_return_sequences": actual_num_return_sequences,
        "do_sample": use_sampling,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "early_stopping": True,
        "attention_mask": attention_mask,
    }
    
    if use_sampling:
        gen_kwargs["temperature"] = max(float(temperature), 1e-9)
        if top_k is not None and top_k > 0: gen_kwargs["top_k"] = top_k
        if top_p is not None and 0.0 < top_p < 1.0: gen_kwargs["top_p"] = top_p
    
    generated_outputs_batched = []
    try:
        with torch.no_grad():
            if use_mixed_precision and torch.cuda.is_available():
                compute_dtype = torch.float16
                if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
                    compute_dtype = torch.bfloat16
                
                with torch.amp.autocast(device_type='cuda', dtype=compute_dtype):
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

def predict_worker(rank, world_size, infer_data_for_rank, model_path_for_worker, worker_settings, return_dict_mp):
    timeout_duration = worker_settings.get('timeout', 3600)
    setup_timeout(timeout_duration)
    
    try:
        use_torch_compile_setting = worker_settings.get('use_torch_compile', False)
        model, tokenizer, device = get_model(model_path_for_worker, rank, use_torch_compile_setting)
        
        eval_batch_size = worker_settings.get('eval_batch_size', 16)
        use_dynamic_batching_setting = worker_settings.get('use_dynamic_batching', False)
        max_tokens_batch = worker_settings.get('max_tokens_per_batch', 8192)
        
        worker_predictions_map = {}
        
        # Debug: Show what data was received by this worker
        print(f"[DEBUG Rank {rank}] Received infer_data_for_rank type: {type(infer_data_for_rank)}")
        print(f"[DEBUG Rank {rank}] Received infer_data_for_rank keys: {list(infer_data_for_rank.keys()) if isinstance(infer_data_for_rank, dict) else 'Not a dict'}")
        if isinstance(infer_data_for_rank, dict) and infer_data_for_rank:
            first_key = list(infer_data_for_rank.keys())[0]
            first_data = infer_data_for_rank[first_key]
            print(f"[DEBUG Rank {rank}] First data structure: {type(first_data)}, keys: {list(first_data.keys()) if isinstance(first_data, dict) else 'Not a dict'}")
            if isinstance(first_data, dict):
                tasks = first_data.get('tasks', [])
                decs = first_data.get('decs', [])
                print(f"[DEBUG Rank {rank}] First data contents: {len(tasks)} tasks, {len(decs)} decoders")
        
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
                    if not current_task_batch: continue
                    
                    batch_pred_groups = multipredict(
                        model, tokenizer, device, current_task_batch,
                        worker_settings.get('num_beams', 1),
                        worker_settings.get('num_return_sequences', 1),
                        worker_settings.get('top_k'),
                        worker_settings.get('top_p'),
                        worker_settings.get('temperature', 1.0),
                        worker_settings.get('max_generation_length', 600),
                        worker_settings.get('max_input_length', 2048),
                        worker_settings.get('use_mixed_precision_inference', False)
                    )
                    all_prediction_groups_for_key.extend(batch_pred_groups)
                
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
'''
    return preamble + function_definitions + worker_logic.strip()

def create_training_worker_script() -> str:
    """Returns the training worker script content."""
    return '''
# Training Worker Script
import os
import sys
import warnings
import torch
import argparse
import signal
import time
import traceback
from random import randint

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers") 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

from transformers import (
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
)
from datasets import load_from_disk, Dataset

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Training timeout reached, exiting...")
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        cleaned_inputs = inputs.copy()
        if "num_items_in_batch" in cleaned_inputs:
            cleaned_inputs.pop("num_items_in_batch")
        return super().compute_loss(model, cleaned_inputs, return_outputs, *args, **kwargs)

def load_tokenizer_train_worker(model_path):
    try:
        return AutoTokenizer.from_pretrained(model_path, legacy=False, use_fast=True)
    except Exception:
        try:
            return AutoTokenizer.from_pretrained(model_path, legacy=False, use_fast=False)
        except Exception as e:
            raise RuntimeError(f"[TrainWorker] Could not load tokenizer for {model_path}") from e

def preprocess_function(batch, tokenizer, max_input_length=2048, max_target_length=512):
    inputs, targets = batch["prompt"], batch["correct_answer"]
    
    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, padding=False)
    
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(text_target=targets, max_length=max_target_length, truncation=True, padding=False)["input_ids"]
    
    model_inputs["labels"] = labels
    return model_inputs

def main(args):
    setup_timeout(args.timeout)
    is_rank_zero = os.environ.get("LOCAL_RANK", "0") == "0"
    
    try:
        if is_rank_zero: print("[Rank 0] Initializing training worker...")
        
        if is_rank_zero: print(f"[Rank 0] Loading tokenizer from {args.model_path}...")
        tokenizer = load_tokenizer_train_worker(args.model_path)
        
        if is_rank_zero: print(f"[Rank 0] Loading model from {args.model_path}...")
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
        
        if args.trainable_layer_patterns:
            if is_rank_zero:
                print(f"[Rank 0] Configuring trainable layers with patterns: {args.trainable_layer_patterns}")
            
            for param in model.parameters():
                param.requires_grad = False
            
            unfrozen_count = 0
            for name, param in model.named_parameters():
                for pattern in args.trainable_layer_patterns:
                    if pattern in name:
                        param.requires_grad = True
                        unfrozen_count +=1
                        break
            if is_rank_zero: print(f"[Rank 0] Unfroze {unfrozen_count} sets of parameters based on patterns.")

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if is_rank_zero:
            print(f"[Rank 0] Model parameters: Total={total_params:,}, Trainable={trainable_params:,}")
            if args.trainable_layer_patterns and trainable_params == 0:
                print("[Rank 0] WARNING: No parameters are trainable after applying patterns!", file=sys.stderr)
        
        if args.use_torch_compile and hasattr(torch, 'compile') and torch.__version__ >= "2.0.0":
            try:
                model = torch.compile(model, mode="reduce-overhead")
                if is_rank_zero: print("[Rank 0] Model compiled with torch.compile.")
            except Exception as e_compile:
                if is_rank_zero: print(f"[Rank 0] torch.compile failed: {e_compile}. Proceeding without compilation.", file=sys.stderr)
        
        if is_rank_zero: print(f"[Rank 0] Loading dataset from {args.train_data_path}...")
        train_dataset = load_from_disk(args.train_data_path)
        if is_rank_zero: print(f"[Rank 0] Dataset loaded with {len(train_dataset)} examples.")
        
        from functools import partial
        preprocess_with_args = partial(
            preprocess_function,
            tokenizer=tokenizer,
            max_input_length=args.max_input_length,
            max_target_length=args.max_target_length
        )
        
        columns_to_remove = [col for col in ["prompt", "correct_answer"] if col in train_dataset.column_names]
        
        num_map_procs = 1
        if hasattr(os, 'cpu_count') and os.cpu_count() is not None:
            num_map_procs = min(os.cpu_count() // 2, 8) if os.cpu_count() > 1 else 1
        
        if is_rank_zero: print(f"[Rank 0] Preprocessing dataset using {num_map_procs} processes...")
        tokenized_dataset = train_dataset.map(
            preprocess_with_args,
            batched=True,
            remove_columns=columns_to_remove,
            num_proc=num_map_procs,
            desc="Tokenizing dataset" if is_rank_zero else None
        )
        if is_rank_zero: print("[Rank 0] Dataset preprocessing complete.")
        
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=tokenizer.pad_token_id,
            pad_to_multiple_of=8 if (args.bf16 or args.fp16) else None,
        )
        
        gc_kwargs_dict = {}
        if args.gradient_checkpointing:
            gc_kwargs_dict['use_reentrant'] = False

        ddp_find_unused_params = None
        if args.use_torch_compile or args.gradient_checkpointing:
            ddp_find_unused_params = False
        
        training_args = Seq2SeqTrainingArguments(
            output_dir=args.reload_path,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            per_device_train_batch_size=args.train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=args.gradient_checkpointing,
            gradient_checkpointing_kwargs=gc_kwargs_dict if args.gradient_checkpointing else None,
            fp16=args.fp16,
            bf16=args.bf16,
            ddp_find_unused_parameters=ddp_find_unused_params,
            logging_strategy="steps",
            logging_steps=args.logging_steps,
            save_strategy="no",
            save_total_limit=0,
            report_to="none",
            seed=args.seed,
            dataloader_num_workers=args.dataloader_num_workers,
            remove_unused_columns=False,
        )
        
        trainer = CustomSeq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            eval_dataset=None,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
        
        if is_rank_zero: print("[Rank 0] Starting model training...")
        train_result = trainer.train()
        if is_rank_zero: 
            print("[Rank 0] Training finished.")

        if trainer.is_world_process_zero():
            print(f"[Rank 0] Saving final model to {args.reload_path}...")
            trainer.save_model()
            tokenizer.save_pretrained(args.reload_path)
            print(f"[Rank 0] Model and tokenizer saved successfully to {args.reload_path}.")
            
    except Exception as e_train_main:
        current_rank = os.environ.get('LOCAL_RANK', 'N/A')
        print(f"[Rank {current_rank}] Error during training worker execution: {e_train_main}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    finally:
        signal.alarm(0)
        if is_rank_zero: print("[Rank 0] Training worker script finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributed Training Worker Script")
    
    parser.add_argument("--model_path", type=str, required=True, help="Path to pretrained model.")
    parser.add_argument("--reload_path", type=str, required=True, help="Path to save fine-tuned model.")
    parser.add_argument("--train_data_path", type=str, required=True, help="Path to preprocessed training data on disk.")
    
    parser.add_argument("--learning_rate", type=float, default=3e-5, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.03, help="Weight decay.")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument("--train_batch_size", type=int, default=1, help="Per-device training batch size.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16, help="Gradient accumulation steps.")
    
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing.")
    parser.add_argument("--bf16", action="store_true", help="Enable BF16 mixed precision training.")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 mixed precision training.")
    parser.add_argument("--use_torch_compile", action="store_true", help="Enable torch.compile (experimental).")
    
    parser.add_argument("--max_input_length", type=int, default=2048, help="Max input sequence length for tokenizer.")
    parser.add_argument("--max_target_length", type=int, default=512, help="Max target sequence length for tokenizer.")
    
    parser.add_argument("--logging_steps", type=int, default=10, help="Log training info every N steps.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (None for random).")
    
    parser.add_argument("--dataloader_num_workers", type=int, default=0, help="Number of workers for DataLoader.")
    parser.add_argument("--timeout", type=int, default=3600, help="Timeout for the training script in seconds.")
    parser.add_argument("--trainable_layer_patterns", nargs='*', default=None, 
                        help="List of patterns to identify trainable layers (e.g., 'encoder.block.11', 'lm_head'). If None, all layers are trainable.")
    
    args = parser.parse_args()
    
    if args.seed is None:
        args.seed = randint(1, 100000)
    
    if args.bf16 and args.fp16:
        print("Warning: Both BF16 and FP16 specified. Prioritizing BF16 if supported, else FP16.", file=sys.stderr)
        if torch.cuda.is_available() and hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
            args.fp16 = False
        else:
            args.bf16 = False
            
    if args.bf16 and not (torch.cuda.is_available() and hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported()):
        print("Warning: BF16 specified but not supported by hardware/PyTorch. Disabling BF16.", file=sys.stderr)
        args.bf16 = False
        if not args.fp16 and torch.cuda.is_available():
             print("Suggesting FP16 as an alternative if available.", file=sys.stderr)

    if args.fp16 and not torch.cuda.is_available():
        print("Warning: FP16 specified but no CUDA GPU available. Disabling FP16.", file=sys.stderr)
        args.fp16 = False

    if (args.bf16 or args.fp16) and not torch.cuda.is_available():
        print("Warning: Mixed precision (BF16/FP16) training requires a CUDA GPU. Disabling.", file=sys.stderr)
        args.bf16 = False
        args.fp16 = False
        
    if args.trainable_layer_patterns is None:
        args.trainable_layer_patterns = []

    main(args)
'''