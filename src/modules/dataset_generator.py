"""
Dataset generation module for ARC Prize 2025 solution.

This module is responsible for creating two primary types of datasets:
1.  TTT (Test-Time Training) Dataset:
    This dataset is designed for "meta-learning" or learning to transform.
    It works as follows:
    - For each original task, one augmentation (variant) is created.
    - From this augmented task's training examples, a leave-one-out strategy is applied.
    - One example is held out (its input becomes the test input, its output the target).
    - The remaining examples from the augmented task are formatted into a prompt.
    - The final TTT item consists of this prompt and the expected output string for the
      held-out example.
    - The goal is to train the model to infer the transformation rule from a few
      examples and apply it to a new input.

2.  Inference Dataset:
    This dataset consists of multiple augmentations (variations) of the original
    training tasks.
    - For each original task, a specified number of augmentations are generated.
    - The distribution of augmentations aims to meet a target total while ensuring
      each task receives a minimum number of variations.
    - Each augmented task (including its prompt and transformation description)
      becomes an item in the inference dataset.

The module also includes functionality to convert the generated TTT items into
HuggingFace `Dataset` objects, suitable for training and evaluation pipelines.
"""

import math
from typing import Dict, List, Tuple, Any
from random import shuffle
import tqdm
from datasets import Dataset
from .transformations import get_n_augs
from .grid_utils import makeprompt, output_prefix, grid_to_string, is_grid
from .config import debug_print, verbose_print
try:
    from .tokenizer_utils import load_tokenizer_with_fallback
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tokenizer_utils import load_tokenizer_with_fallback

def get_token_count_estimate(text: str, tokenizer=None) -> int:
    """Get rough token count estimate. Use actual tokenizer if provided, else word count * 1.3"""
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except:
            pass
    # Fallback: rough estimate (words * 1.3 to account for subword tokenization)
    return max(1, int(len(text.split()) * 1.3))

def make_datasets(train_data: Dict, keys: List[str], 
                  target_ttt: int, target_inference: int, 
                  max_input_tokens: int = 2048, max_target_tokens: int = 512,
                  model_path: str = None) -> Tuple[List, Dict]:
    """Generates TTT and inference datasets with token length filtering."""
    ttt_items = []
    inference_data_dict = {key: {'tasks': [], 'decs': []} for key in keys}
    
    # Initialize tokenizer for accurate token counting (if possible)
    tokenizer = None
    if model_path and not model_path.startswith('local-dummy'):
        tokenizer = load_tokenizer_with_fallback(model_path, mode='inference')
        if tokenizer:
            debug_print(f"Loaded tokenizer for token filtering: {model_path}")
        else:
            debug_print(f"Could not load tokenizer for {model_path}. Using word-count estimation.")
    
    # Track filtering statistics
    ttt_total_generated = 0
    ttt_filtered_prompt = 0
    ttt_filtered_answer = 0
    inference_total_generated = 0
    inference_filtered_prompt = 0
    
    # Generate TTT dataset
    if target_ttt > 0:
        print(f"Generating TTT dataset (target: {target_ttt} items)...")
        with tqdm.tqdm(total=target_ttt, desc="TTT Generation", unit="item") as pbar:
            max_passes = max(10, (target_ttt // max(1, len(keys) if keys else 1)) + 20)
            passes_done = 0
            
            while len(ttt_items) < target_ttt and passes_done < max_passes:
                passes_done += 1
                items_generated_this_pass = 0
                
                shuffled_task_keys = list(keys)
                shuffle(shuffled_task_keys)
                
                for key_idx, task_key in enumerate(shuffled_task_keys):
                    if len(ttt_items) >= target_ttt: 
                        break
                    
                    original_task = train_data[task_key]
                    
                    augmented_tasks_list, _ = get_n_augs(original_task, 1) 
                    if not augmented_tasks_list: 
                        continue
                    
                    current_augmented_task = augmented_tasks_list[0]
                    augmented_train_examples = current_augmented_task.get('train', [])
                    if not augmented_train_examples: 
                        continue
                    
                    indices_for_loo = list(range(len(augmented_train_examples)))
                    shuffle(indices_for_loo)
                    
                    for loo_idx in indices_for_loo:
                        if len(ttt_items) >= target_ttt: 
                            break
                        
                        held_out_example = augmented_train_examples[loo_idx]
                        if not (is_grid(held_out_example.get('input')) and \
                                is_grid(held_out_example.get('output'))):
                            continue
                        
                        remaining_examples_for_prompt = [
                            ex for i, ex in enumerate(augmented_train_examples) if i != loo_idx
                        ]
                        
                        prompt_gen_task_dict = {
                            'train': remaining_examples_for_prompt,
                            'test': [{'input': held_out_example['input']}]
                        }
                        
                        prompt_str = makeprompt(prompt_gen_task_dict)
                        
                        # Skip TTT items with invalid prompts
                        if "[prompt_error]" in prompt_str or "[missing_input]" in prompt_str or \
                           "[no_valid_train_examples]" in prompt_str or "[no_test_data]" in prompt_str:
                            debug_print(f"TTT generation: Skipping item due to prompt error for task {task_key} (LOO idx {loo_idx}). Prompt: {prompt_str[:100]}...")
                            continue
                        
                        target_str = ' ' + output_prefix(held_out_example['output']) + \
                                     grid_to_string(held_out_example['output']) + '.'
                        
                        # Ensure prompt ends with space and answer starts with space
                        prompt_formatted = prompt_str.rstrip() + ' '  # Remove trailing whitespace, add single space
                        
                        ttt_total_generated += 1
                        
                        # Token length filtering for TTT items
                        prompt_tokens = get_token_count_estimate(prompt_formatted, tokenizer)
                        answer_tokens = get_token_count_estimate(target_str, tokenizer)
                        
                        if prompt_tokens > max_input_tokens:
                            ttt_filtered_prompt += 1
                            debug_print(f"TTT: Filtering prompt too long ({prompt_tokens} > {max_input_tokens}) for task {task_key}")
                            continue
                        
                        if answer_tokens > max_target_tokens:
                            ttt_filtered_answer += 1
                            debug_print(f"TTT: Filtering answer too long ({answer_tokens} > {max_target_tokens}) for task {task_key}")
                            continue
                        
                        ttt_items.append((prompt_formatted, target_str))
                        items_generated_this_pass += 1
                        pbar.update(1)
                
                if items_generated_this_pass == 0 and len(keys) > 0:
                    print(f"TTT generation: Pass {passes_done} added 0 items. Stopping early.")
                    break
    
    # Generate inference dataset ensuring all tasks get augmentations
    if target_inference > 0 and keys:
        print(f"Generating inference dataset (target: {target_inference} augmentations across {len(keys)} tasks)...")
        
        # Calculate minimum augmentations per task (ensure every task gets at least some)
        num_tasks = len(keys)
        min_augs_per_task = max(1, target_inference // (num_tasks * 2))  # Conservative minimum
        base_augs_per_task = max(min_augs_per_task, target_inference // num_tasks)
        extra_augs_needed = target_inference % num_tasks
        
        debug_print(f"Distribution plan: {base_augs_per_task} base augs per task, {extra_augs_needed} tasks get +1 extra")
        debug_print(f"Minimum guaranteed per task: {min_augs_per_task}")
        
        # Create distribution plan ensuring no task gets 0
        distribution_plan = {}
        keys_shuffled = keys.copy()
        shuffle(keys_shuffled)  # Randomize which tasks get extra augmentations
        
        for i, task_key in enumerate(keys_shuffled):
            if i < extra_augs_needed:
                distribution_plan[task_key] = base_augs_per_task + 1
            else:
                distribution_plan[task_key] = base_augs_per_task
        
        total_augs_generated = 0
        failed_tasks = []
        
        estimated_total = sum(distribution_plan.values())
        with tqdm.tqdm(total=estimated_total, desc="Inference Augmentation Generation", unit="aug") as pbar:
            for task_key in keys:
                augs_for_this_task = distribution_plan[task_key]
                
                original_task = train_data[task_key]
                augmented_task_dicts_list, decoder_descs_list = get_n_augs(original_task, augs_for_this_task)
                
                if augmented_task_dicts_list:
                    valid_aug_tasks, valid_decs = [], []
                    for aug, dec in zip(augmented_task_dicts_list, decoder_descs_list):
                        pr = makeprompt(aug).rstrip() + ' '  # Ensure prompt ends with space
                        inference_total_generated += 1
                        
                        if "[prompt_error]" in pr or "[missing_input]" in pr:
                            debug_print(f"Skipping invalid augmentation for {task_key}: prompt error")
                            continue
                        
                        # Token length filtering for inference prompts
                        prompt_tokens = get_token_count_estimate(pr, tokenizer)
                        if prompt_tokens > max_input_tokens:
                            inference_filtered_prompt += 1
                            debug_print(f"Inference: Filtering prompt too long ({prompt_tokens} > {max_input_tokens}) for task {task_key}")
                            continue
                        
                        valid_aug_tasks.append(aug)
                        valid_decs.append(dec)

                    if not valid_aug_tasks and augmented_task_dicts_list:
                        # Fallback: include at least one augmentation even if prompt has issues
                        debug_print(f"Using fallback augmentation for {task_key}")
                        valid_aug_tasks.append(augmented_task_dicts_list[0])
                        valid_decs.append(decoder_descs_list[0])

                    inference_data_dict[task_key]['tasks'].extend(valid_aug_tasks)
                    inference_data_dict[task_key]['decs'].extend(valid_decs)
                    
                    num_added = len(valid_aug_tasks)
                    total_augs_generated += num_added
                    pbar.update(num_added)
                    
                    verbose_print(f"Added {num_added}/{augs_for_this_task} planned tasks to {task_key}")
                    
                    if num_added < augs_for_this_task:
                        debug_print(f"WARNING: {task_key} only got {num_added}/{augs_for_this_task} planned augmentations")
                else:
                    debug_print(f"CRITICAL: get_n_augs returned empty list for {task_key}")
                    failed_tasks.append(task_key)
                    
        if failed_tasks:
            print(f"WARNING: {len(failed_tasks)} tasks failed to generate any augmentations: {failed_tasks[:5]}{'...' if len(failed_tasks) > 5 else ''}")
            
        print(f"Generated {total_augs_generated} total inference augmentations (target was {target_inference})")
    
    if ttt_items:
        shuffle(ttt_items)
    
    num_inference_augs = sum(len(d['tasks']) for d in inference_data_dict.values())
    print(f"Generated {len(ttt_items)} TTT items and {num_inference_augs} inference augmentations.")
    
    # Print token filtering statistics
    if ttt_total_generated > 0:
        print(f"TTT Token Filtering: {ttt_total_generated} generated, {ttt_filtered_prompt} filtered (prompt too long), {ttt_filtered_answer} filtered (answer too long)")
        print(f"TTT Final: {len(ttt_items)}/{ttt_total_generated} items kept ({len(ttt_items)/ttt_total_generated*100:.1f}%)")
    
    if inference_total_generated > 0:
        print(f"Inference Token Filtering: {inference_total_generated} generated, {inference_filtered_prompt} filtered (prompt too long)")
        print(f"Inference Final: {num_inference_augs}/{inference_total_generated} items kept ({num_inference_augs/inference_total_generated*100:.1f}%)")
    
    # Write datasets to CSV files when DEBUG_MODE is True
    from .config import DEBUG_MODE
    if DEBUG_MODE and ttt_items:
        import pandas as pd
        import os
        
        # Write TTT dataset to CSV
        ttt_data = []
        for i, (prompt, answer) in enumerate(ttt_items):
            ttt_data.append({
                'key': f'ttt_item_{i}',
                'prompt': prompt,
                'correct_answer': answer
            })
        
        ttt_df = pd.DataFrame(ttt_data)
        ttt_csv_path = '/kaggle/working/debug_ttt_dataset.csv' if os.path.exists('/kaggle') else 'debug_ttt_dataset.csv'
        ttt_df.to_csv(ttt_csv_path, index=False)
        print(f"[DEBUG] TTT dataset written to {ttt_csv_path} ({len(ttt_data)} items)")
    
    # Write inference dataset to CSV when DEBUG_MODE is True
    if DEBUG_MODE and inference_data_dict:
        import pandas as pd
        import os
        
        inference_data = []
        for task_key, data in inference_data_dict.items():
            augmented_tasks = data.get('tasks', [])
            decoders = data.get('decs', [])
            
            for i, (aug_task, decoder) in enumerate(zip(augmented_tasks, decoders)):
                try:
                    prompt = makeprompt(aug_task).rstrip() + ' '  # Ensure consistent formatting
                    inference_data.append({
                        'key': f'{task_key}_aug_{i}',
                        'prompt': prompt,
                        'decoder': str(decoder)
                    })
                except Exception as e:
                    # Skip problematic augmentations
                    inference_data.append({
                        'key': f'{task_key}_aug_{i}',
                        'prompt': f'[ERROR_GENERATING_PROMPT]: {e}',
                        'decoder': str(decoder)
                    })
        
        if inference_data:
            inference_df = pd.DataFrame(inference_data)
            inference_csv_path = '/kaggle/working/debug_inference_dataset.csv' if os.path.exists('/kaggle') else 'debug_inference_dataset.csv'
            inference_df.to_csv(inference_csv_path, index=False)
            print(f"[DEBUG] Inference dataset written to {inference_csv_path} ({len(inference_data)} items)")
    
    # Debug final state
    debug_print("Final inference_data_dict:")
    for key, data in inference_data_dict.items():
        task_count = len(data.get('tasks', []))
        decoder_count = len(data.get('decs', []))
        debug_print(f"  {key}: {task_count} tasks, {decoder_count} decoders")
        if task_count == 0:
            debug_print(f"    WARNING: {key} has 0 tasks - investigating original task structure")
            original_task = train_data.get(key, {})
            train_ex_count = len(original_task.get('train', []))
            test_ex_count = len(original_task.get('test', []))
            debug_print(f"    Original task has {train_ex_count} train examples, {test_ex_count} test examples")
    
    return ttt_items, inference_data_dict

def prep_ttt_dataset(ttt_items: List[Tuple[str, str]], test_size: float) -> Tuple[Dataset, Dataset]:
    """Converts TTT items to HuggingFace datasets."""
    if not ttt_items:
        empty_ds_dict = {'prompt': [], 'correct_answer': []}
        empty_dataset = Dataset.from_dict(empty_ds_dict)
        return empty_dataset, empty_dataset
    
    dataset_dict = {
        'prompt': [item[0] for item in ttt_items],
        'correct_answer': [item[1] for item in ttt_items]
    }
    full_dataset = Dataset.from_dict(dataset_dict)
    
    if len(full_dataset) > 1 and 0 < test_size < 1:
        try:
            split_datasets = full_dataset.train_test_split(test_size=test_size, seed=42)
            return split_datasets['train'], split_datasets['test']
        except Exception as e:
            print(f"Warning: Dataset split failed: {e}. Using full dataset for training, empty for testing.")
            empty_ds_dict = {'prompt': [], 'correct_answer': []}
            return full_dataset, Dataset.from_dict(empty_ds_dict)
    
    empty_ds_dict = {'prompt': [], 'correct_answer': []}
    return full_dataset, Dataset.from_dict(empty_ds_dict)