"""
Dataset generation module for ARC Prize 2025 solution
Handles TTT and inference dataset creation
"""

import math
from typing import Dict, List, Tuple, Any
from random import shuffle
import tqdm
from datasets import Dataset
from .transformations import get_n_augs
from .grid_utils import makeprompt, output_prefix, grid_to_string, is_grid

def make_datasets(train_data: Dict, keys: List[str], 
                  target_ttt: int, target_inference: int) -> Tuple[List, Dict]:
    """Generates TTT and inference datasets."""
    ttt_items = []
    inference_data_dict = {key: {'tasks': [], 'decs': []} for key in keys}
    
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
                        target_str = ' ' + output_prefix(held_out_example['output']) + \
                                     grid_to_string(held_out_example['output']) + '.'
                        
                        ttt_items.append((prompt_str, target_str))
                        items_generated_this_pass += 1
                        pbar.update(1)
                
                if items_generated_this_pass == 0 and len(keys) > 0:
                    print(f"TTT generation: Pass {passes_done} added 0 items. Stopping early.")
                    break
    
    # Generate inference dataset
    if target_inference > 0 and keys:
        print(f"Generating inference dataset (target: {target_inference} augmentations)...")
        num_augs_per_task = max(1, math.ceil(target_inference / max(1, len(keys))))
        total_augs_generated = 0
        
        with tqdm.tqdm(total=target_inference, desc="Inference Augmentation Generation", unit="aug") as pbar:
            for task_key in keys:
                if total_augs_generated >= target_inference: 
                    break
                
                remaining_augs_needed = target_inference - total_augs_generated
                augs_for_this_task = min(num_augs_per_task, remaining_augs_needed)
                
                if augs_for_this_task > 0:
                    original_task = train_data[task_key]
                    augmented_task_dicts_list, decoder_descs_list = get_n_augs(original_task, augs_for_this_task)
                    
                    if augmented_task_dicts_list:
                        valid_aug_tasks, valid_decs = [], []
                        for aug, dec in zip(augmented_task_dicts_list, decoder_descs_list):
                            pr = makeprompt(aug)
                            if "[prompt_error]" in pr or "[missing_input]" in pr:
                                continue
                            valid_aug_tasks.append(aug)
                            valid_decs.append(dec)

                        if not valid_aug_tasks:
                            valid_aug_tasks.append(augmented_task_dicts_list[0])
                            valid_decs.append(decoder_descs_list[0])

                        inference_data_dict[task_key]['tasks'].extend(valid_aug_tasks)
                        inference_data_dict[task_key]['decs'].extend(valid_decs)
                        
                        num_added = len(valid_aug_tasks)
                        total_augs_generated += num_added
                        pbar.update(num_added)
                        
                        # Debug: Show what was added
                        print(f"[DEBUG] Added {num_added} tasks to {task_key}, total now: {len(inference_data_dict[task_key]['tasks'])}")
    
    if ttt_items:
        shuffle(ttt_items)
    
    num_inference_augs = sum(len(d['tasks']) for d in inference_data_dict.values())
    print(f"Generated {len(ttt_items)} TTT items and {num_inference_augs} inference augmentations.")
    
    # Debug final state
    print(f"[DEBUG] Final inference_data_dict:")
    for key, data in inference_data_dict.items():
        print(f"  {key}: {len(data.get('tasks', []))} tasks, {len(data.get('decs', []))} decoders")
    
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