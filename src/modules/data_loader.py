"""
Data loading module for ARC Prize 2025 solution
Handles loading and preprocessing of challenge data
"""

import json
import sys
from typing import Dict, Optional
from random import sample, seed
from .grid_utils import is_grid

def load_data(data_path: str, limit: Optional[int] = None, task_ids: Optional[list] = None, random_seed: Optional[int] = None) -> Dict[str, Dict]:
    """Loads and preprocesses data from JSON file."""
    print(f"Loading data from {data_path}...")
    
    try:
        with open(data_path, 'r') as f:
            raw_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Data file not found at {data_path}. Exiting.", file=sys.stderr)
        return {}
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in {data_path}: {e}. Exiting.", file=sys.stderr)
        return {}
    
    # First, determine which challenges to include
    all_challenge_ids = sorted(raw_data.keys())
    
    if task_ids:
        # If specific task_ids are provided, filter challenges based on them
        challenge_ids_from_tasks = sorted(list(set([tid.split('_')[0] for tid in task_ids])))
        sampled_challenge_ids = [cid for cid in challenge_ids_from_tasks if cid in all_challenge_ids]
        print(f"Limiting to {len(sampled_challenge_ids)} challenges based on {len(task_ids)} specified task IDs.")
    elif limit is not None and limit > 0:
        # Set random seed for reproducible sampling if provided
        if random_seed is not None:
            seed(random_seed)
        # Sample at challenge level, not task level
        num_challenges_to_sample = min(limit, len(all_challenge_ids))
        sampled_challenge_ids = sample(all_challenge_ids, num_challenges_to_sample)
        print(f"Limiting to {num_challenges_to_sample} randomly sampled challenges from {len(all_challenge_ids)} available.")
    else:
        sampled_challenge_ids = all_challenge_ids
    
    # Process all test cases for sampled challenges
    processed_tasks = {}
    
    for challenge_id in sampled_challenge_ids:
        challenge_content = raw_data[challenge_id]
        if not isinstance(challenge_content, dict):
            continue
        
        train_examples = challenge_content.get('train', [])
        test_examples = challenge_content.get('test', [])
        
        if not isinstance(train_examples, list): 
            train_examples = []
        if not isinstance(test_examples, list): 
            test_examples = []
            
        # Process ALL test cases for this challenge
        for test_idx, test_ex_data in enumerate(test_examples):
            if not (isinstance(test_ex_data, dict) and 'input' in test_ex_data and \
                    is_grid(test_ex_data['input'])):
                continue
            
            task_key = f'{challenge_id}_{test_idx}'
            
            task_dict_for_item = {
                'train': train_examples,
                'test': [{'input': test_ex_data['input']}]
            }
            processed_tasks[task_key] = task_dict_for_item

    # If specific task_ids are provided, filter the processed_tasks dict
    if task_ids:
        filtered_tasks = {tid: processed_tasks[tid] for tid in task_ids if tid in processed_tasks}
        print(f"Filtered to {len(filtered_tasks)} specific tasks from the initially processed {len(processed_tasks)} tasks.")
        processed_tasks = filtered_tasks
        
    print(f"Data loading complete. {len(processed_tasks)} tasks processed from {len(sampled_challenge_ids)} challenges.")
    return processed_tasks