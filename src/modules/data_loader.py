"""
Data loading module for ARC Prize 2025 solution
Handles loading and preprocessing of challenge data
"""

import json
import sys
from typing import Dict, Optional
from random import sample
from .grid_utils import is_grid

def load_data(data_path: str, limit: Optional[int] = None) -> Dict[str, Dict]:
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
    
    processed_tasks = {}
    
    for challenge_id in sorted(raw_data.keys()):
        challenge_content = raw_data[challenge_id]
        if not isinstance(challenge_content, dict):
            continue
        
        train_examples = challenge_content.get('train', [])
        test_examples = challenge_content.get('test', [])
        
        if not isinstance(train_examples, list): 
            train_examples = []
        if not isinstance(test_examples, list): 
            test_examples = []
            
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
            
    if limit is not None and limit > 0 and len(processed_tasks) > limit:
        print(f"Limiting to {limit} randomly sampled tasks from {len(processed_tasks)} available.")
        sampled_task_keys = sample(list(processed_tasks.keys()), limit)
        processed_tasks = {key: processed_tasks[key] for key in sampled_task_keys}
        
    print(f"Data loading complete. {len(processed_tasks)} tasks processed.")
    return processed_tasks