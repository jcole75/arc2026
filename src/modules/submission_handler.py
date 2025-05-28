"""
Submission handling module for ARC Prize 2025 solution
Creates and manages submission files
"""

import json
import sys
from typing import Dict, List, Tuple
from .grid_utils import is_grid

def keysplit(key: str) -> Tuple[str, int]:
    """Splits key like '0000000b_0' into ('0000000b', 0)."""
    parts = key.split('_')
    if len(parts) > 1 and parts[-1].isdigit():
        challenge_id_part = '_'.join(parts[:-1])
        test_index_part = int(parts[-1])
        return challenge_id_part, test_index_part
    return key, 0

def make_submission(predictions: Dict[str, List], all_task_keys: List[str], 
                   output_path: str) -> Dict:
    """Creates and saves submission file in the specified JSON format."""
    
    # Group task keys by their base challenge ID
    challenge_id_to_task_keys = {}
    for task_key in all_task_keys:
        challenge_id, _ = keysplit(task_key)
        if challenge_id not in challenge_id_to_task_keys:
            challenge_id_to_task_keys[challenge_id] = []
        challenge_id_to_task_keys[challenge_id].append(task_key)
        
    # Sort challenge IDs for consistent submission order
    sorted_challenge_ids = sorted(challenge_id_to_task_keys.keys())
    
    final_submission_dict = {}
    
    for cid in sorted_challenge_ids:
        # Sort task keys for this challenge by their test index
        task_keys_for_cid = sorted(
            challenge_id_to_task_keys[cid],
            key=lambda tk: keysplit(tk)[1]
        )
        
        final_submission_dict[cid] = []
        
        for task_key in task_keys_for_cid:
            preds_for_task_key = predictions.get(task_key, [])
            
            # Filter for valid grids and count occurrences
            valid_grid_counts = {}
            for pred_item_dict_or_grid in preds_for_task_key:
                pred_grid = pred_item_dict_or_grid
                if isinstance(pred_item_dict_or_grid, dict) and 'final_decoded_grid' in pred_item_dict_or_grid:
                    pred_grid = pred_item_dict_or_grid['final_decoded_grid']
                
                if not pred_grid:
                    continue
                
                # Accept grids up to 50×50 and containing 0‑15 for ARC evaluator
                is_potentially_valid_for_eval = False
                if isinstance(pred_grid, list) and pred_grid and isinstance(pred_grid[0], list):
                    h, w = len(pred_grid), len(pred_grid[0])
                    if 0 < h <= 50 and 0 < w <= 50:
                        all_rows_correct_len = all(isinstance(r, list) and len(r) == w for r in pred_grid)
                        if all_rows_correct_len:
                            all_symbols_valid = all(all(isinstance(x, int) and 0 <= x <= 15 for x in r) for r in pred_grid)
                            if all_symbols_valid:
                                is_potentially_valid_for_eval = True
                
                if not is_potentially_valid_for_eval:
                    if not is_grid(pred_grid):
                         h_orig, w_orig = (len(pred_grid), len(pred_grid[0])) if isinstance(pred_grid, list) and pred_grid and isinstance(pred_grid[0], list) else (0,0)
                         if h_orig > 50 or w_orig > 50:
                             continue

                # Convert grid to hashable tuple for counting
                grid_tuple = tuple(tuple(row) for row in pred_grid)
                valid_grid_counts[grid_tuple] = valid_grid_counts.get(grid_tuple, 0) + 1
        
            # Sort unique valid predictions by frequency (most frequent first)
            sorted_unique_preds = sorted(
                [(list(list(row) for row in grid_tup), count) for grid_tup, count in valid_grid_counts.items()],
                key=lambda item: item[1],
                reverse=True
            )
            
            # Select top 2 predictions for attempt_1 and attempt_2
            attempt1_grid = sorted_unique_preds[0][0] if len(sorted_unique_preds) > 0 else [[0]]
            attempt2_grid = sorted_unique_preds[1][0] if len(sorted_unique_preds) > 1 else [[0]]
            
            final_submission_dict[cid].append({
                'attempt_1': attempt1_grid,
                'attempt_2': attempt2_grid
            })
            
    # Save submission to file
    print(f"Saving submission with {len(final_submission_dict)} challenge IDs to {output_path}...")
    try:
        with open(output_path, 'w') as f:
            json.dump(final_submission_dict, f, indent=4)
        print("Submission saved successfully.")
    except IOError as e:
        print(f"Error saving submission file to {output_path}: {e}", file=sys.stderr)
        
    return final_submission_dict