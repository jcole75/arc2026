"""
Confidence-based filtering module for ARC Prize 2025 solution
Filters tasks based on prediction confidence
"""

import sys
from typing import Dict, List
import numpy as np
from .grid_utils import is_grid, is_valid_prediction
from .config import Z_SCORE_THRESHOLD, MIN_VOTES_SINGLE_PRED, MIN_VOTES_AMBIGUOUS

def apply_confidence_filter(predictions: Dict[str, List], active_task_keys: List[str],
                           model_specific_settings: Dict) -> List[str]:
    """Filters tasks based on prediction confidence, returning keys that still need processing."""
    print("\n--- Applying Confidence-Based Task Filtering ---")
    
    # Get filter thresholds from model settings (with support for nested structure)
    def get_nested_setting(setting_name, section=None, default=None):
        """Get setting from nested config structure with fallback"""
        # First try the nested structure
        if section and section in model_specific_settings:
            section_settings = model_specific_settings[section]
            if setting_name in section_settings:
                return section_settings[setting_name]
        
        # Fallback to top level
        if setting_name in model_specific_settings:
            return model_specific_settings[setting_name]
            
        # Return default
        return default
    
    z_score_filter_thresh = get_nested_setting('z_score_filtering_threshold', 'inference', Z_SCORE_THRESHOLD)
    min_votes_single = get_nested_setting('min_votes_for_single_pred_filter', 'inference', MIN_VOTES_SINGLE_PRED)
    min_votes_ambiguous_pair = get_nested_setting('min_votes_for_ambiguous_filter', 'inference', MIN_VOTES_AMBIGUOUS)
    
    remaining_task_keys_after_filter = []
    num_tasks_filtered_out = 0
    
    for task_key in active_task_keys:
        preds_for_task = predictions.get(task_key, [])
        if not preds_for_task:
            remaining_task_keys_after_filter.append(task_key)
            continue
        
        # Count occurrences of unique valid predictions (excluding fallback patterns)
        valid_pred_counts = {}
        for pred_grid in preds_for_task:
            if is_valid_prediction(pred_grid):
                grid_tuple = tuple(tuple(row) for row in pred_grid)
                valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
        
        if not valid_pred_counts:
            remaining_task_keys_after_filter.append(task_key)
            continue
            
        # Analyze vote distribution for filtering
        vote_counts_list = sorted(list(valid_pred_counts.values()), reverse=True)
        num_unique_predictions = len(vote_counts_list)
        
        task_is_filtered = False
        
        # Case 1: Single dominant prediction with high confidence
        if num_unique_predictions == 1:
            if vote_counts_list[0] >= min_votes_single:
                task_is_filtered = True
        
        # Case 2: Multiple predictions, check for strong consensus or ambiguity
        elif num_unique_predictions >= 2:
            v1_top_vote = vote_counts_list[0]
            v2_second_vote = vote_counts_list[1]
            
            # Subcase 2a: Z-score test for dominance of the top prediction
            if not task_is_filtered and len(vote_counts_list) > 1:
                mean_votes = np.mean(vote_counts_list)
                std_dev_votes = np.std(vote_counts_list)
                if std_dev_votes > 1e-9:
                    z_score_top_pred = (v1_top_vote - mean_votes) / std_dev_votes
                    if z_score_top_pred > z_score_filter_thresh:
                        task_is_filtered = True
            
            # Subcase 2b: Ambiguous case with high agreement on top two
            if not task_is_filtered:
                if v1_top_vote == v2_second_vote and v1_top_vote >= min_votes_ambiguous_pair:
                    if num_unique_predictions == 2:
                        task_is_filtered = True
                    elif num_unique_predictions >= 3:
                        v3_third_vote = vote_counts_list[2]
                        if v2_second_vote > v3_third_vote:
                            task_is_filtered = True
        
        # Add task to appropriate list
        if task_is_filtered:
            num_tasks_filtered_out += 1
        else:
            remaining_task_keys_after_filter.append(task_key)
            
    print(f"Confidence filtering: {num_tasks_filtered_out} tasks met criteria and were filtered.")
    print(f"{len(remaining_task_keys_after_filter)} tasks remain active for further processing.")
    return remaining_task_keys_after_filter