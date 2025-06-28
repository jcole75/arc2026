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
    
    # First pass: collect task data and top vote counts for cross-task z-score analysis
    task_data = {}
    top_vote_counts = []
    
    for task_key in active_task_keys:
        preds_for_task = predictions.get(task_key, [])
        if not preds_for_task:
            task_data[task_key] = {'top_vote_count': 0, 'has_predictions': False}
            continue
        
        # Count occurrences of unique valid predictions (excluding fallback patterns)
        valid_pred_counts = {}
        for pred_grid in preds_for_task:
            if is_valid_prediction(pred_grid):
                grid_tuple = tuple(tuple(row) for row in pred_grid)
                valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
        
        if not valid_pred_counts:
            task_data[task_key] = {'top_vote_count': 0, 'has_predictions': False}
            continue
            
        # Analyze vote distribution
        vote_counts_list = sorted(list(valid_pred_counts.values()), reverse=True)
        top_vote_count = vote_counts_list[0]
        
        task_data[task_key] = {
            'top_vote_count': top_vote_count,
            'vote_counts_list': vote_counts_list,
            'num_unique_predictions': len(vote_counts_list),
            'has_predictions': True
        }
        top_vote_counts.append(top_vote_count)
    
    # Calculate cross-task z-score statistics
    cross_task_z_scores = {}
    if len(top_vote_counts) > 1:
        mean_top_votes = np.mean(top_vote_counts)
        std_top_votes = np.std(top_vote_counts)
        
        if std_top_votes > 1e-9:
            for task_key in active_task_keys:
                if task_data[task_key]['has_predictions']:
                    top_vote = task_data[task_key]['top_vote_count']
                    z_score = (top_vote - mean_top_votes) / std_top_votes
                    cross_task_z_scores[task_key] = z_score
    
    # Second pass: apply filtering logic
    remaining_task_keys_after_filter = []
    num_tasks_filtered_out = 0
    
    for task_key in active_task_keys:
        task_info = task_data[task_key]
        
        # Skip tasks with no predictions
        if not task_info['has_predictions']:
            remaining_task_keys_after_filter.append(task_key)
            continue
        
        vote_counts_list = task_info['vote_counts_list']
        num_unique_predictions = task_info['num_unique_predictions']
        top_vote_count = task_info['top_vote_count']
        
        task_is_filtered = False
        
        # Case 1: Cross-task z-score filtering (NEW: correct implementation)
        if task_key in cross_task_z_scores:
            z_score = cross_task_z_scores[task_key]
            if z_score > z_score_filter_thresh:
                task_is_filtered = True
                print(f"  Task {task_key}: filtered by z-score {z_score:.2f} > {z_score_filter_thresh} (top votes: {top_vote_count})")
        
        # Case 2: Single dominant prediction with high confidence
        if not task_is_filtered and num_unique_predictions == 1:
            if vote_counts_list[0] >= min_votes_single:
                task_is_filtered = True
                print(f"  Task {task_key}: filtered by single prediction threshold {vote_counts_list[0]} >= {min_votes_single}")
        
        # Case 3: Ambiguous case with high agreement on top two
        if not task_is_filtered and num_unique_predictions >= 2:
            v1_top_vote = vote_counts_list[0]
            v2_second_vote = vote_counts_list[1]
            
            if v1_top_vote == v2_second_vote and v1_top_vote >= min_votes_ambiguous_pair:
                if num_unique_predictions == 2:
                    task_is_filtered = True
                    print(f"  Task {task_key}: filtered by ambiguous pair threshold {v1_top_vote} >= {min_votes_ambiguous_pair}")
                elif num_unique_predictions >= 3:
                    v3_third_vote = vote_counts_list[2]
                    if v2_second_vote > v3_third_vote:
                        task_is_filtered = True
                        print(f"  Task {task_key}: filtered by ambiguous pair with clear separation {v1_top_vote}={v2_second_vote} > {v3_third_vote}")
        
        # Add task to appropriate list
        if task_is_filtered:
            num_tasks_filtered_out += 1
        else:
            remaining_task_keys_after_filter.append(task_key)
    
    # Print summary statistics
    if top_vote_counts:
        print(f"Cross-task vote statistics: mean={np.mean(top_vote_counts):.2f}, std={np.std(top_vote_counts):.2f}")
        print(f"Top vote counts: {sorted(top_vote_counts, reverse=True)}")
            
    print(f"Confidence filtering: {num_tasks_filtered_out} tasks met criteria and were filtered.")
    print(f"{len(remaining_task_keys_after_filter)} tasks remain active for further processing.")
    return remaining_task_keys_after_filter