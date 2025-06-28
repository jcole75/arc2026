"""
Confidence-based filtering module for ARC Prize 2025 solution
Filters tasks based on prediction confidence
"""

import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
from .grid_utils import is_grid, is_valid_prediction
from .config import Z_SCORE_THRESHOLD, MIN_VOTES_SINGLE_PRED, MIN_VOTES_AMBIGUOUS
from .scoring import get_solutions_path, load_solutions

def apply_confidence_filter(predictions: Dict[str, List], active_task_keys: List[str],
                           model_specific_settings: Dict, data_path: Optional[str] = None) -> Tuple[List[str], Optional[Dict]]:
    """
    Filters tasks based on prediction confidence, returning keys that still need processing.
    
    Args:
        predictions: Dictionary of task predictions
        active_task_keys: List of task keys to consider
        model_specific_settings: Model-specific configuration
        data_path: Optional path to data file for loading solutions (for accuracy analysis)
        
    Returns:
        Tuple of (remaining_task_keys, filter_stats) where filter_stats contains accuracy info if solutions available
    """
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
    
    # Load solutions if available for accuracy analysis
    solutions_data = None
    filter_stats = None
    
    if data_path:
        solutions_path = get_solutions_path(data_path)
        if solutions_path:
            solutions_data = load_solutions(solutions_path)
    
    # Calculate accuracy statistics if solutions are available
    if solutions_data:
        filter_stats = calculate_filter_accuracy_stats(
            predictions, active_task_keys, remaining_task_keys_after_filter,
            solutions_data, cross_task_z_scores, z_score_filter_thresh
        )
    
    print(f"Confidence filtering: {num_tasks_filtered_out} tasks met criteria and were filtered.")
    print(f"{len(remaining_task_keys_after_filter)} tasks remain active for further processing.")
    
    # Print accuracy statistics if available
    if filter_stats:
        print_filter_accuracy_stats(filter_stats, num_tasks_filtered_out, len(remaining_task_keys_after_filter))
    
    return remaining_task_keys_after_filter, filter_stats


def check_task_correctness(task_key: str, predictions: Dict[str, List], solutions_data: Dict) -> bool:
    """
    Check if a task has at least one correct prediction.
    
    Args:
        task_key: Task identifier
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        True if task has at least one correct prediction, False otherwise
    """
    # Get base task ID by removing the last "_N" suffix if present
    base_task_id = task_key
    if '_' in task_key and task_key.rsplit('_', 1)[-1].isdigit():
        base_task_id = task_key.rsplit('_', 1)[0]
    
    # Check if we have solutions for this task
    if base_task_id not in solutions_data:
        return False
    
    correct_solutions = solutions_data[base_task_id]
    if not isinstance(correct_solutions, list):
        return False
    
    # Get predictions for this task
    task_predictions = predictions.get(task_key, [])
    if not task_predictions:
        return False
    
    # Check if any prediction matches any solution
    for pred_grid in task_predictions:
        if is_valid_prediction(pred_grid):
            for solution in correct_solutions:
                if pred_grid == solution:
                    return True
    
    return False


def calculate_filter_accuracy_stats(predictions: Dict[str, List], all_active_tasks: List[str], 
                                  remaining_tasks: List[str], solutions_data: Dict,
                                  z_scores: Dict[str, float], current_threshold: float) -> Dict:
    """
    Calculate accuracy statistics for the confidence filtering.
    
    Args:
        predictions: Dictionary of task predictions
        all_active_tasks: All tasks before filtering
        remaining_tasks: Tasks remaining after filtering
        solutions_data: Ground truth solutions
        z_scores: Z-scores for tasks
        current_threshold: Current z-score threshold used
        
    Returns:
        Dictionary containing accuracy statistics
    """
    filtered_tasks = [task for task in all_active_tasks if task not in remaining_tasks]
    
    # Check correctness for filtered and remaining tasks
    filtered_correct = 0
    filtered_total = len(filtered_tasks)
    remaining_correct = 0
    remaining_total = len(remaining_tasks)
    
    for task_key in filtered_tasks:
        if check_task_correctness(task_key, predictions, solutions_data):
            filtered_correct += 1
    
    for task_key in remaining_tasks:
        if check_task_correctness(task_key, predictions, solutions_data):
            remaining_correct += 1
    
    # Calculate optimal threshold
    optimal_threshold = find_optimal_z_score_threshold(
        all_active_tasks, predictions, solutions_data, z_scores
    )
    
    # Calculate stats for optimal threshold
    optimal_filtered_correct, optimal_filtered_total, optimal_remaining_correct, optimal_remaining_total = 0, 0, 0, 0
    if optimal_threshold is not None:
        optimal_filtered_tasks = [task for task in all_active_tasks 
                                if task in z_scores and z_scores[task] > optimal_threshold]
        optimal_remaining_tasks = [task for task in all_active_tasks 
                                 if task not in optimal_filtered_tasks]
        
        optimal_filtered_total = len(optimal_filtered_tasks)
        optimal_remaining_total = len(optimal_remaining_tasks)
        
        for task_key in optimal_filtered_tasks:
            if check_task_correctness(task_key, predictions, solutions_data):
                optimal_filtered_correct += 1
        
        for task_key in optimal_remaining_tasks:
            if check_task_correctness(task_key, predictions, solutions_data):
                optimal_remaining_correct += 1
    
    return {
        'filtered_correct': filtered_correct,
        'filtered_total': filtered_total,
        'remaining_correct': remaining_correct,
        'remaining_total': remaining_total,
        'current_threshold': current_threshold,
        'optimal_threshold': optimal_threshold,
        'optimal_filtered_correct': optimal_filtered_correct,
        'optimal_filtered_total': optimal_filtered_total,
        'optimal_remaining_correct': optimal_remaining_correct,
        'optimal_remaining_total': optimal_remaining_total
    }


def find_optimal_z_score_threshold(all_tasks: List[str], predictions: Dict[str, List], 
                                 solutions_data: Dict, z_scores: Dict[str, float]) -> Optional[float]:
    """
    Find the optimal z-score threshold that maximizes correct filterings while minimizing false positives.
    
    Args:
        all_tasks: All active task keys
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        z_scores: Z-scores for tasks
        
    Returns:
        Optimal z-score threshold or None if couldn't be determined
    """
    if not z_scores:
        return None
    
    # Get correctness for all tasks
    task_correctness = {}
    for task_key in all_tasks:
        task_correctness[task_key] = check_task_correctness(task_key, predictions, solutions_data)
    
    # Try different thresholds
    possible_thresholds = sorted(set(z_scores.values()))
    best_threshold = None
    best_score = -1
    
    for threshold in possible_thresholds:
        filtered_tasks = [task for task in all_tasks 
                         if task in z_scores and z_scores[task] > threshold]
        
        if not filtered_tasks:
            continue
            
        # Count correct and incorrect in filtered set
        filtered_correct = sum(1 for task in filtered_tasks if task_correctness.get(task, False))
        filtered_incorrect = len(filtered_tasks) - filtered_correct
        
        # Score: prioritize high precision (avoid false positives) with reasonable recall
        precision = filtered_correct / len(filtered_tasks) if filtered_tasks else 0
        recall = filtered_correct / sum(task_correctness.values()) if sum(task_correctness.values()) > 0 else 0
        
        # F1-like score but heavily weighted toward precision to avoid filtering correct tasks
        score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        # Add bonus for high precision
        score += 0.5 * precision
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold


def print_filter_accuracy_stats(filter_stats: Dict, num_filtered: int, num_remaining: int):
    """
    Print the accuracy statistics for confidence filtering.
    
    Args:
        filter_stats: Statistics dictionary from calculate_filter_accuracy_stats
        num_filtered: Number of tasks filtered out
        num_remaining: Number of tasks remaining
    """
    filtered_correct = filter_stats['filtered_correct']
    filtered_total = filter_stats['filtered_total']
    remaining_correct = filter_stats['remaining_correct']
    remaining_total = filter_stats['remaining_total']
    
    # Calculate percentages
    filtered_accuracy = filtered_correct / filtered_total * 100 if filtered_total > 0 else 0
    remaining_accuracy = remaining_correct / remaining_total * 100 if remaining_total > 0 else 0
    
    print(f"  📊 Filtering accuracy: {filtered_correct}/{filtered_total} filtered tasks were correct ({filtered_accuracy:.1f}%)")
    print(f"  📊 Remaining accuracy: {remaining_correct}/{remaining_total} remaining tasks are correct ({remaining_accuracy:.1f}%)")
    
    # Show optimal threshold information
    optimal_threshold = filter_stats['optimal_threshold']
    if optimal_threshold is not None:
        optimal_filtered_correct = filter_stats['optimal_filtered_correct']
        optimal_filtered_total = filter_stats['optimal_filtered_total']
        current_threshold = filter_stats['current_threshold']
        
        print(f"  🎯 Optimal z-score threshold would have been {optimal_threshold:.1f} (current: {current_threshold:.1f})")
        print(f"     This would filter {optimal_filtered_correct}/{optimal_filtered_total} correct items with minimal false positives")
    else:
        print("  ⚠️ Could not determine optimal z-score threshold")