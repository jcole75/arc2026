"""
Confidence-based filtering module for ARC Prize 2025 solution
Filters tasks based on prediction confidence
"""

import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
from .grid_utils import is_grid, is_valid_prediction
from .config import Z_SCORE_THRESHOLD, MIN_VOTES_SINGLE_PRED, MIN_VOTES_AMBIGUOUS
from .scoring import get_solutions_path, load_solutions, rowwise_pixel_accuracy

def apply_confidence_filter(predictions: Dict[str, List], active_task_keys: List[str],
                           model_specific_settings: Dict, data_path: Optional[str] = None) -> Tuple[List[str], Optional[Dict]]:
    """
    Filters tasks based on prediction confidence, returning keys that still need processing.
    
    Note: This function works with the ensemble control system. The predictions passed to this
    function should already be aggregated according to the ensemble settings (enable_self_ensemble
    and enable_model_ensemble). Tasks filtered here will not be processed by subsequent models.
    
    Args:
        predictions: Dictionary of task predictions (aggregated according to ensemble settings)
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
        
        # Add vote count information to filter stats
        if filter_stats and top_vote_counts:
            filtered_task_keys = [task for task in active_task_keys if task not in remaining_task_keys_after_filter]
            
            # Create task-vote mappings for better organization
            all_task_votes = []
            filtered_task_votes = []
            non_filtered_task_votes = []
            
            for i, task_key in enumerate(active_task_keys):
                if i < len(top_vote_counts):
                    vote_count = top_vote_counts[i]
                    z_score = cross_task_z_scores.get(task_key, 0.0)
                    
                    # Get quality assessment for this task
                    quality, pixel_diff = get_task_vote_quality(task_key, vote_count, predictions, solutions_data)
                    
                    task_vote_info = {
                        'task_key': task_key,
                        'vote_count': vote_count,
                        'z_score': z_score,
                        'quality': quality,
                        'pixel_diff': pixel_diff
                    }
                    
                    all_task_votes.append(task_vote_info)
                    
                    if task_key in filtered_task_keys:
                        filtered_task_votes.append(task_vote_info)
                    else:
                        non_filtered_task_votes.append(task_vote_info)
            
            # Sort by vote count (high to low)
            all_task_votes.sort(key=lambda x: x['vote_count'], reverse=True)
            filtered_task_votes.sort(key=lambda x: x['vote_count'], reverse=True)
            non_filtered_task_votes.sort(key=lambda x: x['vote_count'], reverse=True)
            
            # Extract just the vote counts for display
            all_vote_counts = [item['vote_count'] for item in all_task_votes]
            filtered_vote_counts = [item['vote_count'] for item in filtered_task_votes]
            non_filtered_vote_counts = [item['vote_count'] for item in non_filtered_task_votes]
            
            # Create task lists in sorted order for color coding
            all_sorted_tasks = [item['task_key'] for item in all_task_votes]
            filtered_sorted_tasks = [item['task_key'] for item in filtered_task_votes]
            non_filtered_sorted_tasks = [item['task_key'] for item in non_filtered_task_votes]
            
            # Create color-coded displays for each category (sorted)
            filter_stats['vote_counts'] = {
                'all': all_vote_counts,
                'filtered': filtered_vote_counts,
                'non_filtered': non_filtered_vote_counts,
                'all_detailed': all_task_votes,
                'filtered_detailed': filtered_task_votes,
                'non_filtered_detailed': non_filtered_task_votes,
                'all_colored': create_colored_vote_display(all_vote_counts, all_sorted_tasks, predictions, solutions_data),
                'filtered_colored': create_colored_vote_display(filtered_vote_counts, filtered_sorted_tasks, predictions, solutions_data) if filtered_vote_counts else "None",
                'non_filtered_colored': create_colored_vote_display(non_filtered_vote_counts, non_filtered_sorted_tasks, predictions, solutions_data) if non_filtered_vote_counts else "None"
            }
    
    # Print summary statistics with color coding if solutions available
    if top_vote_counts:
        print(f"Cross-task vote statistics: mean={np.mean(top_vote_counts):.2f}, std={np.std(top_vote_counts):.2f}")
        
        if solutions_data:
            # Create color-coded visualization (pass@1)
            colored_vote_display = create_colored_vote_display(
                top_vote_counts, active_task_keys, predictions, solutions_data
            )
            print(f"Top vote counts (color-coded by quality): {colored_vote_display}")
            
            # Create color-coded visualization for pass@2
            colored_vote_display_top2 = create_colored_vote_display_top2(
                top_vote_counts, active_task_keys, predictions, solutions_data
            )
            print(f"Top vote counts (color-coded by pass@2 quality): {colored_vote_display_top2}")
        else:
            print(f"Top vote counts: {sorted(top_vote_counts, reverse=True)}")
    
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


def check_task_top1_correctness(task_key: str, predictions: Dict[str, List], solutions_data: Dict) -> bool:
    """
    Check if the first prediction for a task is correct (top-1 accuracy).
    
    Args:
        task_key: Task identifier
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        True if the first prediction is correct, False otherwise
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
    
    # Check if the first valid prediction matches any solution
    for pred_grid in task_predictions:
        if is_valid_prediction(pred_grid):
            for solution in correct_solutions:
                if pred_grid == solution:
                    return True
            # Only check the first valid prediction (top-1)
            break
    
    return False


def check_task_top2_correctness(task_key: str, predictions: Dict[str, List], solutions_data: Dict) -> bool:
    """
    Check if either of the top 2 voted predictions for a task is correct (pass@2).
    
    Args:
        task_key: Task identifier
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        True if either of the top 2 predictions is correct, False otherwise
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
    
    # Count occurrences to find the top 2 voted predictions
    valid_pred_counts = {}
    for pred_grid in task_predictions:
        if is_valid_prediction(pred_grid):
            grid_tuple = tuple(tuple(row) for row in pred_grid)
            valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
    
    if not valid_pred_counts:
        return False
    
    # Get top 2 predictions by vote count
    sorted_predictions = sorted(valid_pred_counts.items(), key=lambda x: x[1], reverse=True)
    top_predictions = sorted_predictions[:2]  # Get top 2
    
    # Check if any of the top 2 predictions matches any solution
    for pred_tuple, _ in top_predictions:
        pred_grid = [list(row) for row in pred_tuple]
        for solution in correct_solutions:
            if pred_grid == solution:
                return True
    
    return False


def check_task_top_voted_correctness(task_key: str, predictions: Dict[str, List], solutions_data: Dict) -> bool:
    """
    Check if the top-voted prediction for a task is correct.
    
    Args:
        task_key: Task identifier
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        True if the top-voted prediction is correct, False otherwise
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
    
    # Count occurrences to find the most voted prediction
    valid_pred_counts = {}
    for pred_grid in task_predictions:
        if is_valid_prediction(pred_grid):
            grid_tuple = tuple(tuple(row) for row in pred_grid)
            valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
    
    if not valid_pred_counts:
        return False
    
    # Find the top voted prediction
    top_prediction_tuple = max(valid_pred_counts.items(), key=lambda x: x[1])
    top_prediction_grid = [list(row) for row in top_prediction_tuple[0]]
    
    # Check if top-voted prediction matches any solution
    for solution in correct_solutions:
        if top_prediction_grid == solution:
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
    
    # Check correctness for filtered and remaining tasks (pass@1 and pass@2)
    # Use pass@all for filtered tasks (to maintain existing behavior)
    # Use top-voted and top-2 correctness for remaining tasks
    filtered_correct = 0
    filtered_total = len(filtered_tasks)
    remaining_correct = 0
    remaining_correct_top2 = 0
    remaining_total = len(remaining_tasks)
    
    for task_key in filtered_tasks:
        if check_task_correctness(task_key, predictions, solutions_data):  # Pass@all for filtered
            filtered_correct += 1
    
    for task_key in remaining_tasks:
        if check_task_top_voted_correctness(task_key, predictions, solutions_data):  # Top-voted for remaining
            remaining_correct += 1
        if check_task_top2_correctness(task_key, predictions, solutions_data):  # Top-2 for remaining
            remaining_correct_top2 += 1
    
    # Calculate optimal threshold for pass@1
    optimal_threshold = find_optimal_z_score_threshold(
        all_active_tasks, predictions, solutions_data, z_scores
    )
    
    # Calculate optimal threshold for pass@2  
    optimal_threshold_top2 = find_optimal_z_score_threshold_top2(
        all_active_tasks, predictions, solutions_data, z_scores
    )
    
    # Calculate stats for optimal threshold (pass@1)
    optimal_filtered_correct, optimal_filtered_total, optimal_remaining_correct, optimal_remaining_total = 0, 0, 0, 0
    if optimal_threshold is not None:
        optimal_filtered_tasks = [task for task in all_active_tasks 
                                if task in z_scores and z_scores[task] > optimal_threshold]
        optimal_remaining_tasks = [task for task in all_active_tasks 
                                 if task not in optimal_filtered_tasks]
        
        optimal_filtered_total = len(optimal_filtered_tasks)
        optimal_remaining_total = len(optimal_remaining_tasks)
        
        for task_key in optimal_filtered_tasks:
            if check_task_correctness(task_key, predictions, solutions_data):  # Pass@all for filtered
                optimal_filtered_correct += 1
        
        for task_key in optimal_remaining_tasks:
            if check_task_top_voted_correctness(task_key, predictions, solutions_data):  # Top-voted for remaining
                optimal_remaining_correct += 1
    
    # Calculate stats for optimal threshold (pass@2)
    optimal_filtered_correct_top2, optimal_filtered_total_top2, optimal_remaining_correct_top2, optimal_remaining_total_top2 = 0, 0, 0, 0
    if optimal_threshold_top2 is not None:
        optimal_filtered_tasks_top2 = [task for task in all_active_tasks 
                                     if task in z_scores and z_scores[task] > optimal_threshold_top2]
        optimal_remaining_tasks_top2 = [task for task in all_active_tasks 
                                      if task not in optimal_filtered_tasks_top2]
        
        optimal_filtered_total_top2 = len(optimal_filtered_tasks_top2)
        optimal_remaining_total_top2 = len(optimal_remaining_tasks_top2)
        
        for task_key in optimal_filtered_tasks_top2:
            if check_task_correctness(task_key, predictions, solutions_data):  # Pass@all for filtered
                optimal_filtered_correct_top2 += 1
        
        for task_key in optimal_remaining_tasks_top2:
            if check_task_top2_correctness(task_key, predictions, solutions_data):  # Top-2 for remaining
                optimal_remaining_correct_top2 += 1
    
    return {
        'filtered_correct': filtered_correct,
        'filtered_total': filtered_total,
        'remaining_correct': remaining_correct,
        'remaining_correct_top2': remaining_correct_top2,
        'remaining_total': remaining_total,
        'current_threshold': current_threshold,
        'optimal_threshold': optimal_threshold,
        'optimal_threshold_top2': optimal_threshold_top2,
        'optimal_filtered_correct': optimal_filtered_correct,
        'optimal_filtered_total': optimal_filtered_total,
        'optimal_remaining_correct': optimal_remaining_correct,
        'optimal_remaining_total': optimal_remaining_total,
        'optimal_filtered_correct_top2': optimal_filtered_correct_top2,
        'optimal_filtered_total_top2': optimal_filtered_total_top2,
        'optimal_remaining_correct_top2': optimal_remaining_correct_top2,
        'optimal_remaining_total_top2': optimal_remaining_total_top2
    }


def find_optimal_z_score_threshold(all_tasks: List[str], predictions: Dict[str, List], 
                                 solutions_data: Dict, z_scores: Dict[str, float]) -> Optional[float]:
    """
    Find the optimal z-score threshold above which 100% of filtered tasks are correct.
    Prioritizes perfect precision (100% correct filtered tasks) over recall.
    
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
    
    # Get top-voted correctness for all tasks (not pass@all)
    task_correctness = {}
    for task_key in all_tasks:
        task_correctness[task_key] = check_task_top_voted_correctness(task_key, predictions, solutions_data)
    
    # Try different thresholds - prioritize 100% correct filterings
    possible_thresholds = sorted(set(z_scores.values()), reverse=True)  # Start from highest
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
        
        # Precision is the most important metric - aim for 100%
        precision = filtered_correct / len(filtered_tasks) if filtered_tasks else 0
        recall = filtered_correct / sum(task_correctness.values()) if sum(task_correctness.values()) > 0 else 0
        
        # Prioritize 100% correct answers: perfect precision gets maximum score
        if precision == 1.0:  # 100% correct
            # Among 100% precision thresholds, prefer higher recall (more tasks filtered correctly)
            score = 100 + recall * 10  # Base 100 + bonus for recall
        else:
            # Non-perfect precision gets lower score
            score = precision * 50 + recall * 5
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold


def find_optimal_z_score_threshold_top2(all_tasks: List[str], predictions: Dict[str, List], 
                                       solutions_data: Dict, z_scores: Dict[str, float]) -> Optional[float]:
    """
    Find the optimal z-score threshold above which 100% of filtered tasks are correct using pass@2.
    Prioritizes perfect precision (100% correct filtered tasks) over recall.
    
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
    
    # Get top-2 correctness for all tasks
    task_correctness = {}
    for task_key in all_tasks:
        task_correctness[task_key] = check_task_top2_correctness(task_key, predictions, solutions_data)
    
    # Try different thresholds - prioritize 100% correct filterings
    possible_thresholds = sorted(set(z_scores.values()), reverse=True)  # Start from highest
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
        
        # Precision is the most important metric - aim for 100%
        precision = filtered_correct / len(filtered_tasks) if filtered_tasks else 0
        recall = filtered_correct / sum(task_correctness.values()) if sum(task_correctness.values()) > 0 else 0
        
        # Prioritize 100% correct answers: perfect precision gets maximum score
        if precision == 1.0:  # 100% correct
            # Among 100% precision thresholds, prefer higher recall (more tasks filtered correctly)
            score = 100 + recall * 10  # Base 100 + bonus for recall
        else:
            # Non-perfect precision gets lower score
            score = precision * 50 + recall * 5
        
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
    remaining_correct_top2 = filter_stats.get('remaining_correct_top2', remaining_correct)
    remaining_total = filter_stats['remaining_total']
    
    # Calculate percentages
    filtered_accuracy = filtered_correct / filtered_total * 100 if filtered_total > 0 else 0
    remaining_accuracy = remaining_correct / remaining_total * 100 if remaining_total > 0 else 0
    remaining_accuracy_top2 = remaining_correct_top2 / remaining_total * 100 if remaining_total > 0 else 0
    
    print(f"  📊 Filtering accuracy: {filtered_correct}/{filtered_total} filtered tasks were correct ({filtered_accuracy:.1f}%)")
    print(f"  📊 Remaining accuracy: {remaining_correct}/{remaining_total} remaining tasks are correct ({remaining_accuracy:.1f}%)")
    print(f"  📊 Remaining accuracy (pass@2): {remaining_correct_top2}/{remaining_total} remaining tasks are correct ({remaining_accuracy_top2:.1f}%)")
    
    # Show vote count information if available
    vote_counts = filter_stats.get('vote_counts', {})
    if vote_counts:
        print(f"  🗳️  Vote counts breakdown:")
        print(f"     All tasks: {vote_counts.get('all', [])}")
        if vote_counts.get('filtered'):
            print(f"     Filtered tasks: {vote_counts.get('filtered', [])} (color-coded by quality)")
        if vote_counts.get('non_filtered'):
            print(f"     Non-filtered tasks: {vote_counts.get('non_filtered', [])} (color-coded by quality)")
        
        # Display color-coded vote counts if available
        if vote_counts.get('all_colored'):
            print(f"     Color-coded (all): {vote_counts['all_colored']}")
        if vote_counts.get('filtered_colored') and vote_counts['filtered_colored'] != "None":
            print(f"     Color-coded (filtered): {vote_counts['filtered_colored']}")
        if vote_counts.get('non_filtered_colored') and vote_counts['non_filtered_colored'] != "None":
            print(f"     Color-coded (non-filtered): {vote_counts['non_filtered_colored']}")
    
    # Show optimal threshold information with 100% correct explanation (pass@1)
    optimal_threshold = filter_stats['optimal_threshold']
    if optimal_threshold is not None:
        optimal_filtered_correct = filter_stats['optimal_filtered_correct']
        optimal_filtered_total = filter_stats['optimal_filtered_total']
        current_threshold = filter_stats['current_threshold']
        
        if optimal_filtered_total > 0:
            optimal_accuracy = optimal_filtered_correct / optimal_filtered_total * 100
            if optimal_accuracy == 100.0:
                print(f"  🎯 Optimal z-score threshold: {optimal_threshold:.2f} (current: {current_threshold:.2f})")
                print(f"     This finds the threshold for 100% correct filtering, finding {optimal_filtered_total} tasks with perfect precision")
            else:
                print(f"  🎯 Optimal z-score threshold: {optimal_threshold:.2f} (current: {current_threshold:.2f})")
                print(f"     This would filter {optimal_filtered_total} tasks with {optimal_accuracy:.1f}% accuracy")
        else:
            print(f"  🎯 Optimal z-score threshold: {optimal_threshold:.2f} (current: {current_threshold:.2f})")
            print(f"     This threshold prioritizes 100% correct filtering over quantity")
    else:
        print("  ⚠️ Could not determine optimal z-score threshold (no suitable 100% correct threshold found)")
    
    # Show optimal threshold information for pass@2
    optimal_threshold_top2 = filter_stats.get('optimal_threshold_top2')
    if optimal_threshold_top2 is not None:
        optimal_filtered_correct_top2 = filter_stats['optimal_filtered_correct_top2']
        optimal_filtered_total_top2 = filter_stats['optimal_filtered_total_top2']
        current_threshold = filter_stats['current_threshold']
        
        if optimal_filtered_total_top2 > 0:
            optimal_accuracy_top2 = optimal_filtered_correct_top2 / optimal_filtered_total_top2 * 100
            if optimal_accuracy_top2 == 100.0:
                print(f"  🎯 Optimal z-score threshold (pass@2): {optimal_threshold_top2:.2f} (current: {current_threshold:.2f})")
                print(f"     This finds the threshold for 100% correct filtering (pass@2), finding {optimal_filtered_total_top2} tasks with perfect precision")
            else:
                print(f"  🎯 Optimal z-score threshold (pass@2): {optimal_threshold_top2:.2f} (current: {current_threshold:.2f})")
                print(f"     This would filter {optimal_filtered_total_top2} tasks with {optimal_accuracy_top2:.1f}% accuracy (pass@2)")
        else:
            print(f"  🎯 Optimal z-score threshold (pass@2): {optimal_threshold_top2:.2f} (current: {current_threshold:.2f})")
            print(f"     This threshold prioritizes 100% correct filtering over quantity (pass@2)")
    else:
        print("  ⚠️ Could not determine optimal z-score threshold for pass@2 (no suitable 100% correct threshold found)")


def count_pixel_differences(pred_grid: List[List[int]], solution_grid: List[List[int]]) -> int:
    """
    Count the number of differing pixels between two grids.
    
    Args:
        pred_grid: The predicted grid
        solution_grid: The correct solution grid
        
    Returns:
        Number of pixels that differ between the grids
    """
    if not pred_grid or not solution_grid:
        return float('inf')
    
    # Handle dimension mismatches
    max_rows = max(len(pred_grid), len(solution_grid))
    max_cols = max(len(pred_grid[0]) if pred_grid else 0, len(solution_grid[0]) if solution_grid else 0)
    
    diff_count = 0
    
    for i in range(max_rows):
        for j in range(max_cols):
            # Get pixel values, treating missing cells as different
            pred_pixel = None
            solution_pixel = None
            
            if i < len(pred_grid) and j < len(pred_grid[i]):
                pred_pixel = pred_grid[i][j]
            
            if i < len(solution_grid) and j < len(solution_grid[i]):
                solution_pixel = solution_grid[i][j]
            
            # Count as different if pixels don't match or one is missing
            if pred_pixel != solution_pixel:
                diff_count += 1
    
    return diff_count


def assess_prediction_quality(pred_grid: List[List[int]], correct_solutions: List[List[List[int]]]) -> Tuple[str, int]:
    """
    Assess the quality of a prediction compared to correct solutions based on pixel differences.
    
    Args:
        pred_grid: The predicted grid
        correct_solutions: List of correct solution grids
        
    Returns:
        Tuple of (quality_category, min_pixel_differences)
        Quality categories: 'correct', '1-off', '2-off', '3-off', 'many-off', 'invalid'
    """
    if not is_valid_prediction(pred_grid):
        return 'invalid', float('inf')
    
    min_differences = float('inf')
    
    # Check against all correct solutions
    for solution in correct_solutions:
        if pred_grid == solution:
            return 'correct', 0
        
        # Count pixel differences
        diff_count = count_pixel_differences(pred_grid, solution)
        min_differences = min(min_differences, diff_count)
    
    # Categorize based on minimum pixel differences
    if min_differences == 1:
        return '1-off', min_differences
    elif min_differences == 2:
        return '2-off', min_differences
    elif min_differences == 3:
        return '3-off', min_differences
    elif min_differences <= 10:
        return 'few-off', min_differences
    else:
        return 'many-off', min_differences


def get_task_vote_quality(task_key: str, top_vote_count: int, predictions: Dict[str, List], 
                         solutions_data: Dict) -> Tuple[str, int]:
    """
    Determine the quality of the top voted prediction for a task.
    
    Args:
        task_key: Task identifier
        top_vote_count: Number of votes for the top prediction
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        Tuple of (quality_category, pixel_differences)
    """
    # Get base task ID
    base_task_id = task_key
    if '_' in task_key and task_key.rsplit('_', 1)[-1].isdigit():
        base_task_id = task_key.rsplit('_', 1)[0]
    
    # Check if we have solutions for this task
    if base_task_id not in solutions_data:
        return 'unknown', 0.0
    
    correct_solutions = solutions_data[base_task_id]
    if not isinstance(correct_solutions, list):
        return 'unknown', 0.0
    
    # Get predictions for this task
    task_predictions = predictions.get(task_key, [])
    if not task_predictions:
        return 'unknown', 0.0
    
    # Count occurrences to find the most voted prediction
    valid_pred_counts = {}
    for pred_grid in task_predictions:
        if is_valid_prediction(pred_grid):
            grid_tuple = tuple(tuple(row) for row in pred_grid)
            valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
    
    if not valid_pred_counts:
        return 'invalid', 0.0
    
    # Find the top voted prediction
    top_prediction_tuple = max(valid_pred_counts.items(), key=lambda x: x[1])
    top_prediction_grid = [list(row) for row in top_prediction_tuple[0]]
    
    # Assess quality of top prediction
    return assess_prediction_quality(top_prediction_grid, correct_solutions)


def get_task_vote_quality_top2(task_key: str, top_vote_count: int, predictions: Dict[str, List], 
                              solutions_data: Dict) -> Tuple[str, int]:
    """
    Determine the quality of the top 2 voted predictions for a task (pass@2).
    
    Args:
        task_key: Task identifier
        top_vote_count: Number of votes for the top prediction
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        Tuple of (quality_category, pixel_differences) for the best of top 2 predictions
    """
    # Get base task ID
    base_task_id = task_key
    if '_' in task_key and task_key.rsplit('_', 1)[-1].isdigit():
        base_task_id = task_key.rsplit('_', 1)[0]
    
    # Check if we have solutions for this task
    if base_task_id not in solutions_data:
        return 'unknown', 0.0
    
    correct_solutions = solutions_data[base_task_id]
    if not isinstance(correct_solutions, list):
        return 'unknown', 0.0
    
    # Get predictions for this task
    task_predictions = predictions.get(task_key, [])
    if not task_predictions:
        return 'unknown', 0.0
    
    # Count occurrences to find the top 2 voted predictions
    valid_pred_counts = {}
    for pred_grid in task_predictions:
        if is_valid_prediction(pred_grid):
            grid_tuple = tuple(tuple(row) for row in pred_grid)
            valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
    
    if not valid_pred_counts:
        return 'invalid', 0.0
    
    # Get top 2 predictions by vote count
    sorted_predictions = sorted(valid_pred_counts.items(), key=lambda x: x[1], reverse=True)
    top_predictions = sorted_predictions[:2]  # Get top 2
    
    # Assess quality of both top predictions and return the best
    best_quality = 'many-off'
    best_pixel_diff = float('inf')
    
    quality_priority = {
        'correct': 10, '1-off': 9, '2-off': 8, '3-off': 7, 
        'few-off': 6, 'many-off': 5, 'invalid': 0, 'unknown': 0
    }
    
    for pred_tuple, _ in top_predictions:
        pred_grid = [list(row) for row in pred_tuple]
        quality, pixel_diff = assess_prediction_quality(pred_grid, correct_solutions)
        
        # Update best if this prediction is better quality or same quality with fewer pixel differences
        if (quality_priority.get(quality, 0) > quality_priority.get(best_quality, 0) or
            (quality == best_quality and pixel_diff < best_pixel_diff)):
            best_quality = quality
            best_pixel_diff = pixel_diff
    
    return best_quality, best_pixel_diff


def create_colored_vote_display(top_vote_counts: List[int], active_task_keys: List[str], 
                               predictions: Dict[str, List], solutions_data: Dict) -> str:
    """
    Create a color-coded display of vote counts based on prediction quality.
    
    Args:
        top_vote_counts: List of top vote counts
        active_task_keys: List of active task keys
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        Color-coded string representation
    """
    # ANSI color codes for pixel-based quality
    colors = {
        'correct': '\033[92m',    # Bright green - perfect
        '1-off': '\033[96m',      # Cyan - 1 pixel off
        '2-off': '\033[94m',      # Blue - 2 pixels off
        '3-off': '\033[93m',      # Yellow - 3 pixels off
        'few-off': '\033[95m',    # Magenta - 4-10 pixels off
        'many-off': '\033[91m',   # Red - many pixels off
        'invalid': '\033[90m',    # Dark gray - invalid
        'unknown': '\033[37m',    # Light gray - unknown
        'reset': '\033[0m'        # Reset
    }
    
    # Create mapping from vote count to task quality
    vote_count_to_quality = {}
    
    # Build task data for quality assessment
    task_data = {}
    for task_key in active_task_keys:
        preds_for_task = predictions.get(task_key, [])
        if not preds_for_task:
            continue
        
        # Count occurrences of unique valid predictions
        valid_pred_counts = {}
        for pred_grid in preds_for_task:
            if is_valid_prediction(pred_grid):
                grid_tuple = tuple(tuple(row) for row in pred_grid)
                valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
        
        if not valid_pred_counts:
            continue
        
        # Get top vote count for this task
        vote_counts_list = sorted(list(valid_pred_counts.values()), reverse=True)
        top_vote_count = vote_counts_list[0]
        
        # Assess quality
        quality, pixel_diff = get_task_vote_quality(task_key, top_vote_count, predictions, solutions_data)
        
        # Map vote count to quality (use best quality if there are ties)
        if top_vote_count not in vote_count_to_quality:
            vote_count_to_quality[top_vote_count] = quality
        else:
            # Prioritize better quality (fewer pixel differences is better)
            quality_priority = {
                'correct': 10, '1-off': 9, '2-off': 8, '3-off': 7, 
                'few-off': 6, 'many-off': 5, 'invalid': 0, 'unknown': 0
            }
            current_priority = quality_priority.get(vote_count_to_quality[top_vote_count], 0)
            new_priority = quality_priority.get(quality, 0)
            if new_priority > current_priority:
                vote_count_to_quality[top_vote_count] = quality
    
    # Create colored display
    colored_items = []
    sorted_votes = sorted(top_vote_counts, reverse=True)
    
    for vote_count in sorted_votes:
        quality = vote_count_to_quality.get(vote_count, 'unknown')
        color = colors.get(quality, colors['unknown'])
        colored_items.append(f"{color}{vote_count}{colors['reset']}")
    
    # Add legend
    legend_items = []
    unique_qualities = set(vote_count_to_quality.values())
    for quality in ['correct', '1-off', '2-off', '3-off', 'few-off', 'many-off', 'invalid', 'unknown']:
        if quality in unique_qualities:
            color = colors.get(quality, colors['unknown'])
            legend_items.append(f"{color}{quality}{colors['reset']}")
    
    result = f"[{', '.join(colored_items)}]"
    if legend_items:
        result += f" (Legend: {', '.join(legend_items)})"
    
    return result


def create_colored_vote_display_top2(top_vote_counts: List[int], active_task_keys: List[str], 
                                    predictions: Dict[str, List], solutions_data: Dict) -> str:
    """
    Create a color-coded display of vote counts based on pass@2 prediction quality.
    
    Args:
        top_vote_counts: List of top vote counts
        active_task_keys: List of active task keys
        predictions: Dictionary of task predictions
        solutions_data: Ground truth solutions
        
    Returns:
        Color-coded string representation for pass@2
    """
    # ANSI color codes for pixel-based quality
    colors = {
        'correct': '\033[92m',    # Bright green - perfect
        '1-off': '\033[96m',      # Cyan - 1 pixel off
        '2-off': '\033[94m',      # Blue - 2 pixels off
        '3-off': '\033[93m',      # Yellow - 3 pixels off
        'few-off': '\033[95m',    # Magenta - 4-10 pixels off
        'many-off': '\033[91m',   # Red - many pixels off
        'invalid': '\033[90m',    # Dark gray - invalid
        'unknown': '\033[37m',    # Light gray - unknown
        'reset': '\033[0m'        # Reset
    }
    
    # Create mapping from vote count to task quality (pass@2)
    vote_count_to_quality = {}
    
    # Build task data for quality assessment (pass@2)
    task_data = {}
    for task_key in active_task_keys:
        preds_for_task = predictions.get(task_key, [])
        if not preds_for_task:
            continue
        
        # Count occurrences of unique valid predictions
        valid_pred_counts = {}
        for pred_grid in preds_for_task:
            if is_valid_prediction(pred_grid):
                grid_tuple = tuple(tuple(row) for row in pred_grid)
                valid_pred_counts[grid_tuple] = valid_pred_counts.get(grid_tuple, 0) + 1
        
        if not valid_pred_counts:
            continue
        
        # Get top vote count for this task
        vote_counts_list = sorted(list(valid_pred_counts.values()), reverse=True)
        top_vote_count = vote_counts_list[0]
        
        # Assess quality using pass@2
        quality, pixel_diff = get_task_vote_quality_top2(task_key, top_vote_count, predictions, solutions_data)
        
        # Map vote count to quality (use best quality if there are ties)
        if top_vote_count not in vote_count_to_quality:
            vote_count_to_quality[top_vote_count] = quality
        else:
            # Prioritize better quality (fewer pixel differences is better)
            quality_priority = {
                'correct': 10, '1-off': 9, '2-off': 8, '3-off': 7, 
                'few-off': 6, 'many-off': 5, 'invalid': 0, 'unknown': 0
            }
            current_priority = quality_priority.get(vote_count_to_quality[top_vote_count], 0)
            new_priority = quality_priority.get(quality, 0)
            if new_priority > current_priority:
                vote_count_to_quality[top_vote_count] = quality
    
    # Create colored display
    colored_items = []
    sorted_votes = sorted(top_vote_counts, reverse=True)
    
    for vote_count in sorted_votes:
        quality = vote_count_to_quality.get(vote_count, 'unknown')
        color = colors.get(quality, colors['unknown'])
        colored_items.append(f"{color}{vote_count}{colors['reset']}")
    
    # Add legend
    legend_items = []
    unique_qualities = set(vote_count_to_quality.values())
    for quality in ['correct', '1-off', '2-off', '3-off', 'few-off', 'many-off', 'invalid', 'unknown']:
        if quality in unique_qualities:
            color = colors.get(quality, colors['unknown'])
            legend_items.append(f"{color}{quality}{colors['reset']}")
    
    result = f"[{', '.join(colored_items)}]"
    if legend_items:
        result += f" (Legend: {', '.join(legend_items)})"
    
    return result