"""
Scoring module for ARC Prize 2025 solution.
Evaluates submission against ground truth solutions when available.

# SCORING SYSTEM REFERENCE GUIDE

## Key Files for Scoring System Development:
1. `src/modules/scoring.py` - Main scoring logic, HTML report generation (THIS FILE)
2. `src/modules/grid_utils.py` - Grid parsing and validation functions
3. `src/modules/inference_worker.py` - Prediction collection and processing
4. `src/modules/submission_handler.py` - Final submission creation
5. `src/main.py` - Integration point where scoring is called

## Key Functions for Scoring Features:
- `score_submission()` - Core scoring logic, accepts augmentation_metadata parameter
- `generate_html_report()` - HTML visualization with augmentation stats
- `print_scoring_summary()` - Console output summary
- `score_if_solutions_available()` - Main entry point called from main.py

## Data Flow for Augmentation Tracking:
1. Inference worker processes augmentations and tracks metadata in inference_worker.py:300+
2. Main.py collects overall stats and parsing errors in main.py:350+
3. Augmentation metadata passed to scoring via score_if_solutions_available()
4. HTML report displays augmentation grid and non-parseable statistics

## Adding New Scoring Features:
- Extend `augmentation_metadata` dict structure for new statistics
- Update HTML generation in `generate_html_report()` around line 1160+
- Add navigation links around line 1096+
- Consider updating `print_scoring_summary()` for console output

## HTML Report Sections:
- Overall Stats (#overall-stats)
- Augmentation Stats (#augmentation-stats) - ADDED
- Position Stats (#position-stats)  
- Task Details (#task-details)
"""

import json
import os
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from datetime import datetime
import matplotlib
# Set non-interactive backend for headless environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .visuals import plot_riddle_two_rows
from . import config


def calculate_average_correct_position(vote_metadata: Dict, solutions: Dict, attempted_task_keys: List[str]) -> Optional[float]:
    """
    Calculate the average position of correct answers in the vote count rankings.
    
    Args:
        vote_metadata: Dict with vote counts for each task
        solutions: Dict with correct answers for each task
        attempted_task_keys: List of attempted task keys
        
    Returns:
        Average position (1-indexed) where 1 is best (most votes), or None if no correct answers found
    """
    if not vote_metadata or not solutions:
        return None
    
    positions = []
    
    # Parse attempted task keys to get base task IDs
    attempted_base_tasks = set()
    for task_key in attempted_task_keys:
        # Handle split task IDs (e.g., "0000000b_0" -> "0000000b")
        parts = task_key.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            base_task = parts[0]
        else:
            base_task = task_key
        attempted_base_tasks.add(base_task)
    
    # Check each attempted task
    for task_id in attempted_base_tasks:
        if task_id not in solutions:
            continue
            
        solution_data = solutions[task_id]
        if 'test' not in solution_data:
            continue
            
        # Check each test item in this task
        for test_idx, correct_output in enumerate(solution_data['test']):
            # correct_output is already the full grid for this test item
                
            # Get the task key for this specific test item
            task_key_for_item = f"{task_id}_{test_idx}"
            
            if task_key_for_item not in vote_metadata:
                continue
                
            vote_data = vote_metadata[task_key_for_item]
            vote_counts = vote_data.get('vote_counts', {})
            
            if not vote_counts:
                continue
                
            # Sort unique predictions by vote count (descending)
            sorted_predictions = sorted(vote_counts.items(), key=lambda x: x[1], reverse=True)
            
            # Find position of this correct answer in the sorted list
            correct_str = str(correct_output)
            
            for position, (pred_str, vote_count) in enumerate(sorted_predictions, 1):
                try:
                    # Parse the prediction string back to grid for comparison
                    pred_grid = eval(pred_str)
                    if pred_grid == correct_output:
                        positions.append(position)
                        break
                except:
                    # If parsing fails, try direct string comparison
                    if pred_str == correct_str:
                        positions.append(position)
                        break
    
    if positions:
        return sum(positions) / len(positions)
    else:
        return None


def flatten(matrix: List[List[int]]) -> List[int]:
    """Flatten a 2D matrix into a 1D list."""
    return [item for row in matrix for item in row]


def rowwise_pixel_accuracy(pred: List[List[int]], true: List[List[int]]) -> float:
    """
    Calculate pixel accuracy on a row-by-row basis.
    Handles mismatched dimensions by comparing only overlapping regions.
    """
    if not true:  # Empty true grid
        return 0.0
    
    row_accuracies = []
    # Compare each row up to the minimum of both grid heights
    for i in range(len(true)):
        if i < len(pred):
            # Calculate accuracy for this row
            row_accuracy = calculate_row_pixel_accuracy(pred[i], true[i])
            row_accuracies.append(row_accuracy)
        else:
            # Predicted grid has fewer rows, treat missing rows as 0% accurate
            row_accuracies.append(0.0)
    
    return sum(row_accuracies) / len(row_accuracies) if row_accuracies else 0.0


def calculate_row_pixel_accuracy(pred_row: List[int], true_row: List[int]) -> float:
    """
    Calculate pixel accuracy for a single row.
    Handles mismatched lengths by comparing only overlapping positions.
    """
    if not true_row:  # Empty true row
        return 0.0
    
    matches = 0
    # Compare each pixel up to the minimum of both row lengths
    for i in range(len(true_row)):
        if i < len(pred_row):
            if pred_row[i] == true_row[i]:
                matches += 1
        # If predicted row is shorter, missing pixels are automatically incorrect (no match)
    
    return matches / len(true_row)


def get_solutions_path(data_path: str) -> Optional[str]:
    """
    Derive the solutions file path from the data path.
    
    Args:
        data_path: Path to the challenges file
        
    Returns:
        Path to solutions file if it exists, None otherwise
    """
    data_path = Path(data_path)
    
    # Replace 'challenges' with 'solutions' in the filename
    solutions_filename = data_path.name.replace('challenges', 'solutions')
    solutions_path = data_path.parent / solutions_filename
    
    return str(solutions_path) if solutions_path.exists() else None

def load_solutions(solutions_path: str) -> Optional[Dict]:
    """
    Load solutions from a JSON file.
    
    Args:
        solutions_path: Path to solutions.json file
        
    Returns:
        Dictionary containing solutions or None if loading fails
    """
    try:
        with open(solutions_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load solutions from {solutions_path}: {e}")
        return None


def score_submission(submission_path: str, solutions_path: str, attempted_task_keys: List[str], 
                    augmentation_metadata: Optional[Dict] = None, vote_metadata: Optional[Dict] = None) -> Dict:
    """
    Score a submission against ground truth solutions.
    
    Args:
        submission_path: Path to submission.json file
        solutions_path: Path to solutions.json file
        attempted_task_keys: List of task keys that were attempted in this run
        augmentation_metadata: Optional dict with augmentation statistics and non-parseable info
        vote_metadata: Optional dict with vote counts for true Top-Max scoring
        
    Returns:
        Dictionary containing scoring results and statistics
    """
    try:
        with open(submission_path, 'r') as f:
            submission = json.load(f)
        with open(solutions_path, 'r') as f:
            solutions = json.load(f)
    except Exception as e:
        return {"error": f"Failed to load files: {e}"}

    # Parse attempted task keys to get base task IDs
    attempted_base_tasks = set()
    for task_key in attempted_task_keys:
        # Handle split task IDs (e.g., "0000000b_0" -> "0000000b")
        # Split on the last underscore if it's followed by a digit
        parts = task_key.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            base_task = parts[0]
        else:
            # Regular task ID without test item index
            base_task = task_key
        attempted_base_tasks.add(base_task)

    task_results = []
    item_results = []
    
    # Statistics for different test item positions
    item_position_stats = {}
    
    # Track attempted vs all tasks
    attempted_task_scores = []
    all_task_scores = []

    for task_id, correct_outputs in solutions.items():
        was_attempted = task_id in attempted_base_tasks
        
        if task_id not in submission:
            score_data = {
                "task_id": task_id,
                "top1_score": 0.0,
                "top2_score": 0.0,
                "top3_score": 0.0,
                "top4_score": 0.0,
                "top5_score": 0.0,
                "top_max_score": 0.0,
                "max_attempts_used": 0.0,
                "pixel_accuracy_top1": 0.0,
                "pixel_accuracy_top2": 0.0,
                "pixel_accuracy_top3": 0.0,
                "pixel_accuracy_top4": 0.0,
                "pixel_accuracy_top5": 0.0,
                "task_score": 0.0,
                "attempted": was_attempted,
                "reason": "Missing from submission"
            }
            task_results.append(score_data)
            all_task_scores.append(0.0)
            if was_attempted:
                attempted_task_scores.append(0.0)
            continue

        predictions = submission[task_id]
        if len(predictions) != len(correct_outputs):
            score_data = {
                "task_id": task_id,
                "top1_score": 0.0,
                "top2_score": 0.0,
                "top3_score": 0.0,
                "top4_score": 0.0,
                "top5_score": 0.0,
                "top_max_score": 0.0,
                "max_attempts_used": 0.0,
                "pixel_accuracy_top1": 0.0,
                "pixel_accuracy_top2": 0.0,
                "pixel_accuracy_top3": 0.0,
                "pixel_accuracy_top4": 0.0,
                "pixel_accuracy_top5": 0.0,
                "task_score": 0.0,
                "attempted": was_attempted,
                "reason": "Mismatch in number of outputs"
            }
            task_results.append(score_data)
            all_task_scores.append(0.0)
            if was_attempted:
                attempted_task_scores.append(0.0)
            continue

        # Process each test item in the task
        weight = 1.0 / len(correct_outputs)
        max_attempts = 5  # Support up to top-5
        top_scores = [0.0 for _ in range(max_attempts)]
        top_pixel_acc = [[] for _ in range(max_attempts)]

        for idx, (pred, correct_output) in enumerate(zip(predictions, correct_outputs)):
            if not isinstance(pred, dict):
                # Handle case where pred is not a dictionary
                attempts = [[] for _ in range(max_attempts)]
            else:
                attempts = [
                    pred.get("attempt_1", []),
                    pred.get("attempt_2", []),
                    pred.get("attempt_3", []),
                    pred.get("attempt_4", []),
                    pred.get("attempt_5", [])
                ]

            # Calculate top-k accuracy (cumulative)
            is_correct = [False for _ in range(max_attempts)]
            pixel_accuracies = [0.0 for _ in range(max_attempts)]
            
            for k in range(max_attempts):
                is_correct[k] = attempts[k] == correct_output
                pixel_accuracies[k] = rowwise_pixel_accuracy(attempts[k], correct_output)
                
                # Top-k is true if any of the first k attempts is correct
                is_top_k = any(is_correct[:k+1])
                top_scores[k] += weight if is_top_k else 0.0
                
                # Top-k pixel accuracy is the max of the first k attempts
                max_pixel_k = max(pixel_accuracies[:k+1]) if k < len(pixel_accuracies) else 0.0
                top_pixel_acc[k].append(max_pixel_k)
            
            # Maintain backward compatibility
            top1_score = top_scores[0]
            top2_score = top_scores[1] 
            top1_pixel_acc = top_pixel_acc[0]
            top2_pixel_acc = top_pixel_acc[1]

            # Track statistics by test item position (maintain backward compatibility)
            is_top1 = any(is_correct[:1])
            is_top2 = any(is_correct[:2])
            pixel_top1 = max(pixel_accuracies[:1]) if pixel_accuracies else 0.0
            pixel_top2 = max(pixel_accuracies[:2]) if len(pixel_accuracies) >= 2 else pixel_top1
            
            if idx not in item_position_stats:
                item_position_stats[idx] = {
                    'top1_scores': [],
                    'top2_scores': [],
                    'pixel_top1': [],
                    'pixel_top2': [],
                    'weights': [],
                    'top1_contributions': [],
                    'top2_contributions': []
                }
            
            item_position_stats[idx]['top1_scores'].append(float(is_top1))
            item_position_stats[idx]['top2_scores'].append(float(is_top2))
            item_position_stats[idx]['pixel_top1'].append(pixel_top1)
            item_position_stats[idx]['pixel_top2'].append(pixel_top2)
            item_position_stats[idx]['weights'].append(weight)
            item_position_stats[idx]['top1_contributions'].append(weight if is_top1 else 0.0)
            item_position_stats[idx]['top2_contributions'].append(weight if is_top2 else 0.0)

            item_results.append({
                "task_id": task_id,
                "item_index": idx,
                "top1_score": float(is_top1),
                "top2_score": float(is_top2),
                "pixel_accuracy_top1": pixel_top1,
                "pixel_accuracy_top2": pixel_top2,
                "attempted": was_attempted
            })

        task_score = top2_score  # Task score equals top2 accuracy
        
        # Calculate average pixel accuracy for each top-k
        avg_pixel_acc = []
        for k in range(max_attempts):
            if top_pixel_acc[k]:
                avg_pixel_acc.append(sum(top_pixel_acc[k]) / len(top_pixel_acc[k]))
            else:
                avg_pixel_acc.append(0.0)
        
        # Calculate top-max (whether any prediction is correct)
        # Use vote metadata for true Top-Max if available, otherwise fall back to top_scores
        if vote_metadata:
            # True Top-Max: check if ANY of the unique predictions for each test item is correct
            true_top_max_score = 0.0
            total_unique_attempts = 0
            
            # Check each test item for any correct unique prediction
            for idx, correct_output in enumerate(correct_outputs):
                weight = 1.0 / len(correct_outputs)
                item_has_correct = False
                
                # Construct task key for this specific test item
                task_key_for_item = f"{task_id}_{idx}"
                
                if task_key_for_item in vote_metadata:
                    task_vote_data = vote_metadata[task_key_for_item]
                    all_unique_grids = task_vote_data.get('all_unique_grids', [])
                    total_unique_attempts = max(total_unique_attempts, len(all_unique_grids))
                    
                    # Check if any unique grid matches this test item
                    for unique_grid in all_unique_grids:
                        if unique_grid == correct_output:
                            item_has_correct = True
                            break
                
                if item_has_correct:
                    true_top_max_score += weight
            
            top_max_score = true_top_max_score
            max_attempts_used = total_unique_attempts if total_unique_attempts > 0 else len(top_scores)
        else:
            # Fallback to original logic (limited to 5 attempts)
            top_max_score = top_scores[-1] if top_scores else 0.0
            max_attempts_used = len(top_scores)
        
        task_results.append({
            "task_id": task_id,
            "top1_score": top1_score,
            "top2_score": top2_score,
            "top3_score": top_scores[2] if len(top_scores) > 2 else top2_score,
            "top4_score": top_scores[3] if len(top_scores) > 3 else top2_score,
            "top5_score": top_scores[4] if len(top_scores) > 4 else top2_score,
            "top_max_score": top_max_score,
            "max_attempts_used": max_attempts_used,
            "pixel_accuracy_top1": avg_pixel_acc[0],
            "pixel_accuracy_top2": avg_pixel_acc[1],
            "pixel_accuracy_top3": avg_pixel_acc[2] if len(avg_pixel_acc) > 2 else avg_pixel_acc[1],
            "pixel_accuracy_top4": avg_pixel_acc[3] if len(avg_pixel_acc) > 3 else avg_pixel_acc[1],
            "pixel_accuracy_top5": avg_pixel_acc[4] if len(avg_pixel_acc) > 4 else avg_pixel_acc[1],
            "task_score": task_score,
            "attempted": was_attempted
        })
        
        all_task_scores.append(task_score)
        if was_attempted:
            attempted_task_scores.append(task_score)

    # Calculate overall statistics
    attempted_tasks = [r for r in task_results if r['attempted']]
    
    overall_stats = {
        "total_tasks": len(solutions),
        "attempted_tasks": len(attempted_tasks),
        "attempted_percentage": len(attempted_tasks) / len(solutions) * 100 if solutions else 0.0,
        
        # Scores for attempted tasks only
        "attempted_top1_score": sum([r['top1_score'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_top2_score": sum([r['top2_score'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_top3_score": sum([r['top3_score'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_top4_score": sum([r['top4_score'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_top5_score": sum([r['top5_score'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_top_max_score": sum([r['top_max_score'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_max_attempts_avg": sum([r['max_attempts_used'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_pixel_accuracy_top1": sum([r['pixel_accuracy_top1'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_pixel_accuracy_top2": sum([r['pixel_accuracy_top2'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_pixel_accuracy_top3": sum([r['pixel_accuracy_top3'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_pixel_accuracy_top4": sum([r['pixel_accuracy_top4'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_pixel_accuracy_top5": sum([r['pixel_accuracy_top5'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        
        # Scores for all tasks (including non-attempted as 0)
        "overall_top1_score": sum([r['top1_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_top2_score": sum([r['top2_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_top3_score": sum([r['top3_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_top4_score": sum([r['top4_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_top5_score": sum([r['top5_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_top_max_score": sum([r['top_max_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_max_attempts_avg": sum([r['max_attempts_used'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_pixel_accuracy_top1": sum([r['pixel_accuracy_top1'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_pixel_accuracy_top2": sum([r['pixel_accuracy_top2'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_pixel_accuracy_top3": sum([r['pixel_accuracy_top3'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_pixel_accuracy_top4": sum([r['pixel_accuracy_top4'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_pixel_accuracy_top5": sum([r['pixel_accuracy_top5'] for r in task_results]) / len(task_results) if task_results else 0.0,
    }
    
    # Calculate statistics by test item position
    position_stats = {}
    for pos, stats in item_position_stats.items():
        total_top1_contribution = sum(stats['top1_contributions'])
        total_top2_contribution = sum(stats['top2_contributions'])
        total_possible_contribution = sum(stats['weights'])
        avg_weight = sum(stats['weights']) / len(stats['weights']) if stats['weights'] else 0.0
        
        position_stats[f"position_{pos}"] = {
            "count": len(stats['top1_scores']),
            "top1_accuracy": sum(stats['top1_scores']) / len(stats['top1_scores']) if stats['top1_scores'] else 0.0,
            "top2_accuracy": sum(stats['top2_scores']) / len(stats['top2_scores']) if stats['top2_scores'] else 0.0,
            "pixel_accuracy_top1": sum(stats['pixel_top1']) / len(stats['pixel_top1']) if stats['pixel_top1'] else 0.0,
            "pixel_accuracy_top2": sum(stats['pixel_top2']) / len(stats['pixel_top2']) if stats['pixel_top2'] else 0.0,
            "top1_total_contribution": total_top1_contribution,
            "top2_total_contribution": total_top2_contribution,
            "total_possible_contribution": total_possible_contribution,
            "average_weight_per_item": avg_weight,
        }

    # Calculate average position of correct answers in vote rankings
    avg_correct_position = None
    if vote_metadata:
        avg_correct_position = calculate_average_correct_position(vote_metadata, solutions, attempted_task_keys)
        if avg_correct_position is not None:
            overall_stats["average_correct_answer_position"] = avg_correct_position
            print(f"📍 Average correct answer position calculated: {avg_correct_position:.2f}")
        else:
            print("⚠️ Average correct answer position calculation returned None (no correct answers found in vote rankings)")

    # Add augmentation metadata if provided
    result = {
        "task_results": task_results,
        "item_results": item_results,
        "overall_stats": overall_stats,
        "position_stats": position_stats
    }
    
    if augmentation_metadata:
        result["augmentation_stats"] = augmentation_metadata
    
    if vote_metadata:
        result["vote_metadata"] = vote_metadata
    
    return result


def print_scoring_summary(scoring_results: Dict):
    """Print a formatted summary of scoring results."""
    if "error" in scoring_results:
        print(f"❌ Scoring Error: {scoring_results['error']}")
        return
    
    stats = scoring_results["overall_stats"]
    position_stats = scoring_results["position_stats"]
    
    print("\n" + "=" * 60)
    print("🎯 SCORING RESULTS")
    print("=" * 60)
    
    print(f"\n📊 Task Coverage:")
    print(f"  • Total tasks in solutions: {stats['total_tasks']}")
    print(f"  • Tasks attempted: {stats['attempted_tasks']}")
    print(f"  • Coverage: {stats['attempted_percentage']:.1f}%")
    
    print(f"\n🎯 Accuracy (Attempted Tasks Only):")
    attempted_top1_raw = int(stats['attempted_top1_score'] * stats['attempted_tasks'])
    attempted_top2_raw = int(stats['attempted_top2_score'] * stats['attempted_tasks'])
    attempted_top_max_raw = int(stats['attempted_top_max_score'] * stats['attempted_tasks'])
    print(f"  • Top-1 Accuracy: {stats['attempted_top1_score']:.3f} ({stats['attempted_top1_score']*100:.1f}%) - {attempted_top1_raw}/{stats['attempted_tasks']} tasks")
    print(f"  • Top-2 Accuracy: {stats['attempted_top2_score']:.3f} ({stats['attempted_top2_score']*100:.1f}%) - {attempted_top2_raw}/{stats['attempted_tasks']} tasks")
    print(f"  • Top-Max Accuracy: {stats['attempted_top_max_score']:.3f} ({stats['attempted_top_max_score']*100:.1f}%) - {attempted_top_max_raw}/{stats['attempted_tasks']} tasks (avg {stats['attempted_max_attempts_avg']:.1f} attempts)")
    print(f"  • Pixel Accuracy (Top-1): {stats['attempted_pixel_accuracy_top1']:.3f} ({stats['attempted_pixel_accuracy_top1']*100:.1f}%)")
    print(f"  • Pixel Accuracy (Top-2): {stats['attempted_pixel_accuracy_top2']:.3f} ({stats['attempted_pixel_accuracy_top2']*100:.1f}%)")
    # Display average position of correct answers if available
    if "average_correct_answer_position" in stats:
        avg_pos = stats["average_correct_answer_position"]
        print(f"  • Average correct answer position: {avg_pos:.1f} (1=highest votes)")
    
    print(f"\n🌍 Overall Accuracy (All Tasks):")
    overall_top1_raw = int(stats['overall_top1_score'] * stats['total_tasks'])
    overall_top2_raw = int(stats['overall_top2_score'] * stats['total_tasks'])
    overall_top_max_raw = int(stats['overall_top_max_score'] * stats['total_tasks'])
    print(f"  • Top-1 Accuracy: {stats['overall_top1_score']:.3f} ({stats['overall_top1_score']*100:.1f}%) - {overall_top1_raw}/{stats['total_tasks']} tasks")
    print(f"  • Top-2 Accuracy: {stats['overall_top2_score']:.3f} ({stats['overall_top2_score']*100:.1f}%) - {overall_top2_raw}/{stats['total_tasks']} tasks")
    print(f"  • Top-Max Accuracy: {stats['overall_top_max_score']:.3f} ({stats['overall_top_max_score']*100:.1f}%) - {overall_top_max_raw}/{stats['total_tasks']} tasks (avg {stats['overall_max_attempts_avg']:.1f} attempts)")
    print(f"  • Pixel Accuracy (Top-1): {stats['overall_pixel_accuracy_top1']:.3f} ({stats['overall_pixel_accuracy_top1']*100:.1f}%)")
    print(f"  • Pixel Accuracy (Top-2): {stats['overall_pixel_accuracy_top2']:.3f} ({stats['overall_pixel_accuracy_top2']*100:.1f}%)")
    
    if position_stats:
        print(f"\n📈 Accuracy by Test Item Position:")
        total_top1_contrib = 0.0
        total_top2_contrib = 0.0
        total_possible_contrib = 0.0
        
        for pos_key in sorted(position_stats.keys(), key=lambda x: int(x.split('_')[1])):
            pos_data = position_stats[pos_key]
            pos_num = pos_key.split('_')[1]
            pos_top1_raw = int(pos_data['top1_accuracy'] * pos_data['count'])
            pos_top2_raw = int(pos_data['top2_accuracy'] * pos_data['count'])
            
            total_top1_contrib += pos_data['top1_total_contribution']
            total_top2_contrib += pos_data['top2_total_contribution']
            total_possible_contrib += pos_data['total_possible_contribution']
            
            print(f"  • Position {pos_num} ({pos_data['count']} items, avg weight: {pos_data['average_weight_per_item']:.3f}):")
            print(f"    - Top-1: {pos_data['top1_accuracy']:.3f} ({pos_data['top1_accuracy']*100:.1f}%) - {pos_top1_raw}/{pos_data['count']} items")
            print(f"    - Top-2: {pos_data['top2_accuracy']:.3f} ({pos_data['top2_accuracy']*100:.1f}%) - {pos_top2_raw}/{pos_data['count']} items")
            print(f"    - Contributes {pos_data['top1_total_contribution']:.3f}/{pos_data['total_possible_contribution']:.3f} points (Top-1) | {pos_data['top2_total_contribution']:.3f}/{pos_data['total_possible_contribution']:.3f} points (Top-2)")
        
        print(f"\n📊 Total Contribution Summary:")
        print(f"  • All positions combined: {total_top1_contrib:.3f}/{total_possible_contrib:.3f} points (Top-1) | {total_top2_contrib:.3f}/{total_possible_contrib:.3f} points (Top-2)")
        print(f"  • Overall efficiency: {total_top1_contrib/total_possible_contrib*100:.1f}% (Top-1) | {total_top2_contrib/total_possible_contrib*100:.1f}% (Top-2)")


def plot_grid_with_errors(ax, grid, correct_grid, title="", gridlines=True):
    """
    Plot a grid with error indicators (red X) overlaid on incorrect pixels.
    
    Args:
        ax: matplotlib Axes object
        grid: The predicted grid to display
        correct_grid: The correct grid for comparison
        title: Title for the subplot
        gridlines: Whether to show grid lines
    """
    import numpy as np
    from matplotlib import pyplot as plt
    from .visuals import draw_grid, cmap_values, norm
    
    # Ensure grids are numpy arrays for comparison
    grid = np.array(grid, dtype=int)
    correct_grid = np.array(correct_grid, dtype=int)
    
    # Plot the predicted grid
    ax.imshow(grid, cmap=cmap_values, norm=norm, origin='upper')
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    if gridlines:
        draw_grid(ax, grid, 0.5)
    ax.set_aspect('equal', adjustable='box')
    
    # Add error indicators for mismatched pixels
    if grid.shape == correct_grid.shape:
        rows, cols = grid.shape
        for i in range(rows):
            for j in range(cols):
                if grid[i, j] != correct_grid[i, j]:
                    # Add red X overlay on incorrect pixels
                    ax.plot([j-0.3, j+0.3], [i-0.3, i+0.3], 'r-', linewidth=1.5, alpha=0.8)
                    ax.plot([j-0.3, j+0.3], [i+0.3, i-0.3], 'r-', linewidth=1.5, alpha=0.8)


def plot_task_with_attempts(task_data: Dict, task_id: str, submission_data: Dict, solutions_data: Dict, pixel_acc: float, rank: int, save_location: Optional[str] = None, vote_metadata: Optional[Dict] = None):
    """
    Plot a task with training examples and test cases showing attempts with error indicators.
    Layout: 2 rows only
    Row 1: Train inputs + Test inputs + Attempt 1 (with error indicators)
    Row 2: Train outputs + Test outputs (correct) + Attempt 2 (with error indicators)
    Each input/output pair is displayed in the same column (input in row 1, output in row 2)
    
    Args:
        task_data: The task data from challenges file
        task_id: Task identifier
        submission_data: Submission data for this task
        solutions_data: Solutions data for this task
        pixel_acc: Pixel accuracy score
        rank: Task rank
        save_location: Optional path to save the plot as a file instead of displaying
        vote_metadata: Optional dict with vote counts for all predictions
    """
    import numpy as np
    from matplotlib import pyplot as plt
    from .visuals import plot_grid
    
    # Defensive programming: ensure task_data is a dictionary
    if not isinstance(task_data, dict):
        print(f"   ⚠️ Invalid task_data for {task_id}: expected dict, got {type(task_data).__name__}")
        return
    
    train_examples = task_data.get('train', [])
    test_examples = task_data.get('test', [])
    
    # Ensure we have lists
    if not isinstance(train_examples, list):
        train_examples = []
    if not isinstance(test_examples, list):
        test_examples = []
    
    n_train = len(train_examples)
    n_test = len(test_examples)
    
    if n_train == 0 and n_test == 0:
        print(f"   ⚠️ No examples found for task {task_id}")
        return
    
    # Calculate total columns: train examples (1 col per example) + test examples (1 col for input/output + 1 col for attempts)
    train_cols = n_train  # 1 column per train example (input in row 1, output in row 2)
    test_cols = n_test * 2 if n_test > 0 else 0  # input/output + attempts (attempt_1 in row 1, attempt_2 in row 2)
    total_cols = train_cols + test_cols
    
    if total_cols == 0:
        print(f"   ⚠️ No examples to display for task {task_id}")
        return
    
    fig, axs = plt.subplots(2, total_cols, figsize=(total_cols * 2.5, 6.5))
    
    # Handle single column case
    if total_cols == 1:
        axs = axs.reshape(2, 1)
    
    plt.subplots_adjust(wspace=0.1, hspace=0.3, left=0.05, right=0.95, top=0.85, bottom=0.1)
    
    col_idx = 0
    
    # Plot training examples (input/output pairs in same column)
    for i, example in enumerate(train_examples):
        # Train input in row 1, train output in row 2
        plot_grid(axs[0, col_idx], example['input'], title=f"Train {i+1} Input", gridlines=True)
        plot_grid(axs[1, col_idx], example['output'], title=f"Train {i+1} Output", gridlines=True)
        col_idx += 1
    
    # Plot test examples with attempts
    # Check for submission and solutions data using both full task_id and base task ID
    submission_key = None
    solutions_key = None
    
    if task_id in submission_data:
        submission_key = task_id
    elif '_' in task_id and task_id.rsplit('_', 1)[-1].isdigit():
        base_task_id = task_id.rsplit('_', 1)[0]
        if base_task_id in submission_data:
            submission_key = base_task_id
    
    if task_id in solutions_data:
        solutions_key = task_id
    elif '_' in task_id and task_id.rsplit('_', 1)[-1].isdigit():
        base_task_id = task_id.rsplit('_', 1)[0]
        if base_task_id in solutions_data:
            solutions_key = base_task_id
    
    if n_test > 0 and submission_key and solutions_key:
        predictions = submission_data[submission_key]
        correct_outputs = solutions_data[solutions_key]
        
        for i, (example, pred, correct) in enumerate(zip(test_examples, predictions, correct_outputs)):
            # Test input/output in same column (input in row 1, output in row 2)
            plot_grid(axs[0, col_idx], example['input'], title=f"Test {i+1} Input", gridlines=True)
            plot_grid(axs[1, col_idx], correct, title=f"Test {i+1} Output", gridlines=True)
            col_idx += 1
            
            # Attempts (attempt 1 in row 1, attempt 2 in row 2)
            if not isinstance(pred, dict):
                attempt_1 = []
                attempt_2 = []
            else:
                attempt_1 = pred.get("attempt_1", [])
                attempt_2 = pred.get("attempt_2", [])

            if attempt_1:
                plot_grid_with_errors(axs[0, col_idx], attempt_1, correct, title=f"Attempt 1", gridlines=True)
            else:
                axs[0, col_idx].text(0.5, 0.5, 'No Attempt 1', ha='center', va='center', transform=axs[0, col_idx].transAxes)
                axs[0, col_idx].set_xticks([])
                axs[0, col_idx].set_yticks([])
            
            if attempt_2:
                plot_grid_with_errors(axs[1, col_idx], attempt_2, correct, title=f"Attempt 2", gridlines=True)
            else:
                axs[1, col_idx].text(0.5, 0.5, 'No Attempt 2', ha='center', va='center', transform=axs[1, col_idx].transAxes)
                axs[1, col_idx].set_xticks([])
                axs[1, col_idx].set_yticks([])
            col_idx += 1
            
    elif n_test > 0:
        # Show test examples without attempts (no submission/solutions data)
        for i, example in enumerate(test_examples):
            # Test input/output in same column (input in row 1, output in row 2)
            plot_grid(axs[0, col_idx], example['input'], title=f"Test {i+1} Input", gridlines=True)
            
            if 'output' in example:
                plot_grid(axs[1, col_idx], example['output'], title=f"Test {i+1} Output", gridlines=True)
            else:
                axs[1, col_idx].text(0.5, 0.5, 'Unknown Output', ha='center', va='center', transform=axs[1, col_idx].transAxes)
                axs[1, col_idx].set_xticks([])
                axs[1, col_idx].set_yticks([])
            col_idx += 1
            
            # Empty column for attempt placeholders
            axs[0, col_idx].axis('off')
            axs[1, col_idx].axis('off')
            col_idx += 1
    
    fig.suptitle(f"Rank {rank}: {task_id} (Pixel Acc: {pixel_acc:.3f})", fontsize=14, y=0.95)
    
    if save_location:
        try:
            fig.savefig(save_location, dpi=150, bbox_inches='tight')
            plt.close(fig)  # Close the figure to free memory and prevent display
        except Exception as e_save:
            print(f"   ⚠️ Failed to save plot to {save_location}: {e_save}")
            plt.close(fig)
    else:
        # Fallback to original behavior if no save_location is given
        plt.show()
        plt.close(fig)


def visualize_sorted_tasks_by_pixel_accuracy(scoring_results: Dict, data_path: str, submission_path: str, top_n: int = 10, run_log_data: Optional[Dict] = None):
    """
    Display tasks sorted by pixel accuracy (descending) with visualizations.
    
    Args:
        scoring_results: Results from score_submission
        data_path: Path to the challenges data file
        submission_path: Path to submission.json file
        top_n: Number of top tasks to display
        run_log_data: Optional run log data for progress summary
    """
    if "error" in scoring_results:
        print(f"❌ Cannot visualize due to scoring error: {scoring_results['error']}")
        return
    
    # Setup plot saving directory
    plot_output_dir = "scoring_visualizations"
    # In Kaggle, save to /kaggle/working for persistence across sessions if notebook is saved
    if os.path.exists("/kaggle/working"):
        plot_output_dir = "/kaggle/working/scoring_visualizations"
    
    try:
        os.makedirs(plot_output_dir, exist_ok=True)
        print(f"\n🖼️ Saving task visualizations to: {os.path.abspath(plot_output_dir)}")
        can_save_plots = True
    except OSError as e:
        print(f"\n⚠️ Could not create directory for plots '{plot_output_dir}': {e}. Plots will not be saved.")
        can_save_plots = False

    # Load challenges data
    try:
        with open(data_path, 'r') as f:
            challenges_data = json.load(f)
    except Exception as e:
        print(f"❌ Failed to load challenges data: {e}")
        return
    
    # Load submission data
    try:
        with open(submission_path, 'r') as f:
            submission_data = json.load(f)
    except Exception as e:
        print(f"❌ Failed to load submission data: {e}")
        submission_data = {}
    
    # Load solutions data
    solutions_path = get_solutions_path(data_path)
    if solutions_path:
        try:
            with open(solutions_path, 'r') as f:
                solutions_data = json.load(f)
        except Exception as e:
            print(f"❌ Failed to load solutions data: {e}")
            solutions_data = {}
    else:
        solutions_data = {}
    
    # Sort tasks by attempted status first (attempted=True first), then by pixel accuracy (descending)
    task_results = scoring_results["task_results"]
    sorted_tasks = sorted(task_results, key=lambda x: (not x["attempted"], -x["pixel_accuracy_top2"]))
    
    print(f"\n🎨 TOP {min(top_n, len(sorted_tasks))} TASKS (ATTEMPTED FIRST, THEN BY PIXEL ACCURACY)")
    print("=" * 80)
    
    for i, task_result in enumerate(sorted_tasks[:top_n]):
        task_id = task_result["task_id"]
        pixel_acc = task_result["pixel_accuracy_top2"]
        top2_score = task_result["top2_score"]
        attempted = task_result["attempted"]
        
        print(f"\n📋 Rank {i+1}: {task_id}")
        print(f"   Pixel Accuracy: {pixel_acc:.3f} | Top-2 Score: {top2_score:.3f} | Attempted: {'✓' if attempted else '✗'}")
        
        # Get task data for visualization
        # Handle both processed task keys (e.g., "task_96_0") and base task keys (e.g., "task_96")
        task_data = None
        base_task_id = task_id
        
        # First try with the full task_id
        if task_id in challenges_data:
            task_data = challenges_data[task_id]
        else:
            # Try extracting base task ID by removing the last "_N" suffix if present
            if '_' in task_id and task_id.rsplit('_', 1)[-1].isdigit():
                base_task_id = task_id.rsplit('_', 1)[0]
                if base_task_id in challenges_data:
                    task_data = challenges_data[base_task_id]
        
        if task_data is not None:
            # Ensure task_data is a dictionary with expected structure
            if not isinstance(task_data, dict):
                print(f"   ⚠️ Task {task_id} (base: {base_task_id}) has invalid data structure (expected dict, got {type(task_data).__name__})")
                task_data = None
            elif 'train' not in task_data and 'test' not in task_data:
                print(f"   ⚠️ Task {task_id} (base: {base_task_id}) missing required 'train' or 'test' keys")
                task_data = None
        
        if task_data is not None:
            # Construct save_location and pass it
            save_location_for_plot = None
            if can_save_plots:
                save_location_for_plot = os.path.join(plot_output_dir, f"rank_{i+1}_task_{task_id}.png")
            
            # Create enhanced visualization with attempts
            try:
                plot_task_with_attempts(
                    task_data, task_id, submission_data, solutions_data, 
                    pixel_acc, i+1,
                    save_location=save_location_for_plot
                )
            except Exception as e:
                print(f"   ⚠️ Failed to visualize or save task {task_id}: {e}")
                if "no display name" in str(e).lower() or "could not connect to display" in str(e).lower():
                    print("      Hint: This might be a headless environment. Plots are saved if possible.")
        else:
            print(f"   ⚠️ Task {task_id} not found in challenges data (tried both {task_id} and {base_task_id})")

    # Generate HTML report after all plots are saved
    if can_save_plots:
        html_path = generate_html_report(scoring_results, data_path, submission_path, plot_output_dir, top_n, run_log_data)
        if html_path:
            print(f"📄 Open the HTML report in your browser: file://{os.path.abspath(html_path)}")


def perform_granular_scoring(solutions_path: str, attempted_task_keys: List[str], granular_scoring_data: Dict):
    """
    Perform granular scoring at different ensemble levels.
    
    Args:
        solutions_path: Path to solutions file
        attempted_task_keys: List of task keys that were attempted
        granular_scoring_data: Dict containing per-run and per-model predictions
    """
    from .submission_handler import make_submission
    import tempfile
    import os
    
    print(f"\n{'='*70}")
    print("🎯 GRANULAR ENSEMBLE SCORING ANALYSIS")
    print(f"{'='*70}")
    
    solutions = load_solutions(solutions_path)
    if not solutions:
        print("❌ No solutions available for granular scoring")
        return
    
    per_run_predictions = granular_scoring_data['per_run_predictions']
    per_model_predictions = granular_scoring_data['per_model_predictions']
    model_paths = granular_scoring_data['model_paths_for_tracking']
    ensemble_settings = granular_scoring_data['ensemble_settings_per_model']
    
    # Check if any model has individual run tracking enabled
    any_run_tracking = any(settings['enable_run_tracking'] for settings in ensemble_settings)
    any_model_only_ensemble = any(not settings['enable_model_ensemble'] for settings in ensemble_settings)
    
    # 1. Individual Run Scoring (if any model has enable_run_tracking=True)
    if any_run_tracking:
        print(f"\n📊 INDIVIDUAL RUN SCORES")
        print(f"{'='*50}")
        
        for model_idx, model_path in enumerate(model_paths):
            if not ensemble_settings[model_idx]['enable_run_tracking']:
                continue
                
            model_name = os.path.basename(model_path)
            print(f"\n🔹 Model: {model_name}")
            
            if model_idx not in per_run_predictions:
                continue
                
            for run_idx, run_predictions in per_run_predictions[model_idx].items():
                # Create temporary submission for this run
                with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
                    temp_submission_path = temp_file.name
                
                try:
                    make_submission(run_predictions, attempted_task_keys, temp_submission_path)
                    run_scoring_results = score_submission(temp_submission_path, solutions_path, attempted_task_keys)
                    
                    accuracy = run_scoring_results.get('accuracy_percentage', 0)
                    pixel_accuracy = run_scoring_results.get('pixel_accuracy_percentage', 0)
                    solved_count = run_scoring_results.get('solved_count', 0)
                    
                    print(f"    Run {run_idx+1}: {solved_count:2d}/{len(attempted_task_keys)} tasks ({accuracy:5.1f}%), Pixel: {pixel_accuracy:5.1f}%")
                    
                finally:
                    os.unlink(temp_submission_path)
    
    # 2. Per-Model Scoring (if any model has enable_model_ensemble=False)  
    if any_model_only_ensemble:
        print(f"\n📊 PER-MODEL SCORES")
        print(f"{'='*50}")
        
        for model_idx, model_path in enumerate(model_paths):
            if ensemble_settings[model_idx]['enable_model_ensemble']:
                continue  # Skip models that will be included in global ensemble
                
            model_name = os.path.basename(model_path)
            model_predictions = per_model_predictions[model_idx]
            
            # Create temporary submission for this model
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
                temp_submission_path = temp_file.name
            
            try:
                make_submission(model_predictions, attempted_task_keys, temp_submission_path)
                model_scoring_results = score_submission(temp_submission_path, solutions_path, attempted_task_keys)
                
                accuracy = model_scoring_results.get('accuracy_percentage', 0)
                pixel_accuracy = model_scoring_results.get('pixel_accuracy_percentage', 0)
                solved_count = model_scoring_results.get('solved_count', 0)
                
                print(f"🔹 {model_name}: {solved_count:2d}/{len(attempted_task_keys)} tasks ({accuracy:5.1f}%), Pixel: {pixel_accuracy:5.1f}%")
                
            finally:
                os.unlink(temp_submission_path)


def score_if_solutions_available(submission_path: str, data_path: str, attempted_task_keys: List[str], 
                               augmentation_metadata: Optional[Dict] = None, run_log_data: Optional[Dict] = None,
                               predictions: Optional[Dict[str, List]] = None, granular_scoring_data: Optional[Dict] = None):
    """
    Score the submission if solutions are available.
    
    Args:
        submission_path: Path to submission.json file
        data_path: Path to the challenges data file
        attempted_task_keys: List of task keys that were attempted
        augmentation_metadata: Optional dict with augmentation statistics and non-parseable info
        run_log_data: Optional run log data for progress summary
        predictions: Optional dict with all predictions for true Top-Max scoring
        granular_scoring_data: Optional dict with per-run and per-model prediction data for granular scoring
    """
    solutions_path = get_solutions_path(data_path)
    
    if not solutions_path:
        print(f"\n📝 No solutions file found for scoring (looked for solutions file based on {data_path})")
        return
    
    if not os.path.exists(submission_path):
        print(f"\n❌ Submission file not found: {submission_path}")
        return
    
    print(f"\n🔍 Solutions file found: {solutions_path}")
    print(f"📊 Scoring submission: {submission_path}")
    
    # Extract vote metadata for true Top-Max scoring if predictions are available
    vote_metadata = None
    if predictions:
        print(f"🔍 Predictions data available: {len(predictions)} tasks, {sum(len(v) for v in predictions.values())} total predictions")
        from .submission_handler import extract_vote_metadata
        vote_metadata = extract_vote_metadata(predictions, attempted_task_keys)
        print(f"🗳️ Extracted vote metadata for {len(vote_metadata)} tasks for true Top-Max scoring")
    else:
        print("⚠️ No predictions data provided - vote metadata extraction skipped (average position statistic will not be available)")
    
    # Perform granular scoring if data is provided
    if granular_scoring_data:
        perform_granular_scoring(solutions_path, attempted_task_keys, granular_scoring_data)
    
    scoring_results = score_submission(submission_path, solutions_path, attempted_task_keys, augmentation_metadata, vote_metadata)
    print_scoring_summary(scoring_results)
    
    # Display sorted task visualizations
    visualize_sorted_tasks_by_pixel_accuracy(scoring_results, data_path, submission_path, top_n=10, run_log_data=run_log_data)
    
    return scoring_results

def generate_leaderboard_html(run_logs_list: List[Dict], output_dir: str) -> str:
    """
    Generate an HTML leaderboard page showing all runs.
    
    Args:
        run_logs_list: List of run log dictionaries
        output_dir: Directory to save the HTML file
        
    Returns:
        Path to the generated HTML file
    """
    if not run_logs_list:
        print("⚠️ No run logs found for leaderboard generation")
        return None
    
    # Sort runs by performance - use scoring results if available, otherwise by completion time
    def get_run_score(run_log):
        scoring = run_log.get('scoring_results', {})
        if scoring and 'overall_stats' in scoring:
            return scoring['overall_stats'].get('overall_top2_score', 0)
        return 0
    
    sorted_runs = sorted(run_logs_list, key=get_run_score, reverse=True)
    
    # Generate HTML content
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ARC Prize 2025 - Run Leaderboard</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1600px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header {{
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: #2E7D32;
            margin: 0;
            font-size: 2.5em;
        }}
        .leaderboard {{
            margin: 20px 0;
        }}
        .run-card {{
            background: white;
            border: 2px solid #ddd;
            border-radius: 10px;
            margin: 15px 0;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        .run-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
        }}
        .run-header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 20px;
            font-weight: bold;
            font-size: 1.1em;
            cursor: pointer;
        }}
        .run-header:hover {{
            background: linear-gradient(135deg, #5a6fd8 0%, #6a4190 100%);
        }}
        .run-title {{
            font-size: 1.2em;
            font-weight: bold;
            margin-bottom: 5px;
        }}
        .run-id {{
            font-size: 0.9em;
            opacity: 0.8;
            font-weight: normal;
        }}
        .run-stats {{
            padding: 20px;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        .stat-item {{
            display: flex;
            justify-content: space-between;
            padding: 8px 12px;
            background: #f8f9fa;
            border-radius: 5px;
            border-left: 4px solid #4CAF50;
        }}
        .stat-label {{
            font-weight: bold;
            color: #666;
        }}
        .stat-value {{
            color: #333;
            font-weight: 500;
        }}
        .rank-1 .run-header {{ background: linear-gradient(135deg, #ffd700 0%, #ffb300 100%); color: #333; }}
        .rank-2 .run-header {{ background: linear-gradient(135deg, #c0c0c0 0%, #a0a0a0 100%); color: #333; }}
        .rank-3 .run-header {{ background: linear-gradient(135deg, #cd7f32 0%, #a0522d 100%); color: white; }}
        .status-completed {{ border-left-color: #4CAF50; }}
        .status-running {{ border-left-color: #ff9800; }}
        .status-failed {{ border-left-color: #f44336; }}
        .model-list {{
            margin: 10px 0;
            font-size: 0.9em;
        }}
        .model-badge {{
            display: inline-block;
            background: #e3f2fd;
            color: #1565c0;
            padding: 2px 8px;
            border-radius: 12px;
            margin: 2px;
            font-size: 0.8em;
        }}
        .navigation {{
            text-align: center;
            margin: 20px 0;
        }}
        .nav-button {{
            display: inline-block;
            padding: 10px 20px;
            background: #4CAF50;
            color: white;
            text-decoration: none;
            border-radius: 5px;
            margin: 0 5px;
            transition: background 0.2s ease;
        }}
        .nav-button:hover {{
            background: #45a049;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏆 Run Leaderboard</h1>
            <p class="subtitle">ARC Prize 2025 - All runs sorted by performance (Top-2 accuracy)</p>
            <p style="font-size: 0.9em; color: #666;">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="navigation">
            <a href="#" onclick="location.reload()" class="nav-button">🔄 Refresh</a>
            <a href="scoring_report.html" class="nav-button">📊 Latest Run Details</a>
        </div>
        
        <div class="leaderboard">
"""
    
    # Add run cards
    for i, run_log in enumerate(sorted_runs):
        run_id = run_log.get('run_id', 'unknown')
        run_title = run_log.get('run_title', 'Unknown Run')
        status = run_log.get('status', 'unknown')
        start_time = run_log.get('start_time_formatted', 'Unknown')
        
        # Get performance metrics
        scoring = run_log.get('scoring_results', {})
        overall_stats = scoring.get('overall_stats', {}) if scoring else {}
        
        top2_score = overall_stats.get('overall_top2_score', 0)
        top1_score = overall_stats.get('overall_top1_score', 0)
        attempted_tasks = overall_stats.get('attempted_tasks', 0)
        total_tasks = overall_stats.get('total_tasks', 0)
        
        # Get run statistics
        task_stats = run_log.get('task_stats', {})
        run_overall_stats = run_log.get('overall_stats', {})
        
        # Duration
        duration = run_log.get('total_duration', 0)
        duration_str = f"{duration/60:.1f} min" if duration else "Unknown"
        
        # Environment info
        environment = run_log.get('environment', 'unknown')
        test_mode = run_log.get('test_mode', False)
        
        # Models used
        models = run_log.get('models', [])
        model_names = [os.path.basename(m.get('model_path', '')) for m in models]
        
        # Rank styling
        rank_class = ""
        if i == 0:
            rank_class = "rank-1"
        elif i == 1:
            rank_class = "rank-2"
        elif i == 2:
            rank_class = "rank-3"
        
        # Status styling
        status_class = f"status-{status}"
        
        html_content += f"""
            <div class="run-card {rank_class} {status_class}">
                <div class="run-header" onclick="window.open('run_details_{run_id}.html', '_blank')">
                    <div class="run-title">Rank {i+1}: {run_title}</div>
                    <div class="run-id">ID: {run_id}</div>
                    <span style="float: right;">
                        📅 {start_time[:16] if start_time != 'Unknown' else 'Unknown'} | 
                        🎯 {top2_score:.3f} | 
                        ⏱️ {duration_str}
                    </span>
                </div>
                <div class="run-stats">
                    <div class="stat-item">
                        <span class="stat-label">Top-2 Score:</span>
                        <span class="stat-value">{top2_score:.3f} ({top2_score*100:.1f}%)</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Top-1 Score:</span>
                        <span class="stat-value">{top1_score:.3f} ({top1_score*100:.1f}%)</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Tasks Attempted:</span>
                        <span class="stat-value">{attempted_tasks}/{total_tasks}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Status:</span>
                        <span class="stat-value">{status.title()}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Environment:</span>
                        <span class="stat-value">{environment.title()} {'(Test Mode)' if test_mode else '(Production)'}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Duration:</span>
                        <span class="stat-value">{duration_str}</span>
                    </div>
                </div>
                <div style="padding: 0 20px 20px;">
                    <div class="model-list">
                        <strong>Models:</strong>
                        {"".join([f'<span class="model-badge">{name}</span>' for name in model_names]) if model_names else '<span class="model-badge">None</span>'}
                    </div>
                </div>
            </div>
        """
    
    # Close HTML
    html_content += f"""
        </div>
        
        <div class="footer">
            <p>
                <strong>Run Leaderboard</strong><br>
                <em>ARC Prize 2025 Solution</em><br>
                Auto-refreshes every 30 seconds
            </p>
        </div>
    </div>
    
    <script>
        // Auto-refresh every 30 seconds
        setTimeout(function() {{
            location.reload();
        }}, 30000);
    </script>
</body>
</html>
"""
    
    # Save HTML file
    html_filename = "leaderboard.html"
    html_path = os.path.join(output_dir, html_filename)
    
    try:
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"\n🏆 Leaderboard generated: {os.path.abspath(html_path)}")
        return html_path
    except Exception as e:
        print(f"\n⚠️ Failed to generate leaderboard: {e}")
        return None

def generate_html_report(scoring_results: Dict, data_path: str, submission_path: str, plot_output_dir: str, top_n: int = 10, run_log_data: Optional[Dict] = None) -> str:
    """
    Generate an HTML report with plots and statistics.
    
    Args:
        scoring_results: Results from score_submission
        data_path: Path to the challenges data file
        submission_path: Path to submission.json file
        plot_output_dir: Directory where plots are saved
        top_n: Number of top tasks to include
        run_log_data: Optional run log data for progress summary
        
    Returns:
        Path to the generated HTML file
    """
    if "error" in scoring_results:
        print(f"❌ Cannot generate HTML report due to scoring error: {scoring_results['error']}")
        return None
    
    # Get statistics
    stats = scoring_results["overall_stats"]
    position_stats = scoring_results.get("position_stats", {})
    task_results = scoring_results["task_results"]
    vote_metadata = scoring_results.get("vote_metadata", {})
    
    # Load solutions data for quality classification
    solutions_data = {}
    solutions_path = get_solutions_path(data_path)
    if solutions_path:
        try:
            with open(solutions_path, 'r') as f:
                solutions_data = json.load(f)
        except Exception as e:
            print(f"⚠️ Could not load solutions for quality classification: {e}")
            solutions_data = {}
    
    # Sort tasks by attempted status first, then by pixel accuracy
    sorted_tasks = sorted(task_results, key=lambda x: (not x["attempted"], -x["pixel_accuracy_top2"]))
    
    # Generate HTML content
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ARC Prize 2025 - Scoring Results</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header {{
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: #2E7D32;
            margin: 0;
            font-size: 2.5em;
        }}
        .header .subtitle {{
            color: #666;
            font-size: 1.2em;
            margin: 10px 0 5px 0;
            font-style: italic;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .stats-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .stats-card h3 {{
            margin: 0 0 15px 0;
            font-size: 1.3em;
            border-bottom: 2px solid rgba(255, 255, 255, 0.3);
            padding-bottom: 10px;
        }}
        .stats-card .metric {{
            display: flex;
            justify-content: space-between;
            margin: 8px 0;
            font-size: 1.1em;
        }}
        .stats-card .metric .value {{
            font-weight: bold;
        }}
        .position-stats {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        }}
        .task-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 30px;
            margin-top: 30px;
        }}
        .task-card {{
            background: white;
            border: 2px solid #ddd;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: transform 0.2s ease;
        }}
        .task-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 8px 15px rgba(0, 0, 0, 0.2);
        }}
        .task-header {{
            background: linear-gradient(135deg, #74b9ff, #0984e3);
            color: white;
            padding: 15px;
            font-weight: bold;
            font-size: 1.2em;
        }}
        .task-stats {{
            padding: 15px;
            background: #f8f9fa;
            border-bottom: 1px solid #eee;
        }}
        .task-stats .stat {{
            display: inline-block;
            margin-right: 20px;
            margin-bottom: 5px;
        }}
        .task-stats .stat .label {{
            font-weight: bold;
            color: #666;
        }}
        .task-stats .stat .value {{
            color: #333;
            margin-left: 5px;
        }}
        .task-image {{
            text-align: center;
            padding: 20px;
        }}
        .task-image img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
        }}
        .attempted {{
            background: linear-gradient(135deg, #00b894, #55a3ff);
        }}
        .not-attempted {{
            background: linear-gradient(135deg, #fd79a8, #fdcb6e);
        }}
        .score-high {{ color: #00b894; font-weight: bold; }}
        .score-medium {{ color: #f39c12; font-weight: bold; }}
        .score-low {{ color: #e74c3c; font-weight: bold; }}
        .summary-section {{
            margin: 30px 0;
            padding: 20px;
            background: #f8f9fa;
            border-left: 5px solid #4CAF50;
            border-radius: 0 10px 10px 0;
        }}
        .navigation {{
            position: sticky;
            top: 20px;
            background: white;
            padding: 15px;
            border: 2px solid #4CAF50;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}
        .navigation a {{
            color: #4CAF50;
            text-decoration: none;
            margin-right: 15px;
            font-weight: bold;
        }}
        .navigation a:hover {{
            text-decoration: underline;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding: 20px;
            border-top: 2px solid #ddd;
            color: #666;
            font-size: 0.9em;
        }}
        .run-summary-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .run-summary-table th {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 8px;
            text-align: center;
            font-weight: bold;
            font-size: 0.8em;
        }}
        .run-summary-table td {{
            padding: 10px 6px;
            text-align: center;
            border-bottom: 1px solid #eee;
            font-size: 0.8em;
        }}
        .run-summary-table tr:hover {{
            background-color: #f8f9fa;
        }}
        .run-summary-table .checkpoint-name {{
            text-align: left;
            font-weight: 500;
            max-width: 160px;
            min-width: 140px;
        }}
        .run-summary-table .score-value {{
            font-weight: bold;
            color: #2E7D32;
        }}
        .run-summary-table .delta-positive {{
            color: #4CAF50;
            font-weight: bold;
        }}
        .run-summary-table .delta-negative {{
            color: #f44336;
            font-weight: bold;
        }}
        .run-summary-table .delta-zero {{
            color: #666;
        }}
        
        /* Vote Count Visualization Styles */
        .vote-counts {{
            margin: 15px 0;
            padding: 15px;
            background-color: #f8f9fa;
            border-radius: 8px;
            border-left: 4px solid #007bff;
        }}
        .vote-counts h4 {{
            margin: 0 0 10px 0;
            color: #495057;
            font-size: 1.1em;
        }}
        .vote-count-summary {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 10px;
        }}
        .vote-badge {{
            padding: 4px 8px;
            border-radius: 12px;
            font-size: 0.85em;
            font-weight: bold;
            cursor: pointer;
            transition: all 0.2s ease;
            border: 2px solid transparent;
        }}
        .vote-badge:hover {{
            transform: scale(1.05);
            border-color: #333;
        }}
        .vote-badge.correct {{
            background-color: #28a745;
            color: #ffffff;
            border-color: #1e7e34;
        }}
        .vote-badge.one-off {{
            background-color: #6f42c1;
            color: #ffffff;
            border-color: #5a2d91;
        }}
        .vote-badge.two-off {{
            background-color: #fd7e14;
            color: #ffffff;
            border-color: #e55100;
        }}
        .vote-badge.few-off {{
            background-color: #e83e8c;
            color: #ffffff;
            border-color: #d91a72;
        }}
        .vote-badge.many-off {{
            background-color: #dc3545;
            color: #ffffff;
            border-color: #c82333;
        }}
        .vote-badge.invalid {{
            background-color: #6c757d;
            color: #ffffff;
            border-color: #5a6268;
        }}
        .vote-expand-btn {{
            background: #007bff;
            color: white;
            border: none;
            padding: 6px 12px;
            border-radius: 4px;
            cursor: pointer;
            font-size: 0.9em;
            margin-top: 8px;
        }}
        .vote-expand-btn:hover {{
            background: #0056b3;
        }}
        .vote-details {{
            display: none;
            margin-top: 15px;
            padding: 15px;
            background: white;
            border-radius: 6px;
            border: 1px solid #dee2e6;
        }}
        .vote-details.expanded {{
            display: block;
        }}
        .prediction-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin-top: 15px;
        }}
        .prediction-item {{
            background: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 6px;
            padding: 12px;
        }}
        .prediction-header {{
            font-weight: bold;
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .prediction-votes {{
            background: #007bff;
            color: white;
            padding: 2px 6px;
            border-radius: 10px;
            font-size: 0.8em;
        }}
        .prediction-grid-display {{
            font-family: monospace;
            font-size: 0.8em;
            background: white;
            padding: 8px;
            border-radius: 4px;
            border: 1px solid #dee2e6;
            overflow-x: auto;
        }}
    </style>
    <script>
        // Function to scroll to a specific task visualization
        function scrollToTask(taskId) {{
            const taskElement = document.getElementById('task-' + taskId);
            if (taskElement) {{
                taskElement.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
                // Highlight the task briefly
                taskElement.style.background = '#fffacd';
                setTimeout(() => {{
                    taskElement.style.background = '';
                }}, 2000);
            }}
        }}
        
        // Function to toggle vote count details
        function toggleVoteDetails(taskId) {{
            const detailsElement = document.getElementById('vote-details-' + taskId);
            const buttonElement = document.getElementById('vote-expand-btn-' + taskId);
            
            if (detailsElement.classList.contains('expanded')) {{
                detailsElement.classList.remove('expanded');
                buttonElement.textContent = 'Show All Predictions';
            }} else {{
                detailsElement.classList.add('expanded');
                buttonElement.textContent = 'Hide Predictions';
            }}
        }}
        
        // Function to format grid for display with error indicators
        function formatGridWithErrors(grid, correctGrid) {{
            if (!grid || !Array.isArray(grid)) return 'Invalid grid';
            
            let result = '';
            for (let i = 0; i < grid.length; i++) {{
                if (!Array.isArray(grid[i])) continue;
                for (let j = 0; j < grid[i].length; j++) {{
                    const cell = grid[i][j];
                    const isError = correctGrid && correctGrid[i] && correctGrid[i][j] !== undefined && correctGrid[i][j] !== cell;
                    if (isError) {{
                        result += `<span style="background-color: #ffebee; color: #c62828; font-weight: bold;">${{cell}}</span>`;
                    }} else {{
                        result += cell;
                    }}
                    if (j < grid[i].length - 1) result += ' ';
                }}
                if (i < grid.length - 1) result += '<br>';
            }}
            return result;
        }}
    </script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 {config.RUN_TITLE}</h1>
            <p class="subtitle">ARC Prize 2025 - Scoring Results</p>
            <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="navigation">
            <a href="leaderboard.html">🏆 Run Leaderboard</a>
            <a href="#run-summary">⏱️ Run Progress Summary</a>
            <a href="#overall-stats">📊 Overall Statistics</a>
            <a href="#augmentation-stats">🔄 Augmentation Stats</a>
            <a href="#filtering-stats">🔍 Filtering Stats</a>
            <a href="#position-stats">📈 Position Statistics</a>
            <a href="#task-details">🎨 Task Details</a>
        </div>
"""
    
    # Add run summary section if run log data is available
    if run_log_data and 'models' in run_log_data:
        html_content += f"""
        <div id="run-summary" class="summary-section">
            <h2>⏱️ Run Progress Summary</h2>
            <p>Progress summary showing model runs, scores, task completion, and processed items over time. TTT Items = training items processed, Inference Items = inference items processed.</p>
            <table class="run-summary-table">
                <thead>
                    <tr>
                        <th>Checkpoint</th>
                        <th>Score</th>
                        <th>Delta</th>
                        <th>Solved</th>
                        <th>Delta</th>
                        <th>Active</th>
                        <th>TTT Items</th>
                        <th>Inference Items</th>
                        <th>Time (s)</th>
                    </tr>
                </thead>
                <tbody>
"""
        
        # Generate table rows from model run data
        cumulative_time = 0
        previous_score = 0
        previous_solved = 0
        
        for model_idx, model_data in enumerate(run_log_data['models']):
            model_basename = model_data.get('model_basename', 'Unknown Model')
            runs = model_data.get('runs', [])
            
            for run_idx, run_data in enumerate(runs):
                run_number = run_data.get('run_number', run_idx + 1)
                duration = run_data.get('duration', 0)
                cumulative_time += duration
                
                # Calculate current score and solved tasks
                active_before = run_data.get('active_tasks_before', 0)
                active_after = run_data.get('active_tasks_after', 0)
                ttt_items = run_data.get('ttt_items', 0)
                inference_items = run_data.get('inference_items', 0)
                
                # Retrieve per-run snapshot score/solved; naming may vary ('score'/'final_score')
                score_present = False
                solved_present = False
                current_score = None
                current_solved = None
                
                if 'final_score' in run_data:
                    current_score = run_data.get('final_score')
                    score_present = True
                if 'score' in run_data and current_score is None:
                    current_score = run_data.get('score')
                    score_present = True
                if 'final_solved' in run_data:
                    current_solved = run_data.get('final_solved')
                    solved_present = True
                if 'solved_tasks' in run_data and current_solved is None:
                    current_solved = run_data.get('solved_tasks')
                    solved_present = True
                
                # Fallback ONLY if neither snapshot value is present
                if not score_present and not solved_present and 'overall_stats' in scoring_results:
                    stats = scoring_results['overall_stats']
                    current_score = stats.get('overall_top2_score', 0)
                    task_results = scoring_results.get('task_results', [])
                    current_solved = sum(1 for task in task_results if task.get('task_score', 0) > 0)
                else:
                    # Ensure numeric defaults
                    if current_score is None:
                        current_score = 0.0
                    if current_solved is None:
                        current_solved = 0
                
                # Calculate deltas
                score_delta = current_score - previous_score
                solved_delta = current_solved - previous_solved
                
                # Format delta values
                score_delta_str = f"+{score_delta:.3f}" if score_delta >= 0 else f"{score_delta:.3f}"
                solved_delta_str = f"+{solved_delta}" if solved_delta >= 0 else f"{solved_delta}"
                
                # Determine delta CSS classes
                score_delta_class = "delta-positive" if score_delta > 0 else ("delta-negative" if score_delta < 0 else "delta-zero")
                solved_delta_class = "delta-positive" if solved_delta > 0 else ("delta-negative" if solved_delta < 0 else "delta-zero")
                
                checkpoint_name = f"Model {model_basename} Run {run_number}"
                
                # Get total tasks for display: prefer per-run snapshot
                total_tasks = run_data.get('total_tasks')
                if total_tasks is None and 'overall_stats' in scoring_results:
                    stats = scoring_results['overall_stats']
                    total_tasks = stats.get('total_tasks', 0)
                if total_tasks is None:
                    total_tasks = active_after  # best effort
                
                html_content += f"""
                    <tr>
                        <td class="checkpoint-name">{checkpoint_name}</td>
                        <td class="score-value">{current_score:.3f}</td>
                        <td class="{score_delta_class}">{score_delta_str}</td>
                        <td class="score-value">{current_solved}/{total_tasks}</td>
                        <td class="{solved_delta_class}">{solved_delta_str}</td>
                        <td>{active_after}</td>
                        <td>{ttt_items}</td>
                        <td>{inference_items}</td>
                        <td>{cumulative_time:.1f}</td>
                    </tr>
"""
                
                # Update previous values
                previous_score = current_score
                previous_solved = current_solved
        
        html_content += """
                </tbody>
            </table>
            <p style="font-size: 0.9em; color: #666; margin-top: 10px;">
                📊 Total Progress: Score {:.3f} | Tasks solved {}/{} | Time {:.1f}s
            </p>
        </div>
        """.format(
            previous_score,
            previous_solved,
            stats.get('total_tasks', 0) if 'overall_stats' in scoring_results else 0,
            cumulative_time
        )
    
    html_content += f"""
        <div id="overall-stats" class="stats-grid">
            <div class="stats-card">
                <h3>📊 Task Coverage</h3>
                <div class="metric">
                    <span class="label">Total tasks in solutions:</span>
                    <span class="value">{stats['total_tasks']}</span>
                </div>
                <div class="metric">
                    <span class="label">Tasks attempted:</span>
                    <span class="value">{stats['attempted_tasks']}</span>
                </div>
                <div class="metric">
                    <span class="label">Coverage:</span>
                    <span class="value">{stats['attempted_percentage']:.1f}%</span>
                </div>
            </div>
            
            <div class="stats-card">
                <h3>🎯 Attempted Tasks Accuracy</h3>
                <div class="metric">
                    <span class="label">Top-1 Accuracy:</span>
                    <span class="value">{stats['attempted_top1_score']:.3f} ({stats['attempted_top1_score']*100:.1f}%) - {int(stats['attempted_top1_score'] * stats['attempted_tasks'])}/{stats['attempted_tasks']} tasks</span>
                </div>
                <div class="metric">
                    <span class="label">Top-2 Accuracy:</span>
                    <span class="value">{stats['attempted_top2_score']:.3f} ({stats['attempted_top2_score']*100:.1f}%) - {int(stats['attempted_top2_score'] * stats['attempted_tasks'])}/{stats['attempted_tasks']} tasks</span>
                </div>
                <div class="metric">
                    <span class="label">Top-Max Accuracy:</span>
                    <span class="value">{stats['attempted_top_max_score']:.3f} ({stats['attempted_top_max_score']*100:.1f}%) - {int(stats['attempted_top_max_score'] * stats['attempted_tasks'])}/{stats['attempted_tasks']} tasks (avg {stats['attempted_max_attempts_avg']:.1f} attempts)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-1):</span>
                    <span class="value">{stats['attempted_pixel_accuracy_top1']:.3f} ({stats['attempted_pixel_accuracy_top1']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-2):</span>
                    <span class="value">{stats['attempted_pixel_accuracy_top2']:.3f} ({stats['attempted_pixel_accuracy_top2']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-3):</span>
                    <span class="value">{stats['attempted_pixel_accuracy_top3']:.3f} ({stats['attempted_pixel_accuracy_top3']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-4):</span>
                    <span class="value">{stats['attempted_pixel_accuracy_top4']:.3f} ({stats['attempted_pixel_accuracy_top4']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-5):</span>
                    <span class="value">{stats['attempted_pixel_accuracy_top5']:.3f} ({stats['attempted_pixel_accuracy_top5']*100:.1f}%)</span>
                </div>
            </div>
            
            <div class="stats-card">
                <h3>🌍 Overall Accuracy (All Tasks)</h3>
                <div class="metric">
                    <span class="label">Top-1 Accuracy:</span>
                    <span class="value">{stats['overall_top1_score']:.3f} ({stats['overall_top1_score']*100:.1f}%) - {int(stats['overall_top1_score'] * stats['total_tasks'])}/{stats['total_tasks']} tasks</span>
                </div>
                <div class="metric">
                    <span class="label">Top-2 Accuracy:</span>
                    <span class="value">{stats['overall_top2_score']:.3f} ({stats['overall_top2_score']*100:.1f}%) - {int(stats['overall_top2_score'] * stats['total_tasks'])}/{stats['total_tasks']} tasks</span>
                </div>
                <div class="metric">
                    <span class="label">Top-Max Accuracy:</span>
                    <span class="value">{stats['overall_top_max_score']:.3f} ({stats['overall_top_max_score']*100:.1f}%) - {int(stats['overall_top_max_score'] * stats['total_tasks'])}/{stats['total_tasks']} tasks (avg {stats['overall_max_attempts_avg']:.1f} attempts)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-1):</span>
                    <span class="value">{stats['overall_pixel_accuracy_top1']:.3f} ({stats['overall_pixel_accuracy_top1']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-2):</span>
                    <span class="value">{stats['overall_pixel_accuracy_top2']:.3f} ({stats['overall_pixel_accuracy_top2']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-3):</span>
                    <span class="value">{stats['overall_pixel_accuracy_top3']:.3f} ({stats['overall_pixel_accuracy_top3']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-4):</span>
                    <span class="value">{stats['overall_pixel_accuracy_top4']:.3f} ({stats['overall_pixel_accuracy_top4']*100:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Pixel Accuracy (Top-5):</span>
                    <span class="value">{stats['overall_pixel_accuracy_top5']:.3f} ({stats['overall_pixel_accuracy_top5']*100:.1f}%)</span>
                </div>
            </div>
        </div>
"""
    
    # Add augmentation statistics if available
    augmentation_stats = scoring_results.get("augmentation_stats", {})
    if augmentation_stats:
        html_content += f"""
        <div id="augmentation-stats" class="stats-grid">
            <div class="stats-card">
                <h3>🔄 Augmentation Statistics</h3>
"""
        
        # Overall augmentation stats
        total_augs = augmentation_stats.get('total_augmentations_generated', 0)
        successful_augs = augmentation_stats.get('successful_augmentations', 0)
        failed_augs = augmentation_stats.get('failed_augmentations', 0)
        
        # Calculate percentages safely
        success_pct = (successful_augs/total_augs*100) if total_augs > 0 else 0.0
        failed_pct = (failed_augs/total_augs*100) if total_augs > 0 else 0.0
        
        html_content += f"""
                <div class="metric">
                    <span class="label">Total Augmentations Generated:</span>
                    <span class="value">{total_augs}</span>
                </div>
                <div class="metric">
                    <span class="label">Successful Augmentations:</span>
                    <span class="value">{successful_augs} ({success_pct:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Failed Augmentations:</span>
                    <span class="value">{failed_augs} ({failed_pct:.1f}%)</span>
                </div>
"""
        
        # Augmentation type breakdown if available
        aug_breakdown = augmentation_stats.get('augmentation_type_breakdown', {})
        if aug_breakdown:
            html_content += """
                <div style="margin-top: 15px;">
                    <strong>By Augmentation Type:</strong>
"""
            for aug_type, stats in aug_breakdown.items():
                success_rate = stats.get('success_rate', 0)
                count = stats.get('count', 0)
                html_content += f"""
                    <div class="metric">
                        <span class="label">{aug_type.replace('_', ' ').title()}:</span>
                        <span class="value">{count} items ({success_rate:.1f}% success)</span>
                    </div>
"""
            html_content += "</div>"
        
        html_content += """
            </div>
            
            <div class="stats-card">
                <h3>🚫 Non-Parseable Output Statistics</h3>
"""
        
        # Non-parseable statistics
        total_outputs = augmentation_stats.get('total_model_outputs', 0)
        unparseable_outputs = augmentation_stats.get('unparseable_outputs', 0)
        parsing_errors = augmentation_stats.get('parsing_error_breakdown', {})
        
        # Calculate percentages safely
        unparseable_pct = (unparseable_outputs/total_outputs*100) if total_outputs > 0 else 0.0
        parsed_outputs = total_outputs - unparseable_outputs
        parsed_pct = (parsed_outputs/total_outputs*100) if total_outputs > 0 else 0.0
        
        html_content += f"""
                <div class="metric">
                    <span class="label">Total Model Outputs:</span>
                    <span class="value">{total_outputs}</span>
                </div>
                <div class="metric">
                    <span class="label">Non-Parseable Outputs:</span>
                    <span class="value">{unparseable_outputs} ({unparseable_pct:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Successfully Parsed:</span>
                    <span class="value">{parsed_outputs} ({parsed_pct:.1f}%)</span>
                </div>
"""
        
        # Parsing error breakdown
        if parsing_errors:
            html_content += """
                <div style="margin-top: 15px;">
                    <strong>Parsing Error Types:</strong>
"""
            for error_type, count in parsing_errors.items():
                percentage = count / total_outputs * 100 if total_outputs > 0 else 0
                html_content += f"""
                    <div class="metric">
                        <span class="label">{error_type.replace('_', ' ').title()}:</span>
                        <span class="value">{count} ({percentage:.1f}%)</span>
                    </div>
"""
            html_content += "</div>"
        
        html_content += """
            </div>
        </div>
"""
    
    # Add filtering statistics if available
    filtering_stats = augmentation_stats.get("filtering_stats", {}) if augmentation_stats else {}
    if filtering_stats and filtering_stats.get('total_filtering_calls', 0) > 0:
        html_content += f"""
        <div id="filtering-stats" class="stats-grid">
            <div class="stats-card">
                <h3>🔍 Confidence Filtering Statistics</h3>
                <div style="margin-bottom: 15px; padding: 10px; background: rgba(255,255,255,0.1); border-radius: 5px; font-size: 0.9em;">
                    <strong>📊 Note:</strong> "Correct" metrics vary by context:
                    <ul style="margin: 5px 0; padding-left: 20px;">
                        <li><strong>Vote count colors:</strong> Based on quality of the top-voted prediction</li>
                        <li><strong>Remaining tasks:</strong> Based on top-voted prediction accuracy</li>
                        <li><strong>Filtered tasks:</strong> Based on pass@all (any prediction matches solution)</li>
                        <li><strong>Z-score optimization:</strong> Based on top-voted prediction accuracy</li>
                    </ul>
                    This mixed approach ensures filtering decisions focus on the most likely predictions while maintaining comprehensive coverage for filtered task analysis.
                </div>
"""
        
        # Overall filtering stats
        total_calls = filtering_stats.get('total_filtering_calls', 0)
        total_filtered = filtering_stats.get('total_tasks_filtered', 0)
        total_correct_filtered = filtering_stats.get('total_correct_filtered', 0)
        total_remaining = filtering_stats.get('total_remaining_tasks', 0)
        total_correct_remaining = filtering_stats.get('total_correct_remaining', 0)
        
        # Calculate percentages safely
        filtered_accuracy = (total_correct_filtered/total_filtered*100) if total_filtered > 0 else 0.0
        remaining_accuracy = (total_correct_remaining/total_remaining*100) if total_remaining > 0 else 0.0
        
        html_content += f"""
                <div class="metric">
                    <span class="label">Total Filtering Calls:</span>
                    <span class="value">{total_calls}</span>
                </div>
                <div class="metric">
                    <span class="label">Tasks Filtered (Correct):</span>
                    <span class="value">{total_correct_filtered}/{total_filtered} ({filtered_accuracy:.1f}%)</span>
                </div>
                <div class="metric">
                    <span class="label">Tasks Remaining (Correct):</span>
                    <span class="value">{total_correct_remaining}/{total_remaining} ({remaining_accuracy:.1f}%)</span>
                </div>
"""
        
        # Filtering history if available
        filtering_history = filtering_stats.get('filtering_history', [])
        if filtering_history:
            html_content += """
                <div style="margin-top: 15px;">
                    <strong>Filtering History:</strong>
                    <div style="max-height: 400px; overflow-y: auto; margin-top: 10px;">
"""
            for entry in filtering_history:
                model = entry.get('model', 'Unknown')
                run = entry.get('run', 0)
                stage = entry.get('stage', 'Unknown')
                filtered_correct = entry.get('filtered_correct', 0)
                filtered_total = entry.get('filtered_total', 0)
                remaining_correct = entry.get('remaining_correct', 0)
                remaining_total = entry.get('remaining_total', 0)
                current_threshold = entry.get('current_threshold', 0)
                optimal_threshold = entry.get('optimal_threshold', None)
                
                filtered_acc = (filtered_correct/filtered_total*100) if filtered_total > 0 else 0.0
                remaining_acc = (remaining_correct/remaining_total*100) if remaining_total > 0 else 0.0
                
                # Enhanced threshold explanation for 100% correct filtering
                if optimal_threshold is not None:
                    if filtered_total > 0 and filtered_correct == filtered_total:
                        threshold_info = f"(optimal: {optimal_threshold:.1f} - 100% CORRECT filtering achieved!)"
                    else:
                        threshold_info = f"(optimal: {optimal_threshold:.1f} - finds 100% correct threshold)"
                else:
                    threshold_info = "(optimal: not determined)"
                
                html_content += f"""
                        <div style="font-size: 0.9em; padding: 8px; border-left: 3px solid #4CAF50; margin: 5px 0; background: #f8f9fa;">
                            <strong>{model} Run {run}</strong> ({stage})<br>
                            Filtered: {filtered_correct}/{filtered_total} correct ({filtered_acc:.1f}%) | 
                            Remaining: {remaining_correct}/{remaining_total} correct ({remaining_acc:.1f}%)<br>
                            Threshold: {current_threshold:.1f} {threshold_info}
"""
                
                # Add vote count information if available with enhanced formatting
                vote_counts = entry.get('vote_counts', {})
                if vote_counts:
                    html_content += f"""
                            <div style="margin-top: 8px; font-size: 0.85em;">
                                <strong>Vote Counts (sorted high→low):</strong><br>
"""
                    
                    # HTML color codes for pixel-based quality (matching console colors)
                    html_colors = {
                        'correct': '#00ff00',    # Bright green - perfect
                        '1-off': '#00ffff',      # Cyan - 1 pixel off
                        '2-off': '#5555ff',      # Blue - 2 pixels off
                        '3-off': '#ffff00',      # Yellow - 3 pixels off
                        'few-off': '#ff00ff',    # Magenta - 4-10 pixels off
                        'many-off': '#ff5555',   # Red - many pixels off
                        'invalid': '#888888',    # Dark gray - invalid
                        'unknown': '#bbbbbb'     # Light gray - unknown
                    }
                    
                    # Helper function to format vote counts with quality-based color coding
                    def format_vote_counts(counts_data, label, color):
                        if not counts_data:
                            return f'<span style="color: {color};">{label}:</span> None'
                        
                        # Map label to detailed data key
                        detailed_key = {
                            'All': 'all_detailed',
                            'Filtered': 'filtered_detailed', 
                            'Non-filtered': 'non_filtered_detailed'
                        }.get(label, 'all_detailed')
                        detailed_data = vote_counts.get(detailed_key, [])
                        formatted_items = []
                        
                        for i, count in enumerate(counts_data):
                            if i < len(detailed_data):
                                detail = detailed_data[i]
                                task_key = detail.get('task_key', f'task_{i}')
                                z_score = detail.get('z_score', 0.0)
                                
                                # Get quality from the detail data if available
                                quality = detail.get('quality', 'unknown')
                                item_color = html_colors.get(quality, html_colors['unknown'])
                                
                                # Create tooltip with quality information
                                pixel_diff = detail.get('pixel_diff', 0)
                                tooltip = f"Task: {task_key} | Quality: {quality} | Pixel diff: {pixel_diff} | Z-score: {z_score:.2f} | Click to jump to visualization"
                                
                                formatted_items.append(
                                    f'<span style="color: {item_color}; cursor: pointer; text-decoration: underline;" '
                                    f'title="{tooltip}" '
                                    f'onclick="scrollToTask(\'{task_key}\')">{count}</span>'
                                )
                            else:
                                # Fallback for items without detailed data
                                formatted_items.append(f'<span style="color: #666;">{count}</span>')
                        
                        return f'<span style="color: {color};">{label}:</span> [{", ".join(formatted_items)}]'
                    
                    # Format each category
                    all_formatted = format_vote_counts(vote_counts.get('all', []), 'All', '#666')
                    filtered_formatted = format_vote_counts(vote_counts.get('filtered', []), 'Filtered', '#d32f2f')
                    non_filtered_formatted = format_vote_counts(vote_counts.get('non_filtered', []), 'Non-filtered', '#388e3c')
                    
                    html_content += f"""
                                {all_formatted}<br>
                                {filtered_formatted}<br>
                                {non_filtered_formatted}<br>
                                <div style="margin-top: 8px; font-size: 0.8em; color: #666;">
                                    <strong>Color Legend:</strong>
                                    <span style="color: #00ff00;">■ Correct</span> |
                                    <span style="color: #00ffff;">■ 1-off</span> |
                                    <span style="color: #5555ff;">■ 2-off</span> |
                                    <span style="color: #ffff00;">■ 3-off</span> |
                                    <span style="color: #ff00ff;">■ Few-off</span> |
                                    <span style="color: #ff5555;">■ Many-off</span> |
                                    <span style="color: #888888;">■ Invalid</span> |
                                    <span style="color: #bbbbbb;">■ Unknown</span>
                                </div>
                            </div>
"""
                
                html_content += """
                        </div>
"""
            html_content += """
                    </div>
                </div>
"""
        
        html_content += """
            </div>
        </div>
"""

    # Add position statistics if available  
    if position_stats:
        html_content += f"""
        <div id="position-stats" class="stats-grid">
            <div class="stats-card position-stats">
                <h3>📈 Accuracy by Test Item Position</h3>
"""
        for pos_key in sorted(position_stats.keys(), key=lambda x: int(x.split('_')[1])):
            pos_data = position_stats[pos_key]
            pos_num = pos_key.split('_')[1]
            html_content += f"""
                <div class="metric">
                    <span class="label">Position {pos_num} ({pos_data['count']} items):</span>
                    <span class="value">Top-1: {pos_data['top1_accuracy']:.3f} ({int(pos_data['top1_accuracy'] * pos_data['count'])}/{pos_data['count']}) | Top-2: {pos_data['top2_accuracy']:.3f} ({int(pos_data['top2_accuracy'] * pos_data['count'])}/{pos_data['count']})</span>
                </div>
"""
        html_content += """
            </div>
        </div>
"""

    # Add task details section
    html_content += f"""
        <div class="summary-section">
            <h2 id="task-details">🎨 Top {min(top_n, len(sorted_tasks))} Tasks (Attempted First, Then By Pixel Accuracy)</h2>
            <p>Click on any image to view it in full size. Tasks are sorted by attempted status first (attempted tasks shown first), then by pixel accuracy (highest first).</p>
        </div>
        
        <div class="task-grid">
"""
    
    # Add individual task cards
    for i, task_result in enumerate(sorted_tasks[:top_n]):
        task_id = task_result["task_id"]
        pixel_acc = task_result["pixel_accuracy_top2"]
        pixel_acc_top1 = task_result["pixel_accuracy_top1"]
        top1_score = task_result["top1_score"]
        top2_score = task_result["top2_score"]
        attempted = task_result["attempted"]
        
        # Determine score class for styling
        if top2_score >= 0.8:
            score_class = "score-high"
        elif top2_score >= 0.4:
            score_class = "score-medium"
        else:
            score_class = "score-low"
        
        # Get image path
        image_filename = f"rank_{i+1}_task_{task_id}.png"
        image_path = os.path.join(plot_output_dir, image_filename)
        
        # Check if image exists
        image_exists = os.path.exists(image_path)
        
        attempted_class = "attempted" if attempted else "not-attempted"
        
        html_content += f"""
            <div class="task-card" id="task-{task_id}">
                <div class="task-header {attempted_class}">
                    Rank {i+1}: {task_id}
                    <span style="float: right;">{'✓ Attempted' if attempted else '✗ Not Attempted'}</span>
                </div>
                <div class="task-stats">
                    <div class="stat">
                        <span class="label">Pixel Accuracy (Top-2):</span>
                        <span class="value {score_class}">{pixel_acc:.3f}</span>
                    </div>
                    <div class="stat">
                        <span class="label">Pixel Accuracy (Top-1):</span>
                        <span class="value">{pixel_acc_top1:.3f}</span>
                    </div>
                    <div class="stat">
                        <span class="label">Top-1 Score:</span>
                        <span class="value">{top1_score:.3f}</span>
                    </div>
                    <div class="stat">
                        <span class="label">Top-2 Score:</span>
                        <span class="value {score_class}">{top2_score:.3f}</span>
                    </div>
                </div>"""
        
        # Add vote count visualization if vote metadata is available
        if vote_metadata:
            # Helper function to determine prediction quality
            def get_prediction_quality(grid, correct_grid):
                if not grid or not correct_grid:
                    return "invalid"
                
                try:
                    if grid == correct_grid:
                        return "correct"
                    
                    # Calculate pixel differences for quality classification
                    pixel_accuracy = rowwise_pixel_accuracy(grid, correct_grid)
                    if pixel_accuracy >= 0.95:
                        return "one-off"
                    elif pixel_accuracy >= 0.85:
                        return "two-off"
                    elif pixel_accuracy >= 0.5:
                        return "few-off"
                    else:
                        return "many-off"
                except:
                    return "invalid"
            
            # Collect vote data for all test items in this task
            task_vote_data = []
            for test_idx in range(10):  # Check up to 10 test items
                task_key = f"{task_id}_{test_idx}"
                if task_key in vote_metadata:
                    task_vote_data.append((test_idx, vote_metadata[task_key]))
            
            if task_vote_data:
                html_content += f"""
                <div class="vote-counts">
                    <h4>🗳️ Prediction Vote Counts</h4>
                    <div class="vote-count-summary">"""
                
                # Generate vote count badges for each test item
                for test_idx, vote_data in task_vote_data:
                    unique_grids = vote_data.get('all_unique_grids', [])
                    vote_counts = vote_data.get('vote_counts', {})
                    total_predictions = vote_data.get('total_predictions', 0)
                    
                    if unique_grids and vote_counts:
                        # Get the top prediction and its vote count
                        sorted_grids = sorted(unique_grids, key=lambda g: vote_counts.get(str(g), 0), reverse=True)
                        top_grid = sorted_grids[0] if sorted_grids else None
                        top_votes = vote_counts.get(str(top_grid), 0) if top_grid else 0
                        
                        # Determine quality class based on correct answer
                        quality_class = "many-off"  # Default
                        if task_id in solutions_data and test_idx < len(solutions_data[task_id]):
                            correct_grid = solutions_data[task_id][test_idx]
                            quality_class = get_prediction_quality(top_grid, correct_grid)
                        
                        html_content += f"""
                        <span class="vote-badge {quality_class}" 
                              title="Test item {test_idx}: {len(unique_grids)} unique predictions, top has {top_votes} votes, quality: {quality_class}">
                            Item {test_idx}: {top_votes}/{total_predictions}
                        </span>"""
                
                html_content += f"""
                    </div>
                    <div style="margin-top: 8px; font-size: 0.8em; color: #666;">
                        <strong>Quality Legend:</strong>
                        <span class="vote-badge correct" style="font-size: 0.7em;">Correct</span>
                        <span class="vote-badge one-off" style="font-size: 0.7em;">1-off</span>
                        <span class="vote-badge two-off" style="font-size: 0.7em;">2-off</span>
                        <span class="vote-badge few-off" style="font-size: 0.7em;">Few-off</span>
                        <span class="vote-badge many-off" style="font-size: 0.7em;">Many-off</span>
                        <span class="vote-badge invalid" style="font-size: 0.7em;">Invalid</span>
                    </div>
                    <button class="vote-expand-btn" id="vote-expand-btn-{task_id}" 
                            onclick="toggleVoteDetails('{task_id}')">
                        Show All Predictions
                    </button>
                    <div class="vote-details" id="vote-details-{task_id}">
                        <h5>Detailed Prediction Analysis</h5>
                        <div class="prediction-grid">"""
                
                # Generate detailed prediction views
                for test_idx, vote_data in task_vote_data:
                    unique_grids = vote_data.get('all_unique_grids', [])
                    vote_counts = vote_data.get('vote_counts', {})
                    
                    if unique_grids and vote_counts:
                        # Get correct answer for this test item
                        correct_grid = None
                        if task_id in solutions_data and test_idx < len(solutions_data[task_id]):
                            correct_grid = solutions_data[task_id][test_idx]
                        
                        # Sort by vote count (descending)
                        sorted_grids = sorted(unique_grids, key=lambda g: vote_counts.get(str(g), 0), reverse=True)
                        
                        for rank, grid in enumerate(sorted_grids[:5]):  # Show top 5 predictions
                            votes = vote_counts.get(str(grid), 0)
                            
                            # Determine quality for this specific prediction
                            quality = get_prediction_quality(grid, correct_grid) if correct_grid else "unknown"
                            
                            # Format grid for display with error indicators
                            grid_display = ""
                            if isinstance(grid, list) and len(grid) > 0:
                                for i, row in enumerate(grid[:8]):  # Show up to 8 rows
                                    if isinstance(row, list):
                                        row_display = ""
                                        for j, cell in enumerate(row[:12]):  # Show up to 12 columns
                                            # Check if this cell is incorrect
                                            is_error = (correct_grid and 
                                                      i < len(correct_grid) and 
                                                      j < len(correct_grid[i]) and 
                                                      correct_grid[i][j] != cell)
                                            
                                            if is_error:
                                                row_display += f'<span style="background: #ffebee; color: #c62828; font-weight: bold; padding: 1px 2px;">{cell}</span>'
                                            else:
                                                row_display += str(cell)
                                            
                                            if j < len(row) - 1 and j < 11:
                                                row_display += " "
                                        
                                        grid_display += row_display
                                        if i < len(grid) - 1 and i < 7:
                                            grid_display += "<br>"
                                
                                if len(grid) > 8:
                                    grid_display += "<br>..."
                            else:
                                grid_display = str(grid)[:200] + ('...' if len(str(grid)) > 200 else '')
                            
                            html_content += f"""
                            <div class="prediction-item">
                                <div class="prediction-header">
                                    <span>Item {test_idx} - Rank {rank + 1} ({quality})</span>
                                    <span class="prediction-votes">{votes} votes</span>
                                </div>
                                <div class="prediction-grid-display">
                                    {grid_display}
                                </div>
                            </div>"""
                
                html_content += """
                        </div>
                    </div>
                </div>"""
        
        html_content += """
                <div class="task-image">
"""
        
        if image_exists:
            # Use relative path for the HTML
            relative_image_path = image_filename
            html_content += f"""
                    <a href="{relative_image_path}" target="_blank">
                        <img src="{relative_image_path}" alt="Task {task_id} visualization" 
                             title="Click to view full size">
                    </a>
                    <p style="margin-top: 10px; font-size: 0.9em; color: #666;">
                        Click image to view full size
                    </p>
"""
        else:
            html_content += f"""
                    <p style="color: #e74c3c; font-style: italic;">
                        ⚠️ Visualization not available for this task
                    </p>
"""
        
        html_content += """
                </div>
            </div>
"""
    
    # Close the HTML
    html_content += f"""
        </div>
        
        <div class="footer">
            <p>
                <strong>{config.RUN_TITLE}</strong><br>
                <em>ARC Prize 2025 Solution</em><br>
                Data Path: {data_path}<br>
                Submission Path: {submission_path}<br>
                Plot Directory: {os.path.abspath(plot_output_dir)}
            </p>
        </div>
    </div>
</body>
</html>
"""
    
    # Save HTML file
    html_filename = "scoring_report.html"
    html_path = os.path.join(plot_output_dir, html_filename)
    
    try:
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"\n📄 HTML report generated: {os.path.abspath(html_path)}")
        
        # Generate leaderboard if run logs are available
        try:
            from .config import get_all_run_logs
            run_logs = get_all_run_logs()
            if run_logs:
                generate_leaderboard_html(run_logs, plot_output_dir)
            else:
                print("📊 No run logs found for leaderboard generation")
        except Exception as e:
            print(f"⚠️ Failed to generate leaderboard: {e}")
        
        return html_path
    except Exception as e:
        print(f"\n⚠️ Failed to generate HTML report: {e}")
        return None