"""
Scoring module for ARC Prize 2025 solution.
Evaluates submission against ground truth solutions when available.
"""

import json
import os
from typing import List, Dict, Tuple, Optional
from pathlib import Path


def flatten(matrix: List[List[int]]) -> List[int]:
    """Flatten a 2D matrix into a 1D list."""
    return [item for row in matrix for item in row]


def rowwise_pixel_accuracy(pred: List[List[int]], true: List[List[int]]) -> float:
    """Calculate pixel accuracy on a row-by-row basis."""
    if len(pred) != len(true):
        return 0.0
    
    row_accuracies = []
    for p_row, t_row in zip(pred, true):
        if len(p_row) != len(t_row):
            row_accuracies.append(0.0)
        else:
            matches = sum(p == t for p, t in zip(p_row, t_row))
            row_accuracies.append(matches / len(t_row))
    
    return sum(row_accuracies) / len(row_accuracies) if row_accuracies else 0.0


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


def score_submission(submission_path: str, solutions_path: str, attempted_task_keys: List[str]) -> Dict:
    """
    Score a submission against ground truth solutions.
    
    Args:
        submission_path: Path to submission.json file
        solutions_path: Path to solutions.json file
        attempted_task_keys: List of task keys that were attempted in this run
        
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
        # Handle both regular task IDs and split task IDs (e.g., "task_123_0")
        if '_' in task_key and task_key.rsplit('_', 1)[-1].isdigit():
            base_task = task_key.rsplit('_', 1)[0]
        else:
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
                "pixel_accuracy_top1": 0.0,
                "pixel_accuracy_top2": 0.0,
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
                "pixel_accuracy_top1": 0.0,
                "pixel_accuracy_top2": 0.0,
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
        top1_score = 0.0
        top2_score = 0.0
        top1_pixel_acc = []
        top2_pixel_acc = []

        for idx, (pred, correct_output) in enumerate(zip(predictions, correct_outputs)):
            attempt_1 = pred.get("attempt_1", [])
            attempt_2 = pred.get("attempt_2", [])

            is_top1 = attempt_1 == correct_output
            is_top2 = is_top1 or attempt_2 == correct_output

            top1_score += weight if is_top1 else 0.0
            top2_score += weight if is_top2 else 0.0

            pixel_top1 = rowwise_pixel_accuracy(attempt_1, correct_output)
            pixel_top2 = max(pixel_top1, rowwise_pixel_accuracy(attempt_2, correct_output))

            top1_pixel_acc.append(pixel_top1)
            top2_pixel_acc.append(pixel_top2)

            # Track statistics by test item position
            if idx not in item_position_stats:
                item_position_stats[idx] = {
                    'top1_scores': [],
                    'top2_scores': [],
                    'pixel_top1': [],
                    'pixel_top2': []
                }
            
            item_position_stats[idx]['top1_scores'].append(float(is_top1))
            item_position_stats[idx]['top2_scores'].append(float(is_top2))
            item_position_stats[idx]['pixel_top1'].append(pixel_top1)
            item_position_stats[idx]['pixel_top2'].append(pixel_top2)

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
        
        task_results.append({
            "task_id": task_id,
            "top1_score": top1_score,
            "top2_score": top2_score,
            "pixel_accuracy_top1": sum(top1_pixel_acc) / len(top1_pixel_acc) if top1_pixel_acc else 0.0,
            "pixel_accuracy_top2": sum(top2_pixel_acc) / len(top2_pixel_acc) if top2_pixel_acc else 0.0,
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
        "attempted_pixel_accuracy_top1": sum([r['pixel_accuracy_top1'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        "attempted_pixel_accuracy_top2": sum([r['pixel_accuracy_top2'] for r in attempted_tasks]) / len(attempted_tasks) if attempted_tasks else 0.0,
        
        # Scores for all tasks (including non-attempted as 0)
        "overall_top1_score": sum([r['top1_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_top2_score": sum([r['top2_score'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_pixel_accuracy_top1": sum([r['pixel_accuracy_top1'] for r in task_results]) / len(task_results) if task_results else 0.0,
        "overall_pixel_accuracy_top2": sum([r['pixel_accuracy_top2'] for r in task_results]) / len(task_results) if task_results else 0.0,
    }
    
    # Calculate statistics by test item position
    position_stats = {}
    for pos, stats in item_position_stats.items():
        position_stats[f"position_{pos}"] = {
            "count": len(stats['top1_scores']),
            "top1_accuracy": sum(stats['top1_scores']) / len(stats['top1_scores']) if stats['top1_scores'] else 0.0,
            "top2_accuracy": sum(stats['top2_scores']) / len(stats['top2_scores']) if stats['top2_scores'] else 0.0,
            "pixel_accuracy_top1": sum(stats['pixel_top1']) / len(stats['pixel_top1']) if stats['pixel_top1'] else 0.0,
            "pixel_accuracy_top2": sum(stats['pixel_top2']) / len(stats['pixel_top2']) if stats['pixel_top2'] else 0.0,
        }

    return {
        "task_results": task_results,
        "item_results": item_results,
        "overall_stats": overall_stats,
        "position_stats": position_stats
    }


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
    print(f"  • Top-1 Accuracy: {stats['attempted_top1_score']:.3f} ({stats['attempted_top1_score']*100:.1f}%)")
    print(f"  • Top-2 Accuracy: {stats['attempted_top2_score']:.3f} ({stats['attempted_top2_score']*100:.1f}%)")
    print(f"  • Pixel Accuracy (Top-1): {stats['attempted_pixel_accuracy_top1']:.3f}")
    print(f"  • Pixel Accuracy (Top-2): {stats['attempted_pixel_accuracy_top2']:.3f}")
    
    print(f"\n🌍 Overall Accuracy (All Tasks):")
    print(f"  • Top-1 Accuracy: {stats['overall_top1_score']:.3f} ({stats['overall_top1_score']*100:.1f}%)")
    print(f"  • Top-2 Accuracy: {stats['overall_top2_score']:.3f} ({stats['overall_top2_score']*100:.1f}%)")
    print(f"  • Pixel Accuracy (Top-1): {stats['overall_pixel_accuracy_top1']:.3f}")
    print(f"  • Pixel Accuracy (Top-2): {stats['overall_pixel_accuracy_top2']:.3f}")
    
    if position_stats:
        print(f"\n📈 Accuracy by Test Item Position:")
        for pos_key in sorted(position_stats.keys(), key=lambda x: int(x.split('_')[1])):
            pos_data = position_stats[pos_key]
            pos_num = pos_key.split('_')[1]
            print(f"  • Position {pos_num} ({pos_data['count']} items):")
            print(f"    - Top-1: {pos_data['top1_accuracy']:.3f} ({pos_data['top1_accuracy']*100:.1f}%)")
            print(f"    - Top-2: {pos_data['top2_accuracy']:.3f} ({pos_data['top2_accuracy']*100:.1f}%)")


def score_if_solutions_available(submission_path: str, data_path: str, attempted_task_keys: List[str]):
    """
    Score the submission if solutions are available.
    
    Args:
        submission_path: Path to submission.json file
        data_path: Path to the challenges data file
        attempted_task_keys: List of task keys that were attempted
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
    
    scoring_results = score_submission(submission_path, solutions_path, attempted_task_keys)
    print_scoring_summary(scoring_results)
    
    return scoring_results