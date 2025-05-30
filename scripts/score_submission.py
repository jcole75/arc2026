#!/usr/bin/env python3
"""
Standalone script to score a submission.json file against solutions.
Usage: python score_submission.py submission.json [solutions.json]
"""

import sys
import json
import os
from pathlib import Path

# Add src to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from modules.scoring import score_submission, print_scoring_summary, get_solutions_path

def main():
    if len(sys.argv) < 2:
        print("Usage: python score_submission.py submission.json [solutions.json]")
        print("Example: python score_submission.py submission.json")
        print("Example: python score_submission.py submission.json solutions.json")
        sys.exit(1)
    
    submission_path = sys.argv[1]
    
    if not os.path.exists(submission_path):
        print(f"Error: Submission file not found: {submission_path}")
        sys.exit(1)
    
    # Determine solutions path
    if len(sys.argv) >= 3:
        solutions_path = sys.argv[2]
        if not os.path.exists(solutions_path):
            print(f"Error: Solutions file not found: {solutions_path}")
            sys.exit(1)
    else:
        # Try to auto-detect solutions file
        # Look for solutions file in common locations
        common_solutions_paths = [
            "/kaggle/input/arc-prize-2025/arc-agi_evaluation_solutions.json",
            "arc-agi_evaluation_solutions.json",
            "solutions.json",
            "src/tests/test_data.json"  # fallback for local testing
        ]
        
        solutions_path = None
        for path in common_solutions_paths:
            if os.path.exists(path):
                solutions_path = path
                break
        
        if not solutions_path:
            print("Error: No solutions file found. Please specify the path manually.")
            print("Tried looking for:")
            for path in common_solutions_paths:
                print(f"  - {path}")
            sys.exit(1)
    
    print(f"Scoring submission: {submission_path}")
    print(f"Using solutions: {solutions_path}")
    print()
    
    # Load submission to get attempted task keys
    try:
        with open(submission_path, 'r') as f:
            submission = json.load(f)
        attempted_keys = list(submission.keys())
    except Exception as e:
        print(f"Error reading submission file: {e}")
        sys.exit(1)
    
    # Score the submission
    try:
        results = score_submission(submission_path, solutions_path, attempted_keys)
        print_scoring_summary(results)
    except Exception as e:
        print(f"Error during scoring: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()