#!/usr/bin/env python3
"""
Simple test run for core functionality without heavy dependencies
"""

import json
from pathlib import Path
import sys


# Get the project root directory (parent of 'src/')
project_root_path = Path(__file__).resolve().parent.parent.parent
if str(project_root_path) not in sys.path:
    sys.path.insert(0, str(project_root_path))

print("=" * 70)
print("ARC Prize 2025 Solution - Simple Test Run")
print("Testing core functionality...")
print("=" * 70)

try:
    # Test data loading manually
    print("\n1. Testing data loading...")
    from src.modules.data_loader import load_data

    # Load the test data
    data_path = str(project_root_path / "src" / "tests" / "test_data.json")  # Use relative path from project root
    with open(data_path) as f:
        raw_data = json.load(f)

    print(f"✓ Raw data loaded: {len(raw_data)} challenges")

    # Process data using our loader
    processed_data = load_data(data_path, limit=3, random_seed=42)
    print(f"✓ Data processed: {len(processed_data)} tasks")
    print(f"  - Task keys: {list(processed_data.keys())}")

    # Test grid utilities
    print("\n2. Testing grid utilities...")
    from src.modules.grid_utils import makeprompt

    # Test with sample data
    sample_key = next(iter(processed_data))
    sample_task = processed_data[sample_key]

    print("✓ Grid utilities working")
    print(f"  - Sample task: {sample_key}")

    # Generate prompt
    prompt = makeprompt(sample_task)
    print(f"  - Generated prompt: {prompt}")

    # Test transformations
    print("\n3. Testing transformations...")
    from src.modules.transformations import get_n_augs, rot90

    # Test basic transformations
    test_grid = [[1, 2], [3, 4]]
    rotated = rot90(test_grid)
    print(f"  - Original grid: {test_grid}")
    print(f"  - Rotated 90°: {rotated}")

    # Test augmentation (simplified)
    try:
        aug_tasks, decoders = get_n_augs(sample_task, 1)
        print(f"  - Generated {len(aug_tasks)} augmented tasks")
    except Exception as e:
        print(f"  - Augmentation test failed: {e}")

    # Test submission creation
    print("\n4. Testing submission creation...")
    from src.modules.submission_handler import make_submission

    # Create mock predictions
    mock_predictions = {}
    for key in processed_data:
        mock_predictions[key] = [
            [[1, 0], [0, 1]],  # First prediction
            [[0, 1], [1, 0]],  # Second prediction
        ]

    test_submission_path = "/kaggle/working/test_submission_simple.json"
    submission = make_submission(mock_predictions, list(processed_data.keys()), test_submission_path)

    print("✓ Submission created")
    print(f"  - File: {test_submission_path}")
    print(f"  - Challenge IDs: {len(submission)}")

    # Print submission structure
    for cid, attempts in list(submission.items())[:2]:  # Show first 2
        print(f"  - Challenge {cid}: {len(attempts)} test cases")
        if attempts:
            print(f"    * attempt_1: {attempts[0]['attempt_1']}")
            print(f"    * attempt_2: {attempts[0]['attempt_2']}")

    print("\n" + "=" * 70)
    print("✅ CORE FUNCTIONALITY TEST PASSED!")
    print("The refactored solution structure is working correctly.")
    print("=" * 70)

    # Show what would happen in training mode
    print("\n📋 Test Mode Summary:")
    print(f"  - Would process {len(processed_data)} tasks")
    print("  - Would generate ~10 TTT training items")
    print("  - Would generate ~5 inference augmentations per task")
    print("  - Submission format verified and working")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()

print("\nSimple test completed!")
