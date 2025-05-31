#!/usr/bin/env python3
"""
Test run script for ARC Prize 2025 solution
Tests the data processing pipeline without requiring ML models
"""

import sys
import os
from pathlib import Path

# Get the project root directory (parent of 'src/')
project_root_path = Path(__file__).resolve().parent.parent.parent
if str(project_root_path) not in sys.path:
    sys.path.insert(0, str(project_root_path))

print("="*70)
print("ARC Prize 2025 Solution - Test Run")
print("Testing data processing pipeline...")
print("="*70)

try:
    # Test configuration loading
    print("\n1. Testing configuration loading...")
    from src.modules.config import APP_CONFIG
    print(f"✓ Configuration loaded successfully")
    print(f"  - TEST_MODE: {APP_CONFIG.get('TEST_MODE', False)}")
    print(f"  - DATA_PATH: {APP_CONFIG.get('DATA_PATH', 'src/tests/test_data.json')}") # Default from config.py for local
    print(f"  - TEST_MODE_NUM_TASKS: {APP_CONFIG.get('TEST_MODE_NUM_TASKS', 3)}")
    print(f"  - TEST_MODE_TTT_ITEMS: {APP_CONFIG.get('TEST_MODE_TTT_ITEMS', 10)}")
    
    # Test data loading
    print("\n2. Testing data loading...")
    from src.modules.data_loader import load_data
    
    # Define here for clarity or use .get directly in function calls
    data_path_val = APP_CONFIG.get('DATA_PATH', 'src/tests/test_data.json')
    test_mode_num_tasks_val = APP_CONFIG.get('TEST_MODE_NUM_TASKS', 3)
    all_task_data = load_data(data_path_val, limit=test_mode_num_tasks_val)
    print(f"✓ Data loaded successfully")
    print(f"  - Number of tasks loaded: {len(all_task_data)}")
    print(f"  - Task keys: {list(all_task_data.keys())}")
    
    # Test a sample task
    if all_task_data:
        sample_key = list(all_task_data.keys())[0]
        sample_task = all_task_data[sample_key]
        print(f"  - Sample task '{sample_key}':")
        print(f"    * Train examples: {len(sample_task.get('train', []))}")
        print(f"    * Test examples: {len(sample_task.get('test', []))}")
    
    # Test grid utilities
    print("\n3. Testing grid utilities...")
    from src.modules.grid_utils import is_grid, grid_to_string, makeprompt
    
    test_grid = [[1, 2], [3, 4]]
    print(f"✓ Grid utilities working")
    print(f"  - is_grid([[1,2],[3,4]]): {is_grid(test_grid)}")
    print(f"  - grid_to_string([[1,2],[3,4]]): '{grid_to_string(test_grid)}'")
    
    # Test prompt generation with sample task
    if all_task_data:
        sample_task = all_task_data[sample_key]
        prompt = makeprompt(sample_task)
        print(f"  - Sample prompt length: {len(prompt)} characters")
        print(f"  - Sample prompt preview: {prompt[:100]}...")
    
    # Test transformations
    print("\n4. Testing transformations...")
    from src.modules.transformations import get_n_augs, GEOM_FUNCTIONS
    
    print(f"✓ Transformations loaded")
    print(f"  - Available geometric functions: {len(GEOM_FUNCTIONS)}")
    print(f"  - Function names: {list(GEOM_FUNCTIONS.keys())}")
    
    # Test augmentation generation
    if all_task_data:
        sample_task = all_task_data[sample_key]
        aug_tasks, aug_decoders = get_n_augs(sample_task, 2)
        print(f"  - Generated {len(aug_tasks)} augmented tasks")
        print(f"  - Generated {len(aug_decoders)} decoders")
    
    # Test dataset generation
    print("\n5. Testing dataset generation...")
    from src.modules.dataset_generator import make_datasets, prep_ttt_dataset
    
    print(f"✓ Dataset generator loaded")
    
    # Generate small test datasets
    test_mode_ttt_items_val = APP_CONFIG.get('TEST_MODE_TTT_ITEMS', 10)
    test_mode_inference_items_val = APP_CONFIG.get('TEST_MODE_INFERENCE_ITEMS', 5)
    ttt_items, inference_data = make_datasets(
        all_task_data, 
        list(all_task_data.keys()), 
        target_ttt=test_mode_ttt_items_val,
        target_inference=test_mode_inference_items_val
    )
    
    print(f"  - TTT items generated: {len(ttt_items)}")
    print(f"  - Inference data keys: {len(inference_data)}")
    
    if ttt_items:
        print(f"  - Sample TTT item prompt length: {len(ttt_items[0][0])}")
        print(f"  - Sample TTT item target length: {len(ttt_items[0][1])}")
    
    # Test submission handler
    print("\n6. Testing submission handler...")
    from src.modules.submission_handler import make_submission
    
    # Create mock predictions for testing
    mock_predictions = {}
    for key in all_task_data.keys():
        mock_predictions[key] = [[[1, 0], [0, 1]], [[0, 1], [1, 0]]]  # Mock grid predictions
    
    submission_path = "/kaggle/working/test_submission.json"
    submission = make_submission(mock_predictions, list(all_task_data.keys()), submission_path)
    print(f"✓ Submission handler working")
    print(f"  - Submission file created: {submission_path}")
    print(f"  - Challenge IDs in submission: {len(submission)}")
    
    # Test confidence filter
    print("\n7. Testing confidence filter...")
    from src.modules.confidence_filter import apply_confidence_filter
    
    # Mock model settings for testing
    mock_settings = {
        'z_score_filtering_threshold': 1.5,
        'min_votes_for_single_pred_filter': 2,
        'min_votes_for_ambiguous_filter': 3
    }
    
    remaining_keys = apply_confidence_filter(
        mock_predictions, 
        list(all_task_data.keys()), 
        mock_settings
    )
    print(f"✓ Confidence filter working")
    print(f"  - Remaining tasks after filtering: {len(remaining_keys)}")
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED!")
    print("Data processing pipeline is working correctly.")
    print("Ready for full execution with ML models.")
    print("="*70)
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Some dependencies may be missing in this environment.")
    
except Exception as e:
    print(f"❌ Error during testing: {e}")
    import traceback
    traceback.print_exc()
    
print("\nTest run completed.")