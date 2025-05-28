#!/usr/bin/env python3
"""
Test script to verify all modules can be imported correctly
"""

import sys
from pathlib import Path

# Get the project root directory (parent of 'src/')
project_root_path = Path(__file__).resolve().parent.parent.parent
if str(project_root_path) not in sys.path:
    sys.path.insert(0, str(project_root_path))

print("Testing module imports...")

try:
    from src.modules import config
    print("✓ config module imported successfully")
    print(f"  - TEST_MODE: {config.TEST_MODE}")
    print(f"  - MODEL_PATHS: {config.MODEL_PATHS}")
except Exception as e:
    print(f"✗ Failed to import config: {e}")

try:
    from src.modules import grid_utils
    print("✓ grid_utils module imported successfully")
    test_grid = [[1, 2], [3, 4]]
    print(f"  - is_grid([[1,2],[3,4]]): {grid_utils.is_grid(test_grid)}")
except Exception as e:
    print(f"✗ Failed to import grid_utils: {e}")

try:
    from src.modules import data_loader
    print("✓ data_loader module imported successfully")
except Exception as e:
    print(f"✗ Failed to import data_loader: {e}")

try:
    from src.modules import dataset_generator
    print("✓ dataset_generator module imported successfully")
except Exception as e:
    print(f"✗ Failed to import dataset_generator: {e}")

try:
    from src.modules import transformations
    print("✓ transformations module imported successfully")
    print(f"  - Available geometric functions: {list(transformations.GEOM_FUNCTIONS.keys())}")
except Exception as e:
    print(f"✗ Failed to import transformations: {e}")

try:
    from src.modules import distributed_executor
    print("✓ distributed_executor module imported successfully")
except Exception as e:
    print(f"✗ Failed to import distributed_executor: {e}")

try:
    from src.modules import submission_handler
    print("✓ submission_handler module imported successfully")
except Exception as e:
    print(f"✗ Failed to import submission_handler: {e}")

try:
    from src.modules import confidence_filter
    print("✓ confidence_filter module imported successfully")
except Exception as e:
    print(f"✗ Failed to import confidence_filter: {e}")

try:
    from src.modules import worker_scripts
    print("✓ worker_scripts module imported successfully")
except Exception as e:
    print(f"✗ Failed to import worker_scripts: {e}")

try:
    from src.modules import utils
    print("✓ utils module imported successfully")
except Exception as e:
    print(f"✗ Failed to import utils: {e}")

print("\nAll module imports tested!")
print("\nTesting main.py import...")

try:
    # Test importing main module
    from src import main
    print("✓ main module imported successfully")
    print(f"  - main function available: {hasattr(main, 'main')}")
except Exception as e:
    print(f"✗ Failed to import main: {e}")

print("\nModule testing completed!")