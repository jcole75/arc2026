#!/usr/bin/env python3
"""
Test script to verify all modules can be imported correctly
"""

import sys
from pathlib import Path

# Add modules directory to path
modules_path = Path(__file__).parent / "modules"
if str(modules_path) not in sys.path:
    sys.path.append(str(modules_path))

print("Testing module imports...")

try:
    import config
    print("✓ config module imported successfully")
    print(f"  - TEST_MODE: {config.TEST_MODE}")
    print(f"  - MODEL_PATHS: {config.MODEL_PATHS}")
except Exception as e:
    print(f"✗ Failed to import config: {e}")

try:
    import grid_utils
    print("✓ grid_utils module imported successfully")
    test_grid = [[1, 2], [3, 4]]
    print(f"  - is_grid([[1,2],[3,4]]): {grid_utils.is_grid(test_grid)}")
except Exception as e:
    print(f"✗ Failed to import grid_utils: {e}")

try:
    import data_loader
    print("✓ data_loader module imported successfully")
except Exception as e:
    print(f"✗ Failed to import data_loader: {e}")

try:
    import dataset_generator
    print("✓ dataset_generator module imported successfully")
except Exception as e:
    print(f"✗ Failed to import dataset_generator: {e}")

try:
    import transformations
    print("✓ transformations module imported successfully")
    print(f"  - Available geometric functions: {list(transformations.GEOM_FUNCTIONS.keys())}")
except Exception as e:
    print(f"✗ Failed to import transformations: {e}")

try:
    import distributed_executor
    print("✓ distributed_executor module imported successfully")
except Exception as e:
    print(f"✗ Failed to import distributed_executor: {e}")

try:
    import submission_handler
    print("✓ submission_handler module imported successfully")
except Exception as e:
    print(f"✗ Failed to import submission_handler: {e}")

try:
    import confidence_filter
    print("✓ confidence_filter module imported successfully")
except Exception as e:
    print(f"✗ Failed to import confidence_filter: {e}")

try:
    import worker_scripts
    print("✓ worker_scripts module imported successfully")
except Exception as e:
    print(f"✗ Failed to import worker_scripts: {e}")

try:
    import utils
    print("✓ utils module imported successfully")
except Exception as e:
    print(f"✗ Failed to import utils: {e}")

print("\nAll module imports tested!")
print("\nTesting main.py import...")

try:
    # Test importing main module
    import main
    print("✓ main module imported successfully")
    print(f"  - main function available: {hasattr(main, 'main')}")
except Exception as e:
    print(f"✗ Failed to import main: {e}")

print("\nModule testing completed!")