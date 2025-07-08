#!/usr/bin/env python3
"""
Test script to verify local execution works with config.py
"""

import sys
from pathlib import Path

# Get the project root directory (parent of 'src/')
project_root_path = Path(__file__).resolve().parent.parent.parent
if str(project_root_path) not in sys.path:
    sys.path.insert(0, str(project_root_path))

print("🧪 Testing Local Execution")
print("=" * 50)

try:
    # Test config loading
    print("1. Testing config module...")
    from src.modules import config
    print(f"   ✓ Config loaded")
    print(f"   - TEST_MODE: {config.TEST_MODE}")
    print(f"   - Environment detection: {'Kaggle' if hasattr(config, 'is_kaggle') else 'Local'}")
    
    # Test main import
    print("2. Testing main module import...")
    from src import main
    print(f"   ✓ Main module imported")
    print(f"   - Has main function: {hasattr(main, 'main')}")
    
    # Test other modules
    print("3. Testing other modules...")
    from src.modules import grid_utils
    from src.modules import data_loader
    print(f"   ✓ Core modules imported successfully")
    
    print("\n✅ Local execution test passed!")
    print("💡 You can run 'python -m src.main' for full local execution")
    
except Exception as e:
    print(f"❌ Local execution test failed: {e}")
    import traceback
    traceback.print_exc()

print("\nLocal test completed!")