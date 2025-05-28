#!/usr/bin/env python3
"""
Test script to verify local execution works with config.py
"""

import sys
from pathlib import Path

# Add modules directory to path (simulating local development)
modules_path = Path(__file__).parent / "modules"
if str(modules_path) not in sys.path:
    sys.path.append(str(modules_path))

print("🧪 Testing Local Execution")
print("=" * 50)

try:
    # Test config loading
    print("1. Testing config module...")
    import config
    print(f"   ✓ Config loaded")
    print(f"   - TEST_MODE: {config.TEST_MODE}")
    print(f"   - Environment detection: {'Kaggle' if hasattr(config, 'is_kaggle') else 'Local'}")
    
    # Test main import
    print("2. Testing main module import...")
    import main
    print(f"   ✓ Main module imported")
    print(f"   - Has main function: {hasattr(main, 'main')}")
    
    # Test other modules
    print("3. Testing other modules...")
    import grid_utils
    import data_loader
    print(f"   ✓ Core modules imported successfully")
    
    print("\n✅ Local execution test passed!")
    print("💡 You can run 'python3 main.py' for full local execution")
    
except Exception as e:
    print(f"❌ Local execution test failed: {e}")
    import traceback
    traceback.print_exc()

print("\nLocal test completed!")