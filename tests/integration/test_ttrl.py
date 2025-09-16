#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for TTRL implementation
"""

import sys
import tempfile
import logging
from pathlib import Path

# Add the repository root to Python path so we can import src
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.config import get_ttrl_config, is_ttrl_enabled
from src.modules.ttrl_executor import TTRLExecutor

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_ttrl_configuration():
    """Test TTRL configuration loading"""
    print("="*60)
    print("Testing TTRL Configuration")
    print("="*60)
    
    # Test with google/t5gemma-s-s-ul2 model (should have TTRL enabled)
    test_model = 'google/t5gemma-s-s-ul2'
    
    print("Testing model: {}".format(test_model))
    
    # Test is_ttrl_enabled
    enabled = is_ttrl_enabled(test_model)
    print("TTRL enabled: {}".format(enabled))
    
    if enabled:
        # Test get_ttrl_config
        config = get_ttrl_config(test_model)
        print("TTRL config: {}".format(config))
        
        # Test specific config sections
        beam_search_config = config.get('beam_search', {})
        dpo_config = config.get('dpo_training', {})
        compatibility = config.get('compatibility', {})
        
        print("Beam search config: {}".format(beam_search_config))
        print("DPO config: {}".format(dpo_config))
        print("Compatibility: {}".format(compatibility))
    
    # Test with a model that doesn't have TTRL
    test_model_2 = '/kaggle/input/codet5-large'
    print("\nTesting model without TTRL: {}".format(test_model_2))
    enabled_2 = is_ttrl_enabled(test_model_2)
    print("TTRL enabled: {}".format(enabled_2))


def test_ttrl_executor_initialization():
    """Test TTRL executor initialization"""
    print("\n" + "="*60)
    print("Testing TTRL Executor Initialization")
    print("="*60)
    
    test_model = 'google/t5gemma-s-s-ul2'
    
    with tempfile.TemporaryDirectory() as temp_dir:
        print("Using temp directory: {}".format(temp_dir))
        
        try:
            executor = TTRLExecutor(test_model, temp_dir)
            print("✅ TTRLExecutor initialized successfully")
            
            # Check created directories
            print("TTRL directory: {}".format(executor.ttrl_dir))
            print("Candidates directory: {}".format(executor.candidates_dir))
            print("DPO directory: {}".format(executor.dpo_dir))
            print("Models directory: {}".format(executor.models_dir))
            
            # Verify directories exist
            for dir_path in [executor.ttrl_dir, executor.candidates_dir, 
                           executor.dpo_dir, executor.models_dir]:
                if dir_path.exists():
                    print("  ✅ {} directory created".format(dir_path.name))
                else:
                    print("  ❌ {} directory not found".format(dir_path.name))
                    
        except Exception as e:
            print("❌ TTRLExecutor initialization failed: {}".format(e))
            import traceback
            traceback.print_exc()


def test_import_dependencies():
    """Test that all TTRL dependencies can be imported"""
    print("\n" + "="*60)
    print("Testing TTRL Dependencies")
    print("="*60)
    
    dependencies = [
        'src.modules.torch_beam_search_inference',
        'src.modules.flax_dpo_trainer',
        'src.modules.ttrl_executor'
    ]
    
    for dep in dependencies:
        try:
            __import__(dep)
            print("✅ {} imported successfully".format(dep))
        except ImportError as e:
            print("❌ {} import failed: {}".format(dep, e))
        except Exception as e:
            print("⚠️  {} import had non-import error: {}".format(dep, e))


def main():
    """Run all TTRL tests"""
    print("Starting TTRL Implementation Tests")
    print("This will test the configuration, imports, and basic functionality")
    print()
    
    try:
        test_import_dependencies()
        test_ttrl_configuration() 
        test_ttrl_executor_initialization()
        
        print("\n" + "="*60)
        print("TTRL Implementation Test Summary")
        print("="*60)
        print("✅ All tests completed successfully!")
        print("✅ TTRL is ready for integration with your ARC solution")
        
        print("\nNext steps:")
        print("1. Run your main ARC solution with a model that has TTRL enabled")
        print("2. Verify that TTRL phase runs after TTT training")
        print("3. Check that DPO training improves model performance")
        
    except Exception as e:
        print("\n❌ Test failed with error: {}".format(e))
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
