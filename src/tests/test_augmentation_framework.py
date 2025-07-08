#!/usr/bin/env python3
"""
Test script for the new flexible augmentation framework.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.augmentation_framework import (
    AugmentationManager, 
    get_n_augs_flexible,
    apply_decoder_description_flexible
)
from modules.config import AUGMENTATION_CONFIG, debug_print
from modules.data_loader import load_data
from modules.config import get_data_path, TEST_MODE_NUM_TASKS

def test_augmentation_framework():
    """Test the new augmentation framework."""
    print("Testing flexible augmentation framework...")
    
    # Load test data
    data_path = get_data_path()
    train_data = load_data(data_path, limit=3)  # Load just 3 tasks for testing
    
    if not train_data:
        print("ERROR: No training data loaded")
        return False
    
    task_keys = list(train_data.keys())[:3]
    print(f"Testing with {len(task_keys)} tasks: {task_keys}")
    
    # Test TTT augmentations
    print("\n--- Testing TTT Augmentations ---")
    for i, task_key in enumerate(task_keys):
        print(f"\nTask {i+1}: {task_key}")
        task = train_data[task_key]
        
        # Generate TTT augmentations
        ttt_augs, ttt_decoders = get_n_augs_flexible(task, 2, 'ttt')
        print(f"  Generated {len(ttt_augs)} TTT augmentations")
        
        if ttt_augs:
            # Test decoder application
            first_aug = ttt_augs[0]
            first_decoder = ttt_decoders[0]
            print(f"  First augmentation has {len(first_aug['train'])} training examples")
            print(f"  Decoder type: {first_decoder.get('type', 'legacy')}")
            
            # Test applying decoder to a sample grid
            test_grid = [[1, 2], [3, 4]]
            decoded_grid = apply_decoder_description_flexible(test_grid, first_decoder)
            print(f"  Decoder test - input: {test_grid}, output: {decoded_grid}")
    
    # Test Inference augmentations
    print("\n--- Testing Inference Augmentations ---")
    for i, task_key in enumerate(task_keys):
        print(f"\nTask {i+1}: {task_key}")
        task = train_data[task_key]
        
        # Generate inference augmentations
        inf_augs, inf_decoders = get_n_augs_flexible(task, 3, 'inference')
        print(f"  Generated {len(inf_augs)} inference augmentations")
        
        if inf_augs:
            first_aug = inf_augs[0]
            first_decoder = inf_decoders[0]
            print(f"  First augmentation has {len(first_aug['train'])} training examples")
            print(f"  Decoder type: {first_decoder.get('type', 'legacy')}")
    
    # Test configuration
    print("\n--- Testing Configuration ---")
    print("Current augmentation configuration:")
    for aug_name, config in AUGMENTATION_CONFIG.items():
        enabled = config.get('enabled', False)
        use_ttt = config.get('use_for_ttt', False)
        use_inf = config.get('use_for_inference', False)
        weight = config.get('weight', 0.0)
        reversible = config.get('reversible', True)
        desc = config.get('description', 'No description')
        
        print(f"  {aug_name}: {'✓' if enabled else '✗'} (TTT: {'✓' if use_ttt else '✗'}, INF: {'✓' if use_inf else '✗'}) "
              f"weight={weight} reversible={reversible}")
        print(f"    {desc}")
    
    # Test AugmentationManager directly
    print("\n--- Testing AugmentationManager ---")
    manager = AugmentationManager()
    
    # Test enabled augmentations for each use case
    ttt_augs = manager.get_augmentations_for_use_case('ttt')
    inf_augs = manager.get_augmentations_for_use_case('inference')
    
    print(f"Enabled for TTT: {[aug.name for aug in ttt_augs]}")
    print(f"Enabled for Inference: {[aug.name for aug in inf_augs]}")
    
    # Test with a simple task
    simple_task = {
        'train': [
            {'input': [[0, 1], [1, 0]], 'output': [[1, 0], [0, 1]]},
            {'input': [[0, 0], [1, 1]], 'output': [[1, 1], [0, 0]]}
        ],
        'test': [{'input': [[1, 1], [0, 0]]}]
    }
    
    print("\n--- Testing with Simple Task ---")
    ttt_result = manager.generate_augmentations(simple_task, 2, 'ttt')
    inf_result = manager.generate_augmentations(simple_task, 2, 'inference')
    
    print(f"Simple task TTT: {len(ttt_result[0])} augmentations")
    print(f"Simple task Inference: {len(inf_result[0])} augmentations")
    
    if ttt_result[0]:
        print("Sample TTT decoder:", ttt_result[1][0])
    if inf_result[0]:
        print("Sample Inference decoder:", inf_result[1][0])
    
    print("\n✓ Augmentation framework test completed successfully!")
    return True

def test_backward_compatibility():
    """Test that the new system works with existing code."""
    print("\n--- Testing Backward Compatibility ---")
    
    # Test import of legacy function should still work
    try:
        from modules.transformations import get_n_augs
        print("✓ Legacy get_n_augs import works")
    except ImportError as e:
        print(f"✗ Legacy import failed: {e}")
        return False
    
    # Load a simple task
    data_path = get_data_path()
    train_data = load_data(data_path, limit=1)
    
    if train_data:
        task_key = list(train_data.keys())[0]
        task = train_data[task_key]
        
        # Test legacy function
        try:
            legacy_augs, legacy_decoders = get_n_augs(task, 2)
            print(f"✓ Legacy get_n_augs works: {len(legacy_augs)} augmentations")
        except Exception as e:
            print(f"✗ Legacy get_n_augs failed: {e}")
            return False
        
        # Test new function with same task
        try:
            new_augs, new_decoders = get_n_augs_flexible(task, 2, 'inference')
            print(f"✓ New get_n_augs_flexible works: {len(new_augs)} augmentations")
        except Exception as e:
            print(f"✗ New get_n_augs_flexible failed: {e}")
            return False
        
        # Compare decoder formats
        if legacy_decoders and new_decoders:
            print(f"Legacy decoder format: {legacy_decoders[0]}")
            print(f"New decoder format: {new_decoders[0]}")
    
    print("✓ Backward compatibility test passed!")
    return True

if __name__ == '__main__':
    print("ARC 2025 - Flexible Augmentation Framework Test")
    print("=" * 50)
    
    try:
        success = test_augmentation_framework()
        if success:
            success = test_backward_compatibility()
        
        if success:
            print("\n🎉 All tests passed! Augmentation framework is working correctly.")
        else:
            print("\n❌ Some tests failed. Check the output above.")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n💥 Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)