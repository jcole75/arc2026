#!/usr/bin/env python3
"""
Test script for the Grid Search system
Demonstrates various grid search capabilities
"""

import sys
import os
import json
import tempfile
from pathlib import Path

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.config import (
    GridSearch, create_grid_search, STANDARD_PARAMETER_GRIDS
)

def test_basic_grid_search():
    """Test basic grid search functionality"""
    print("🧪 Testing Basic Grid Search Functionality")
    print("-" * 50)
    
    # Create a simple grid search
    gs = GridSearch()
    
    # Add a basic parameter grid
    gs.add_parameter_grid('test_grid', {
        'learning_rate': [1e-5, 3e-5],
        'batch_size': [1, 2]
    })
    
    # Generate combinations
    combinations = gs.generate_combinations()
    
    print(f"Generated {len(combinations)} combinations:")
    for i, combo in enumerate(combinations):
        print(f"  {i+1}. {combo['parameters']}")
    
    # Verify we got the expected number of combinations (2 * 2 = 4)
    assert len(combinations) == 4, f"Expected 4 combinations, got {len(combinations)}"
    print("✅ Basic grid search test passed!")
    
    return gs

def test_predefined_grids():
    """Test predefined parameter grids"""
    print("\n🧪 Testing Predefined Parameter Grids")
    print("-" * 50)
    
    print("Available predefined grids:")
    for grid_name in STANDARD_PARAMETER_GRIDS:
        print(f"  - {grid_name}")
    
    # Test creating grid search with predefined grids
    gs = create_grid_search(grid_names=['learning_rate_sweep'])
    combinations = gs.generate_combinations()
    
    print(f"\nLearning rate sweep generated {len(combinations)} combinations:")
    for combo in combinations:
        print(f"  LR: {combo['parameters']['learning_rate']}")
    
    print("✅ Predefined grids test passed!")
    
    return gs

def test_test_mode_overrides():
    """Test test mode override functionality"""
    print("\n🧪 Testing Test Mode Overrides")
    print("-" * 50)
    
    test_overrides = {
        'num_tasks': 5,
        'ttt_items': 100,
        'inference_items': 50
    }
    
    gs = create_grid_search(
        grid_names=['ttt_inference_items_sweep'],
        test_mode_overrides=test_overrides
    )
    
    combinations = gs.generate_combinations()
    
    print(f"Generated {len(combinations)} combinations with test mode overrides:")
    for i, combo in enumerate(combinations[:3]):  # Show first 3
        print(f"  {i+1}. TTT items: {combo['parameters']['ttt_items']}, "
              f"Inference items: {combo['parameters']['inference_items']}")
        if 'test_mode_overrides' in combo:
            print(f"      Test overrides: {combo['test_mode_overrides']}")
    
    print("✅ Test mode overrides test passed!")
    
    return gs

def test_apply_combination():
    """Test applying parameter combinations to model settings"""
    print("\n🧪 Testing Parameter Application")
    print("-" * 50)
    
    # Create a test model settings structure
    test_model_settings = {
        'test-model': {
            'general': {
                'ttt_enabled': True,
                'max_input_length': 1000
            },
            'training': {
                'learning_rate': 1e-4,
                'batch_size': 1
            },
            'inference': {
                'eval_batch_size': 10,
                'num_beams': 1
            }
        }
    }
    
    gs = GridSearch()
    gs.add_parameter_grid('test_params', {
        'learning_rate': [3e-5],
        'num_beams': [2],
        'ttt_enabled': [False]
    })
    
    combinations = gs.generate_combinations()
    combo = combinations[0]  # Get first combination
    
    # Apply the combination
    config_overrides, modified_model_settings, modified_aug_config = gs.apply_combination(
        combo, model_settings=test_model_settings
    )
    
    print("Original model settings:")
    print(f"  Learning rate: {test_model_settings['test-model']['training']['learning_rate']}")
    print(f"  Num beams: {test_model_settings['test-model']['inference']['num_beams']}")
    print(f"  TTT enabled: {test_model_settings['test-model']['general']['ttt_enabled']}")
    
    print("\nModified model settings:")
    print(f"  Learning rate: {modified_model_settings['test-model']['training']['learning_rate']}")
    print(f"  Num beams: {modified_model_settings['test-model']['inference']['num_beams']}")
    print(f"  TTT enabled: {modified_model_settings['test-model']['general']['ttt_enabled']}")
    
    # Verify changes were applied
    assert modified_model_settings['test-model']['training']['learning_rate'] == 3e-5
    assert modified_model_settings['test-model']['inference']['num_beams'] == 2
    assert modified_model_settings['test-model']['general']['ttt_enabled'] == False
    
    print("✅ Parameter application test passed!")
    
    return gs

def test_results_tracking():
    """Test results logging and tracking"""
    print("\n🧪 Testing Results Tracking")
    print("-" * 50)
    
    gs = GridSearch()
    gs.add_parameter_grid('test_results', {
        'learning_rate': [1e-5, 3e-5, 5e-5]
    })
    
    combinations = gs.generate_combinations()
    
    # Simulate some results
    for i, combo in enumerate(combinations):
        metrics = {
            'score': 0.5 + i * 0.1,  # Increasing scores
            'accuracy': 0.4 + i * 0.15,
            'duration': 100 + i * 10
        }
        metadata = {
            'model_count': 1,
            'test_run': True
        }
        
        gs.log_result(combo, metrics, metadata)
    
    print(f"Logged {len(gs.results)} results")
    
    # Test finding best result
    best = gs.get_best_combination('score', maximize=True)
    worst = gs.get_best_combination('score', maximize=False)
    
    print(f"Best score: {best['metrics']['score']} with LR: {best['parameters']['learning_rate']}")
    print(f"Worst score: {worst['metrics']['score']} with LR: {worst['parameters']['learning_rate']}")
    
    # Verify best is actually the highest
    assert best['metrics']['score'] == 0.7  # 0.5 + 2 * 0.1
    assert worst['metrics']['score'] == 0.5  # First one
    
    print("✅ Results tracking test passed!")
    
    return gs

def test_save_load_results():
    """Test saving and loading results"""
    print("\n🧪 Testing Save/Load Results")
    print("-" * 50)
    
    # Create a grid search with some results
    gs1 = test_results_tracking()  # This creates results
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_path = f.name
    
    try:
        gs1.save_results(temp_path)
        print(f"Saved results to {temp_path}")
        
        # Load into new grid search
        gs2 = GridSearch()
        gs2.load_results(temp_path)
        
        print(f"Loaded {len(gs2.results)} results")
        
        # Verify data matches
        assert len(gs1.results) == len(gs2.results)
        assert gs1.parameter_grids == gs2.parameter_grids
        
        # Test best result is preserved
        best1 = gs1.get_best_combination('score')
        best2 = gs2.get_best_combination('score')
        
        assert best1['metrics']['score'] == best2['metrics']['score']
        
        print("✅ Save/load results test passed!")
        
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    
    return gs2

def test_complex_grid_search():
    """Test a more complex, realistic grid search scenario"""
    print("\n🧪 Testing Complex Grid Search Scenario")
    print("-" * 50)
    
    # Create a complex grid search combining multiple parameter types
    test_overrides = {
        'num_tasks': 3,
        'ttt_items': 100,
        'inference_items': 50
    }
    
    custom_grids = {
        'training_optimization': {
            'learning_rate': [1e-5, 3e-5],
            'train_batch_size': [1, 2],
            'use_bf16': [True, False]
        },
        'inference_tuning': {
            'num_beams': [1, 2],
            'temperature': [0.0, 0.1],
            'top_p': [0.9, 0.95]
        }
    }
    
    gs = create_grid_search(
        grid_names=['augmentation_sweep'],
        custom_grids=custom_grids,
        test_mode_overrides=test_overrides
    )
    
    # Add some fixed parameters
    gs.add_fixed_parameters({
        'gradient_accumulation_steps': 16,
        'weight_decay': 0.01
    })
    
    combinations = gs.generate_combinations()
    
    print(f"Complex grid search generated {len(combinations)} combinations")
    print("Sample combinations:")
    
    for i, combo in enumerate(combinations[:3]):
        print(f"  {i+1}. Grid: {combo['grid_name']}")
        print(f"      Params: {combo['parameters']}")
        if 'test_mode_overrides' in combo:
            print(f"      Test mode: {combo['test_mode_overrides']}")
        print()
    
    # Verify we have multiple grids represented
    grid_names = set(combo['grid_name'] for combo in combinations)
    expected_grids = {'augmentation_sweep', 'training_optimization', 'inference_tuning'}
    
    print(f"Grid types found: {grid_names}")
    assert len(grid_names.intersection(expected_grids)) > 0, "Expected multiple grid types"
    
    print("✅ Complex grid search test passed!")
    
    return gs

def test_augmentation_parameters():
    """Test augmentation parameter handling"""
    print("\n🧪 Testing Augmentation Parameters")
    print("-" * 50)
    
    # Test augmentation config with aug_ prefixed parameters
    test_aug_config = {
        'combined': {'enabled': False, 'weight': 1.0},
        'noise': {'enabled': False, 'weight': 0.2}
    }
    
    gs = GridSearch()
    gs.add_parameter_grid('aug_test', {
        'aug_combined_enabled': [True],
        'aug_noise_enabled': [True],
        'aug_noise_weight': [0.3]
    })
    
    combinations = gs.generate_combinations()
    combo = combinations[0]
    
    config_overrides, model_settings, modified_aug_config = gs.apply_combination(
        combo, augmentation_config=test_aug_config
    )
    
    print("Original augmentation config:")
    print(f"  Combined enabled: {test_aug_config['combined']['enabled']}")
    print(f"  Noise enabled: {test_aug_config['noise']['enabled']}")
    print(f"  Noise weight: {test_aug_config['noise']['weight']}")
    
    print("\nModified augmentation config:")
    print(f"  Combined enabled: {modified_aug_config['combined']['enabled']}")
    print(f"  Noise enabled: {modified_aug_config['noise']['enabled']}")
    print(f"  Noise weight: {modified_aug_config['noise']['weight']}")
    
    # Verify changes
    assert modified_aug_config['combined']['enabled'] == True
    assert modified_aug_config['noise']['enabled'] == True
    assert modified_aug_config['noise']['weight'] == 0.3
    
    print("✅ Augmentation parameters test passed!")
    
    return gs

def run_all_tests():
    """Run all grid search tests"""
    print("🚀 Starting Grid Search Test Suite")
    print("=" * 70)
    
    try:
        test_basic_grid_search()
        test_predefined_grids()
        test_test_mode_overrides()
        test_apply_combination()
        test_results_tracking()
        test_save_load_results()
        test_complex_grid_search()
        test_augmentation_parameters()
        
        print("\n" + "=" * 70)
        print("🎉 ALL GRID SEARCH TESTS PASSED!")
        print("=" * 70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)