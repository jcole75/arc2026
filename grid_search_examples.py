#!/usr/bin/env python3
"""
Grid Search Examples for ARC Prize 2025 Solution

This file demonstrates various ways to use the grid search system
for hyperparameter optimization and testing.
"""

from src.main_grid_search import run_grid_search
from src.modules.config import create_grid_search, STANDARD_PARAMETER_GRIDS

def example_quick_test():
    """
    Example 1: Quick test with minimal parameters
    Good for rapid iteration and testing
    """
    print("🔍 Example 1: Quick Test Grid Search")
    print("-" * 50)
    
    # Small test with fast execution
    test_overrides = {
        'num_tasks': 2,      # Only test on 2 tasks
        'ttt_items': 50,     # Minimal TTT items
        'inference_items': 20 # Minimal inference items
    }
    
    result = run_grid_search(
        grid_names=['learning_rate_sweep'],
        test_mode_overrides=test_overrides,
        max_combinations=2,  # Limit to 2 combinations
        save_results_path='quick_test_results.json'
    )
    
    print("✅ Quick test completed!")
    return result

def example_comprehensive_training_search():
    """
    Example 2: Comprehensive training parameter search
    Tests various training configurations
    """
    print("\n🔍 Example 2: Comprehensive Training Search")
    print("-" * 50)
    
    # More thorough test mode settings
    test_overrides = {
        'num_tasks': 5,
        'ttt_items': 500,
        'inference_items': 200
    }
    
    # Custom training parameter grid
    custom_grids = {
        'training_comprehensive': {
            'learning_rate': [1e-5, 3e-5, 5e-5],
            'train_batch_size': [1, 2],
            'gradient_accumulation_steps': [8, 16],
            'use_bf16': [True, False]
        }
    }
    
    # Fixed parameters that we don't want to search over
    fixed_params = {
        'weight_decay': 0.01,
        'num_train_epochs': 1
    }
    
    gs = create_grid_search(
        custom_grids=custom_grids,
        test_mode_overrides=test_overrides
    )
    gs.add_fixed_parameters(fixed_params)
    
    # Show combinations without running
    combinations = gs.generate_combinations()
    print(f"Would test {len(combinations)} combinations:")
    
    for i, combo in enumerate(combinations[:3]):  # Show first 3
        print(f"  {i+1}. LR: {combo['parameters']['learning_rate']}, "
              f"Batch: {combo['parameters']['train_batch_size']}, "
              f"BF16: {combo['parameters']['use_bf16']}")
    
    print(f"  ... and {len(combinations) - 3} more combinations")
    print("(Set run_full=True to actually execute)")
    
    # Uncomment to run full search:
    # result = run_grid_search(
    #     custom_grids=custom_grids,
    #     test_mode_overrides=test_overrides,
    #     fixed_parameters=fixed_params,
    #     save_results_path='training_search_results.json'
    # )
    
    return combinations

def example_inference_optimization():
    """
    Example 3: Inference parameter optimization
    Focuses on generation and beam search parameters
    """
    print("\n🔍 Example 3: Inference Optimization")
    print("-" * 50)
    
    test_overrides = {
        'num_tasks': 3,
        'ttt_items': 200,    # Minimal TTT for faster testing
        'inference_items': 500  # More inference items to test generation
    }
    
    # Use predefined beam search and generation grids
    result = run_grid_search(
        grid_names=['beam_search_sweep', 'generation_params_sweep'],
        test_mode_overrides=test_overrides,
        max_combinations=6,  # Limit for demo
        save_results_path='inference_optimization_results.json'
    )
    
    return result

def example_augmentation_ablation():
    """
    Example 4: Augmentation ablation study
    Tests different augmentation combinations
    """
    print("\n🔍 Example 4: Augmentation Ablation Study")
    print("-" * 50)
    
    test_overrides = {
        'num_tasks': 3,
        'ttt_items': 300,
        'inference_items': 150
    }
    
    # Custom augmentation grid for ablation
    custom_grids = {
        'augmentation_ablation': {
            'aug_combined_enabled': [True, False],
            'aug_noise_enabled': [True, False],
            'aug_noise_weight': [0.1, 0.3],
            'ttt_enabled': [True, False]  # Also test TTT on/off
        }
    }
    
    gs = create_grid_search(
        custom_grids=custom_grids,
        test_mode_overrides=test_overrides
    )
    
    combinations = gs.generate_combinations()
    print(f"Augmentation ablation would test {len(combinations)} combinations")
    
    # Show sample combinations
    for i, combo in enumerate(combinations[:4]):
        params = combo['parameters']
        print(f"  {i+1}. Combined: {params['aug_combined_enabled']}, "
              f"Noise: {params['aug_noise_enabled']}, "
              f"TTT: {params['ttt_enabled']}")
    
    print("(Uncomment to run full ablation study)")
    
    # Uncomment to run:
    # result = run_grid_search(
    #     custom_grids=custom_grids,
    #     test_mode_overrides=test_overrides,
    #     save_results_path='augmentation_ablation_results.json'
    # )
    
    return combinations

def example_production_ready_search():
    """
    Example 5: Production-ready parameter search
    Uses realistic parameters for actual optimization
    """
    print("\n🔍 Example 5: Production-Ready Search")
    print("-" * 50)
    
    # More realistic test settings
    test_overrides = {
        'num_tasks': 10,      # Test on more tasks
        'ttt_items': 2000,    # Substantial TTT data
        'inference_items': 1000  # Good inference coverage
    }
    
    # Multi-grid search covering key parameters
    grid_names = [
        'learning_rate_sweep',
        'mixed_precision_sweep',
        'ttt_inference_items_sweep'
    ]
    
    # Conservative custom parameters
    custom_grids = {
        'production_tuning': {
            'num_beams': [1, 2],
            'diverse_penalty': [0.5, 0.8],
            'temperature': [0.0, 0.1]
        }
    }
    
    # Fixed production settings
    fixed_params = {
        'weight_decay': 0.01,
        'gradient_accumulation_steps': 16,
        'use_gradient_checkpointing': True
    }
    
    gs = create_grid_search(
        grid_names=grid_names,
        custom_grids=custom_grids,
        test_mode_overrides=test_overrides
    )
    gs.add_fixed_parameters(fixed_params)
    
    combinations = gs.generate_combinations()
    print(f"Production search would test {len(combinations)} combinations")
    print("This would take substantial time to complete.")
    
    print("\nSample combinations:")
    for i, combo in enumerate(combinations[:3]):
        print(f"  {i+1}. Grid: {combo['grid_name']}")
        print(f"      Params: {combo['parameters']}")
    
    print("\n⚠️  Set run_production=True to execute (will take hours)")
    
    # Uncomment for production run:
    # result = run_grid_search(
    #     grid_names=grid_names,
    #     custom_grids=custom_grids,
    #     test_mode_overrides=test_overrides,
    #     fixed_parameters=fixed_params,
    #     save_results_path='production_search_results.json'
    # )
    
    return combinations

def show_available_grids():
    """Show all available predefined parameter grids"""
    print("\n📋 Available Predefined Parameter Grids:")
    print("-" * 50)
    
    for grid_name, grid_params in STANDARD_PARAMETER_GRIDS.items():
        print(f"\n• {grid_name}:")
        for param, values in grid_params.items():
            print(f"    {param}: {values}")

def main():
    """Run example demonstrations"""
    print("🚀 ARC Prize 2025 Grid Search Examples")
    print("=" * 70)
    
    # Show available grids first
    show_available_grids()
    
    # Run examples (most are demonstration only)
    example_quick_test()
    example_comprehensive_training_search()
    example_inference_optimization()
    example_augmentation_ablation()
    example_production_ready_search()
    
    print("\n" + "=" * 70)
    print("📚 Examples completed!")
    print("\nTo use grid search in your own scripts:")
    print("  from src.main_grid_search import run_grid_search")
    print("  from src.modules.config import create_grid_search")
    print("\nSee this file for detailed usage patterns.")
    print("=" * 70)

if __name__ == "__main__":
    main()