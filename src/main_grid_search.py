#!/usr/bin/env python3
"""
Grid Search Main Script for ARC Prize 2025 Solution
Runs multiple parameter combinations and tracks results
"""

import os
import sys
import time
import json
from pathlib import Path

# Import the main execution function
from .main import main as run_main_solution
from .modules.config import (
    GridSearch, create_grid_search, apply_notebook_config, 
    STANDARD_PARAMETER_GRIDS, current_run_logger
)
from .modules.grid_search_reporting import (
    generate_grid_search_html_report, generate_grid_search_overview,
    save_grid_search_results
)

def run_grid_search(
    grid_names=None,
    custom_grids=None,
    test_mode_overrides=None,
    fixed_parameters=None,
    max_combinations=None,
    save_results_path=None
):
    """
    Run grid search across parameter combinations
    
    Args:
        grid_names (list): Names of predefined parameter grids to use
        custom_grids (dict): Custom parameter grids
        test_mode_overrides (dict): Test mode settings
        fixed_parameters (dict): Fixed parameters that won't be searched
        max_combinations (int): Maximum number of combinations to test
        save_results_path (str): Path to save results
        
    Returns:
        dict: Grid search results including best combination
    """
    
    print("🔍 Starting Grid Search for ARC Prize 2025 Solution")
    print("=" * 70)
    
    # Create grid search instance
    gs = create_grid_search(
        grid_names=grid_names,
        test_mode_overrides=test_mode_overrides,
        custom_grids=custom_grids
    )
    
    # Add fixed parameters if provided
    if fixed_parameters:
        gs.add_fixed_parameters(fixed_parameters)
    
    # Generate all combinations
    combinations = gs.generate_combinations()
    
    if max_combinations and len(combinations) > max_combinations:
        print(f"⚠️  Limiting to {max_combinations} combinations (total: {len(combinations)})")
        combinations = combinations[:max_combinations]
    
    print(f"📊 Testing {len(combinations)} parameter combinations")
    
    if not combinations:
        print("❌ No parameter combinations to test!")
        return None
    
    # Show first few combinations as preview
    print("\n📋 Parameter combinations preview:")
    for i, combo in enumerate(combinations[:3]):
        print(f"  {i+1}. {combo['grid_name']}: {combo['parameters']}")
    if len(combinations) > 3:
        print(f"  ... and {len(combinations) - 3} more combinations")
    
    print("\n" + "=" * 70)
    
    grid_search_start_time = time.time()
    results_summary = []
    
    # Run each combination
    for i, combination in enumerate(combinations):
        combo_start_time = time.time()
        print(f"\n🧪 Running combination {i+1}/{len(combinations)}")
        print(f"   Grid: {combination['grid_name']}")
        print(f"   Parameters: {combination['parameters']}")
        
        if 'test_mode_overrides' in combination:
            print(f"   Test mode: {combination['test_mode_overrides']}")
        
        try:
            # Apply combination to get modified configs
            config_overrides, model_settings, augmentation_config = gs.apply_combination(combination)
            
            # Apply configuration overrides using the existing mechanism
            apply_notebook_config(
                notebook_config=config_overrides,
                notebook_model_settings=model_settings,
                notebook_augmentation_config=augmentation_config
            )
            
            # Run the main solution
            print(f"   ▶️  Starting execution...")
            run_main_solution()
            
            # Extract metrics from the run logger
            if current_run_logger and current_run_logger.run_data:
                run_data = current_run_logger.run_data
                
                # Calculate metrics
                metrics = extract_metrics_from_run(run_data)
                metadata = {
                    'run_id': run_data.get('run_id'),
                    'duration': run_data.get('total_duration', time.time() - combo_start_time),
                    'environment': run_data.get('environment'),
                    'models_processed': len(run_data.get('models', []))
                }
                
                # Log result
                gs.log_result(combination, metrics, metadata)
                
                combo_duration = time.time() - combo_start_time
                print(f"   ✅ Completed in {combo_duration:.1f}s")
                print(f"   📊 Score: {metrics.get('score', 'N/A')}")
                print(f"   📈 Accuracy: {metrics.get('accuracy', 'N/A')}")
                
                # Add to summary
                results_summary.append({
                    'combination_id': i + 1,
                    'parameters': combination['parameters'],
                    'score': metrics.get('score', 0),
                    'accuracy': metrics.get('accuracy', 0),
                    'duration': combo_duration
                })
                
            else:
                print(f"   ⚠️  No run data available for metrics extraction")
                
        except Exception as e:
            print(f"   ❌ Failed: {str(e)}")
            
            # Log failed result
            gs.log_result(combination, {'score': 0, 'accuracy': 0, 'error': str(e)}, 
                         {'duration': time.time() - combo_start_time, 'failed': True})
        
        print(f"   ⏱️  Combination time: {time.time() - combo_start_time:.1f}s")
    
    total_grid_search_time = time.time() - grid_search_start_time
    
    # Print final results
    print("\n" + "=" * 70)
    print("🏆 GRID SEARCH COMPLETE")
    print("=" * 70)
    print(f"⏱️  Total time: {total_grid_search_time:.1f}s")
    print(f"📊 Combinations tested: {len(gs.results)}")
    
    if gs.results:
        # Find best result
        best_result = gs.get_best_combination(metric_name='score', maximize=True)
        
        if best_result:
            print(f"\n🥇 BEST COMBINATION:")
            print(f"   Grid: {best_result['grid_name']}")
            print(f"   Parameters: {best_result['parameters']}")
            print(f"   Score: {best_result['metrics'].get('score', 'N/A')}")
            print(f"   Accuracy: {best_result['metrics'].get('accuracy', 'N/A')}")
        
        # Show top 3 results
        sorted_results = sorted(gs.results, 
                               key=lambda x: x['metrics'].get('score', 0), 
                               reverse=True)
        
        print(f"\n📈 TOP 3 RESULTS:")
        for i, result in enumerate(sorted_results[:3]):
            print(f"   {i+1}. Score: {result['metrics'].get('score', 'N/A')} | "
                  f"Params: {result['parameters']}")
        
        # Save results and generate HTML reports
        if save_results_path:
            gs.save_results(save_results_path)
            print(f"\n💾 Results saved to: {save_results_path}")
        
        # Generate HTML reports
        report_name = f"grid_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        json_path, html_path, overview_path = save_grid_search_results(
            gs, 
            output_dir="grid_search_reports",
            report_name=report_name
        )
        
        print(f"\n📊 HTML Report Generated:")
        if html_path:
            print(f"   📄 Report: {html_path}")
        if overview_path:
            print(f"   📋 Overview: {overview_path}")
    
    return {
        'grid_search': gs,
        'results_summary': results_summary,
        'best_result': best_result if gs.results else None,
        'total_time': total_grid_search_time,
        'reports': {
            'json_path': json_path,
            'html_path': html_path,
            'overview_path': overview_path
        }
    }

def extract_metrics_from_run(run_data):
    """Extract metrics from run data for grid search evaluation"""
    metrics = {}
    
    # Extract scoring results if available
    scoring_results = run_data.get('scoring_results', {})
    if scoring_results:
        metrics['score'] = scoring_results.get('score', 0)
        metrics['accuracy'] = scoring_results.get('accuracy', 0)
        metrics['correct_tasks'] = scoring_results.get('correct_tasks', 0)
        metrics['total_tasks'] = scoring_results.get('total_tasks', 0)
    
    # Extract overall statistics
    overall_stats = run_data.get('overall_stats', {})
    if overall_stats:
        metrics['parsing_success_rate'] = overall_stats.get('parsing_success_rate', 0)
        metrics['validation_success_rate'] = overall_stats.get('validation_success_rate', 0)
        metrics['total_raw_outputs'] = overall_stats.get('total_raw_outputs', 0)
        metrics['total_valid_outputs'] = overall_stats.get('total_valid_outputs', 0)
    
    # Extract task statistics
    task_stats = run_data.get('task_stats', {})
    if task_stats:
        metrics['tasks_processed'] = task_stats.get('tasks_processed', 0)
        metrics['active_tasks_remaining'] = task_stats.get('active_tasks_remaining', 0)
    
    # Calculate efficiency metrics
    if run_data.get('total_duration'):
        metrics['outputs_per_second'] = metrics.get('total_raw_outputs', 0) / run_data['total_duration']
        metrics['valid_outputs_per_second'] = metrics.get('total_valid_outputs', 0) / run_data['total_duration']
    
    return metrics

def main():
    """Main entry point for grid search"""
    
    # Example usage - can be customized
    
    # Quick test mode grid search
    quick_test_overrides = {
        'num_tasks': 3,
        'ttt_items': 50,
        'inference_items': 20
    }
    
    # Run a small grid search for testing
    result = run_grid_search(
        grid_names=['learning_rate_sweep'],
        test_mode_overrides=quick_test_overrides,
        max_combinations=3,
        save_results_path='grid_search_results.json'
    )
    
    if result:
        print(f"\n🎯 Grid search completed successfully!")
        if result['best_result']:
            print(f"Best score: {result['best_result']['metrics'].get('score', 'N/A')}")

if __name__ == "__main__":
    main()