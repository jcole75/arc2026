# Grid Search System Guide

This guide explains how to use the comprehensive grid search system implemented for the ARC Prize 2025 solution.

## Overview

The grid search system allows you to systematically test different parameter combinations to optimize your model's performance. It supports:

- **Test Mode Overrides**: Control the number of tasks, TTT items, and inference items
- **Parameter Grids**: Test multiple values for training, inference, and augmentation parameters
- **Results Tracking**: Automatically log and compare results across combinations
- **Flexible Configuration**: Use predefined grids or create custom parameter searches

## Quick Start

### Basic Usage

```python
from src.main_grid_search import run_grid_search

# Simple learning rate search with minimal test data
test_overrides = {
    'num_tasks': 3,
    'ttt_items': 100,
    'inference_items': 50
}

result = run_grid_search(
    grid_names=['learning_rate_sweep'],
    test_mode_overrides=test_overrides,
    max_combinations=4,
    save_results_path='results.json'
)
```

### Advanced Custom Grid

```python
from src.modules.config import create_grid_search

# Create custom parameter grid
custom_grids = {
    'training_optimization': {
        'learning_rate': [1e-5, 3e-5, 5e-5],
        'train_batch_size': [1, 2],
        'use_bf16': [True, False]
    }
}

gs = create_grid_search(
    custom_grids=custom_grids,
    test_mode_overrides={'num_tasks': 5, 'ttt_items': 500}
)

# Add fixed parameters
gs.add_fixed_parameters({'weight_decay': 0.01})

# Generate and run combinations
combinations = gs.generate_combinations()
# ... run combinations with your logic
```

## Predefined Parameter Grids

The system includes several predefined grids for common optimization scenarios:

### `learning_rate_sweep`
- **Parameters**: `learning_rate`
- **Values**: `[1e-5, 3e-5, 5e-5, 1e-4]`
- **Use case**: Finding optimal learning rate

### `batch_size_sweep`
- **Parameters**: `train_batch_size`, `eval_batch_size`
- **Values**: Training: `[1, 2, 4]`, Eval: `[5, 10, 20]`
- **Use case**: Memory and throughput optimization

### `beam_search_sweep`
- **Parameters**: `num_beams`, `num_return_sequences`, `diverse_num_groups`, `diverse_penalty`
- **Use case**: Optimizing generation quality and diversity

### `generation_params_sweep`
- **Parameters**: `top_k`, `top_p`, `temperature`
- **Use case**: Fine-tuning text generation behavior

### `augmentation_sweep`
- **Parameters**: Various `aug_*_enabled` and `aug_*_weight` parameters
- **Use case**: Ablation studies on data augmentation

### `ttt_inference_items_sweep`
- **Parameters**: `ttt_items`, `inference_items`
- **Use case**: Balancing training data size and inference coverage

### `mixed_precision_sweep`
- **Parameters**: `use_bf16`, `use_fp16`, `use_mixed_precision_inference`
- **Use case**: Optimizing training speed and memory usage

## Test Mode Overrides

Control the execution scope for faster iteration:

```python
test_overrides = {
    'num_tasks': 3,        # Limit to 3 tasks instead of full dataset
    'ttt_items': 100,      # Use 100 TTT items instead of 20000
    'inference_items': 50  # Use 50 inference items instead of 20000
}
```

## Parameter Types and Application

The grid search system automatically applies parameters to the correct model sections:

### Training Parameters
Applied to `model_settings[model]['training']`:
- `learning_rate`, `weight_decay`, `num_train_epochs`
- `gradient_accumulation_steps`, `train_batch_size`
- `use_bf16`, `use_fp16`

### Inference Parameters
Applied to `model_settings[model]['inference']`:
- `eval_batch_size`, `num_beams`, `num_return_sequences`
- `top_k`, `top_p`, `temperature`
- `use_diverse_beam_search`, `diverse_num_groups`, `diverse_penalty`

### General Parameters
Applied to `model_settings[model]['general']`:
- `max_input_length`, `max_target_length`, `max_generation_length`
- `ttt_enabled`, `airv_enabled`

### Augmentation Parameters
Applied to `AUGMENTATION_CONFIG` using `aug_` prefix:
- `aug_combined_enabled` → `AUGMENTATION_CONFIG['combined']['enabled']`
- `aug_noise_weight` → `AUGMENTATION_CONFIG['noise']['weight']`

## Results and Analysis

### Automatic Results Tracking

The system automatically tracks:
- **Performance metrics**: Score, accuracy, parsing success rate
- **Efficiency metrics**: Outputs per second, total duration
- **Task statistics**: Tasks processed, active tasks remaining

### HTML Reporting System

The grid search system now generates comprehensive HTML reports similar to the scoring system:

#### Individual Reports
Each grid search run automatically generates:
- **Detailed HTML report** with performance metrics and parameter analysis
- **JSON results file** for programmatic access
- **Interactive tables** with expandable parameter details
- **Color-coded rankings** (gold/silver/bronze for top performers)

#### Overview Dashboard
- **Central overview page** showing all past grid search experiments
- **Summary statistics** (total reports, success rates, storage usage)
- **Clickable report cards** for easy navigation
- **Auto-refresh functionality** for real-time monitoring

#### Report Features
- **Performance analysis**: Score distribution, timing statistics
- **Parameter insights**: Grid coverage, successful combinations
- **Visual styling**: Responsive design with modern UI
- **Export options**: Both JSON and HTML formats

#### Accessing Reports

```python
# Run grid search with automatic HTML report generation
result = run_grid_search(
    grid_names=['learning_rate_sweep'],
    test_mode_overrides={'num_tasks': 3},
    save_results_path='results.json'
)

# Access report paths
html_report = result['reports']['html_path']
overview_page = result['reports']['overview_path']
json_results = result['reports']['json_path']

print(f"📊 View detailed report: {html_report}")
print(f"📋 View overview: {overview_page}")
```

#### Manual Report Generation

```python
from src.modules.grid_search_reporting import (
    generate_grid_search_html_report,
    generate_grid_search_overview,
    save_grid_search_results
)

# Generate report from existing results
html_path = generate_grid_search_html_report(
    grid_search_results=gs.results,
    output_dir="custom_reports",
    report_name="my_experiment"
)

# Generate overview of all reports
overview_path = generate_grid_search_overview(
    reports_dir="custom_reports"
)
```

### Accessing Results

```python
# Get best combination
best = gs.get_best_combination('score', maximize=True)
print(f"Best score: {best['metrics']['score']}")
print(f"Best parameters: {best['parameters']}")

# Save/load results
gs.save_results('grid_search_results.json')

# Load previous results
gs2 = GridSearch()
gs2.load_results('grid_search_results.json')
```

## Usage Examples

### Example 1: Quick Development Testing
```python
# Fast iteration for development with HTML reporting
result = run_grid_search(
    grid_names=['learning_rate_sweep'],
    test_mode_overrides={'num_tasks': 2, 'ttt_items': 50, 'inference_items': 20},
    max_combinations=2,
    save_results_path='dev_test_results.json'
)

# View the generated HTML report
print(f"📊 Report available at: {result['reports']['html_path']}")
```

### Example 2: Comprehensive Training Search
```python
# Thorough training parameter optimization
custom_grids = {
    'training_comprehensive': {
        'learning_rate': [1e-5, 3e-5, 5e-5],
        'train_batch_size': [1, 2],
        'use_bf16': [True, False]
    }
}

run_grid_search(
    custom_grids=custom_grids,
    test_mode_overrides={'num_tasks': 5, 'ttt_items': 500},
    save_results_path='training_optimization.json'
)
```

### Example 3: Augmentation Ablation Study
```python
# Test different augmentation combinations
custom_grids = {
    'augmentation_ablation': {
        'aug_combined_enabled': [True, False],
        'aug_noise_enabled': [True, False],
        'ttt_enabled': [True, False]
    }
}

run_grid_search(
    custom_grids=custom_grids,
    test_mode_overrides={'num_tasks': 3, 'ttt_items': 300}
)
```

### Example 4: Production Parameter Search
```python
# Realistic production optimization
run_grid_search(
    grid_names=['learning_rate_sweep', 'mixed_precision_sweep'],
    test_mode_overrides={'num_tasks': 10, 'ttt_items': 2000, 'inference_items': 1000},
    fixed_parameters={'weight_decay': 0.01, 'gradient_accumulation_steps': 16},
    save_results_path='production_optimization.json'
)
```

## Performance Considerations

### Time Management
- Start with small `test_mode_overrides` for rapid iteration
- Use `max_combinations` to limit search scope initially
- Production searches can take hours - plan accordingly

### Memory Usage
- Monitor batch sizes in combination with model sizes
- Consider mixed precision options for memory efficiency
- Test locally with dummy models first

### Result Interpretation
- Focus on consistent improvements across multiple combinations
- Consider both score and efficiency metrics
- Save intermediate results for analysis

## Integration with Existing Workflow

The grid search system integrates seamlessly with your existing ARC solution:

1. **Configuration**: Uses the same `config.py` structure
2. **Execution**: Runs the same `main.py` pipeline
3. **Results**: Compatible with existing scoring and logging systems

### Notebook Integration
```python
# In Kaggle notebook, apply grid search results
best_config = grid_search_results['best_result']['parameters']
apply_notebook_config(notebook_config=best_config)

# Then run normal solution
from src.main import main
main()
```

## Troubleshooting

### Common Issues

1. **Parameter not applied**: Check parameter name matches expected model settings
2. **Grid too large**: Use `max_combinations` to limit scope
3. **Memory errors**: Reduce batch sizes or use mixed precision
4. **Time limits**: Start with smaller test mode overrides

### Debugging

Enable detailed logging:
```python
import src.modules.config as config
config.DEBUG_MODE = True
config.VERBOSE_LOGGING = True
```

Check parameter application:
```python
# Verify parameters are applied correctly
config_overrides, model_settings, aug_config = gs.apply_combination(combination)
print("Modified settings:", model_settings)
```

## Files and Structure

### Core Implementation
- `src/modules/config.py`: GridSearch class and predefined grids
- `src/main_grid_search.py`: Main grid search execution script
- `src/modules/grid_search_reporting.py`: HTML reporting system
- `src/tests/test_grid_search.py`: Comprehensive test suite

### Usage Examples
- `grid_search_examples.py`: Demonstration scripts
- `docs/GRID_SEARCH_GUIDE.md`: This documentation

### Generated Files
- `*_results.json`: Grid search results and metadata
- `grid_search_reports/*.html`: Individual HTML reports for each experiment
- `grid_search_reports/grid_search_overview.html`: Overview dashboard
- `grid_search_*.csv`: Detailed parameter combination logs

## Advanced Features

### Custom Metrics
```python
# Define custom evaluation metrics
def extract_custom_metrics(run_data):
    return {
        'efficiency_score': run_data['valid_outputs'] / run_data['total_duration'],
        'memory_usage': calculate_memory_metrics(run_data)
    }

# Use in grid search evaluation
gs.log_result(combination, extract_custom_metrics(run_data))
```

### Conditional Parameters
```python
# Use parameter constraints
if combination['parameters']['use_bf16']:
    combination['parameters']['learning_rate'] *= 0.5  # Adjust LR for bf16
```

### Multi-Objective Optimization
```python
# Find best combinations for different objectives
best_speed = gs.get_best_combination('outputs_per_second', maximize=True)
best_accuracy = gs.get_best_combination('accuracy', maximize=True)
best_efficiency = gs.get_best_combination('efficiency_score', maximize=True)
```

## HTML Reporting System Details

### Report Structure

The HTML reporting system generates professional-looking reports with:

#### Individual Report Contents
1. **Header Section**: Experiment name, timestamp, overall statistics
2. **Performance Cards**: Score metrics, timing data, success rates
3. **Detailed Results Table**: 
   - Ranked by performance (gold/silver/bronze styling)
   - Expandable parameter details
   - Status indicators (success/failure)
   - Duration and efficiency metrics

#### Overview Dashboard Contents
1. **Summary Statistics**: Total experiments, recent activity, storage usage
2. **Report Cards**: Clickable cards for each experiment
3. **Filtering Options**: Recent vs. archived experiments
4. **Auto-refresh**: Real-time updates every 60 seconds

### Visual Features
- **Color-coded rankings**: Top performers highlighted in gold/silver/bronze
- **Responsive design**: Works on desktop and mobile browsers
- **Interactive elements**: Expandable parameter sections
- **Modern styling**: Clean, professional appearance similar to scoring reports

### Report Management
```python
# Clean up old reports (example)
import os
import glob
from datetime import datetime, timedelta

def cleanup_old_reports(days_to_keep=30):
    reports_dir = "grid_search_reports"
    cutoff_date = datetime.now() - timedelta(days=days_to_keep)
    
    for report_file in glob.glob(f"{reports_dir}/*.html"):
        # Parse timestamp from filename
        if "grid_search_report_" in report_file:
            timestamp_str = report_file.split("_")[-1].replace(".html", "")
            try:
                file_date = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                if file_date < cutoff_date:
                    os.remove(report_file)
                    print(f"Cleaned up old report: {report_file}")
            except ValueError:
                pass  # Skip files with unexpected naming
```

### Integration with Existing Workflow

The HTML reporting system integrates seamlessly with:
- **Existing config system**: Uses same parameter structure
- **Scoring system**: Similar visual design and layout
- **Run logging**: Extracts metrics from existing run logs
- **File organization**: Keeps reports organized by timestamp

## Conclusion

The grid search system provides a powerful and flexible way to optimize your ARC Prize 2025 solution. With the new HTML reporting system, you can:

1. **Track experiments visually** with comprehensive HTML reports
2. **Compare results easily** using the overview dashboard
3. **Monitor progress** with real-time auto-refresh
4. **Share findings** with professional-looking reports

Start with small test cases, iterate quickly, and gradually expand to comprehensive searches for production deployment. The HTML reports make it easy to track your optimization journey and identify the best parameter combinations.

For questions or issues, refer to the test suite in `src/tests/test_grid_search.py` for detailed usage examples.