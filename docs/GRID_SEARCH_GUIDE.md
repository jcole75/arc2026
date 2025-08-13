# Implicit Grid Search System Guide

This guide explains how to use the new implicit grid search system for the ARC Prize 2025 solution.

## Overview

The implicit grid search system automatically detects and runs parameter sweeps when you specify lists in your model configurations. No complex setup or additional classes required - just use lists where you want to test multiple values!

## How It Works

1. **Detection**: System automatically finds parameters with list values (more than one element)
2. **Expansion**: Generates all combinations using cartesian product
3. **Execution**: Each combination runs as a separate experiment
4. **Results**: Individual results for each combination

## Quick Start

### Basic Usage

Simply specify lists in your model configuration:

```python
# In MODEL_SETTINGS configuration
'training': {
    'learning_rate': [1e-5, 3e-5, 5e-5],  # 3 values - will be varied
    'weight_decay': [0.01, 0.03],         # 2 values - will be varied  
    'num_train_epochs': 1                 # Single value - stays constant
    # Creates 3 × 2 = 6 combinations total
}
```

### Check for Grid Search

```python
from src.modules.config import has_implicit_grid_search, MODEL_SETTINGS

# Check if current configuration has grid search
if has_implicit_grid_search(MODEL_SETTINGS):
    print("Grid search detected!")
```

### Expand Configurations

```python
from src.modules.config import expand_model_configurations

# Get all combinations
combinations = expand_model_configurations(MODEL_SETTINGS)

for combo in combinations:
    print(f"Combination {combo['combination_id']}: {combo['parameters_used']}")
    # Use combo['model_settings'] for execution
```

## Supported Sections

Any parameter in any model section can use list values:

### Training Parameters
```python
'training': {
    'learning_rate': [1e-5, 3e-5, 5e-5],
    'weight_decay': [0.01, 0.03, 0.05],
    'train_batch_size': [1, 2, 4],
    'use_bf16': [True, False],
    'gradient_accumulation_steps': [8, 16]
}
```

### Inference Parameters
```python
'inference': {
    'num_beams': [1, 2, 4],
    'temperature': [0.0, 0.3, 0.7],
    'top_p': [0.9, 0.95],
    'eval_batch_size': [10, 20, 50]
}
```

### General Parameters
```python
'general': {
    'max_input_length': [2000, 3000, 4000],
    'ttt_enabled': [True, False],
    'airv_enabled': [True, False]
}
```

### Ensemble Parameters
```python
'ensembling': {
    'enable_self_ensemble': [True, False],
    'enable_model_ensemble': [True, False],
    'enable_run_tracking': [True, False]
}
```

## Example Configurations

### Learning Rate Sweep
```python
'google/t5gemma-2b-2b-ul2-it': {
    'training': {
        'learning_rate': [1e-5, 3e-5, 5e-5, 1e-4],  # 4 combinations
        # ... other single-value parameters
    }
}
```

### Mixed Precision Testing
```python
'training': {
    'use_bf16': [True, False],                    # 2 values
    'use_fp16': [True, False],                    # 2 values
    'learning_rate': [3e-5, 5e-5],              # 2 values
    # Creates 2 × 2 × 2 = 8 combinations
}
```

### Ensemble Control Sweep
```python
'ensembling': {
    'enable_self_ensemble': [True, False],       # 2 values  
    'enable_run_tracking': [True, False],        # 2 values
    # Creates 2 × 2 = 4 combinations
}
```

### Beam Search Optimization
```python
'inference': {
    'num_beams': [1, 2, 4],                     # 3 values
    'temperature': [0.0, 0.1, 0.3],            # 3 values
    'top_p': 0.95                              # Single value
    # Creates 3 × 3 = 9 combinations
}
```

## System Output

When grid search is detected, the system automatically logs:

```
📊 Detected implicit grid search: 6 parameter combinations
   Combination 0: learning_rate=1e-5, weight_decay=0.01
   Combination 1: learning_rate=1e-5, weight_decay=0.03
   Combination 2: learning_rate=3e-5, weight_decay=0.01
   Combination 3: learning_rate=3e-5, weight_decay=0.03
   Combination 4: learning_rate=5e-5, weight_decay=0.01
   Combination 5: learning_rate=5e-5, weight_decay=0.03
```

## Integration with Existing Code

The system is designed to work with your existing pipeline:

```python
from src.modules.config import expand_model_configurations

# Get all combinations
combinations = expand_model_configurations(MODEL_SETTINGS)

for combo in combinations:
    print(f"Running combination {combo['combination_id']}...")
    
    # Use the expanded model settings
    model_settings = combo['model_settings']
    
    # Run your existing pipeline with these settings
    # ... your training/inference code here ...
    
    # Log results for this combination
    print(f"Parameters: {combo['parameters_used']}")
```

## Advanced Usage

### Conditional Parameters

You can create more complex combinations by using notebook overrides:

```python
# In notebook
notebook_model_settings = {
    'google/t5gemma-2b-2b-ul2-it': {
        'training': {
            'learning_rate': [1e-5, 3e-5] if USE_FAST_TRAINING else [3e-5, 5e-5, 1e-4],
            'train_batch_size': [1, 2] if LOW_MEMORY else [4, 8, 16]
        }
    }
}
```

### Mixed Single and List Values

Only list parameters trigger grid search - single values remain constant:

```python
'training': {
    'learning_rate': [1e-5, 3e-5],        # Will vary
    'weight_decay': 0.01,                 # Always 0.01
    'num_train_epochs': 1,                # Always 1
    'train_batch_size': [1, 2],           # Will vary
}
# Creates 2 × 2 = 4 combinations (learning_rate × train_batch_size)
```

## Limitations

1. **Single Model**: Currently supports one model with list parameters per run
2. **Multiple Models**: If multiple models have list parameters, only the first is processed
3. **Large Spaces**: Be careful with large parameter spaces (many combinations take time)

## Performance Considerations

### Time Management
```python
# Small test first
'training': {
    'learning_rate': [3e-5, 5e-5],        # Just 2 values
    'weight_decay': 0.01                  # Keep others fixed
}

# Then expand once you're confident
'training': {
    'learning_rate': [1e-5, 3e-5, 5e-5, 1e-4],     # 4 values
    'weight_decay': [0.01, 0.03, 0.05],             # 3 values
    'train_batch_size': [1, 2]                      # 2 values
}
# 4 × 3 × 2 = 24 combinations - plan accordingly!
```

### Memory Usage
Monitor batch sizes and model combinations:
```python
'inference': {
    'eval_batch_size': [10, 20] if LOW_MEMORY else [50, 100, 200],
    'use_mixed_precision_inference': [True, False]
}
```

## Comparison with Old System

### Old System (Complex)
```python
# Required separate classes and configuration
from src.modules.config import GridSearch, create_grid_search

gs = create_grid_search(
    grid_names=['learning_rate_sweep'],
    custom_grids={'my_grid': {'learning_rate': [1e-5, 3e-5]}}
)
combinations = gs.generate_combinations()
# ... complex application logic
```

### New System (Simple)
```python
# Just use lists in your existing config
'training': {
    'learning_rate': [1e-5, 3e-5],  # Grid search automatically detected!
}

# Expand when needed
combinations = expand_model_configurations(MODEL_SETTINGS)
```

## Real-World Examples

### Quick Development Testing
```python
# Test with 2 learning rates, keep everything else simple
MODEL_SETTINGS['google/t5gemma-s-s-ul2']['training']['learning_rate'] = [3e-5, 5e-5]
```

### Production Optimization
```python
# Comprehensive search across key parameters
MODEL_SETTINGS['google/t5gemma-2b-2b-ul2-it'].update({
    'training': {
        'learning_rate': [1e-5, 3e-5, 5e-5],
        'weight_decay': [0.0, 0.01, 0.03],
        'train_batch_size': [1, 2] if not USE_TPU else [3, 6],
        'use_bf16': [True, False],
    },
    'inference': {
        'num_beams': [1, 2],
        'temperature': [0.0, 0.1]
    }
})
# Creates 3×3×2×2×2×2 = 144 combinations
```

### Ensemble Control Study
```python
# Study different ensemble configurations
MODEL_SETTINGS['google/t5gemma-2b-2b-ul2-it']['ensembling'] = {
    'enable_self_ensemble': [True, False],
    'enable_model_ensemble': [True, False], 
    'enable_run_tracking': [True, False]
}
# Test all 8 combinations of ensemble settings
```

## Troubleshooting

### No Grid Search Detected
- Ensure lists have more than one element: `[value]` won't trigger, `[value1, value2]` will
- Check that parameters are in the correct model configuration structure

### Too Many Combinations
- Start small with 2-3 values per parameter
- Use conditional logic to reduce combinations based on context
- Consider separate runs for different parameter groups

### Parameter Not Applied
- Verify parameter names match exactly what's expected in the model settings
- Check the section (training/inference/general/ensembling) is correct

## Migration from Old System

If you have existing grid search code:

1. **Remove**: Delete imports of `GridSearch`, `create_grid_search`, etc.
2. **Replace**: Convert parameter grids to list values in model settings
3. **Simplify**: Use `expand_model_configurations()` instead of complex grid classes

### Before
```python
from src.modules.config import create_grid_search
gs = create_grid_search(custom_grids={'test': {'learning_rate': [1e-5, 3e-5]}})
```

### After  
```python
MODEL_SETTINGS['your_model']['training']['learning_rate'] = [1e-5, 3e-5]
combinations = expand_model_configurations(MODEL_SETTINGS)
```

## Conclusion

The implicit grid search system provides a much simpler way to test parameter combinations:

1. **No setup required** - just use lists in your config
2. **Automatic detection** - system finds and logs combinations
3. **Clean integration** - works with existing model settings
4. **Flexible usage** - any parameter in any section can be a list

Start with small parameter sweeps and gradually expand as you identify the most important parameters to optimize!