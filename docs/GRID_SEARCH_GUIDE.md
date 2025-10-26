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
from src.modules.config import detect_list_parameters, MODEL_SETTINGS

# Check if current configuration has implicit grid search
has_grid = bool(detect_list_parameters(MODEL_SETTINGS))
if has_grid:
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

### Paired (Zipped) Parameters

Sometimes parameters should move together instead of forming a full cartesian product
(e.g. LoRA `r` and `alpha`). Use the reserved `_grid_zip_groups` key to zip related
lists by index:

```python
'training': {
    'lora': {
        '_grid_zip_groups': [['r', 'alpha']],
        'enabled': True,
        'r': [8, 16],        # Pair with alpha
        'alpha': [16, 32],   # Pair with r
        'dropout': [0.0, 0.1]
    }
}
# Creates 2 (zipped r/alpha pairs) × 2 (dropout) = 4 combinations
```

`_grid_zip_groups` can live at any level in the model configuration. Use dotted paths
when the paired values are in different sub-dicts:

```python
MODEL_SETTINGS['modelA'] = {
    '_grid_zip_groups': [['training.learning_rate', 'training.weight_decay']],
    'training': {
        'learning_rate': [1e-5, 3e-5],
        'weight_decay': [0.01, 0.02],
    },
}
# Produces (1e-5, 0.01) and (3e-5, 0.02)
```

The helper removes `_grid_zip_groups` before each run, so your pipeline sees only the
resolved scalar values.

### Repeat Runs for Statistical Confidence

Pass `--repeat N` (or `REPEAT=N make implicit-grid`) to re-run every detected
combination multiple times:

```bash
python -m src.main_implicit_grid_search --repeat 3 --max-combinations 4
```

Each run appears in the HTML/JSON reports with its unique run ID along with the base
combination it came from, making it easy to compare variance across repeats.

Customize the underlying pipeline `RUN_TITLE` with the `RUN_TITLE` variable or the
`--run-title` flag. The value can be a template that references `{combo_id}`,
`{base_combo_id}`, `{repeat_index}`, `{repeat_number}`, `{repeat_count}`, and `{run_index}`:

```bash
make implicit-grid REPEAT=3 RUN_TITLE="LoRA Sweep {combo_id} (repeat {repeat_number})"
```

## Mini LR Grid Search Inside `make run`

Once you are happy with a shortlist of learning rates, you can let the main pipeline
(`make run`) try them automatically before inference. Add a `training.mini_lr_grid`
block to the target model config:

```python
"training": {
    "learning_rate": 5e-5,
    "mini_lr_grid": {
        "enabled": True,
        "values": [3e-5, 5e-5, 7e-5],
        "metric": ["loss_train_min", "loss_train_final"],
        "max_trials": 3
    }
}
```

Key fields:
- `values`: explicit list of candidate rates (accepts strings like `'base'` or `'0.8x'`).
- `multipliers`: optional scale factors applied to the base LR; can be combined with `values`.
- `num_trials`/`min`/`max`: generate evenly spaced candidates when you prefer ranges
  (log spacing by default, set `spacing="linear"` for arithmetic spacing).
- `metric`/`metrics`: priority-ordered list of keys from `training_metrics.json` – the
  orchestrator picks the lowest non-null value, defaulting to `loss_train_min`.
- `max_trials`: limit how many candidates run (useful when `values` is large).

For each candidate the pipeline fine-tunes into an isolated reload directory, captures
training metrics, and keeps the checkpoint with the best metric. The winning weights are
copied into `RELOAD_PATH`, so subsequent inference sees the chosen learning rate without
additional changes. All temporary directories are cleaned up automatically.
Optional extras within `mini_lr_grid`:
- `ttt_items` / `limit_examples` / `max_examples`: cap how many TTFT rows each trial consumes (handy when `TEST_MODE_TTT_ITEMS` is large).
- `max_steps` / `steps`: stop each trial after a fixed number of optimizer steps regardless of dataset size.
- `interpolation`: set to `"quadratic"` to fit a parabola in log(LR) space and request a refined candidate (defaults to off).
- `interpolation_verify`: run an additional confirmation trial at the interpolated LR (defaults to on); combine with `interpolation_min_rel_distance` to skip refinements that are already near sampled values.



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

### Old System (Legacy, removed)
```python
# Legacy explicit grid helpers (create_grid_search, GridSearch) were removed.
# Use list-valued parameters + expand_model_configurations instead.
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

### Before (legacy API, removed)
```python
# old_create_grid_search(custom_grids={...})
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
