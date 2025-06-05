# Augmentation Framework Guide

This guide explains how to use and extend the flexible augmentation framework in the ARC Prize 2025 solution.

## Overview

The new augmentation framework provides:
- **Modular augmentation types**: Easy to add new augmentation strategies
- **TTT/Inference separation**: Different augmentations for training vs inference
- **Reversible/Non-reversible support**: Control which augmentations can be decoded
- **Weighted sampling**: Configure relative frequency of augmentation types
- **Backward compatibility**: Works with existing code

## Current Augmentation Types

### 1. Combined (Default)
- **Description**: Geometric + color transformations (like original system)
- **Reversible**: Yes
- **Use cases**: TTT and Inference
- **Weight**: 1.0

### 2. Geometric Only
- **Description**: Rotation and mirroring transformations only
- **Reversible**: Yes
- **Use cases**: TTT and Inference
- **Weight**: 1.0
- **Status**: Disabled (use Combined instead)

### 3. Color Only
- **Description**: Color permutations only
- **Reversible**: Yes
- **Use cases**: TTT and Inference
- **Weight**: 1.0
- **Status**: Disabled (use Combined instead)

### 4. Order Permutation
- **Description**: Shuffle training example order
- **Reversible**: No
- **Use cases**: TTT only (not inference)
- **Weight**: 0.5

### 5. Noise Addition
- **Description**: Add random noise to grids
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 0.2
- **Status**: Disabled by default

### 6. Random Cropping
- **Description**: Crop grids to smaller sizes
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 0.3
- **Status**: Disabled by default

## Configuration

Edit `src/modules/config.py` to configure augmentations:

```python
AUGMENTATION_CONFIG = {
    'combined': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'description': 'Combined geometric + color augmentation'
    },
    'noise': {
        'enabled': False,  # Enable/disable this augmentation
        'reversible': False,
        'use_for_ttt': True,    # Use for TTT training
        'use_for_inference': False,  # Don't use for inference
        'weight': 0.2,  # Relative frequency
        'description': 'Add random noise to grids'
    }
}
```

### Configuration Options

- **enabled**: Whether this augmentation type is active
- **reversible**: Whether the augmentation can be decoded/reversed
- **use_for_ttt**: Use in TTT (Test-Time Training) dataset generation
- **use_for_inference**: Use in inference dataset generation
- **weight**: Relative frequency (higher = more frequent)
- **description**: Human-readable description

## Adding New Augmentation Types

### Step 1: Create Augmentation Class

Create a new class in `src/modules/augmentation_framework.py`:

```python
class MyAugmentation(AugmentationBase):
    """My custom augmentation."""
    
    def __init__(self):
        super().__init__("my_augmentation", reversible=False)
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate augmented versions of a task."""
        if not self._validate_task(task):
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        for i in range(num_variants):
            try:
                # Your augmentation logic here
                augmented_task = self._transform_task(task)
                decoder_desc = {'type': 'my_augmentation', 'param': value}
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
            except Exception as e:
                debug_print(f"Error in my_augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Apply decoder to reverse the augmentation."""
        if not self.reversible:
            return grid  # Non-reversible augmentation
        
        # Your decoder logic here
        return decoded_grid
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        # Add validation logic
        return True
    
    def _transform_task(self, task: Dict) -> Dict:
        """Apply your transformation to the task."""
        # Your transformation logic here
        return transformed_task
```

### Step 2: Register Augmentation

Add your augmentation to the `AugmentationManager` in the `__init__` method:

```python
class AugmentationManager:
    def __init__(self):
        self.augmentations = {
            'combined': CombinedAugmentation(),
            'geometric': GeometricAugmentation(),
            'color': ColorAugmentation(),
            'order': OrderAugmentation(),
            'noise': NoiseAugmentation(),
            'crop': CropAugmentation(),
            'my_augmentation': MyAugmentation(),  # Add your augmentation here
        }
```

### Step 3: Add Configuration

Add configuration to `AUGMENTATION_CONFIG` in `src/modules/config.py`:

```python
AUGMENTATION_CONFIG = {
    # ... existing augmentations ...
    'my_augmentation': {
        'enabled': True,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.3,
        'description': 'My custom augmentation'
    }
}
```

### Step 4: Test Your Augmentation

Create a test or use the existing test framework:

```python
# Test with a simple task
manager = AugmentationManager()
task = {
    'train': [{'input': [[0, 1]], 'output': [[1, 0]]}],
    'test': [{'input': [[1, 0]]}]
}

augmented_tasks, decoders = manager.generate_augmentations(task, 2, 'ttt')
print(f"Generated {len(augmented_tasks)} augmentations")
```

## Usage Examples

### Basic Usage

```python
from modules.augmentation_framework import get_n_augs_flexible

# Generate TTT augmentations
ttt_augs, ttt_decoders = get_n_augs_flexible(task, 5, 'ttt')

# Generate inference augmentations  
inf_augs, inf_decoders = get_n_augs_flexible(task, 10, 'inference')
```

### Direct Manager Usage

```python
from modules.augmentation_framework import AugmentationManager

manager = AugmentationManager()

# Get enabled augmentations for TTT
ttt_augs = manager.get_augmentations_for_use_case('ttt')
print([aug.name for aug in ttt_augs])

# Generate augmentations
augmented_tasks, decoders = manager.generate_augmentations(task, 5, 'ttt')
```

### Applying Decoders

```python
from modules.augmentation_framework import apply_decoder_description_flexible

# Apply decoder to reverse transformation
decoded_grid = apply_decoder_description_flexible(prediction_grid, decoder_desc)
```

## Best Practices

### 1. Validation
Always validate input tasks and examples:
```python
def _validate_task(self, task: Dict) -> bool:
    test_examples = task.get('test', [])
    return (
        isinstance(test_examples, list) and 
        len(test_examples) > 0 and 
        isinstance(test_examples[0], dict) and 
        'input' in test_examples[0] and 
        is_grid(test_examples[0]['input'])
    )
```

### 2. Error Handling
Handle errors gracefully:
```python
try:
    augmented_task = self._transform_task(task)
    # ... validation ...
    augmented_tasks.append(augmented_task)
except Exception as e:
    debug_print(f"Error in augmentation {i}: {e}")
    continue  # Skip failed augmentation
```

### 3. Reversibility
For non-reversible augmentations:
```python
def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
    """Non-reversible augmentation returns grid as-is."""
    return grid
```

### 4. Performance
Use efficient transformations and avoid deep copying when possible.

### 5. Debugging
Use `debug_print()` for debugging information:
```python
from modules.config import debug_print
debug_print(f"Applied {self.name} augmentation with params: {params}")
```

## Backward Compatibility

The framework maintains backward compatibility:
- `get_n_augs()` from `transformations.py` still works
- Legacy decoder format is supported
- Existing code requires no changes

## Common Augmentation Ideas

### 1. Scale/Resize
```python
def _scale_grid(self, grid, scale_factor):
    # Implement grid scaling
    pass
```

### 2. Pattern Injection
```python
def _inject_pattern(self, grid, pattern):
    # Add specific patterns to grids
    pass
```

### 3. Symmetry Breaking
```python
def _break_symmetry(self, grid):
    # Intentionally break grid symmetries
    pass
```

### 4. Context Masking
```python
def _mask_context(self, grid, mask_prob):
    # Mask parts of the grid
    pass
```

### 5. Multi-step Transformations
```python
def _multi_step_transform(self, grid, steps):
    # Apply sequence of transformations
    pass
```

## Testing

Run the augmentation test suite:
```bash
python src/tests/test_augmentation_framework.py
```

This tests:
- Framework functionality
- Configuration loading
- TTT vs inference separation
- Backward compatibility
- Decoder application

## Debugging

Enable debug mode in `config.py`:
```python
DEBUG_MODE = True
```

This will show detailed logging of augmentation generation and application.

## Performance Considerations

1. **Caching**: Consider caching expensive transformations
2. **Lazy Loading**: Generate augmentations on-demand
3. **Batch Processing**: Process multiple augmentations together
4. **Memory Usage**: Be mindful of memory with large datasets

## Migration from Original System

The new system is backward compatible, but to fully utilize new features:

1. **Replace direct calls**:
   ```python
   # Old
   from modules.transformations import get_n_augs
   augs, decoders = get_n_augs(task, 5)
   
   # New
   from modules.augmentation_framework import get_n_augs_flexible
   augs, decoders = get_n_augs_flexible(task, 5, 'inference')
   ```

2. **Update configurations**: Use `AUGMENTATION_CONFIG` instead of hardcoded values

3. **Separate TTT/Inference**: Specify use case explicitly

This framework provides the foundation for extensive augmentation experimentation while maintaining compatibility with existing code.