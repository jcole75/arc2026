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
- **Weight**: 0.1
- **Status**: Enabled by default

### 7. Duplicate
- **Description**: Creates extra copies of the same riddle
- **Reversible**: No
- **Use cases**: TTT and Inference
- **Weight**: 1.0
- **Status**: Disabled by default

### 8. Mixup
- **Description**: Combines tasks by adding numbers mod 10
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 0.1
- **Status**: Enabled by default

### 9. Input-Output Swap
- **Description**: Swaps input and output grids with configurable probability
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 0.2
- **Status**: Enabled by default

### 10. Combine
- **Description**: Combines multiple riddles by merging training pairs and test boards
- **Reversible**: Yes (can split combined outputs back into constituent parts)
- **Use cases**: TTT and Inference
- **Weight**: 0.1
- **Status**: Can be enabled for experimental use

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
    },
    'combine': {
        'enabled': False,  # Enable for experimental use
        'reversible': True,   # Can be reversed by splitting the combined output
        'use_for_ttt': True,
        'use_for_inference': True,  # Now usable for inference since it's reversible
        'weight': 0.1,  # Relative frequency
        'max_tasks_to_combine': 3,  # Maximum number of tasks to combine
        'test_board_combination_methods': ['horizontal', 'vertical', 'color_separator'],
        'description': 'Combines multiple riddles by merging training pairs and test boards'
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

## Combine Augmentation Details

The combine augmentation is a powerful technique that merges multiple ARC tasks into a single mega-task. This creates complex training examples that can help models learn to handle multiple patterns simultaneously.

### How It Works

1. **Training Pair Combination**: All training examples from multiple tasks are merged into one large training set
2. **Test Board Combination**: Test input grids are combined using various spatial arrangements
3. **Output Generation**: The model must produce outputs that solve all the combined sub-problems

### Combination Methods

#### Horizontal Combination
```python
def _combine_grids_horizontally(self, grids):
    """Combine grids side by side"""
    max_height = max(len(grid) for grid in grids)
    combined_grid = []
    for row_idx in range(max_height):
        combined_row = []
        for grid in grids:
            if row_idx < len(grid):
                combined_row.extend(grid[row_idx])
            else:
                # Pad with zeros if grid is shorter
                combined_row.extend([0] * len(grid[0]))
        combined_grid.append(combined_row)
    return combined_grid
```

#### Vertical Combination
```python
def _combine_grids_vertically(self, grids):
    """Stack grids on top of each other"""
    combined_grid = []
    for grid in grids:
        combined_grid.extend(grid)
    return combined_grid
```

#### Color Separator Combination
```python
def _combine_grids_with_separator(self, grids, separator_color=9):
    """Combine grids with colored separator lines"""
    combined_grid = []
    max_width = max(len(grid[0]) for grid in grids if grid)
    
    for i, grid in enumerate(grids):
        if i > 0:
            # Add horizontal separator
            separator_row = [separator_color] * max_width
            combined_grid.append(separator_row)
        
        # Add grid (pad if necessary)
        for row in grid:
            padded_row = row + [0] * (max_width - len(row))
            combined_grid.append(padded_row)
    
    return combined_grid
```

### Configuration Options

- **max_tasks_to_combine**: Maximum number of tasks to merge (default: 3)
- **test_board_combination_methods**: List of combination methods to randomly choose from
- **enabled**: Set to `True` to enable this experimental augmentation
- **weight**: Relative frequency compared to other augmentations

### Use Cases

1. **Multi-Pattern Learning**: Training on tasks that require understanding multiple transformation patterns
2. **Spatial Reasoning**: Learning to work with larger, more complex grid arrangements
3. **Context Switching**: Developing ability to handle different sub-problems within one context

### Decoder Requirements

To make the combine augmentation reversible, the decoder must store metadata about how the original grids were combined:

```python
decoder_desc = {
    'type': 'combine',
    'method': 'horizontal',  # or 'vertical', 'color_separator'
    'num_combined': 3,
    'original_sizes': [
        {'width': 5, 'height': 4},  # First task dimensions
        {'width': 3, 'height': 4},  # Second task dimensions  
        {'width': 6, 'height': 4}   # Third task dimensions
    ],
    'separator_color': 9  # For color_separator method
}
```

### Decoding Process

1. **Horizontal Split**: Use original widths to split the combined output column-wise
2. **Vertical Split**: Use original heights to split the combined output row-wise
3. **Separator Split**: Find separator lines and split between them, using original dimensions for validation

### Multi-Task Outputs

The decoder can handle two approaches:
- **Single Task**: Return only the first sub-task's solution (current implementation)
- **Multi-Task**: Return all sub-task solutions (requires framework extension)

### Implementation Example

```python
class CombineAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("combine", reversible=False)
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        # Select tasks to combine (would need access to task pool)
        # For now, duplicate the current task multiple times with variations
        augmented_tasks = []
        decoder_descriptions = []
        
        config = AUGMENTATION_CONFIG.get('combine', {})
        max_combine = config.get('max_tasks_to_combine', 3)
        methods = config.get('test_board_combination_methods', ['horizontal'])
        
        for i in range(num_variants):
            try:
                # Create a synthetic combined task
                method = random.choice(methods)
                num_to_combine = random.randint(2, max_combine)
                
                combined_task, original_sizes = self._create_combined_task(task, num_to_combine, method)
                decoder_desc = {
                    'type': 'combine',
                    'method': method,
                    'num_combined': num_to_combine,
                    'original_sizes': original_sizes,  # Store original grid dimensions
                    'separator_color': 9 if method == 'color_separator' else None
                }
                
                augmented_tasks.append(combined_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in combine augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Split the combined output back into constituent parts"""
        method = decoder_desc.get('method', 'horizontal')
        num_combined = decoder_desc.get('num_combined', 2)
        original_sizes = decoder_desc.get('original_sizes', [])
        
        if method == 'horizontal':
            return self._split_grid_horizontally(grid, original_sizes)
        elif method == 'vertical':
            return self._split_grid_vertically(grid, original_sizes)
        elif method == 'color_separator':
            return self._split_grid_with_separator(grid, original_sizes)
        
        return grid  # Fallback to original if splitting fails
    
    def _split_grid_horizontally(self, grid, original_sizes):
        """Split horizontally combined grid back into parts"""
        if not original_sizes:
            return grid
        
        split_grids = []
        col_offset = 0
        
        for width in original_sizes:
            part_grid = []
            for row in grid:
                if col_offset + width <= len(row):
                    part_row = row[col_offset:col_offset + width]
                    part_grid.append(part_row)
            split_grids.append(part_grid)
            col_offset += width
        
        # Return the first part (or could return all parts for multi-task)
        return split_grids[0] if split_grids else grid
    
    def _split_grid_vertically(self, grid, original_sizes):
        """Split vertically combined grid back into parts"""
        if not original_sizes:
            return grid
        
        split_grids = []
        row_offset = 0
        
        for height in original_sizes:
            if row_offset + height <= len(grid):
                part_grid = grid[row_offset:row_offset + height]
                split_grids.append(part_grid)
            row_offset += height
        
        # Return the first part (or could return all parts for multi-task)
        return split_grids[0] if split_grids else grid
    
    def _split_grid_with_separator(self, grid, original_sizes, separator_color=9):
        """Split grid that was combined with color separators"""
        if not original_sizes:
            return grid
        
        split_grids = []
        row_offset = 0
        
        for i, height in enumerate(original_sizes):
            if i > 0:
                # Skip separator row
                row_offset += 1
            
            if row_offset + height <= len(grid):
                part_grid = grid[row_offset:row_offset + height]
                split_grids.append(part_grid)
            row_offset += height
        
        # Return the first part (or could return all parts for multi-task)
        return split_grids[0] if split_grids else grid
```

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

### 6. Task Combination (Combine Augmentation)
```python
def _combine_tasks(self, tasks, combination_method):
    # Combine multiple tasks into one mega-task
    # Methods: 'horizontal', 'vertical', 'color_separator'
    combined_task = {
        'train': [],
        'test': []
    }
    
    # Merge all training pairs
    for task in tasks:
        combined_task['train'].extend(task.get('train', []))
    
    # Combine test boards based on method
    test_boards = [task.get('test', [{}])[0].get('input', []) for task in tasks]
    
    if combination_method == 'horizontal':
        combined_test = self._combine_grids_horizontally(test_boards)
    elif combination_method == 'vertical':
        combined_test = self._combine_grids_vertically(test_boards)
    elif combination_method == 'color_separator':
        combined_test = self._combine_grids_with_separator(test_boards)
    
    combined_task['test'] = [{'input': combined_test}]
    return combined_task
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