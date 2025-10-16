# Augmentation Framework Guide

This guide explains how to use and extend the flexible augmentation framework in the ARC Prize 2025 solution.

## Overview

The augmentation framework provides:
- **Modular augmentation types**: Easy to add new augmentation strategies
- **TTT/Inference separation**: Different augmentations for training vs inference
- **Reversible/Non-reversible support**: Control which augmentations can be decoded
- **Weighted sampling**: Configure relative frequency of augmentation types
- **Backward compatibility**: Works with existing code
- **Enhanced grid combination**: Proper handling of different board dimensions with dominant color padding

## Current Augmentation Types

### 1. Combine ⭐ (Currently Enabled)
- **Description**: Combines multiple riddles by merging training pairs and test boards
- **Reversible**: Yes (can split combined outputs back into constituent parts)
- **Use cases**: TTT and Inference
- **Weight**: 0.3
- **Status**: ✅ **Enabled** - Primary augmentation type
- **Recent Improvements**: 
  - Fixed grid combination to use dominant color padding instead of zeros
  - Enhanced TTT training examples with proper combined input-output pairs
  - Improved visualization with verification information

### 2. Combined/Geometric-Color (Primary Framework) ⭐
- **Description**: Geometric + color transformations (like original system)
- **Reversible**: Yes
- **Use cases**: TTT and Inference
- **Weight**: 1.0
- **Status**: ✅ **Enabled** - Primary augmentation strategy
- **Training Shuffle**: ✅ **Always shuffles training examples** for better diversity

### 3. Geometric Only
- **Description**: Rotation and mirroring transformations only
- **Reversible**: Yes
- **Use cases**: TTT and Inference
- **Weight**: 1.0
- **Status**: ⚠️ **Disabled** (use Combined instead)

### 4. Color Only
- **Description**: Color permutations only
- **Reversible**: Yes
- **Use cases**: TTT and Inference
- **Weight**: 1.0
- **Status**: ⚠️ **Disabled** (use Combined instead)

### 5. Order Permutation ⭐
- **Description**: Shuffle training example order (specialized augmentation)
- **Reversible**: No
- **Use cases**: TTT only (not inference)
- **Weight**: 0.8
- **Status**: ✅ **Enabled** - Specialized order shuffling for TTT
- **Training Shuffle**: ✅ **Explicitly designed for training order permutation**

### 6. Noise Addition
- **Description**: Add random noise to grids
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 0.2
- **Status**: ⚠️ **Disabled by default**

### 7. Random Cropping
- **Description**: Crop grids to smaller sizes
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 0.1
- **Status**: 🔧 **Available but commented out**

### 8. Duplicate
- **Description**: Creates extra copies of the same riddle
- **Reversible**: No
- **Use cases**: TTT and Inference
- **Weight**: 1.0
- **Status**: ⚠️ **Disabled by default**

### 9. Mixup ⭐
- **Description**: Combines tasks by adding numbers mod 10
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 1.0
- **Status**: ✅ **Enabled** - Active for TTT when task pool available
- **Training Shuffle**: ✅ **Always shuffles mixed training examples**

### 10. Input-Output Swap
- **Description**: Swaps input and output grids with configurable probability
- **Reversible**: No
- **Use cases**: TTT only
- **Weight**: 0.2
- **Status**: 🔧 **Available but commented out**

## Configuration

Edit `src/modules/config/augmentation.py` to configure augmentations:

```python
AUGMENTATION_CONFIG = {
    'geometric_color': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'description': 'Combined geometric + color augmentation (like original system)'
    },
    'order': {
        'enabled': True,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.8,
        'description': 'Training example order permutation (non-reversible)'
    },
    'combine': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'max_tasks_to_combine': 3,
        'test_board_combination_methods': ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical'],
        'augment_train_pairs': True,  # Set to False to only combine test pairs
        'description': 'Combines multiple riddles by merging training pairs and test boards in various ways'
    },
    'mixup': {
        'enabled': True,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 1.0,
        'description': 'Mixup augmentation that combines tasks by adding numbers mod 10'
    }
}
```

### Configuration Options

- **enabled**: Whether this augmentation type is active
- **reversible**: Whether the augmentation can be decoded/reversed
- **use_for_ttt**: Use in TTT (Test-Time Training) dataset generation
- **use_for_inference**: Use in inference dataset generation
- **weight**: Relative frequency (higher = more frequent)
- **weight_ttt / weight_inference**: Optional specialized weights per use-case (fallback to `weight`)
- **aug_before_with**: Optional chaining hook; runs the named augmentation before this one
- **description**: Human-readable description

#### Chaining with `aug_before_with`

Some augmentations benefit from running a reversible normalization step first (e.g., geometric/color) before a complex or non-reversible augmentation. You can specify:

```python
AUGMENTATION_CONFIG['mixup']['aug_before_with'] = 'geometric_color'
AUGMENTATION_CONFIG['combine']['aug_before_with'] = 'geometric_color'
```

When set, the manager will:
- Generate k pre-augmented tasks with the specified augmentation.
- Apply the target augmentation to each pre-augmented task.
- Compose decoders into a chain so decoding applies in the correct order.

Decoder format for chains:

```python
decoder = {
  'type': 'chain',
  'sequence': [ decoder_for_target_aug, decoder_for_pre_aug ]
}
```

Decoding order follows the sequence as listed; each sub-decoder is applied in turn, which reverses the application order.

Note: If the target augmentation is non-reversible (e.g., mixup), only the reversible parts are undone.

## Training Example Shuffling ⭐

**All augmentation types now automatically shuffle training examples** to prevent models from learning spurious patterns based on training example order.

### How It Works

1. **During Augmentation**: After transforming training examples, they are shuffled using Python's `random.shuffle()`
2. **Order Independence**: Models learn to be robust to training example presentation order
3. **Better Generalization**: Prevents overfitting to specific ordering patterns
4. **Consistent Implementation**: Applied across all augmentation types for consistency

### Benefits

- **Improved Robustness**: Models don't rely on specific training example ordering
- **Better Generalization**: Reduces overfitting to presentation patterns
- **More Realistic**: Real-world tasks don't have predetermined example orders
- **Enhanced Diversity**: Each augmentation variant has a different training example order

### Implementation

```python
# Example from geometric_color augmentation
transformed_train = []
for ex in train_examples:
    if self._validate_example(ex):
        transformed_train.append({
            'input': encoder(ex['input']),
            'output': encoder(ex['output'])
        })

# Shuffle training examples for better diversity
shuffle(transformed_train)

augmented_task = {
    'train': transformed_train,
    'test': [{'input': transformed_test_input}]
}
```

### Specialized Order Augmentations

In addition to automatic shuffling, specialized augmentation types focus on order manipulation:

- **OrderAugmentation**: Creates multiple variants with different training example orders
- **CombineAugmentation**: Shuffles after merging training examples from multiple tasks

## Combine Augmentation Details ⭐

The combine augmentation is the current primary augmentation technique that merges multiple ARC tasks into a single mega-task. This creates complex training examples that help models learn to handle multiple patterns simultaneously.

### How It Works

1. **Training Pair Combination**: All training examples from multiple tasks are merged into one large training set
2. **Test Board Combination**: Test input grids are combined using various spatial arrangements
3. **Output Generation**: The model must produce outputs that solve all the combined sub-problems
4. **Enhanced TTT Training**: Creates combined input-output pairs for proper Test-Time Training

### Combination Methods

#### 1. Horizontal Combination
Combines grids side by side with proper dimension handling:

```python
def _combine_grids_horizontally(self, grids):
    """Combine grids side by side, filling extra space with dominant color."""
    # Find the most frequent color for padding
    dominant_color = self._get_dominant_color(grid)
    # Combine grids using dominant color for padding short grids
```

#### 2. Vertical Combination
Stacks grids on top of each other with width normalization:

```python
def _combine_grids_vertically(self, grids):
    """Stack grids on top of each other, filling extra space with dominant color."""
    # Find maximum width and pad narrower grids with dominant color
```

#### 3. Color Separator Combination
Combines grids with colored separator lines:

```python
def _combine_grids_with_separator(self, grids, separator_color=9):
    """Combine grids with colored separator lines, filling extra space with dominant color."""
    # Use separator color (default: 9) between grids
    # Pad with dominant color of each grid
```

### Recent Improvements

1. **Dominant Color Padding**: Grids now use the most frequent color for padding instead of zeros
2. **Enhanced Dimension Handling**: Proper support for grids of different sizes
3. **TTT Training Enhancement**: Creates combined input-output training pairs
4. **Improved Visualization**: Shows verification information in dataset visualization

### Configuration Options

- **max_tasks_to_combine**: Maximum number of tasks to merge (default: 3)
- **test_board_combination_methods**: List of combination methods ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical']
- **augment_train_pairs**: Whether to augment/combine training pairs (default: True). If False, only test pairs are combined
- **enabled**: Set to `True` to enable (currently enabled)
- **weight**: Relative frequency (1.0)

### Use Cases

1. **Multi-Pattern Learning**: Training on tasks requiring understanding of multiple transformation patterns
2. **Spatial Reasoning**: Learning to work with larger, more complex grid arrangements
3. **Context Switching**: Developing ability to handle different sub-problems within one context
4. **Robustness Training**: Handling grids of varying dimensions and complexity

### Training Pair Augmentation Control

The `augment_train_pairs` option controls whether training examples are also combined spatially:

#### When `augment_train_pairs = True` (Default)
- Both training and test examples are combined using the same method
- Training examples from multiple task variants are spatially combined
- Results in larger, more complex training examples that match test complexity
- Best for models that need to learn complex spatial relationships

#### When `augment_train_pairs = False`
- Only test examples are combined spatially
- Training examples remain in their original, simpler form
- The model learns from simple examples but must generalize to complex test cases
- Useful when you want to test the model's ability to generalize from simple to complex patterns

**Example Usage:**
```python
# To disable training pair augmentation
AUGMENTATION_CONFIG = {
    'combine': {
        'enabled': True,
        'augment_train_pairs': False,  # Only combine test pairs
        # ... other settings
    }
}
```

### Decoder Requirements

The combine augmentation stores metadata for reversibility:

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
3. **Separator Split**: Find separator lines and split between them

## Testing and Visualization

### Running Tests

```bash
# Test augmentation framework
python src/tests/test_augmentation_framework.py

# Generate dataset visualizations
python -m src.tests.test_dataset_visualization_enhanced --plots-per-aug 20 --port 8250
```

### Visualization Features

The enhanced visualization now includes:
- **Original Task References**: Shows original riddle for each augmented item
- **Verification Information**: Displays decoder details and augmentation parameters
- **Multiple Augmentation Types**: Groups by augmentation type when using `--plots-per-aug`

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
```

### Step 2: Register Augmentation

Add to `AugmentationManager`:

```python
class AugmentationManager:
    def __init__(self):
        self.augmentations = {
            'combine': CombineAugmentation(),
            'my_augmentation': MyAugmentation(),  # Add here
            # ... other augmentations
        }
```

### Step 3: Add Configuration

Add to `AUGMENTATION_CONFIG` in `src/modules/config/augmentation.py`:

```python
AUGMENTATION_CONFIG = {
    'my_augmentation': {
        'enabled': True,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.3,
        'description': 'My custom augmentation'
    },
    # ... existing augmentations
}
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

### Graph-Constrained Generation (optional)
- Set `graph_decode.enabled: true` in a model’s inference config to attach a generation-time constraint that enforces the ARC header + row format while decoding logits.
- When enabled, the logits processor blocks tokens that would violate the inferred grid shape or palette, helping beams stay on-structure without changing prompts or downstream decoders.
- Additional knobs (`graph_decode.enforce_header`) let you relax header parity checks for experimentation; use cautiously and monitor logs for masked-sequence counts.
- Internally the system uses `decode_graph.ArcDecodeGraph` to parse the emitted text one character at a time. The graph derives the expected height/width from the header and restricts logits for each beam to the palette specified. Invalid beams are forced toward EOS, keeping the existing decoding/voting code path intact.

**Future extensions:** you can extend the graph to incorporate task-aware palettes (e.g., only colours observed in the prompt), add penalties instead of hard masks, or expose more knobs such as `allow_partial_rows` for exploratory decoding. Contributions in `src/modules/decode_graph.py` and `src/modules/generation/graph_logits_processor.py` are straightforward—each new rule simply adjusts the allowed-character set before logits are masked.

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
    augmented_tasks.append(augmented_task)
except Exception as e:
    debug_print(f"Error in augmentation {i}: {e}")
    continue  # Skip failed augmentation
```

### 3. Dimension Handling
For grid combinations, use dominant color padding:
```python
def _get_dominant_color(self, grid: List[List[int]]) -> int:
    """Get the most frequent color in a grid."""
    color_counts = {}
    for row in grid:
        for cell in row:
            color_counts[cell] = color_counts.get(cell, 0) + 1
    return max(color_counts.keys(), key=lambda k: color_counts[k])
```

### 4. Debugging
Use `debug_print()` for debugging information:
```python
from modules.config import debug_print
debug_print(f"Applied {self.name} augmentation with params: {params}")
```

## Performance Considerations

1. **Caching**: Consider caching expensive transformations
2. **Lazy Loading**: Generate augmentations on-demand
3. **Batch Processing**: Process multiple augmentations together
4. **Memory Usage**: Be mindful of memory with large datasets
5. **Dominant Color Calculation**: Cache color frequency calculations for large grids

## Migration from Original System

The framework maintains backward compatibility:
- `get_n_augs()` from `transformations.py` still works
- Legacy decoder format is supported
- Existing code requires no changes

To fully utilize new features:

```python
# Old
from modules.transformations import get_n_augs
augs, decoders = get_n_augs(task, 5)

# New (recommended)
from modules.augmentation_framework import get_n_augs_flexible
augs, decoders = get_n_augs_flexible(task, 5, 'inference')
```

## Current Status and Recommendations

### Production Configuration (Updated)
- ✅ **Multiple augmentation types enabled** - Geometric-color, order, combine, and mixup
- ✅ **Automatic training shuffling** - All augmentations now shuffle training examples
- ✅ **Legacy system migrated** - Single unified augmentation framework
- ✅ **Enhanced visualization** - Shows verification information and original references
- ✅ **Backward compatibility** - Legacy functions redirect to new system

### Next Steps
1. **Monitor augmentation performance**: Use visualization tools to verify augmentation quality
2. **Tune weights and parameters**: Adjust augmentation weights based on performance metrics
3. **Experiment with additional types**: Enable noise, crop, or input-output swap if needed
4. **Add custom augmentations**: Implement domain-specific transformations for specific patterns

This framework provides a robust foundation for augmentation experimentation while maintaining compatibility with existing code and providing enhanced debugging capabilities.
