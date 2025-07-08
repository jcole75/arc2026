# Combine and Mixup Augmentations - Technical Documentation

## Overview

This document provides a detailed technical explanation of two advanced data augmentation techniques implemented in the ARC Prize 2025 solution: **Combine Augmentation** and **Mixup Augmentation**. Both techniques enhance training diversity by creating composite tasks, but they operate using fundamentally different approaches.

## Table of Contents

1. [Mixup Augmentation](#mixup-augmentation)
2. [Combine Augmentation](#combine-augmentation)
3. [Configuration](#configuration)
4. [Usage and Integration](#usage-and-integration)
5. [Technical Implementation Details](#technical-implementation-details)
6. [Use Cases and Benefits](#use-cases-and-benefits)

---

## Mixup Augmentation

### Concept

Mixup augmentation combines two different ARC tasks by mathematically merging their grids using **modulo arithmetic**. This creates hybrid tasks that retain characteristics from both source tasks while generating entirely new pattern combinations.

### Core Algorithm

**Implementation Location**: `src/modules/augmentation_framework.py:581-691`

#### Grid Mixing Process

```python
def _mix_grids(self, grid1: List[List[int]], grid2: List[List[int]]) -> List[List[int]]:
    """Mix two grids by adding values mod 10."""
    # Pad grids to match the largest dimensions using dominant colors
    # Then perform element-wise addition with modulo 10
    mixed_row = [(val1 + val2) % 10 for val1, val2 in zip(row1, row2)]
```

**Mathematical Formula**: `new_value = (value1 + value2) % 10`

#### Key Characteristics

- **Non-Reversible**: Once mixed, original grids cannot be recovered
- **Dimension Handling**: Automatically pads to larger grid dimensions when sizes differ
- **Training Diversity**: Shuffles mixed training examples for additional variety
- **Task Pool Dependency**: Requires a pool of other tasks to mix with

#### Step-by-Step Process

1. **Task Selection**: Randomly select another task from the task pool
2. **Validation**: Ensure both tasks have valid structure and grids
3. **Dimension Standardization**: Pad smaller grids to match larger dimensions using dominant colors
4. **Training Example Mixing**:
   - Pair corresponding training examples from both tasks
   - Mix input grids: `mixed_input[i][j] = (input1[i][j] + input2[i][j]) % 10`
   - Mix output grids: `mixed_output[i][j] = (output1[i][j] + output2[i][j]) % 10`
5. **Test Input Mixing**: Apply same mixing logic to test inputs
6. **Shuffling**: Randomize order of mixed training examples

#### Example

**Task A Input Grid**:
```
[[1, 2],
 [3, 4]]
```

**Task B Input Grid** (different size):
```
[[5, 6, 7],
 [8, 9, 0],
 [1, 2, 3]]
```

**After Padding** (Task A padded to 3x3 using dominant color 1):
```
Task A: [[1, 2, 1],    Task B: [[5, 6, 7],
         [3, 4, 1],             [8, 9, 0],
         [1, 1, 1]]             [1, 2, 3]]
```

**Mixed Result**:
```
[[6, 8, 8],  # (1+5)%10=6, (2+6)%10=8, (1+7)%10=8
 [1, 3, 1],  # (3+8)%10=1, (4+9)%10=3, (1+0)%10=1
 [2, 3, 4]]  # (1+1)%10=2, (1+2)%10=3, (1+3)%10=4
```

### Configuration

```python
'mixup': {
    'enabled': True,
    'reversible': False,          # Cannot be undone
    'use_for_ttt': True,         # Used for Test-Time Training
    'use_for_inference': False,   # Not used for inference (non-reversible)
    'weight': 0.1,               # 10% probability in augmentation selection
    'description': 'Mixup augmentation that combines tasks by adding numbers mod 10'
}
```

---

## Combine Augmentation

### Concept

Combine augmentation creates **mega-tasks** by spatially arranging multiple ARC tasks into a single composite grid. Unlike mixup, this process is **fully reversible** - the combined output can be split back into constituent parts for multi-task ensemble voting.

### Core Algorithm

**Implementation Location**: `src/modules/augmentation_framework.py:913-1546`

#### Combination Methods

1. **Horizontal**: Place grids side-by-side
2. **Vertical**: Stack grids top-to-bottom  
3. **Color Separator Horizontal**: Stack vertically with separator rows
4. **Color Separator Vertical**: Place side-by-side with separator columns

#### Key Characteristics

- **Reversible**: Combined outputs can be split back into original parts
- **Multi-Task Training**: Merges training examples from multiple tasks
- **Ensemble Support**: Enables voting across multiple sub-task solutions
- **Size Validation**: Comprehensive checks prevent invalid combinations

#### Step-by-Step Process

1. **Task Variant Creation**: Generate enhanced variations of the base task
   - Original task (no modification)
   - Enhanced variants using transformations like:
     - Color shifts, mirroring, rotation, color inversion, color swapping
2. **Adaptive Training/Test Combination**: Create different combination strategies
   - **train_more**: Training examples use more combinations than test
   - **test_more**: Test examples use more combinations than training
   - **same**: Equal combinations for both (maintains consistency)
3. **Training Data Combination**: Spatially combine training examples using same method as test data
4. **Grid Combination**: Spatially arrange test grids using selected method
5. **Size Metadata Storage**: Record original dimensions for later splitting
6. **Validation**: Ensure combined result meets size and structure constraints

#### Combination Method Details

##### Horizontal Combination
```
Grid A: [[1,2]]    Grid B: [[3,4]]
Result: [[1,2,3,4]]
```

##### Vertical Combination  
```
Grid A: [[1,2]]    Grid B: [[3,4]]
Result: [[1,2],
         [3,4]]
```

##### Color Separator Horizontal Combination
```
Grid A: [[1,2]]    Grid B: [[3,4]]
Result: [[1,2],
         [9,9],    # Separator row (color 9)
         [3,4]]
```

##### Color Separator Vertical Combination
```
Grid A: [[1,2]]    Grid B: [[3,4]]
Result: [[1,2,9,3,4]]  # Separator column (color 9) between grids
```

#### Validation and Safety

The combine augmentation includes extensive validation:

- **Size Limits**: Combined grids cannot exceed 200x200 pixels
- **Structure Validation**: Ensures consistent row lengths and valid grid structure
- **Error Recovery**: Failed combinations are retried with different parameters
- **Memory Efficiency**: Prevents creation of excessively large composite grids

#### Decoding Process

**Splitting Algorithm**: `_split_combined_grid()`

1. **Method Detection**: Identify how the grid was originally combined
2. **Size Metadata**: Use stored dimensions to calculate split boundaries
3. **Safe Extraction**: Extract sub-grids with bounds checking
4. **Multi-Task Support**: Return all sub-grids for ensemble voting

### Configuration

```python
'combine': {
    'enabled': True,
    'reversible': True,                    # Can be reversed by splitting
    'use_for_ttt': True,                  # Used for Test-Time Training
    'use_for_inference': False,           # Disabled for inference
    'weight': 0.1,                        # 10% probability in augmentation selection
    'max_tasks_to_combine': 3,            # Maximum tasks per combination
    'test_board_combination_methods': ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical'],
    'description': 'Combines multiple riddles by merging training pairs and test boards'
}
```

---

## Technical Implementation Details

### Class Hierarchy

Both augmentations inherit from `AugmentationBase`:

```python
class MixupAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("mixup", reversible=False)

class CombineAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("combine", reversible=True)
```

### Core Methods

#### Mixup Augmentation
- `set_task_pool(tasks)`: Set available tasks for mixing
- `_mix_grids(grid1, grid2)`: Core mathematical mixing logic
- `augment(task, num_variants)`: Generate mixed variants
- `apply_decoder(grid, decoder_desc)`: Returns grid as-is (non-reversible)

#### Combine Augmentation
- `_create_combined_task()`: Generate synthetic mega-tasks
- `_validate_and_combine_grids()`: Safe grid combination with validation
- `_split_combined_grid()`: Reverse combination for decoding
- `apply_decoder_multi_task()`: Multi-task voting support

### Error Handling

Both augmentations implement robust error handling:

- **Graceful Degradation**: Failed augmentations are skipped without crashing
- **Retry Logic**: Multiple attempts with different parameters
- **Validation Chains**: Multi-level validation prevents invalid data
- **Debug Logging**: Comprehensive logging for troubleshooting

---

## Usage and Integration

### Augmentation Manager Integration

```python
class AugmentationManager:
    def __init__(self):
        self.augmentations = {
            'mixup': MixupAugmentation(),
            'combine': CombineAugmentation()
        }
    
    def set_task_pool_for_mixup(self, tasks: List[Dict]):
        """Set the task pool for mixup augmentation."""
        if 'mixup' in self.augmentations:
            self.augmentations['mixup'].set_task_pool(tasks)
```

### TTT (Test-Time Training) Usage

Both augmentations are primarily used during TTT:

1. **Dataset Generation**: Create augmented training examples
2. **Model Fine-tuning**: Train on mixed/combined tasks
3. **Pattern Recognition**: Learn complex cross-task patterns

### Inference Considerations

- **Mixup**: Not used for inference (irreversible)
- **Combine**: Disabled for inference (complexity concerns)
- **Future Enhancement**: Could enable combine for multi-task ensemble voting

---

## Use Cases and Benefits

### Mixup Augmentation Benefits

1. **Cross-Task Generalization**: Learn patterns that span multiple tasks
2. **Regularization**: Prevent overfitting to specific color/pattern combinations
3. **Robustness**: Handle tasks with mixed or noisy color schemes
4. **Data Efficiency**: Generate many variations from limited task pool

### Combine Augmentation Benefits

1. **Multi-Task Learning**: Train models to handle complex composite scenarios
2. **Scale Robustness**: Handle varying grid sizes and spatial arrangements
3. **Ensemble Voting**: Enable sophisticated multi-task solution voting
4. **Real-World Preparation**: Train for scenarios with multiple simultaneous patterns
5. **Adaptive Complexity**: Different combination strategies for training vs test create surprising but learnable patterns
6. **Enhanced Transformations**: Rich variety of geometric and color transformations for better generalization

### Performance Considerations

- **Memory Usage**: Combine augmentation can create large grids
- **Computational Cost**: Both augmentations add processing overhead
- **Training Time**: Additional variants increase TTT duration
- **Quality vs Quantity**: Balance augmentation diversity with training efficiency

---

## Configuration Tuning

### Weight Adjustment
```python
# Increase for more augmentation diversity
'weight': 0.2  # 20% probability

# Decrease for faster training
'weight': 0.05  # 5% probability
```

### Combine Parameters
```python
# Maximum complexity
'max_tasks_to_combine': 4

# Preferred combination methods
'test_board_combination_methods': ['horizontal', 'vertical']  # Remove separators for simplicity
# Or use specific separator types
'test_board_combination_methods': ['horizontal', 'color_separator_horizontal', 'color_separator_vertical']
```

### Use Case Selection
```python
# Enable for inference (experimental)
'use_for_inference': True

# Disable for TTT (reduces training time)
'use_for_ttt': False
```

## Recent Improvements

The combine augmentation has been significantly enhanced with the following improvements:

### Fixed Issues

1. **Color Separator Enhancement**: 
   - Split `color_separator` into `color_separator_horizontal` and `color_separator_vertical`
   - Added support for vertical separator columns in addition to horizontal separator rows
   - Updated all combination and splitting logic to handle both directions

2. **Training/Test Consistency**:
   - Training examples now use the same spatial combination method as test examples
   - Eliminated inconsistency where training data was simply merged while test data was spatially combined
   - Both training and test items now follow the same augmentation approach

3. **Eliminated Redundant Training Items**:
   - Removed duplicate training item creation logic
   - Single, consistent approach for combining training examples
   - No more extra training items that could confuse the learning process

4. **Enhanced Test Variation**:
   - Implemented adaptive combination strategies: `train_more`, `test_more`, `same`
   - Training and test examples can use different numbers of combinations
   - Added rich transformation library: mirroring, rotation, color inversion, color swapping
   - Test items are now meaningfully different while remaining understandable

### New Features

- **Adaptive Combination Strategies**: Training examples might combine 3 tasks while test combines 2, creating surprising but learnable patterns
- **Enhanced Transformations**: Beyond simple color shifts, now includes geometric transformations and advanced color manipulations
- **Improved Separator Logic**: Full support for both horizontal and vertical color separators with proper splitting

### Configuration Updates

The configuration now supports separate horizontal and vertical color separators:

```python
'test_board_combination_methods': ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical']
```

This comprehensive implementation provides powerful data augmentation capabilities while maintaining code safety and configurability for the ARC Prize 2025 solution.