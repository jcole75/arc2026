# Augmentation Visualization Tests

This directory contains test scripts to visualize and verify the ARC augmentation framework, particularly the improved combine augmentation.

## Available Tests

### 1. Complete Augmentation Visualization Test
**File:** `test_augmentation_visualization.py`

**Purpose:** Shows all enabled augmentation types applied to ARC tasks with side-by-side comparisons of original vs augmented tasks.

**Usage:**
```bash
# Test all augmentations on 3 tasks, showing 2 examples per type
python -m src.tests.test_augmentation_visualization --num-tasks 3 --num-augs 2

# Quick test with 1 task and 1 example per type  
python -m src.tests.test_augmentation_visualization --num-tasks 1 --num-augs 1

# Custom output directory
python -m src.tests.test_augmentation_visualization --output-dir my_augmentation_report
```

**Output:** Interactive HTML report showing all augmentation types with detailed metadata and statistics.

### 2. Combine Augmentation Specific Test
**File:** `test_combine_augmentation_visualization.py`

**Purpose:** Specifically tests and visualizes the improved combine augmentation, demonstrating all the fixes and enhancements made.

**Usage:**
```bash
# Test combine augmentation on 2 tasks
python -m src.tests.test_combine_augmentation_visualization --num-tasks 2

# Test single task in detail
python -m src.tests.test_combine_augmentation_visualization --num-tasks 1

# Custom output directory
python -m src.tests.test_combine_augmentation_visualization --output-dir combine_test_results
```

**Output:** Detailed HTML report showing:
- Original vs combined tasks for each combination method
- All supported methods: `horizontal`, `vertical`, `color_separator_horizontal`, `color_separator_vertical`
- Combination strategies: `train_more`, `test_more`, `same`
- Enhanced transformations and metadata

### 3. Basic Augmentation Framework Test
**File:** `test_augmentation_framework.py`

**Purpose:** Basic unit tests for the augmentation framework without visualization.

**Usage:**
```bash
python -m src.tests.test_augmentation_framework
```

## Recent Fix: Method Consistency

**Fixed Issue:** The visualization tests now correctly match the displayed method with the actual combination method used. Previously, there was a mismatch where the test would request a specific method (e.g., "horizontal") but the augmentation would randomly select a different method, causing confusion in the visualization.

**Solution:** Added method and num_to_combine parameters to the `CombineAugmentation.augment()` method, allowing tests to specify exactly which combination method to use. The visualization now shows both the requested and actual methods, with clear indication if they match.

## Understanding the Combine Augmentation Improvements

The combine augmentation test specifically demonstrates these key improvements:

### ✅ **Fixed Color Separator Issues**
- **Before:** Only `color_separator` with horizontal separators
- **After:** Separate `color_separator_horizontal` and `color_separator_vertical` methods
- **Demo:** Test shows both types working correctly with appropriate separators

### ✅ **Fixed Training/Test Consistency**  
- **Before:** Training examples were just merged, test examples were spatially combined
- **After:** Both training and test examples use the same spatial combination method
- **Demo:** Test shows consistent combination approach for both training and test data

### ✅ **Removed Extra Training Items**
- **Before:** Redundant training item creation logic created duplicates
- **After:** Single, consistent approach for combining training examples
- **Demo:** Test shows appropriate number of training examples without redundancy

### ✅ **Enhanced Test Variation**
- **Before:** Simple color shifts only
- **After:** Adaptive strategies (`train_more`, `test_more`, `same`) with rich transformations
- **Demo:** Test shows different combination strategies and enhanced transformations

## Viewing the Results

1. **Run any test** - it will generate an HTML report
2. **Open the HTML file** in any web browser
3. **View side-by-side comparisons** of original vs augmented tasks
4. **Check metadata sections** for detailed information about each augmentation
5. **Verify improvements** are working as expected

## Key Features of the Visualization

### Task Comparisons
- **Side-by-side layout:** Original task on left, augmented task on right
- **Grid visualization:** Uses ARC's standard color palette and grid display
- **Multiple examples:** Shows training and test examples clearly

### Detailed Metadata
- **Augmentation type:** Geometric, color, combine, mixup, etc.
- **Parameters:** Method, transformation details, color mappings
- **Statistics:** Number of training/test examples before and after
- **Success indicators:** Which improvements are demonstrated

### Interactive Reports
- **Table of contents:** Easy navigation between examples
- **Responsive layout:** Works on different screen sizes
- **Professional styling:** Clean, readable presentation

## Configuration

The tests use the current augmentation configuration from `src/modules/config.py`. You can modify which augmentations are enabled by updating `AUGMENTATION_CONFIG`.

## Troubleshooting

### No Augmentations Generated
- Check that augmentations are enabled in config
- Verify the `use_for_ttt` and `use_for_inference` flags
- Ensure input tasks have valid structure

### Visualization Errors
- Check that matplotlib and required dependencies are installed
- Verify output directory permissions
- Ensure sufficient memory for large combined grids

### HTML Report Issues
- Try opening in a different web browser
- Check file permissions on the generated HTML
- Ensure all images are embedded properly (base64 encoding)

## Example Command Sequence

```bash
# Run a comprehensive test showing all improvements
python -m src.tests.test_combine_augmentation_visualization --num-tasks 2

# Open the generated report
# (The test will show you the exact file path)
open combine_augmentation_test/combine_augmentation_task_X_0.html

# Run the general augmentation test for comparison
python -m src.tests.test_augmentation_visualization --num-tasks 1 --num-augs 1

# View both reports to see all augmentation types
```

This testing suite provides comprehensive validation and visualization of the augmentation improvements, making it easy to verify that all fixes are working correctly and understand how the augmentations transform the input tasks.