# RE-ARC-2: Reverse-Engineering the Abstraction and Reasoning Corpus 2

This repository extends the work of Michael Hodel on [RE-ARC](https://github.com/michaelhodel/re-arc) and Simon Strandgaard on [arc-dataset-collection](git@github.com:neoneye/arc-dataset-collection.git) and provides a comprehensive ARC training system. It loads core ARC datasets and uses generators, verifiers, and augmentors **on-the-fly** to generate fresh puzzle variations each time during training, ensuring maximum diversity and preventing overfitting.

## Key Features

- **Dynamic Generation**: Generates new puzzle variations every epoch using RE-ARC generators for 400+ tasks
- **Comprehensive Augmentation**: Applies color permutation, geometric transformations, scaling, and example shuffling to all puzzles during sampling
- **Extensive Dataset Integration**: Loads and combines 16+ additional ARC-style datasets seamlessly
- **No Pre-Processing**: Loads datasets directly without intermediate file generation
- **Maximum Diversity**: Fresh puzzle variations every training iteration

## Dataset Coverage

- **Core ARC Datasets**: ARC-1 train/eval + ARC-2 train/eval (all loaded by default)
- **Additional Datasets**: 16 external datasets including Mini-ARC, IPARC, ConceptARC, ARC-Heavy, and more
- **Total Scale**: 7,634 unique puzzles across all datasets (7,285 after filtering by max grid size)
- **Generator Coverage**: 400 puzzles with procedural generators, 6,885 using original data

## Installation

### From Git (Recommended)

Since pip doesn't automatically include git submodules, you need to clone and install manually:

```bash
# Clone with submodules
git clone --recursive https://github.com/DriesSmit/re-arc-2.git
cd re-arc-2

# Install in your environment
pip install -e .
```

Alternatively, if you already cloned without `--recursive`:
```bash
git clone https://github.com/DriesSmit/re-arc-2.git
cd re-arc-2
git submodule update --init --recursive
pip install -e .
```

### Development Installation

For local development:

```bash
# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Upgrade pip
./venv/bin/pip install --upgrade pip

# Install package and dependencies
./venv/bin/pip install -e .

# Initialize submodules to get additional datasets
git submodule update --init --recursive
```

## Quick Start

Run the example script to load datasets and visualize samples:

```bash
python main.py
```

This will:
1. Display all available dataset names (core and additional)
2. Load ARC datasets (excluding ARC-2 eval) directly into memory
3. Create a DataLoader that generates fresh puzzle variations on-the-fly during sampling
4. Generate and save 30 sample visualizations to `data/visualizations/`

**Note**: No dataset files are pre-generated. All puzzle variations are created dynamically during training.

## API Usage

```python 
from re_arc import DataLoader

# Display available datasets
dataset_names = DataLoader.get_dataset_names()
print("Available datasets:")
print(f"  Core datasets: {dataset_names['core']}")
print(f"  Additional datasets: {dataset_names['additional']}")

# Create data loader that loads ARC datasets directly and generates variations on-the-fly
# Option 1: Exclude specific datasets (loads all others)
data_loader = DataLoader(
    exclude=["ARC-2 eval"],           # Exclude specific datasets
    augment=True,                     # Apply color and geometric transformations
    diff_lb=0, diff_ub=1,            # Difficulty range for generated puzzles
    max_gridsize=30,                  # Filter out puzzles with grids larger than 30x30
    min_examples_per_puzzle=2,        # Minimum training examples when augment=True
    max_examples_per_puzzle=3         # Maximum training examples when augment=True
)

# Option 2: Include only specific datasets
data_loader = DataLoader(
    include=["ARC-1 train", "ARC-1 eval", "ARC-2 train", "1D-ARC", "Mini-ARC"],
    augment=True
)

# Option 3: Load all datasets (default behavior)
data_loader = DataLoader(augment=True)

# Sample puzzles - each call returns a fresh variation
puzzle = next(data_loader)
print(f"Task: {puzzle['task_id']}")
print(f"Train examples: {len(puzzle['train'])}")
print(f"Test examples: {len(puzzle['test'])}")

# For generator-supported puzzles, completely new puzzles are created each time
# For other puzzles, color permutations and geometric transformations are applied
```

## Architecture

The system operates with three main components working together dynamically:

### 1. Dynamic Puzzle Generation
- **RE-ARC Generators**: Create completely new puzzle instances using procedural generation for 400+ tasks
- **Real-time Creation**: Fresh puzzles generated every training iteration, not pre-computed
- **Verifier Validation**: Each generated puzzle is validated using corresponding verifier programs

### 2. Universal Augmentation
- **Example Sampling**: When `augment=True`, randomly samples between `min_examples_per_puzzle` and `max_examples_per_puzzle` training examples from all available examples, plus 1 test example
- **Color Permutation**: Always applied to scramble color mappings while preserving logic
- **Geometric Transformations**: Rotations, reflections, and transpositions applied to all puzzles
- **Adaptive Scaling**: Dynamic scaling factor (automatically limited to keep max dimension ≤ 30)
- **Example Shuffling**: Randomizes training and test example order within puzzles
- **Consistent Application**: Same transformation applied across all examples in a puzzle to maintain solvability

### 3. Direct Dataset Loading
- **No Intermediate Files**: ARC datasets loaded directly from JSON into memory
- **Unified Format**: All datasets converted to consistent train/test structure on-the-fly
- **Selective Loading**: Choose specific additional datasets or use comprehensive defaults

This architecture ensures **maximum training diversity** while maintaining **minimal storage footprint** and **zero pre-processing time**.

## Included Datasets

| Dataset | Puzzles | Type | Notes |
|---------|---------|------|-------|
| ARC-1 train | 400 | Core | |
| ARC-1 eval | 394 | Core | 6 excluded (overlap with ARC-2 eval) |
| ARC-2 train | 233 | Core | |
| ARC-2 eval | 120 | Core | |
| 1D-ARC | 901 | External | |
| arc_1d | 738 | External | |
| ARC_synthetic_extend | 419 | External | |
| arc-community | 23 | External | |
| arc-dataset-diva | 1,200 | External | |
| arc-dataset-tama | 1,000 | External | |
| ARC-Heavy | 1,200 | External | |
| ConceptARC | 179 | External | |
| dbigham | 21 | External | |
| IPARC | 600 | External | |
| Mini-ARC | 149 | External | |
| nosound | 9 | External | |
| PQA | 70 | External | |
| Sequence_ARC | 25 | External | |
| Sort-of-ARC | 20 | External | |
| synth_riddles | 53 | External | |

## Dependencies

The only major dependency is the [ARC-DSL](https://github.com/michaelhodel/arc-dsl), which is included as `dsl.py` since it's not provided as a Python package. Additional dependencies are minimal: numpy, matplotlib.

## Original Work

- **Generators**: `re_arc/generators.py` contains task-specific example generators
- **Verifiers**: `re_arc/verifiers.py` contains corresponding task solver programs  
- **DSL**: `re_arc/dsl.py` provides the ARC domain-specific language

## Examples

#### Original ARC Task (00d62c1b)
![00d62c1b (original)](imgs/00d62c1b_original.png "00d62c1b (original)")

#### Generated Variation (00d62c1b)
![00d62c1b (generated)](imgs/00d62c1b_generated.png "00d62c1b (generated)")