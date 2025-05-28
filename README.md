# Tufa Labs - ARC Prize 2025 Solution

**Authors:** Jack Cole, Dries Smit

MindsAI official 2025 solution to ARC Prize 2025 (ARC-AGI-2). This repo contains the current solution with a modular architecture for easy iteration and maintenance.

## About

This repository contains our team's solution for the ARC Prize 2025 challenge. The Abstraction and Reasoning Corpus (ARC) is a benchmark designed to measure artificial general intelligence by testing systems on their ability to acquire new skills and solve novel problems through few-shot learning.

## Architecture

The solution has been refactored into a modular architecture:

### Core Files
- `main.py` - Main execution script following Kaggle naming conventions
- `mindsai-2025.ipynb` - Jupyter notebook entry point (refactored to use modules)
- `requirements.txt` - Python dependencies

### Modules Directory (`modules/`)
- `config.py` - Configuration constants and model settings
- `grid_utils.py` - Grid validation, conversion, and transformation utilities
- `transformations.py` - Geometric transformations and augmentation logic
- `data_loader.py` - Data loading and preprocessing functions
- `dataset_generator.py` - TTT and inference dataset generation
- `distributed_executor.py` - Distributed training and inference coordination
- `worker_scripts.py` - Dynamic worker script generation
- `submission_handler.py` - Submission file creation and management
- `confidence_filter.py` - Confidence-based task filtering
- `utils.py` - General utility functions

### Key Features
- **Modular Design**: Clean separation of concerns for maintainability
- **Kaggle Compatible**: Follows Kaggle naming conventions and structure
- **Distributed Processing**: Multi-GPU training and inference support
- **Test-Time Training (TTT)**: Dynamic fine-tuning during inference
- **Confidence Filtering**: Intelligent task filtering based on prediction confidence
- **Robust Error Handling**: Comprehensive error handling and fallback mechanisms

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch with CUDA support
- Transformers library
- Required dependencies (see `requirements.txt`)

### Installation
```bash
git clone https://github.com/tufalabs/arc2025solution.git
cd arc2025solution
pip install -r requirements.txt
```

### Usage

#### Kaggle Environment
The solution is designed to run in Kaggle notebooks. Simply execute the `mindsai-2025.ipynb` notebook or run:

```bash
python main.py
```

#### Local Testing
For local testing and development:

```bash
# Test module imports
python test_imports.py

# Run the main solution
python main.py
```

### Configuration

Edit `modules/config.py` to adjust:
- Model paths and settings
- Training hyperparameters
- Inference parameters
- Filtering thresholds
- Test mode settings

## File Structure

```
arc2025solution/
├── main.py                    # Main execution script
├── mindsai-2025.ipynb        # Jupyter notebook entry point
├── requirements.txt          # Python dependencies
├── setup_kaggle.py          # Kaggle environment setup script
├── test_imports.py          # Module import testing script
├── README.md               # This file
└── modules/               # Core modules directory
    ├── __init__.py
    ├── config.py           # Configuration and settings
    ├── grid_utils.py       # Grid manipulation utilities
    ├── transformations.py  # Geometric transformations
    ├── data_loader.py      # Data loading functions
    ├── dataset_generator.py # Dataset generation logic
    ├── distributed_executor.py # Distributed processing
    ├── worker_scripts.py   # Dynamic worker script generation
    ├── submission_handler.py # Submission file management
    ├── confidence_filter.py # Confidence-based filtering
    └── utils.py           # General utilities
```

## Development

### Adding New Features
1. Create new modules in the `modules/` directory
2. Import them in `main.py`
3. Update configuration in `config.py` as needed
4. Test imports with `test_imports.py`

### Testing
- Use `test_imports.py` to verify module imports
- Set `TEST_MODE = True` in `config.py` for quick testing
- Adjust `TEST_MODE_NUM_TASKS` for smaller test runs

### Debugging
- Check `/kaggle/working/submission.json` for output
- Review console output for detailed logging
- Use confidence filtering logs to understand task processing
