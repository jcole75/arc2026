# Gemini Agent Instructions

This document provides instructions for the Gemini agent to interact with the ARC Prize 2025 solution codebase.

## Project Overview

This project is the MindsAI official 2025 solution to the ARC Prize 2025 (ARC-AGI-2). It uses a modular architecture for easy iteration and maintenance. The goal is to solve Abstraction and Reasoning Corpus (ARC) challenges, which are designed to measure artificial general intelligence.

The solution employs a sophisticated approach combining:
- **Test-Time Training (TTT)**: Fine-tuning language models on generated synthetic examples.
- **Distributed Processing**: Multi-GPU training and inference using PyTorch and Accelerate.
- **Ensemble Methods**: Multiple model runs with confidence-based filtering.
- **Grid Transformations**: Systematic data augmentation for pattern recognition.
- **Augmentation Framework**: Advanced data augmentation with combine strategies.
- **TPU Support**: Flax/JAX implementation for TPU training and inference.

## Key Technologies

- **Python 3.8+**
- **PyTorch**
- **Transformers**
- **Accelerate**
- **Flax/JAX**
- **Pandas**
- **scikit-learn**
- **Matplotlib**

## Commands

### Installation

```bash
pip install -r requirements.txt
```

### Running the Solution

- **Local Development**:
  ```bash
  python -m src.main
  ```
- **Implicit Grid Search**:
  ```bash
  # Preferred
  make implicit-grid
  # Or directly
  python -m src.main_implicit_grid_search
  ```
- **Pretraining**:
  ```bash
  python run_pretraining.py
  ```

### Testing

- **Test all module imports**:
  ```bash
  python src/tests/test_imports.py
  ```
- **Run simple test**:
  ```bash
  python src/tests/test_run_simple.py
  ```
- **Run all tests**:
  ```bash
  pytest
  ```

## File Structure

- `src/main.py`: Main entry point for the solution pipeline.
- `tufa-2025-v4.ipynb`: Primary notebook with configuration overrides.
- `requirements.txt`: Python dependencies.
- `src/modules/`: Core library modules.
  - `config/`: Configuration package.
    - `__init__.py`: Main config exports and initialization.
    - `env.py`: Environment detection and setup.
    - `models.py`: Model paths and settings.
    - `paths.py`: File and directory paths.
    - `augmentation.py`: Augmentation configuration.
    - `grid_search.py`: Implicit and explicit grid utilities.
    - `run_logging.py`: Logging configuration.
  - `data_loader.py`: Data loading and preprocessing.
  - `distributed_executor.py`: Training and inference coordination.
  - `training_worker.py`: Distributed training worker.
  - `inference_worker.py`: Distributed inference worker.
  - `augmentation_framework.py`: Data augmentation system.
- `src/tests/`: Test scripts.
- `data/`: ARC challenge datasets.
- `docs/`: Project documentation.

## Development Workflow

This project uses a dual-configuration system, which is important to understand for development.

### Local Development

1.  Modify code in the `src/` directory.
2.  Adjust configuration in the appropriate files within `src/modules/config/` (e.g., `env.py` for test settings, `models.py` for model configurations).
3.  Run tests locally using the commands in the "Testing" section.

### Kaggle Development

1.  For code changes, modify the relevant files in `src/` and then update the Kaggle dataset using the `./update_dataset.sh` script.
2.  For configuration changes that don't involve code modification, edit the `NOTEBOOK_CONFIG` dictionary directly in the `tufa-2025-v4.ipynb` notebook. This avoids the need to re-upload the dataset.

### Adding New Features

1.  Create new modules in the `src/modules/` directory.
2.  Import them in `src/main.py` or other relevant entry points.
3.  Update configuration in the appropriate config files in `src/modules/config/` and the `NOTEBOOK_CONFIG` in `tufa-2025-v4.ipynb` as needed.
4.  Add tests for the new feature in the `src/tests/` directory.
5.  Run `python src/tests/test_imports.py` to verify module imports.

## Documentation

This project is extensively documented. Before making changes, it is highly recommended to review the following documents in the `docs/` directory:

- `DOCUMENTATION_INDEX.md`: An index of all documentation.
- `PROJECT_DOCUMENTATION.md`: A complete overview of the project.
- `CONFIGURATION_GUIDE.md`: A guide to the dual-configuration system.
- `INTERACTION_GUIDE.md`: A guide for developers interacting with the project.
- `agents.md`: A guide specifically for AI agents.
