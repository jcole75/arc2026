# Tufa Labs - ARC Prize 2025 Solution

**Authors:** Jack Cole, Dries Smit

MindsAI official 2025 solution to ARC Prize 2025 (ARC-AGI-2). This repo contains the current solution with a modular architecture for easy iteration and maintenance.

## About

This repository contains our team's solution for the ARC Prize 2025 challenge. The Abstraction and Reasoning Corpus (ARC) is a benchmark designed to measure artificial general intelligence by testing systems on their ability to acquire new skills and solve novel problems through few-shot learning.

## Architecture

Our solution uses a sophisticated approach combining multiple advanced techniques:

- **Test-Time Training (TTT)**: Fine-tuning language models on generated synthetic examples
- **Distributed Processing**: Multi-GPU training and inference using PyTorch and Accelerate
- **Ensemble Methods**: Multiple model runs with confidence-based filtering
- **Grid Transformations**: Systematic data augmentation for pattern recognition
- **Augmentation Framework**: Advanced data augmentation with combine strategies
- **TPU Support**: Flax/JAX implementation for TPU training and inference

### Core Files
- `src/main.py` - Main entry point that orchestrates the entire pipeline
- `mindsai-2025.ipynb` - Kaggle submission notebook with configuration overrides
- `requirements.txt` - Python dependencies

### Modules Directory (`src/modules/`)

**Core Infrastructure:**
- `config.py` - Configuration constants and environment detection
- `data_loader.py` - ARC challenge data loading and preprocessing
- `utils.py` - General utility functions
- `grid_utils.py` - Grid manipulation and validation utilities

**Training & Inference:**
- `distributed_executor.py` - Training and inference coordination
- `training_worker.py` - Distributed training worker
- `inference_worker.py` - Distributed inference worker
- `pretraining_worker.py` - Pretraining worker for base model training
- `flax_trainer.py` - Flax/JAX trainer implementation
- `arc_tpu_training.py` - TPU-specific training logic
- `flax_tpu_inference.py` - TPU inference implementation

**Data Processing:**
- `dataset_generator.py` - TTT and inference dataset generation
- `augmentation_framework.py` - Advanced data augmentation system
- `transformations.py` - Grid transformation and augmentation logic

**Output & Analysis:**
- `submission_handler.py` - Final submission file creation
- `confidence_filter.py` - Prediction filtering and voting
- `scoring.py` - Evaluation and scoring utilities
- `visuals.py` - Visualization and analysis tools
- `diverse_beam_search.py` - Advanced beam search implementation

### Key Features
- **Advanced Augmentation**: Multi-strategy data augmentation with combine operations
- **TPU/GPU Support**: Both PyTorch and Flax/JAX implementations
- **Distributed Processing**: Multi-GPU training and inference support
- **Test-Time Training (TTT)**: Dynamic fine-tuning during inference
- **Confidence Filtering**: Intelligent task filtering based on prediction confidence
- **Ensemble Methods**: Multiple model runs with sophisticated voting
- **Environment Detection**: Automatic Kaggle vs local environment detection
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
The solution automatically detects Kaggle environment and configures accordingly. The `mindsai-2025.ipynb` notebook:
1. Copies code from Kaggle dataset
2. Applies configuration overrides
3. Executes the main solution pipeline

Simply execute the notebook in Kaggle.

#### Local Development
For local testing and development:

```bash
# Activate virtual environment (recommended)
source .venv/bin/activate

# Run the main solution (automatic environment detection)
python -m src.main

# Test module imports
python src/tests/test_imports.py

# Run with grid search
python -m src.main_grid_search

# Run pretraining
python run_pretraining.py
```

### Configuration

The solution uses environment-aware configuration:

#### Environment Detection
- **Kaggle**: Automatically detected via `/kaggle` directory existence
- **Local**: Uses local development paths and dummy models for testing

#### Execution Modes
- **Production Mode**: Full dataset, multiple models, production filtering thresholds
- **Test Mode**: Limited dataset (3 tasks), faster execution for development

#### Key Configuration Files
- `src/modules/config.py` - Main configuration and environment detection
- `mindsai-2025.ipynb` - Kaggle-specific configuration overrides

#### Configurable Settings
- Model paths and settings (environment-aware)
- Training hyperparameters and mixed precision
- Inference parameters and beam search
- Filtering thresholds and confidence voting
- Test mode settings and dataset limits
- TPU/GPU preferences and distributed settings

## File Structure

```
arc2025solution/
├── README.md                         # This file
├── CLAUDE.md                         # AI assistant instructions
├── requirements.txt                  # Python dependencies
├── mindsai-2025.ipynb               # Kaggle submission notebook
├── update_dataset.sh                # Script to update Kaggle dataset
├── submission.json                  # Generated submission file
├── data/                            # ARC challenge datasets
│   ├── arc-agi-1_training_challenges.json
│   ├── arc-agi-1_training_solutions.json
│   ├── arc-agi-1_evaluation_challenges.json
│   ├── arc-agi-1_evaluation_solutions.json
│   ├── arc-agi-2_training_challenges.json
│   ├── arc-agi-2_training_solutions.json
│   ├── arc-agi-2_evaluation_challenges.json
│   └── arc-agi-2_evaluation_solutions.json
├── archive/                         # Archived/old files
│   └── original_solution.py
├── docs/                           # Documentation files
│   ├── ARC_TECHNICAL_REFERENCE.md
│   ├── AUGMENTATION_GUIDE.md
│   ├── CONFIGURATION_GUIDE.md
│   ├── PRETRAINING.md
│   ├── TRAINING_IMPROVEMENTS.md
│   └── [additional documentation files]
├── scripts/                        # Utility scripts
│   ├── setup_kaggle.py
│   ├── upload_to_kaggle.py
│   └── score_submission.py
├── model_fine_tuned/              # Fine-tuned model artifacts
├── model_fine_tuned_averaged/     # Averaged model artifacts
├── run_logs/                      # Execution logs
├── scoring_visualizations/        # Scoring analysis and visualizations
└── src/                          # Source code
    ├── __init__.py
    ├── main.py                   # Main entry point
    ├── main_grid_search.py      # Grid search execution
    ├── run_pretraining.py       # Pretraining script
    ├── modules/                 # Core library modules
    │   ├── __init__.py
    │   ├── config.py                    # Configuration and environment detection
    │   ├── data_loader.py              # Data loading and preprocessing
    │   ├── utils.py                    # General utilities
    │   ├── grid_utils.py               # Grid manipulation utilities
    │   ├── distributed_executor.py     # Training/inference coordination
    │   ├── training_worker.py          # Distributed training worker
    │   ├── inference_worker.py         # Distributed inference worker
    │   ├── pretraining_worker.py       # Pretraining worker
    │   ├── flax_trainer.py             # Flax/JAX trainer
    │   ├── arc_tpu_training.py         # TPU training logic
    │   ├── flax_tpu_inference.py       # TPU inference
    │   ├── dataset_generator.py        # Dataset generation
    │   ├── augmentation_framework.py   # Data augmentation system
    │   ├── transformations.py          # Grid transformations
    │   ├── submission_handler.py       # Submission file creation
    │   ├── confidence_filter.py        # Prediction filtering
    │   ├── scoring.py                  # Evaluation utilities
    │   ├── visuals.py                  # Visualization tools
    │   └── diverse_beam_search.py      # Advanced beam search
    └── tests/                          # Test scripts
        ├── __init__.py
        ├── test_data.json
        ├── test_imports.py
        ├── test_augmentation_framework.py
        ├── test_grid_search.py
        ├── test_training_worker.py
        └── [additional test files]
```

## Development

### Adding New Features
1. Create new modules in the `src/modules/` directory
2. Import them in `src/main.py` or relevant entry points
3. Update configuration in `src/modules/config.py` as needed
4. Test imports with `src/tests/test_imports.py`
5. Update notebook configuration to match if needed

### Testing
The solution includes comprehensive testing infrastructure:

- **Import Testing**: `src/tests/test_imports.py` - Verify module imports
- **Augmentation Testing**: `src/tests/test_augmentation_framework.py` - Test data augmentation
- **Training Testing**: `src/tests/test_training_worker.py` - Test training workflows
- **Grid Search Testing**: `src/tests/test_grid_search.py` - Test hyperparameter search
- **Integration Testing**: Various test files for end-to-end validation

#### Quick Testing
- Set `TEST_MODE = True` in `src/modules/config.py` for rapid iteration
- Adjust `TEST_MODE_NUM_TASKS` (default: 3) for smaller test runs
- Use local environment for faster testing with dummy models

### Debugging

#### Log Analysis
- Check `submission.json` for final output
- Review `run_logs/` directory for execution logs
- Monitor console output for detailed progress logging
- Use confidence filtering logs to understand task processing

#### Visualization Tools
- `scoring_visualizations/` - Analysis of model performance
- HTML reports for augmentation and pipeline analysis
- Visualization tools in `src/modules/visuals.py`

#### Common Issues
- **Environment Detection**: Verify `/kaggle` directory detection works correctly
- **Distributed Workers**: Check worker scripts can find required files
- **Memory Usage**: Monitor GPU memory usage during training/inference
- **Model Compatibility**: Ensure models work with T5/sequence-to-sequence format

### Key Development Practices

1. **Test locally first** with `TEST_MODE = True`
2. **Check environment detection** works correctly
3. **Verify distributed workers** can find required files
4. **Update documentation** when changing structure
5. **Test configuration overrides** work from notebook
6. **Keep notebook synchronized** with config changes
