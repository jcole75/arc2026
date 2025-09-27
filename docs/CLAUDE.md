# CLAUDE.md - AI Assistant Instructions

This file provides context and instructions for AI assistants working with the ARC Prize 2025 solution codebase.

## 🎯 Project Overview

This is an **ARC Prize 2025 competition solution** for abstract reasoning challenges. The solution uses:

- **Test-Time Training (TTT)**: Fine-tuning language models on generated synthetic examples
- **Distributed Processing**: Multi-GPU training and inference using PyTorch and Accelerate
- **Ensemble Methods**: Multiple model runs with confidence-based filtering
- **Grid Transformations**: Systematic data augmentation for pattern recognition

## 📁 Project Structure

```
arc2025solution/
├── src/                          # Main source package
│   ├── main.py                   # Entry point - orchestrates the entire pipeline
│   ├── main_implicit_grid_search.py # Implicit grid search runner for hyperparameter optimization
│   ├── modules/                  # Core functionality modules
│   │   ├── config/               # Configuration module directory
│   │   │   ├── __init__.py       # Main config exports and initialization
│   │   │   ├── env.py            # Environment detection and setup
│   │   │   ├── models.py         # Model paths and settings
│   │   │   ├── paths.py          # File and directory paths
│   │   │   ├── augmentation.py   # Augmentation configuration
│   │   │   ├── grid_search.py    # Grid search parameters
│   │   │   └── run_logging.py    # Logging configuration
│   │   ├── data_loader.py        # ARC challenge data loading
│   │   ├── dataset_generator.py  # TTT/inference dataset generation
│   │   ├── distributed_executor.py # Training/inference coordination
│   │   ├── confidence_filter.py  # Prediction filtering and voting
│   │   ├── submission_handler.py # Final submission file creation
│   │   ├── training_worker.py    # Distributed training worker
│   │   ├── inference_worker.py   # Distributed inference worker
│   │   ├── transformations.py    # Grid augmentation transformations
│   │   ├── grid_utils.py         # Grid manipulation utilities
│   │   ├── utils.py              # General utilities
│   │   ├── worker_scripts.py     # Worker script management
│   │   ├── implicit_grid_reporting.py # HTML/JSON reporting for grid search results
│   │   └── scoring.py            # ARC evaluation scoring system
│   └── tests/                    # Test files and validation data
├── docs/                         # Documentation
├── tufa-2025-v4.ipynb           # Primary notebook (Kaggle/local)
├── requirements.txt             # Python dependencies
└── README.md                    # Main documentation
```

## 🔧 Key Configuration

### Environment Detection
- **Kaggle**: Automatically detected via `/kaggle` directory existence
- **Local**: Uses local development paths and dummy models for testing

### Execution Modes
- **Production Mode**: Full dataset, multiple models, production filtering thresholds
- **Test Mode**: Limited dataset (3 tasks), faster execution for development

### Model Paths
- **Kaggle**: `/kaggle/input/model-name/`
- **Local**: `local-dummy-model` (generates mock predictions)

## 🚀 Running the Solution

### Local Development
```bash
# Activate virtual environment
source .venv/bin/activate

# Run main solution pipeline
python -m src.main

# Run implicit grid search for hyperparameter optimization
make implicit-grid
# Or directly
python -m src.main_implicit_grid_search --report-prefix my_grid_search --max-combinations 10
```

### Kaggle Environment
The solution is designed to run in Kaggle notebooks. The `tufa-2025-v4.ipynb` notebook:
1. Copies code from Kaggle dataset
2. Applies configuration overrides
3. Executes the main solution pipeline

### Implicit Grid Search
The implicit grid search system automatically explores hyperparameter combinations defined in `MODEL_SETTINGS`. It generates HTML and JSON reports with comprehensive ARC scoring metrics including top-1, top-2, top-max accuracy, and pixel accuracy scores.

## 🛠️ Common Tasks

### Adding New Models
1. Update `MODEL_PATHS` in `src/modules/config/models.py` or notebook configuration
2. Add model-specific settings to `MODEL_SETTINGS` in `src/modules/config/models.py`
3. Ensure model compatibility with the T5/sequence-to-sequence format

### Hyperparameter Optimization
1. Define parameter ranges as lists in `MODEL_SETTINGS` in `src/modules/config/models.py` (e.g., `learning_rate: [1e-4, 2e-4, 5e-4]`)
2. Configure grid search parameters in `src/modules/config/grid_search.py`
3. Run implicit grid search: `python -m src.main_implicit_grid_search`
4. Review generated HTML reports in `test_reports/` directory
5. Select best performing combination based on ARC scores

### Debugging
- Check logs for distributed worker status
- Verify GPU availability and memory usage
- Monitor dataset generation progress and TTT training metrics
- Use implicit grid search reports to diagnose scoring issues

### Testing Changes
- Use `TEST_MODE = True` in `src/modules/config/env.py` for faster iteration
- Run local tests before Kaggle deployment
- Verify configuration overrides work correctly
- Test scoring system with `TEST_MODE_NUM_TASKS` for smaller datasets

## 📝 Code Conventions

### Error Handling
- Distributed workers should handle failures gracefully
- Timeouts are enforced to prevent hanging processes
- Fallback mechanisms exist for critical failures

### Performance
- Use mixed precision training when supported
- Implement dynamic batching for inference
- Cache expensive computations when possible

### Logging
- Include rank information for distributed processes
- Log dataset generation progress and metrics
- Report timing information for performance monitoring

## 🔍 Key Files to Understand

1. **`src/main.py`**: Main execution flow, model iteration, and pipeline coordination
2. **`src/main_implicit_grid_search.py`**: Hyperparameter optimization with automatic scoring and reporting
3. **`src/modules/config/__init__.py`**: Main configuration exports and initialization
4. **`src/modules/config/env.py`**: Environment detection and test mode settings
5. **`src/modules/config/models.py`**: Model paths, settings, and configurations
6. **`src/modules/config/paths.py`**: File and directory path configurations
7. **`src/modules/distributed_executor.py`**: Training and inference distribution logic
8. **`src/modules/dataset_generator.py`**: TTT and inference dataset creation
9. **`src/modules/scoring.py`**: ARC evaluation scoring system with top-1/2/max and pixel accuracy
10. **`src/modules/implicit_grid_reporting.py`**: HTML/JSON report generation for grid search results
11. **`tufa-2025-v4.ipynb`**: Kaggle notebook with configuration overrides

## ⚠️ Important Notes

### Mixed Precision
The `--mixed_precision no` parameter is used when `use_mixed_precision` is disabled in training configuration. This can be helpful for debugging or hardware compatibility.

### Path Handling
- All paths use environment-aware configuration
- Worker scripts are resolved relative to module location
- Temporary files are cleaned up after processing

### Configuration Overrides
The notebook can override config module settings using the `apply_notebook_config()` function, allowing Kaggle-specific customization without modifying core code. Configuration is now organized across multiple files in `src/modules/config/`.

### Implicit Grid Search Scoring
The grid search system handles task ID format mismatches between submission files (task_N format) and solution files (hex IDs) through automatic hex-mapping. It supports both test mode (limited tasks via `TEST_MODE_NUM_TASKS`) and production mode, with placeholder prediction detection for accurate scoring.

## 🎯 When Working on This Codebase

1. **Test locally first** with `TEST_MODE = True`
2. **Check environment detection** works correctly
3. **Verify distributed workers** can find required files
4. **Update documentation** when changing structure
5. **Test configuration overrides** work from notebook
6. **Keep notebook synchronized** - When making changes to config files in `src/modules/config/`, always update the notebook configuration to match. The notebook represents the actual Kaggle submission and must reflect the latest settings.

## 🔬 Scaling Runs System

### Overview
The scaling runs system implements a **5-phase sequential evaluation** protocol for studying compute-efficient resource allocation across pretraining, AIRV (Augment, Inference, Reverse-augmentation, Vote), and TTFT (Test-Time Fine-Tuning):

1. **pretrain** → Optional warm-start with RE-ARC synthetic data generation
2. **zero_shot** → Inference directly from pretrained weights (no AIRV, no TTFT)
3. **airv_only** → AIRV augmentations without TTFT
4. **ttft_only** → TTFT fine-tuning without AIRV
5. **ttft_airv** → Full pipeline with both TTFT and AIRV

### Configuration
- **Environment**: Set `SCALING_ENABLED="True"` to enable scaling metrics collection
- **Model Config**: Scaling phases are defined in `src/modules/config/model_configs/t5gemma_2b.py`
- **Output Directory**: Metrics are written to `${ARC_SCALING_LOG_DIR}/scaling_metrics.csv`

### SkyPilot Integration
The scaling manager tool (`arc-scale`) automates:
- **Launch**: Submit jobs with `arc-scale launch test --label my-run`
- **Monitor**: Track progress with `arc-scale status`
- **Harvest**: Download logs with `arc-scale harvest my-run`
- **Report**: Generate summaries with `arc-scale report my-run --update-plan`

### Key Environment Variables
```bash
SCALING_ENABLED="True"                    # Enable scaling system
SCALING_PHASES="pretrain,zero_shot,airv_only,ttft_only,ttft_airv"
ARC_SCALING_LOG_DIR="/path/to/scaling"    # Output directory
MODEL_CONFIG_MODULES="t5gemma_2b"         # Model configuration
```

### Troubleshooting Scaling Runs
- **No CSV data**: Check that `SCALING_ENABLED="True"` (case-sensitive)
- **Missing phases**: Verify `scaling.enabled_default: True` in model config
- **Harvest fails**: Ensure logs are synced with `sky jobs logs <job_id> --sync-down`
- **Phase order**: System follows: pretrain → zero_shot → airv_only → ttft_only → ttft_airv

## 📚 Additional Resources

- See `docs/` directory for detailed technical documentation
- Check `requirements.txt` for dependency requirements
- Review test files in `src/tests/` for usage examples
- See `docs/SCALING_RUN_PLAN.md` for detailed scaling system architecture
- See `docs/scaling_paper.md` for theoretical background
