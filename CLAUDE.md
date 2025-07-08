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
│   ├── modules/                  # Core functionality modules
│   │   ├── config.py             # Configuration and environment detection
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
│   │   └── worker_scripts.py     # Worker script management
│   └── tests/                    # Test files and validation data
├── docs/                         # Documentation
├── mindsai-2025.ipynb           # Kaggle submission notebook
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

# Run with Python module syntax
python -m src.main
```

### Kaggle Environment
The solution is designed to run in Kaggle notebooks. The `mindsai-2025.ipynb` notebook:
1. Copies code from Kaggle dataset
2. Applies configuration overrides
3. Executes the main solution pipeline

## 🛠️ Common Tasks

### Adding New Models
1. Update `MODEL_PATHS` in `config.py` or notebook configuration
2. Add model-specific settings to `MODEL_SETTINGS`
3. Ensure model compatibility with the T5/sequence-to-sequence format

### Debugging
- Check logs for distributed worker status
- Verify GPU availability and memory usage
- Monitor dataset generation progress and TTT training metrics

### Testing Changes
- Use `TEST_MODE = True` for faster iteration
- Run local tests before Kaggle deployment
- Verify configuration overrides work correctly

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
2. **`src/modules/config.py`**: All configuration constants and environment detection
3. **`src/modules/distributed_executor.py`**: Training and inference distribution logic
4. **`src/modules/dataset_generator.py`**: TTT and inference dataset creation
5. **`mindsai-2025.ipynb`**: Kaggle notebook with configuration overrides

## ⚠️ Important Notes

### Mixed Precision
The `--mixed_precision no` parameter is used when `use_mixed_precision` is disabled in training configuration. This can be helpful for debugging or hardware compatibility.

### Path Handling
- All paths use environment-aware configuration
- Worker scripts are resolved relative to module location
- Temporary files are cleaned up after processing

### Configuration Overrides
The notebook can override config.py settings using the `apply_notebook_config()` function, allowing Kaggle-specific customization without modifying core code.

## 🎯 When Working on This Codebase

1. **Test locally first** with `TEST_MODE = True`
2. **Check environment detection** works correctly
3. **Verify distributed workers** can find required files
4. **Update documentation** when changing structure
5. **Test configuration overrides** work from notebook
6. **Keep notebook synchronized** - When making changes to `config.py`, always update the notebook configuration to match. The notebook represents the actual Kaggle submission and must reflect the latest settings.

## 📚 Additional Resources

- See `docs/` directory for detailed technical documentation
- Check `requirements.txt` for dependency requirements
- Review test files in `src/tests/` for usage examples