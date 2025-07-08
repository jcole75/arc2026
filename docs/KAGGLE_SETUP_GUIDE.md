# Kaggle Setup Guide - ARC 2025 Solution

This guide explains how to use the automated Kaggle dataset system for deploying your ARC solution code.

## 🎯 Overview

The system automatically:
1. Creates a Kaggle dataset containing all your solution code (excluding the notebook)
2. Updates the dataset when you make changes
3. Allows the notebook to download and run the latest code from the dataset

## 📁 New Project Structure

The solution has been refactored to use a proper Python package structure:

```
arc2025solution/
├── src/                          # Main source package
│   ├── __init__.py
│   ├── main.py                   # Entry point
│   ├── modules/                  # Core modules
│   │   ├── __init__.py
│   │   ├── config.py             # Configuration with notebook override support
│   │   ├── data_loader.py        # Data loading utilities
│   │   ├── dataset_generator.py  # TTT/inference dataset generation
│   │   ├── distributed_executor.py # Training and inference orchestration
│   │   ├── confidence_filter.py  # Prediction confidence filtering
│   │   ├── submission_handler.py # Final submission processing
│   │   ├── training_worker.py    # Distributed training worker
│   │   ├── inference_worker.py   # Distributed inference worker
│   │   ├── transformations.py    # Grid transformations
│   │   ├── grid_utils.py         # Grid utility functions
│   │   ├── utils.py              # General utilities
│   │   └── worker_scripts.py     # Worker script utilities
│   └── tests/                    # Test files
│       ├── test_data.json
│       └── *.py test files
├── docs/                         # Documentation
├── mindsai-2025.ipynb           # Kaggle submission notebook
├── requirements.txt
└── README.md
```

## 🚀 Initial Setup

### 1. Install Kaggle CLI
```bash
pip install kaggle
```

### 2. Run Initial Upload
```bash
cd /path/to/arc2025solution
python3 scripts/upload_to_kaggle.py
```

This will:
- Setup your Kaggle API credentials
- Create a new dataset called `arc2025-solution-code`
- Upload the entire `src/` directory and supporting files

## 📦 Dataset Contents

The dataset includes:
- ✅ `main.py` - Main execution script (from `src/main.py`)
- ✅ `modules/` - All Python modules (from `src/modules/`)
- ✅ `requirements.txt` - Dependencies
- ✅ `README.md` - Main project README
- ✅ `.gitignore` - Git ignore patterns
- ✅ `ARC_TECHNICAL_REFERENCE.md` (from `docs/`)
- ✅ `CONFIGURATION_GUIDE.md` (from `docs/`)
- ✅ `DOCUMENTATION_INDEX.md` (from `docs/`)
- ✅ `INTERACTION_GUIDE.md` (from `docs/`)
- ✅ `KAGGLE_SETUP_GUIDE.md` (this file, from `docs/`)
- ✅ `PROJECT_DOCUMENTATION.md` (from `docs/`)
- ✅ `READY_TO_UPLOAD.md` (from `docs/`)
- ✅ `TEST_RESULTS.md` (from `docs/`)
- ✅ `setup_kaggle.py` (from `scripts/`)
- ✅ `test_imports.py` (from `src/tests/`)
- ✅ `test_data.json` (from `src/tests/`)
*Note: The exact list of docs and test files depends on the `include_mapping` in `scripts/upload_to_kaggle.py`.*

**Excluded from dataset:**
- ❌ `*.ipynb` - Jupyter notebooks (stays in Kaggle notebooks)
- ❌ `__pycache__/` - Python cache files
- ❌ Temporary files and credentials

## 🔄 Ongoing Updates

### Quick Update (Recommended)
```bash
./update_dataset.sh "Description of changes"
```

### Manual Update
```bash
python3 scripts/upload_to_kaggle.py
```

The system automatically detects if the dataset exists and updates it with a new version.

## 📓 Using in Kaggle Notebooks

### 1. Add Dataset to Notebook
In your Kaggle notebook:
1. Go to "Input" section
2. Click "Add Input"
3. Search for "arc2025-solution-code"
4. Add the dataset by user "jcole75"

### 2. Run the Notebook
The notebook (`mindsai-2025.ipynb`) automatically:
1. Detects the dataset at `/kaggle/input/arc2025-solution-code/`
2. Copies all files to `/kaggle/working/`
3. Sets up Python paths
4. Executes the main solution

### 3. Verify Setup
The notebook will show:
```
📦 Copying code from dataset: /kaggle/input/arc2025-solution-code
  ✓ Copied file: main.py
  ✓ Copied directory: modules/ (11 files)
  ✓ Copied file: requirements.txt
  ...
📋 Copied 8/8 items from dataset
```

## 🛠️ Development Workflow

### 1. Make Code Changes
Edit any files in your local solution directory:
- Update modules in `src/modules/`
- Modify `src/main.py`
- Update configuration in `src/modules/config.py`

### 2. Test Locally (Optional)
```bash
python3 src/tests/test_run_simple.py
```

### 3. Upload Changes
```bash
./update_dataset.sh "Added new feature X"
```

### 4. Use in Kaggle
The next time you run your Kaggle notebook, it will automatically use the updated code.

## 📁 File Structure

```
Local Development:
arc2025solution/
├── mindsai-2025.ipynb      # Notebook (stays in Kaggle)
├── requirements.txt
├── README.md
├── .gitignore
├── update_dataset.sh         # Utility script for Kaggle dataset updates
├── archive/                  # Archived files
│   └── original_solution.py
├── docs/                     # Documentation
│   ├── KAGGLE_SETUP_GUIDE.md # This guide
│   └── ...                   # Other documentation files
├── scripts/                  # Helper scripts
│   ├── upload_to_kaggle.py   # Kaggle dataset upload script
│   └── setup_kaggle.py       # Kaggle environment setup script (if used)
└── src/                      # All source code
    ├── main.py               # Main script for local execution
    ├── modules/              # Core library modules for the solution
    │   ├── __init__.py
    │   ├── config.py
    │   └── ...               # Other module files
    └── tests/                # Test scripts and data
        ├── __init__.py
        ├── test_data.json
        └── ...               # Other test files (e.g., test_run_simple.py)
```

Kaggle Dataset:
/kaggle/input/arc2025-solution-code/
├── main.py
├── modules/
│   ├── config.py
│   ├── grid_utils.py
│   └── ...
└── requirements.txt

Kaggle Notebook Runtime:
/kaggle/working/              # Copied from dataset
├── main.py
├── modules/
│   ├── config.py
│   ├── grid_utils.py
│   └── ...
└── requirements.txt
```

## 🔧 Configuration

### Two Configuration Methods

#### Method 1: Notebook Configuration (Recommended for Kaggle)
Edit the `NOTEBOOK_CONFIG` section directly in your Kaggle notebook:

```python
NOTEBOOK_CONFIG = {
    # Test Mode Settings
    'TEST_MODE': False,  # Set to True for testing
    'TEST_MODE_NUM_TASKS': 5,
    
    # Model Configuration  
    'MODEL_PATHS': [
        '/kaggle/input/your-model-dataset/model1',
        '/kaggle/input/your-model-dataset/model2',
    ],
    
    # Global Settings
    'GLOBAL_TTT_ENABLED': True,
    'EXPAND_FACTOR': 0,
    'PRUNE_FACTOR': 0,
    
    # Other settings...
}
```

**Benefits:**
- ✅ No need to re-upload dataset for config changes
- ✅ Quick testing/production mode switching  
- ✅ Clear visibility of settings in notebook

#### Method 2: Local Configuration (For Local Development)
Edit `src/modules/config.py` for local development and testing:

```python
# For testing
TEST_MODE = True
TEST_MODE_NUM_TASKS = 5

# For production  
TEST_MODE = False

# Model paths for local testing
MODEL_PATHS = [
    '/path/to/local/models/model1',
]
```

**Benefits:**
- ✅ Works for local development
- ✅ Version controlled with your code
- ✅ Consistent with existing workflow

### Configuration Priority
1. **Kaggle Notebook**: Notebook config overrides dataset config
2. **Local Development**: Uses `src/modules/config.py` directly

## 🔍 Troubleshooting

### Dataset Not Found
- Verify dataset name: `arc2025-solution-code`
- Check it's added to notebook inputs
- Ensure dataset is public

### Import Errors
- Check module files were copied correctly
- Verify Python path setup in notebook
- Check for missing dependencies

### Upload Failures
- Verify Kaggle credentials are correct
- Check internet connection
- Ensure kaggle CLI is installed

### Permission Errors
```bash
chmod 600 ~/.kaggle/kaggle.json
```

## 📊 Dataset Information

- **Title**: ARC 2025 Solution Code
- **URL**: https://www.kaggle.com/datasets/jcole75/arc2025-solution-code
- **License**: CC0-1.0
- **Updates**: Automatic versioning with each upload

## 💡 Tips

1. **Test First**: Always test changes locally with `python3 src/tests/test_run_simple.py` (or your primary local test script)
2. **Small Updates**: Make frequent small updates rather than large changes
3. **Descriptive Messages**: Use meaningful descriptions when updating
4. **Version Control**: The dataset maintains version history automatically
5. **Backup**: Keep local git backups of your code

## 🆘 Emergency Fallback

If the dataset system fails, the notebook includes fallback mechanisms:
1. Direct script execution from working directory
2. Emergency empty submission creation
3. Detailed error logging for debugging

This ensures your submission always works, even if there are issues with the dataset system.