# ARC Prize 2025 Solution - Project Documentation

## 🎯 Project Overview

This is the **MindsAI Team** solution for the **ARC Prize 2025** competition on Kaggle.

**Authors**: Jack Cole, Dries Smit  
**Competition**: ARC Prize 2025 (Kaggle)  
**Objective**: Achieve 85% accuracy on ARC-AGI-2 private evaluation dataset  
**Prize**: $125K guaranteed + $700K Grand Prize (if >85% accuracy)  

## 🏆 Competition Details

### ARC Prize 2025 Key Facts
- **Platform**: Kaggle competition
- **Timeline**: March 26 - November 3, 2025
- **Target**: 85% accuracy on ARC-AGI-2 private evaluation dataset
- **Submission**: Kaggle notebook only (no internet access)
- **Compute**: ~$50 worth per submission, L4x4 GPUs
- **Open Source**: Required for prize eligibility (CC0 or MIT-0 license)

### Competition Structure
- **Semi-Private**: Leaderboard during competition
- **Private**: Final evaluation on private dataset
- **ARC-AGI-2**: New dataset addressing brute-force vulnerabilities from ARC-AGI-1

### Evaluation System
- **Format**: Same as ARC-AGI-1 but improved dataset
- **Scoring**: Accuracy on reasoning tasks
- **Challenge**: Novel reasoning capabilities, not computational brute force

## 📁 Project Architecture

### Core Structure
```
arc2025solution/
├── main.py                    # Main execution script (Kaggle entry point)
├── mindsai-2025.ipynb        # Kaggle notebook (with inline config)
├── modules/                  # Modular solution components
│   ├── config.py             # Configuration constants
│   ├── grid_utils.py         # Grid validation and manipulation
│   ├── transformations.py    # Geometric transformations
│   ├── data_loader.py        # Data loading and preprocessing
│   ├── dataset_generator.py  # TTT and inference dataset generation
│   ├── distributed_executor.py # Multi-GPU training/inference
│   ├── worker_scripts.py     # Dynamic worker script generation
│   ├── submission_handler.py # Kaggle submission format
│   ├── confidence_filter.py  # Prediction confidence filtering
│   └── utils.py             # General utilities
├── upload_to_kaggle.py       # Dataset upload automation
├── update_dataset.sh         # Quick update script
└── docs/                    # Documentation files
```

### Kaggle Dataset
- **ID**: `jcole75/arc2025-solution-code`
- **URL**: https://www.kaggle.com/datasets/jcole75/arc2025-solution-code
- **Content**: All code modules (auto-uploaded, excludes notebook)
- **Usage**: Added as input to Kaggle notebook

## 🔧 Configuration System

### Dual Configuration Approach
1. **Kaggle Notebook**: Inline `NOTEBOOK_CONFIG` (no re-uploads needed)
2. **Local Development**: `modules/config.py` (version controlled)

### Key Configuration Areas
- **Test vs Production Mode**: Dataset size, thresholds
- **Model Paths**: Location of ML models in Kaggle inputs
- **TTT Settings**: Test-time training parameters
- **Filtering**: Confidence-based task filtering thresholds
- **Distributed**: Multi-GPU settings

## 🚀 Core Features

### 1. Test-Time Training (TTT)
- **Purpose**: Fine-tune models during inference
- **Method**: Leave-one-out augmentation from training examples
- **Configuration**: `GLOBAL_TTT_ENABLED`, target item counts

### 2. Geometric Augmentation
- **Transformations**: 8 geometric functions (rotation, mirroring)
- **Color Mapping**: Permutation-based color transformations
- **Decoding**: Reverse transformations for final predictions

### 3. Distributed Processing
- **Training**: Multi-GPU fine-tuning with `accelerate`
- **Inference**: Parallel prediction across available GPUs
- **Worker Scripts**: Dynamically generated for isolation

### 4. Confidence Filtering
- **Z-score**: Statistical dominance of top predictions
- **Consensus**: Minimum vote thresholds for single/ambiguous cases
- **Adaptive**: Reduces compute on high-confidence tasks

### 5. Diverse Beam Search
- **Purpose**: Generate diverse, high-quality solutions via enhanced beam search
- **Method**: Multiple groups with diversity penalties to encourage varied outputs
- **Configuration**: Per-model settings for groups, penalty strength, and activation
- **Benefits**: Improved solution diversity and ensemble performance

### 6. Submission Generation
- **Format**: Kaggle-compliant JSON structure
- **Attempts**: Top 2 predictions per test case
- **Validation**: Grid size/symbol constraints for ARC evaluator

## 📊 Data Format (ARC-AGI-2)

### Input Structure
```json
{
  "challenge_id": {
    "train": [
      {
        "input": [[0,1,0], [1,1,1], [0,1,0]],
        "output": [[1,0,1], [0,0,0], [1,0,1]]
      }
    ],
    "test": [
      {
        "input": [[2,3,2], [3,3,3], [2,3,2]]
      }
    ]
  }
}
```

### Grid Constraints
- **Size**: 1x1 to 30x30 (original), up to 50x50 accepted by evaluator
- **Symbols**: 0-9 (original), 0-15 accepted by evaluator
- **Format**: List of lists of integers

### Submission Format
```json
{
  "challenge_id": [
    {
      "attempt_1": [[1,0],[0,1]],
      "attempt_2": [[0,1],[1,0]]
    }
  ]
}
```

## 🛠️ Development Workflow

### Local Development
```bash
# Setup
git clone <repo>
cd arc2025solution
pip install -r requirements.txt

# Test
python3 test_local_run.py      # Basic functionality
python3 test_run_simple.py     # Core pipeline
python3 main.py                # Full execution (with models)

# Configuration
vim modules/config.py          # Edit local settings
```

### Kaggle Deployment
```bash
# Upload/Update dataset
./update_dataset.sh "Description of changes"

# In Kaggle notebook:
# 1. Add 'arc2025-solution-code' as input
# 2. Edit NOTEBOOK_CONFIG section
# 3. Run notebook
```

### Configuration Changes
- **Code Changes**: Require dataset update (`./update_dataset.sh`)
- **Settings Changes**: Edit `NOTEBOOK_CONFIG` in Kaggle notebook (no upload)

## 🧪 Testing Strategy

### Test Modes
- **TEST_MODE = True**: Small dataset (5 tasks), fast execution
- **TEST_MODE = False**: Full competition dataset

### Test Scripts
- `test_imports.py`: Module import validation
- `test_run_simple.py`: Core pipeline without ML dependencies
- `test_upload_system.py`: Dataset upload validation
- `test_local_run.py`: Local development validation

### Performance Monitoring
- Timing per model/run
- Memory usage tracking
- Confidence filtering effectiveness
- Submission file validation

## 📈 Solution Strategy

### Multi-Model Approach
- **Models**: LT5-ARC, CodeT5-Large (configurable)
- **Ensemble**: Multiple models + self-ensemble per model
- **TTT**: Per-model fine-tuning on task-specific data

### Augmentation Strategy
- **Geometric**: 8 transformations to increase data diversity
- **Color**: Symbol permutations for color-blind reasoning
- **Leave-One-Out**: Training examples for TTT data generation

### Confidence Management
- **Early Stopping**: Filter confident tasks to save compute
- **Vote Aggregation**: Consensus-based prediction selection
- **Thresholds**: Adaptive based on prediction distribution

## 🔍 Debugging & Troubleshooting

### Common Issues
1. **Import Errors**: Check module paths, dependencies
2. **Config Not Applied**: Verify notebook config syntax
3. **Model Not Found**: Check Kaggle input paths
4. **GPU Memory**: Reduce batch sizes, enable gradient checkpointing
5. **Time Limits**: Enable filtering, reduce test parameters

### Monitoring Points
- Configuration effective values
- Dataset loading success
- Model loading and compilation
- TTT training progress
- Inference batch processing
- Submission file generation

### Debug Features
- Extensive logging throughout pipeline
- Configuration validation and reporting
- File structure verification
- Fallback mechanisms for robustness

## 📚 Key Dependencies

### Core ML Stack
- **PyTorch**: Model execution and training
- **Transformers**: Seq2Seq models (T5-based)
- **Accelerate**: Multi-GPU training coordination
- **Datasets**: HuggingFace dataset handling

### Utility Libraries
- **NumPy**: Numerical operations
- **tqdm**: Progress bars
- **pandas**: Data manipulation (minimal usage)

### Kaggle-Specific
- **kaggle**: CLI for dataset management
- **subprocess**: Worker script execution
- **multiprocessing**: Distributed inference

## 🔄 Future Interaction Guidelines

### When Modifying This Project
1. **Read Current Config**: Check both `modules/config.py` and notebook config
2. **Test Locally First**: Use test scripts before Kaggle submission
3. **Update Documentation**: Modify this file for significant changes
4. **Version Control**: Use descriptive commit messages and dataset updates

### When Debugging Issues
1. **Check Configuration**: Verify effective config values are correct
2. **Review Logs**: Look for specific error patterns in output
3. **Test Components**: Use individual test scripts to isolate issues
4. **Validate Environment**: Confirm Kaggle vs local detection works

### When Adding Features
1. **Modular Design**: Add new functionality as separate modules
2. **Configuration**: Add new settings to both config systems
3. **Testing**: Create test scripts for new functionality
4. **Documentation**: Update this file and relevant guides

## 📝 Important Notes

### Kaggle Constraints
- **Offline Only**: No internet access during execution
- **Compute Limits**: ~$50 per submission, L4x4 GPUs
- **Time Limits**: Kaggle session timeouts
- **Memory Limits**: GPU and system memory constraints

### Competition Requirements
- **Open Source**: All code must be open sourced (CC0/MIT-0)
- **Private Eval**: Final scoring on unseen private dataset
- **Novel Reasoning**: Brute force approaches discouraged

### Architecture Benefits
- **Maintainable**: Clean modular structure
- **Flexible**: Dual configuration system
- **Robust**: Multiple fallback mechanisms
- **Scalable**: Multi-GPU distributed processing
- **Testable**: Comprehensive test suite

This documentation should provide complete context for future interactions with the ARC Prize 2025 solution project.