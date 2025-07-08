# Interaction Guide for Future Development

## 🎯 Quick Start for Future Sessions

### Understanding the Project
1. **Read**: `PROJECT_DOCUMENTATION.md` - Complete project overview
2. **Review**: `ARC_TECHNICAL_REFERENCE.md` - Competition and data format details
3. **Check**: `CONFIGURATION_GUIDE.md` - How to modify settings

### Current State
- ✅ **Fully Modular Architecture**: Clean separation of concerns
- ✅ **Kaggle Dataset**: Live at `jcole75/arc2025-solution-code`
- ✅ **Dual Configuration**: Notebook config + local config.py
- ✅ **Upload Automation**: `./update_dataset.sh` for easy updates
- ✅ **Production Ready**: Tested and validated system

## 🔧 Common Modification Scenarios

### 1. Changing Algorithm/Model Logic
```bash
# Modify relevant module
vim modules/grid_utils.py        # Grid processing
vim modules/transformations.py   # Augmentation logic
vim modules/dataset_generator.py # TTT/inference data
vim modules/distributed_executor.py # Training/inference

# Test locally
python3 test_run_simple.py

# Upload changes
./update_dataset.sh "Improved grid processing algorithm"
```

### 2. Adding New Models
```python
# In Kaggle notebook NOTEBOOK_CONFIG:
'MODEL_PATHS': [
    '/kaggle/input/lt5-arc',
    '/kaggle/input/your-new-model',  # Add here
],

# Or for local testing in modules/config.py:
MODEL_PATHS = [
    '/path/to/local/model',
]
```

### 3. Adjusting Hyperparameters
```python
# In Kaggle notebook - NO upload needed:
NOTEBOOK_CONFIG = {
    'TEST_MODE': True,  # For testing
    'GLOBAL_TTT_ENABLED': False,  # Disable TTT
    'Z_SCORE_THRESHOLD': 2.0,  # More conservative filtering
    # ... other settings
}
```

### 4. Debugging Issues
```bash
# Test individual components
python3 test_imports.py          # Module imports
python3 test_upload_system.py    # Upload system
python3 test_local_run.py        # Local execution

# Check configuration
python3 -c "import modules.config; print(f'TEST_MODE: {modules.config.TEST_MODE}')"

# Validate dataset
ls -la /kaggle/input/arc2025-solution-code/  # In Kaggle
```

## 📊 Monitoring and Analysis

### Performance Tracking
- **Timing**: Each model/run is timed automatically
- **Memory**: GPU memory cleanup between runs
- **Filtering**: Confidence filtering effectiveness logged
- **Submissions**: File size and structure validation

### Key Metrics to Watch
- TTT dataset generation speed
- Model loading and inference time
- Confidence filtering reduction
- Final submission completeness

### Debugging Outputs
- Configuration effective values
- File copying success/failure
- Model import and compilation status
- Prediction aggregation statistics

## 🧪 Testing Strategy

### Before Any Changes
```bash
# Always test the current state first
python3 test_run_simple.py
```

### After Code Changes
```bash
# Test individual modules
python3 test_imports.py

# Test full pipeline (without ML)
python3 test_run_simple.py

# Test upload system
python3 test_upload_system.py

# Upload and test in Kaggle
./update_dataset.sh "Description of changes"
```

### Configuration Testing
```python
# In Kaggle notebook, start with TEST_MODE: True
NOTEBOOK_CONFIG = {
    'TEST_MODE': True,
    'TEST_MODE_NUM_TASKS': 3,
    # ... test with small dataset first
}
```

## 🔄 Development Workflow

### Typical Feature Development
1. **Plan**: Understand what needs to change
2. **Implement**: Modify relevant modules
3. **Test Locally**: Use test scripts
4. **Upload**: Use `./update_dataset.sh`
5. **Validate**: Test in Kaggle with `TEST_MODE: True`
6. **Deploy**: Switch to production settings

### Emergency Fixes
1. **Identify**: Use debug outputs to locate issue
2. **Fix**: Make minimal targeted change
3. **Test**: Quick validation with test scripts
4. **Deploy**: Fast upload with descriptive message

### Performance Optimization
1. **Profile**: Monitor timing and memory usage
2. **Optimize**: Focus on bottlenecks (TTT, inference)
3. **Validate**: Ensure accuracy maintained
4. **Benchmark**: Compare against previous performance

## 🚨 Common Pitfalls to Avoid

### Configuration Issues
- ❌ Forgetting to update model paths in `NOTEBOOK_CONFIG`
- ❌ Using test mode settings for production runs
- ❌ Not verifying configuration was applied correctly

### Code Changes
- ❌ Modifying notebook without testing in dataset first
- ❌ Breaking import paths or module structure
- ❌ Not handling edge cases in grid processing

### Kaggle Environment
- ❌ Exceeding compute/memory limits
- ❌ Forgetting offline-only constraint
- ❌ Not handling Kaggle-specific paths correctly

## 📋 Checklists

### Before Major Changes
- [ ] Current state working correctly
- [ ] Test scripts passing
- [ ] Configuration documented
- [ ] Backup strategy in place

### After Code Changes
- [ ] Local tests passing
- [ ] Configuration still valid
- [ ] Upload successful
- [ ] Kaggle test execution successful
- [ ] Performance acceptable

### Before Competition Submission
- [ ] `TEST_MODE: False` 
- [ ] Correct model paths configured
- [ ] Production thresholds set
- [ ] Full pipeline tested
- [ ] Submission format validated

## 🔍 Key Files to Know

### Core Implementation
- `main.py` - Entry point, orchestrates everything
- `modules/config.py` - All configuration constants
- `modules/grid_utils.py` - Grid validation and conversion
- `modules/dataset_generator.py` - TTT and inference data generation

### Infrastructure
- `upload_to_kaggle.py` - Dataset upload automation
- `mindsai-2025.ipynb` - Kaggle notebook with inline config
- `update_dataset.sh` - Quick update script

### Documentation
- `PROJECT_DOCUMENTATION.md` - Complete project overview
- `ARC_TECHNICAL_REFERENCE.md` - Competition and format details
- `CONFIGURATION_GUIDE.md` - Configuration system guide
- `KAGGLE_SETUP_GUIDE.md` - Kaggle-specific setup

### Testing
- `test_run_simple.py` - Core pipeline test (no ML deps)
- `test_imports.py` - Module import validation
- `test_upload_system.py` - Upload system validation
- `test_local_run.py` - Local execution test

## 💡 Best Practices

### Code Quality
- Keep modules focused and single-purpose
- Add comprehensive error handling
- Use descriptive variable and function names
- Comment complex algorithms and business logic

### Configuration Management
- Use notebook config for quick iterations
- Keep `config.py` for local development
- Document all configuration options
- Test both modes regularly

### Kaggle Optimization
- Monitor compute usage carefully
- Use test mode for development
- Optimize batch sizes for memory
- Enable confidence filtering to save compute

### Documentation
- Update this guide for significant changes
- Document new configuration options
- Explain complex algorithmic changes
- Keep examples current and working

## 🎯 Competition Strategy

### Model Selection
- Test multiple models systematically
- Balance accuracy vs compute cost
- Consider ensemble benefits
- Monitor overfitting on public leaderboard

### Hyperparameter Tuning
- Use test mode for rapid iteration
- Focus on high-impact parameters first
- Document successful configurations
- Keep fallback conservative settings

### Submission Strategy
- Multiple submission attempts with different configs
- Progressive confidence threshold adjustment
- Ensemble different approaches
- Save compute budget for final submissions

This guide should provide everything needed for effective future interactions with the ARC Prize 2025 solution project.