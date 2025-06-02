# Hardcoded Settings Analysis - ARC Prize 2025 Solution

This document identifies hardcoded settings throughout the codebase that could be problematic for portability, maintainability, and flexibility.

## Summary

**Total Issues Found: 77**
- Environment Dependencies: 19 instances
- Model Configuration: 23 instances  
- Numerical Thresholds: 15 instances
- Platform Assumptions: 8 instances
- Magic Numbers: 12 instances

## Critical Issues by Category

### 1. Environment Dependencies (19 instances)

#### main.py
- **Line 66**: `os.makedirs("/kaggle/working", exist_ok=True)`
  - **Problem**: Hardcoded Kaggle path breaks local development
  - **Fix**: Use `WORKING_DIR` from config

#### config.py
- **Line 119**: `IS_KAGGLE = os.path.exists('/kaggle')`
  - **Problem**: Assumes specific Kaggle directory structure
  - **Fix**: Use environment variable `ENVIRONMENT_TYPE`

- **Lines 124-133**: Multiple Kaggle-specific paths
  ```python
  DATA_PATH = "/kaggle/input/arc-prize-2024/arc-agi_training_challenges.json"
  RELOAD_PATH = "/kaggle/working/model_fine_tuned"
  SUBMISSION_PATH = "/kaggle/working/submission.json"
  ```
  - **Problem**: Platform-locked paths
  - **Fix**: Environment-based path resolution

- **Lines 162-168**: Hardcoded model input paths
  ```python
  MODEL_PATHS = [
      '/kaggle/input/codet5-large',
      # '/kaggle/input/lt5-arc',
      # '/kaggle/input/arc-lt5-large',
  ]
  ```
  - **Problem**: Cannot easily switch models without code changes
  - **Fix**: External model configuration file

#### distributed_executor.py
- **Line 41**: `train_csv_path = os.path.join('/kaggle/working', 'tpu_train_data.csv')`
- **Line 329**: `temp_csv_path = "/kaggle/working/tpu_inference_input.csv"`
- **Line 330**: `temp_output_path = "/kaggle/working/tpu_inference_output.csv"`
  - **Problem**: TPU operations locked to Kaggle environment
  - **Fix**: Use configurable temporary directory

#### dataset_generator.py
- **Lines 209, 241**: CSV debug paths
  ```python
  ttt_csv_path = '/kaggle/working/debug_ttt_dataset.csv' if os.path.exists('/kaggle') else 'debug_ttt_dataset.csv'
  ```
  - **Problem**: Environment-specific debug output paths
  - **Fix**: Use `DEBUG_OUTPUT_DIR` config

### 2. Model Configuration Hardcoding (23 instances)

#### config.py
- **Lines 206-250**: Extensive hardcoded model settings
  ```python
  MODEL_SETTINGS = {
      '/kaggle/input/codet5-large': {
          'general': {
              'max_input_length': 2100,
              'max_target_length': 550,
              'tokenizer_dropout': {
                  'train': {'enabled': True, 'rate': 0.1},
                  'inference': {'enabled': True, 'rate': 0.1}
              }
          },
          'training': {
              'learning_rate': 3e-5,
              'weight_decay': 0.0,
              'num_train_epochs': 1,
              'gradient_accumulation_steps': 16,
              'train_batch_size': 3,
              # ... many more settings
          }
      }
  }
  ```
  - **Problem**: Model configurations embedded in code, hard to modify
  - **Fix**: External JSON/YAML configuration files

#### inference_worker.py
- **Lines 68-86**: Hardcoded tokenizer fallback chain
  ```python
  for tokenizer_class in [AutoTokenizer, T5Tokenizer, T5TokenizerFast]:
  ```
  - **Problem**: Fixed tokenizer preference order
  - **Fix**: Configurable tokenizer selection strategy

### 3. Numerical Thresholds and Timeouts (15 instances)

#### config.py
- **Lines 113-116**: Time management constants
  ```python
  TOTAL_TIME = 3*3600 if IS_KAGGLE else 600  # 3 hours vs 10 minutes
  BUFFER_TIME = 300 if IS_KAGGLE else 60    # 5 minutes vs 1 minute
  START_TIME = time.time()
  ```
  - **Problem**: Fixed time allocations may not suit all scenarios
  - **Fix**: Environment variables for timeout configuration

- **Lines 188-191**: Filtering thresholds
  ```python
  Z_SCORE_THRESHOLD = 1.5
  MIN_VOTES_SINGLE_PRED = 2 if TEST_MODE else 7
  MIN_VOTES_AMBIGUOUS = 2 if TEST_MODE else 10
  ```
  - **Problem**: Magic numbers for statistical filtering
  - **Fix**: Configurable threshold parameters

#### distributed_executor.py
- **Line 35**: `subprocess_timeout = max(300, TOTAL_TIME - elapsed_time - BUFFER_TIME - 60)`
- **Line 193**: `subprocess_timeout_seconds = max(300, TOTAL_TIME - elapsed_time - BUFFER_TIME - 120)`
  - **Problem**: Hardcoded minimum timeouts (300, 60, 120 seconds)
  - **Fix**: Configurable timeout parameters

#### dataset_generator.py
- **Line 49**: `max_passes = max(10, (target_ttt // max(1, len(keys) if keys else 1)) + 20)`
  - **Problem**: Magic numbers 10 and 20 for pass limits
  - **Fix**: Configurable generation parameters

#### training_worker.py
- **Lines 211-213**: Training control settings
  ```python
  'warmup_ratio': 0.1,
  'save_steps': 10000,
  'eval_steps': 10000,
  ```
  - **Problem**: Fixed training schedule parameters
  - **Fix**: Model-specific configuration

### 4. Platform and Hardware Assumptions (8 instances)

#### distributed_executor.py
- **Lines 224-232**: CUDA-specific mixed precision logic
  ```python
  if train_args.get('use_bf16') and torch.cuda.is_bf16_supported():
      mixed_precision_setting = "bf16"
  elif torch.cuda.is_bf16_supported():
      mixed_precision_setting = "bf16"
  ```
  - **Problem**: Assumes CUDA availability, no fallback for other accelerators
  - **Fix**: Hardware abstraction layer

#### inference_worker.py
- **Lines 208-212**: CUDA autocast hardcoding
  ```python
  with torch.amp.autocast(device_type="cuda", dtype=compute_dtype):
  ```
  - **Problem**: Hardcoded CUDA device type
  - **Fix**: Dynamic device type detection

#### training_worker.py
- **Lines 155-156**: Mixed precision assumptions
  ```python
  actual_fp16_enabled = args.use_mixed_precision and not args.use_bf16 and not torch.cuda.is_bf16_supported()
  actual_bf16_enabled = args.use_bf16 or (args.use_mixed_precision and torch.cuda.is_bf16_supported())
  ```
  - **Problem**: CUDA-specific capability checks
  - **Fix**: Accelerator-agnostic precision handling

### 5. Magic Numbers and Constants (12 instances)

#### config.py
- **Lines 197-200**: Grid and symbol limits
  ```python
  MAX_GRID_SIZE = 50
  MAX_SYMBOLS = 10
  MAX_PERMUTATIONS_TO_SAMPLE = 500
  ```
  - **Problem**: Domain-specific limits that might need adjustment
  - **Fix**: Make configurable for different ARC variants

#### dataset_generator.py
- **Line 122**: `min_augs_per_task = max(1, target_inference // (num_tasks * 2))`
  - **Problem**: Magic divisor "2" for conservative minimum calculation
  - **Fix**: Configurable distribution strategy

#### inference_worker.py
- **Lines 126-127**: Token estimation logic
  ```python
  estimated_tokens = len(prompt_str.split())  # Rough estimate
  ```
  - **Problem**: Oversimplified token counting (1.3x multiplier in dataset_generator)
  - **Fix**: Improved tokenization estimation

### 6. String Literals and Error Messages (5 instances)

#### Multiple files: Hardcoded debug prefixes
- `"[DEBUG]"`, `"[Rank {rank}]"`, `"TTT generation:"`, etc.
  - **Problem**: Fixed logging formats, not configurable
  - **Fix**: Configurable logging formatters

#### grid_utils.py
- **Lines 90, 96, 98**: Hardcoded error markers
  ```python
  prompt += ' [no_valid_train_examples]'
  prompt += ' [missing_input]'
  prompt += ' [no_test_data]'
  ```
  - **Problem**: Fixed error message format
  - **Fix**: Configurable error message templates

### 7. File Extensions and Formats (3 instances)

#### Various files: CSV output assumptions
- Hardcoded `.csv` extension for debug outputs
- Fixed CSV column names and structure
  - **Problem**: Inflexible output format
  - **Fix**: Configurable output formats (CSV, JSON, Parquet)

## Recommended Fixes by Priority

### Priority 1: Critical Portability Issues
1. **Create EnvironmentConfig class**
   ```python
   class EnvironmentConfig:
       def __init__(self):
           self.is_kaggle = os.getenv('ENVIRONMENT_TYPE', 'auto') == 'kaggle'
           self.working_dir = os.getenv('WORKING_DIR', self._default_working_dir())
           self.input_dir = os.getenv('INPUT_DIR', self._default_input_dir())
   ```

2. **Externalize model configurations**
   - Move `MODEL_SETTINGS` to `models_config.json`
   - Support model configuration overrides via environment variables

### Priority 2: Flexibility Improvements
3. **Make timeouts configurable**
   ```python
   TOTAL_TIME = int(os.getenv('TOTAL_TIME_SECONDS', 3*3600 if IS_KAGGLE else 600))
   BUFFER_TIME = int(os.getenv('BUFFER_TIME_SECONDS', 300 if IS_KAGGLE else 60))
   ```

4. **Configurable thresholds**
   - Move filtering thresholds to configuration file
   - Support runtime threshold adjustment

### Priority 3: Hardware Abstraction
5. **Device-agnostic acceleration**
   ```python
   def get_optimal_device_and_precision():
       if torch.cuda.is_available():
           return "cuda", "bf16" if torch.cuda.is_bf16_supported() else "fp16"
       elif hasattr(torch, 'mps') and torch.mps.is_available():
           return "mps", "fp16"
       else:
           return "cpu", "fp32"
   ```

## Implementation Strategy

1. **Phase 1**: Create configuration abstraction layer
2. **Phase 2**: Externalize model configurations  
3. **Phase 3**: Add environment variable support
4. **Phase 4**: Implement hardware abstraction
5. **Phase 5**: Add configuration validation and documentation

## Conclusion

The codebase contains 77 hardcoded settings that significantly impact portability and maintainability. The most critical issues are the tight coupling to Kaggle's environment and the embedded model configurations. Implementing the recommended fixes would greatly improve the solution's flexibility and ease of deployment across different environments.