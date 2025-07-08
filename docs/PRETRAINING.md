# Pre-training System for ARC Prize 2025 Solution

This document describes the pre-training system that has been integrated into the ARC Prize 2025 solution. The system uses augmentation methods from `flax_pod_trainer_hydra.py` and supports both GPU (PyTorch) and TPU (JAX/Flax) training.

## Overview

The pre-training system allows you to:
- Pre-train models using the same augmentation techniques as the standalone TPU trainer
- Support both GPU and TPU environments seamlessly
- Integrate with the existing TTT (Test-Time Training) and AIRV (Augmented Inference Reverse Augmentation and Voting) pipeline
- Use existing dataset files that work with `flax_pod_trainer_hydra.py`

## Key Features

### Multi-Answer Augmentation
The system imports and uses the multi-answer augmentation from `flax_pod_trainer_hydra.py`, which:
- Applies geometric transformations (rotations, mirrors)
- Generates color permutations
- Creates multiple valid solutions for ARC puzzles
- Formats answers with proper grid dimensions and separators

### Complete Augmentation Pipeline
All augmentation methods from `flax_pod_trainer_hydra.py` are available:
- Character answer reversal
- Multi-answer augmentation (geometric + color transformations)
- Span masking
- Word reversals (prompt, answer, both)
- Span corruption

### Device Flexibility
- **GPU Mode**: Uses PyTorch with HuggingFace Transformers
- **TPU Mode**: Uses JAX/Flax with the same training components as the standalone trainer
- Automatic device detection and configuration

## Configuration

### Environment Variables

Set these in your `.env` file or environment:

```bash
# Enable pre-training mode
PRETRAINING_ENABLED=True

# Pre-training mode: full, fast, or test
PRETRAINING_MODE=full

# Use TPU (default: False for GPU)
USE_TPU=False
```

### Dataset Configuration

Edit `src/modules/config.py` and update the `PRETRAINING_DATASET_CONFIG`:

```python
PRETRAINING_DATASET_CONFIG = {
    'dataset_files': [
        'path/to/dataset1.csv.gz',
        'path/to/dataset2.csv.gz',
        # Add more dataset files here
    ],
    'max_samples_per_file': 50000,
    'total_max_samples': 200000,
    'shuffle_files': True,
    'sample_fraction': 1.0,
}
```

### Training Configuration

The system supports separate configurations for GPU and TPU training:

#### GPU Training (PyTorch)
```python
'gpu_training': {
    'per_device_train_batch_size': 2,
    'gradient_accumulation_steps': 32,
    'learning_rate': 3e-5,
    'weight_decay': 0.01,
    'num_train_epochs': 1,
    'use_bf16': True,
    'use_gradient_checkpointing': True,
    # ... more options
}
```

#### TPU Training (JAX/Flax)
```python
'tpu_training': {
    'per_device_train_batch_size': 8,
    'gradient_accumulation_steps': 8,
    'learning_rate': 5e-5,
    'num_train_epochs': 1,
    'use_swp': True,  # Stochastic Weight Perturbation
    'layer_dropout_rate': 0.1,
    'tokenizer_dropout': {'enabled': True, 'rate': 0.15},
    # ... more options
}
```

## Usage

### 1. Standalone Pre-training Script

Use the provided script to pre-train models independently:

```bash
# GPU pre-training
python run_pretraining.py \
    --model-path /path/to/base/model \
    --output-dir /path/to/pretrained/model \
    --dataset-files dataset1.csv.gz dataset2.csv.gz \
    --mode full \
    --batch-size 4 \
    --learning-rate 3e-5

# TPU pre-training
python run_pretraining.py \
    --model-path /path/to/base/model \
    --output-dir /path/to/pretrained/model \
    --dataset-files dataset1.csv.gz dataset2.csv.gz \
    --mode full \
    --use-tpu \
    --batch-size 8 \
    --learning-rate 5e-5
```

### 2. Integrated with Main Solution

When `PRETRAINING_ENABLED=True`, the main solution will:
1. Check for existing pre-trained models
2. Run pre-training for models that don't have pre-trained versions
3. Use the pre-trained models for the TTT and AIRV pipeline

### 3. Pre-training Modes

#### Full Mode (`full`)
- Uses all augmentations at full strength
- Maximum dataset samples
- Best quality but slowest

#### Fast Mode (`fast`)
- Reduced augmentation rates
- Limited to 10,000 samples
- Good for testing and development

#### Test Mode (`test`)
- Minimal augmentations
- Limited to 1,000 samples
- Quick validation of the pipeline

## Dataset Format

The pre-training system uses the same dataset format as `flax_pod_trainer_hydra.py`:

### CSV Format
```csv
prompt,correct_answer
"solve: train input1 010 101 output1 3 3 101 010 ...",".../answer format"
```

### Required Columns
- `prompt`: The input prompt (can be ARC format or other)
- `correct_answer`: The target answer

### Supported File Formats
- `.csv` - Standard CSV files
- `.csv.gz` - Compressed CSV files
- `.parquet` - Parquet files

## Multi-GPU and Multi-TPU Support

The system automatically detects and uses available devices:

### GPU Setup
```python
# Automatically uses all available GPUs with PyTorch DistributedDataParallel
# Batch size is per-device, total batch = batch_size * num_gpus * gradient_accumulation_steps
```

### TPU Setup
```python
# Uses JAX's automatic device detection and sharding
# Optimized for TPU pod training with proper device mapping
```

## Integration with Existing Pipeline

The pre-training system integrates seamlessly with the existing ARC solution:

1. **Pre-training Phase**: Models are pre-trained using the augmented datasets
2. **TTT Phase**: Test-time training uses the pre-trained models as starting points
3. **AIRV Phase**: Inference uses the fine-tuned models with augmentation and voting

## Advanced Configuration

### Stochastic Weight Perturbation (TPU only)
```python
'use_swp': True,
'swp_steps': 150,         # Apply SWP every 150 steps on average
'swp_ratio': 0.008,       # Perturbation strength
'swp_tensor_perturb_prob': 0.15,  # Probability of perturbing each tensor
```

### Layer Dropout (TPU only)
```python
'layer_dropout_rate': 0.1,  # 10% chance to drop each layer
'layer_dropout_exclude_layers': [0, -1],  # Don't drop first/last layers
```

### Tokenizer Dropout (TPU only)
```python
'tokenizer_dropout': {
    'enabled': True,
    'rate': 0.15  # BPE dropout rate
}
```

## Monitoring and Debugging

### Logging
The system provides detailed logging:
- Dataset loading and processing statistics
- Augmentation application rates and success
- Training progress and metrics
- Device utilization and memory usage

### Validation
- Automatic validation of dataset files
- Configuration consistency checks
- Model compatibility verification

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure `flax_pod_trainer_hydra.py` is in the correct location
2. **Memory Issues**: Reduce batch size or enable gradient checkpointing
3. **Dataset Loading**: Check file paths and formats
4. **TPU Initialization**: Ensure JAX and Flax are properly installed

### Performance Tips

1. **Use larger batch sizes on TPUs** (8-16 per device)
2. **Enable mixed precision** for faster training
3. **Use gradient checkpointing** for memory efficiency
4. **Preprocess datasets** to reduce loading time

## Example Workflow

```bash
# 1. Set up environment
echo "PRETRAINING_ENABLED=True" >> .env
echo "PRETRAINING_MODE=fast" >> .env

# 2. Configure datasets in config.py
# Edit PRETRAINING_DATASET_CONFIG['dataset_files']

# 3. Run pre-training
python run_pretraining.py \
    --model-path /kaggle/input/codet5-large \
    --output-dir /kaggle/working/pretrained_models/codet5-large_pretrained \
    --dataset-files /kaggle/input/dataset1.csv.gz \
    --mode fast

# 4. Run main solution (will use pre-trained model)
python -m src.main
```

This integration allows you to leverage the powerful augmentation methods from `flax_pod_trainer_hydra.py` within the distributed multi-GPU/TPU framework of the main ARC solution.