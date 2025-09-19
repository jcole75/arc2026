# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an ARC (Abstraction and Reasoning Corpus) puzzle-solving project that experiments with multiple neural approaches including fine-tuned T5 models, BERT-style training with iterative refinement, and automated prompt optimization. The codebase supports both standard autoregressive training and novel non-autoregressive approaches with constrained token selection.

## Development Commands

```bash
# Environment setup
make install              # Create venv and install dependencies

# Training
make train_bert          # Run BERT-style training with iterative refinement

# Evaluation  
make all                 # Kill GPU processes then evaluate all models
python eval_models.py    # Direct model evaluation (multiple architectures)

# Monitoring
make tensorboard         # Launch TensorBoard on port 6006

# Utilities
make kill               # Kill Python GPU processes (uses nvidia-smi)
```

## Architecture Overview

### Data Pipeline
- **ARCDataset** (`data_loader.py`): Loads ARC-AGI-1/2 datasets with geometric augmentations (rotations, flips, upscaling)
- **Prompt Generation** (`config.py`): Converts grids to T5-style format: `solve: train input1 ... output1 <metadata> ... test tinput1 ... toutput1`
- **Tokenization**: Supports standard T5 tokenizers and extended digit tokenizers for BERT-style training

### Training Approaches

**Standard T5 Fine-tuning:**
- Autoregressive seq2seq training on formatted prompts
- Includes metadata hints (dimensions, colors) in target format
- Configured via main `config.py`

**BERT-style Training** (`bert/`):
- Freezes T5 encoder, trains only decoder with extended tokenizer
- Non-autoregressive with bidirectional attention (`use_cache=False`)
- Iterative refinement during training using constrained token selection
- Scrambles grid tokens for denoising objective
- Configured via `bert/config.py`

### Key Components

**Model Loading** (`eval_models.py`):
- Memory-aware loading based on GPU capacity
- Supports quantization (4-bit BitsAndBytes) for larger models
- Handles T5, Qwen2.5, DeepSeek architectures

**Evaluation Framework**:
- Grid-size analysis and cell-level accuracy tracking
- Visual output with ARC colormap (`bert/utils.py`: `ARC_CMAP`)
- Saves correct answers for rejection sampling

**Prompt Optimization** (`prompt_tuner.py`):
- Uses GPT-4 mini to iteratively improve prompts
- Tracks performance history for context
- Integrates with evaluation pipeline

## Configuration Patterns

### Model Definitions (`config.py`)
Models are defined with memory requirements and type specifications:
```python
MODELS = [
    {
        "name": "T5-finetuned", 
        "model_id": "models/fine_tuned_t5_code",
        "params": "770M",
        "max_memory_gb": 3,
        "model_type": "t5"
    }
]
```

### Training Configuration (`bert/config.py`)
```python
TRAINING_CONFIG = {
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "iters_per_puzzle": 3,  # Iterative refinement steps
    "eval_every_n_steps": 400
}
```

## Data Format

**Input Format**: ARC puzzles as JSON with train/test examples
**Prompt Format**: `solve: train input1 <rows> output1 <length> <height> <width> <colors> <rows> test tinput1 <rows> toutput1`
**Target Format**: `<length> <height> <width> <colors> <grid_rows_space_separated>`

## Testing and Validation

**Autoregressive Testing** (`bert/test.py`):
- `check_model_auto_perf()`: Tests model.generate() with cell-level accuracy
- Uses encoder tokenizer for decoding (T5 seq2seq architecture)
- Explicit failure assertions (no silent failures)

**Data Visualization** (`bert/test.py`):
- `visualise_data()`: Generates grid visualizations with ARC colormap
- Shows training examples, test input, and target output

## Memory and Performance

- GPU memory optimization with automatic model selection
- Gradient accumulation for large effective batch sizes
- Cache clearing between iterations (`torch.cuda.empty_cache()`)
- TensorBoard logging for training monitoring

## Important File Locations

- **Entry points**: `eval_models.py`, `bert/train.py`
- **Core configs**: `config.py`, `bert/config.py` 
- **Data utilities**: `data_loader.py`, `utils.py`, `bert/utils.py`
- **Model paths**: `models/fine_tuned_t5_code`, `models/fine_tuned_bert_t5`
- **Tokenizers**: `models/bert_t5/encoder_tokenizer`, `models/bert_t5/decoder_tokenizer`
- **Logs**: `bert/logs/` (timestamped directories)

## Code Quality Standards

**No Silent Failures**: This codebase prioritizes explicit failures over silent errors. Do NOT use:
- `try/except` blocks that hide errors
- `if variable is not None:` checks that allow None to pass silently
- `.get()` with default values that mask missing keys
- Any pattern that allows code to continue when something is wrong

**Preferred Pattern**: Use explicit assertions and let the code fail loudly:
```python
# Good - fails explicitly
assert generated_grid is not None, "Failed to decode generated grid"
assert len(generated_grid) == len(target_grid), f"Grid height mismatch: {len(generated_grid)} vs {len(target_grid)}"

# Bad - silent failure
if generated_grid is not None and target_grid is not None:
    # continues even if grids are None
```

## Common Debugging

- Use `make kill` before training to clear GPU memory
- Check `nvidia-smi` for memory usage
- TensorBoard logs saved in timestamped directories under `bert/logs/`
- Model checkpoints saved automatically during training based on validation performance
- Use explicit assertions in test functions - code fails loudly on errors