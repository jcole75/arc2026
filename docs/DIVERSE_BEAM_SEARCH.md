Of course. Here is the complete content for `docs/DIVERSE_BEAM_SEARCH.md`.

```markdown
# Diverse Beam Search Implementation

This document describes the diverse beam search implementation added to the ARC Prize 2025 solution.

## Overview

Diverse beam search is an enhanced decoding algorithm that generates more diverse outputs compared to standard beam search. It's based on the paper "Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models" by Vijayakumar et al. (2016).

## Key Features

- **Multiple Groups**: Maintains M groups of beams, each with B/M beams
- **Diversity Penalty**: Penalizes tokens chosen by previous groups to encourage diversity
- **Sequential Processing**: Groups are processed one after another
- **Configurable Parameters**: Easy to tune diversity strength and group sizes

## Configuration

### Model Settings

Diverse beam search can be configured per model in `src/modules/config.py`:

```python
'inference': {
    # ... other settings ...
    'use_diverse_beam_search': True,   # Enable/disable diverse beam search
    'diverse_num_groups': 2,           # Number of diverse groups (M)
    'diverse_penalty': 0.5,            # Diversity penalty strength (λ)
}
```

### Parameters

- **`use_diverse_beam_search`**: Boolean flag to enable/disable diverse beam search
- **`diverse_num_groups`**: Number of groups (M in paper). Must divide `num_beams` evenly
- **`diverse_penalty`**: Diversity penalty strength (λ in paper). Higher values = more diversity

## How It Works

1. **Group Division**: Total beam size is divided into M groups of size B/M each
2. **Sequential Generation**: Groups generate tokens one after another
3. **Diversity Penalty**: Each group's logits are penalized for tokens chosen by previous groups
4. **Beam Search**: Standard beam search is performed within each group
5. **Result Combination**: Results from all groups are combined and sorted by score

## Example Usage

### In Configuration
```python
# Enable diverse beam search for a model
MODEL_SETTINGS['/path/to/model']['inference'].update({
    'num_beams': 4,
    'num_return_sequences': 4,
    'use_diverse_beam_search': True,
    'diverse_num_groups': 2,        # 2 groups of 2 beams each
    'diverse_penalty': 0.7,         # Strong diversity penalty
})
```

### Direct API Usage
```python
from src.modules.diverse_beam_search import diverse_beam_search_generate

# Generate diverse sequences
output_sequences = diverse_beam_search_generate(
    model=model,
    input_ids=input_ids,
    attention_mask=attention_mask,
    num_groups=2,
    num_return_sequences=4,
    diversity_penalty=0.5,
    max_length=512
)
```

## Benefits for ARC Tasks

1. **Solution Diversity**: Generates more varied approaches to solve ARC puzzles
2. **Pattern Exploration**: Explores different transformation patterns
3. **Robustness**: Reduces risk of getting stuck in local optima
4. **Multiple Hypotheses**: Provides multiple potential solutions for ensemble voting

## Implementation Details

### Architecture
- `DiverseBeamSearchConfig`: Configuration dataclass
- `DiverseBeamSearchState`: State management for multi-group search
- `DiverseBeamSearch`: Main implementation class
- `diverse_beam_search_generate`: Convenience function

### Integration Points
- **Inference Worker**: Integrated into `multipredict()` function
- **Model Configuration**: Added to all model configs in `config.py`
- **Automatic Activation**: Enabled when `use_diverse_beam_search=True` and `num_beams > 1`

### Performance Considerations
- **Memory**: Uses more memory due to multiple groups
- **Computation**: Slightly more expensive than standard beam search
- **Parallelization**: Groups are processed sequentially (as per algorithm)

## Tuning Guidelines

### Diversity Penalty (λ)
- **Low (0.1-0.3)**: Mild diversity, similar to standard beam search
- **Medium (0.4-0.7)**: Balanced diversity and quality
- **High (0.8-1.5)**: Strong diversity, may reduce individual solution quality

### Number of Groups
- **2 Groups**: Good balance of diversity and quality
- **3-4 Groups**: Higher diversity, may reduce quality
- **More Groups**: Diminishing returns, increased computation

### Recommended Settings by Model Size
- **Small Models**: 2 groups, penalty 0.3-0.5
- **Medium Models**: 2 groups, penalty 0.5-0.7
- **Large Models**: 2-3 groups, penalty 0.6-0.8

## Limitations

### TPU/Flax Inference
- **Supported**: Diverse beam search is supported for TPU/Flax models.
- **Mechanism**: It uses the native `num_beam_groups` and `diversity_penalty` parameters of the Hugging Face `generate` method for Flax models.
- **Activation**: When `USE_TPU = True` and a model has `use_diverse_beam_search = True` in its configuration, the appropriate parameters are passed to the TPU inference script (`flax_tpu_inference.py`).
- **Configuration**: The same configuration parameters (`diverse_num_groups`, `diverse_penalty`) in `config.py` are used for both GPU (PyTorch) and TPU (Flax) inference, ensuring consistent behavior.
- **Requirement**: As with the standard implementation, `num_beams` must be evenly divisible by `diverse_num_groups`. The system will raise an error if this condition is not met. Also, `num_return_sequences` will be automatically set to `num_beams`.

## Troubleshooting

### Common Issues
1. **Beam size not divisible by groups**: Ensure `num_beams % diverse_num_groups == 0`
2. **Memory issues**: Reduce `diverse_num_groups` or `num_beams`
3. **Poor diversity**: Increase `diverse_penalty`
4. **Poor quality**: Decrease `diverse_penalty`

### Debug Options
- Set `DEBUG_MODE = True` in config to see generation details
- Monitor output diversity in scoring reports
- Check beam search vs diverse beam search performance comparisons

## Current Model Configurations

| Model | Enabled | Groups | Penalty | Reasoning |
|-------|---------|--------|---------|-----------|
| codet5-large | False | 2 | 0.5 | Single beam baseline |
| lt5-arc | True | 2 | 0.8 | High diversity for this model |
| codet5-small | False | 2 | 0.5 | Single beam (num_beams=1) |
| arc-lt5-large | True | 2 | 0.6 | Moderate diversity |
| local-dummy-model | False | 2 | 0.5 | Testing only |

## References

- Vijayakumar et al. "Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models" (2016)
- Original Lua implementation provided as reference
- [Hugging Face Transformers documentation on beam search](https://huggingface.co/docs/transformers/generation_strategies)
```