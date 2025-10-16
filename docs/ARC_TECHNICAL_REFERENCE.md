# ARC Technical Reference - Data Formats & Evaluation

## 🎯 ARC-AGI-2 Dataset Overview

### Dataset Characteristics
- **Format**: Same structure as ARC-AGI-1 with improved task design
- **Improvements**: Removed brute-force susceptible tasks, better difficulty calibration
- **Size**: Undisclosed (competition security)
- **Challenge**: Novel reasoning capabilities over pattern memorization

## 📊 Data Structure Specification

### Task Structure
```json
{
  "task_id": {
    "train": [
      {
        "input": [[int, int, ...], [int, int, ...], ...],
        "output": [[int, int, ...], [int, int, ...], ...]
      },
      // Multiple training examples (typically 1-4)
    ],
    "test": [
      {
        "input": [[int, int, ...], [int, int, ...], ...]
        // No output provided - this is what we predict
      },
      {
        "input": [[int, int, ...], [int, int, ...], ...]
        // IMPORTANT: Can have multiple test cases per task (typically 1-2, sometimes more)
      }
    ]
  }
}
```

### Grid Constraints

#### Original ARC Specifications
- **Dimensions**: 1×1 to 30×30 grids
- **Symbols**: Integers 0-9 (10 possible colors)
- **Structure**: Rectangular grids (all rows same length)

#### Evaluator Acceptance (Broader)
- **Dimensions**: Up to 50×50 grids accepted
- **Symbols**: Integers 0-9 accepted

### Example Task (Single Test Case)
```json
{
  "00d62c1b": {
    "train": [
      {
        "input": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        "output": [[1, 1, 1], [1, 0, 1], [1, 1, 1]]
      },
      {
        "input": [[0, 0], [0, 2]],
        "output": [[2, 2], [2, 0]]
      }
    ],
    "test": [
      {
        "input": [[0, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
      }
    ]
  }
}
```

### Example Task (Multiple Test Cases)
```json
{
  "025d127b": {
    "train": [
      {
        "input": [[1, 2], [3, 4]],
        "output": [[4, 3], [2, 1]]
      }
    ],
    "test": [
      {
        "input": [[5, 6], [7, 8]]
      },
      {
        "input": [[9, 1], [2, 3]]
      }
    ]
  }
}
```

## 🎯 Submission Format

### Required Structure
```json
{
  "challenge_id": [
    {
      "attempt_1": [[int, int, ...], [int, int, ...], ...],
      "attempt_2": [[int, int, ...], [int, int, ...], ...]
    },
    {
      "attempt_1": [[int, int, ...], [int, int, ...], ...],
      "attempt_2": [[int, int, ...], [int, int, ...], ...]
    }
    // IMPORTANT: One object per test case in the challenge
    // If task has 2 test cases, submission needs 2 objects
  ]
}
```

### Submission Rules
- **Attempts**: Exactly 2 attempts per test case
- **Format**: Lists of lists of integers
- **Validation**: Must be valid grids (rectangular, proper symbols)
- **Fallback**: Invalid grids default to `[[0]]`

### Example Submission (Single Test Case Per Task)
```json
{
  "00d62c1b": [
    {
      "attempt_1": [[3, 3, 3, 3], [3, 0, 3, 3], [3, 3, 3, 3], [3, 3, 3, 3]],
      "attempt_2": [[3, 3, 3, 3], [3, 1, 3, 3], [3, 3, 3, 3], [3, 3, 3, 3]]
    }
  ],
  "025d127b": [
    {
      "attempt_1": [[8, 7], [6, 5]],
      "attempt_2": [[7, 8], [5, 6]]
    }
  ]
}
```

### Example Submission (Multiple Test Cases)
```json
{
  "025d127b": [
    {
      "attempt_1": [[8, 7], [6, 5]],
      "attempt_2": [[7, 8], [5, 6]]
    },
    {
      "attempt_1": [[3, 2], [1, 9]],
      "attempt_2": [[2, 3], [9, 1]]
    }
  ]
}
```

### Key Points About Multiple Test Cases
- **Task Processing**: Our solution processes each test case independently
- **Task Keys**: Generated as `challenge_id_test_index` (e.g., `025d127b_0`, `025d127b_1`)
- **Submission Assembly**: `make_submission()` groups predictions by challenge ID
- **Ordering**: Test cases must be in same order as original task data

## 🔍 Grid Processing Functions

### Core Grid Operations
```python
# Grid validation
def is_grid(grid: List[List[int]]) -> bool:
    """Validates ARC grid format and constraints"""

# Grid conversion
def grid_to_string(grid: List[List[int]]) -> str:
    """Converts grid to space-separated string format"""

# String to grid
def output_to_grid(output: str) -> List[List[int]]:
    """Converts model output string back to grid format"""

# Grid properties
def shape(grid: List[List[int]]) -> Tuple[int, int]:
    """Returns (height, width) of grid"""
```

### Model Input/Output Format

#### Prompt Generation
```python
def makeprompt(task: Dict) -> str:
    """
    Generates model input prompt from task
    Format: 'solve: train input1 <grid> output1 <size> <symbols> <grid>. test tinput1 <grid> toutput1 '
    """
```

#### Example Prompt
```
solve: train input1 000 010 000 output1 11 3 3 10 111 101 111. input2 00 02 output2 5 2 2 20 22 20. test tinput1 0000 0300 0000 0000 toutput1 
```

#### Output Parsing
```python
def output_to_string(output: str) -> str:
    """Extract grid string from model output after 'toutput1'"""

def output_prefix(grid: List[List[int]]) -> str:
    """Generate size and symbol prefix: '<total_size> <height> <width> <unique symbols in order they are encountered> '"""
```

## 🔄 Geometric Transformations

### Available Transformations
```python
GEOM_FUNCTIONS = {
    'identity': identity,    # No change
    'rot90': rot90,         # 90° clockwise rotation
    'rot180': rot180,       # 180° rotation
    'rot270': rot270,       # 270° clockwise rotation
    'hmirror': hmirror,     # Horizontal mirror (flip vertically)
    'vmirror': vmirror,     # Vertical mirror (flip horizontally)
    'dmirror': dmirror,     # Diagonal mirror (transpose)
    'cmirror': cmirror,     # Counter-diagonal mirror
}
```

### Transformation Pairs
Each encoding transformation has a corresponding decoding transformation:
- `rot90` ↔ `rot270`
- `rot180` ↔ `rot180` 
- `hmirror` ↔ `hmirror`
- `vmirror` ↔ `vmirror`
- `dmirror` ↔ `dmirror`
- `cmirror` ↔ `cmirror`

### Color Transformations
- **Permutations**: Random symbol remapping (0→3, 1→7, etc.)
- **Reversible**: Inverse mapping stored for decoding

## 📈 Evaluation Metrics

### Competition Scoring
- **Metric**: Accuracy (exact match)
- **Granularity**: Per-task % accuracy (if 1 out of 2 test cases correct, 50% for that task)
- **Threshold**: 85% accuracy for Grand Prize
- **Evaluation**: Private dataset only visible at competition end

### Our Internal Metrics
- **Confidence Scoring**: Vote aggregation across augmentations
- **Z-score Filtering**: Statistical significance of top predictions
- **Consensus Thresholds**: Minimum votes for high-confidence filtering

## 🧠 Reasoning Strategy

### Test-Time Training/Test-Time Fine Tuning (TTT/TTFT)
- **Objective**: Adapt model to task-specific patterns
- **Method**: Leave-one-out training on augmented examples
- **Data**: Generated from task's training examples

### Augmentation Strategy - Augment, Inference, Reverse augmentation, Vote (AIRV)
- **Geometric**: 8-fold augmentation via transformations
- **Color**: Symbol permutation for color-invariant reasoning
- **Order**: Training example permutation for robustness
- **Decoding**: Reverse all transformations for final prediction
- **Logits Constraints (optional)**: Enabling `graph_decode` applies a generation-time graph that filters invalid header/row token sequences before they are decoded to grids. The graph consumes the header tokens to infer expected grid shape (total cells, height, width) and restricts subsequent logits so beams cannot emit contradictory row lengths or out-of-palette symbols. A configuration block under `inference.graph_decode` (per model) toggles the behaviour and controls whether header consistency is enforced.

#### Graph-Constrained Generation Details
- **State Machine**: `src/modules/decode_graph.py` implements a streaming finite-state machine that walks through the ARC header (`total height width palette`) and row body. Each call updates the state with the decoded text so far and derives the set of allowed next characters.
- **Logits Processor**: `GraphConstrainedLogitsProcessor` (attached when `graph_decode.enabled=true`) decodes each beam prefix using the tokenizer, advances the graph state, and masks logits that would lead to an impossible character. If a beam violates the constraints it is forced to terminate via EOS.
- **Fallback Behaviour**: When the config flag is off, generation follows the previous search behaviour. The processor only affects inference-time decoding and leaves prompts, post-processing, and TTT data untouched.

### Ensemble Approach
- **Multi-Model**: Different architectures (LT5, CodeT5)
- **Self-Ensemble**: Multiple runs per model
- **Augmentation Ensemble**: Multiple transformed versions per task
- **Vote Aggregation**: Consensus across all predictions

### Confidence-Based Task Filtering in Ensemble Processing

The solution employs a confidence-based filtering mechanism to optimize resource usage during ensemble and self-ensemble runs. Instead of processing every task with every configured model and run, this filter progressively removes tasks from the active processing list as sufficient confidence in their solution is achieved.

**Progressive Filtering:**

The core idea is that filtering is not a single, final step. Instead, it's applied **after each individual model execution cycle** (which includes a model's own self-ensemble runs if configured).

1.  **Aggregated Predictions:** The system maintains a global collection of predictions for each task, accumulated from all models and runs processed so far.
2.  **Filter Invocation:** After a model (or one of its self-ensemble iterations) completes its predictions, the `apply_confidence_filter` function is called.
3.  **Input to Filter:** This function receives:
    *   The current `aggregated_predictions` (containing all votes from all prior processing).
    *   The list of `active_task_keys` (tasks still considered unsolved).
    *   The specific filter settings for the model that just ran.
4.  **Output of Filter:** The function returns an updated list of `active_task_keys`. Tasks for which high confidence is now met are removed from this list.
5.  **Reduced Workload:** Subsequent models or ensemble runs will only process tasks remaining in the updated `active_task_keys` list, saving computation or increasing computation on more difficult items (depending on the settings).

**Filtering Logic (`confidence_filter.py`):**

The decision to filter out a task (i.e., consider it confidently solved) is based on the distribution of votes for its various predictions in the `aggregated_predictions`:

1.  **Vote Counting:** For a given task, the filter first counts the occurrences of each unique, valid prediction grid. Fallback or invalid predictions are ignored.
2.  **No Valid Predictions:** If a task has no valid predictions yet, it remains active.
3.  **Filtering Criteria:**
    *   **Case 1: Single Dominant Prediction:** If there's only one unique valid prediction for a task, and its vote count meets or exceeds a minimum threshold (`min_votes_for_single_pred_filter`), the task is filtered. This indicates a strong consensus on a single answer.
    *   **Case 2: Multiple Predictions:** If there are multiple unique valid predictions:
        *   **Z-Score Test:** The Z-score of the top-voted prediction relative to the mean of all vote counts is calculated. If this Z-score exceeds a threshold (`z_score_filtering_threshold`), the top prediction is considered significantly dominant, and the task is filtered. This helps identify a clear winner even if other, less popular predictions exist.
        *   **Ambiguous Strong Agreement:** If the Z-score test doesn't pass, the filter checks for a specific ambiguous scenario: if the top two predictions have *identical* vote counts, and this count meets or exceeds `min_votes_for_ambiguous_filter`, the task is filtered. This applies if there are exactly two unique predictions, or if there are three or more but the top two are tied and clearly more popular than the third. This handles cases where the model is confidently narrowed down to two possibilities.

**Configuration:**

The thresholds for the filtering logic are configurable:

*   **Global Defaults (`config.py`):**
    *   `Z_SCORE_THRESHOLD`: Default Z-score for the dominance test.
    *   `MIN_VOTES_SINGLE_PRED`: Default minimum votes for the single dominant prediction case.
    *   `MIN_VOTES_AMBIGUOUS`: Default minimum votes for the ambiguous strong agreement case.
*   **Per-Model Overrides (`MODEL_SETTINGS` in `config.py`):**
    Each model defined in `MODEL_SETTINGS` can have its own set of these thresholds:
    *   `z_score_filtering_threshold`
    *   `min_votes_for_single_pred_filter`
    *   `min_votes_for_ambiguous_filter`

    This allows, for example, a generally weaker model to require a stronger consensus (higher thresholds) before its predictions contribute to filtering a task, or a very strong model to filter tasks more aggressively (lower thresholds). When `apply_confidence_filter` is called, it uses the specific settings of the model that just completed its run.

This progressive, configurable filtering mechanism is crucial for managing the computational budget, especially with multiple models and extensive self-ensembling, by focusing resources on tasks that remain challenging.

## 🔧 Technical Implementation

### Model Architecture Requirements
- **Type**: Sequence-to-sequence (T5-style)
- **Input**: Text prompt format
- **Output**: Text grid representation
- **Tokenization**: Standard T5 tokenizer
- **Generation**: Diverse beam search, standard beam search, or sampling

### Computational Constraints
- **Kaggle Limits**: ~$50 compute budget per submission
- **Hardware**: L4×4 GPU configuration
- **Memory**: Limited by Kaggle environment
- **Time**: Session timeout constraints

### Efficiency Optimizations
- **Dynamic Batching**: Token-based batch size optimization
- **Gradient Checkpointing**: Memory vs compute tradeoff
- **Mixed Precision**: BF16/FP16 for faster training/inference
- **Early Stopping**: Confidence-based filtering

## 🚨 Error Handling

### Invalid Grid Handling
- **Detection**: Comprehensive validation functions
- **Fallback**: Default to `[[0]]` for invalid outputs
- **Logging**: Record invalid cases for debugging
- **Robustness**: Multiple parsing attempts

### Model Failure Recovery
- **Timeouts**: Signal handlers for stuck processes
- **Memory**: GPU memory cleanup between runs
- **Fallbacks**: Multiple execution methods in notebook
- **Emergency**: Minimal submission creation if all fails

## 📊 Data Flow Pipeline

### Training Data Flow - TTT - Test-Time Training
```
Original Task → Augmentation → Leave-One-Out → TTT Dataset → Fine-tuning
```

### Inference Data Flow - AIRV - Augmentation, Inference, Reverse Augmentation, Vote
```
Original Task → Augmentation → Model Inference → Decoding (Reverse Augmentation) → Vote Aggregation → Submission
```

### Quality Control
- **Validation**: Grid format checks at each stage
- **Logging**: Comprehensive progress tracking
- **Fallbacks**: Default handling for edge cases
- **Verification**: Submission format validation

This technical reference provides the essential details for understanding ARC's data formats, evaluation system, and our solution's approach to the challenge.
