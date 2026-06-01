# Technical Specification: Ensembling Qwen 4B and CodeT5 Large for ARC-AGI TTT

This document compiles the comprehensive architectural, data formatting, ensembling, and multiprocessing specifications to combine the causal **Qwen 4B** model and the seq2seq **CodeT5 Large** model on Kaggle's 4x NVIDIA L4 GPUs. It is structured to serve as an exact, complete instruction set for an AI model to construct a drop-in replacement notebook/script.

---

## 1. Top-Level Configurations & Ensembling Parameters

To allow easy tuning, a unified configuration block must be defined at the top of the notebook:

```python
# ==============================================================================
# 0. GLOBAL HARDWARE, TIMEOUT & DATA CONFIGURATION
# ==============================================================================
NUM_GPUS = 4                                                 # 4x Kaggle NVIDIA L4 GPUs
TOTAL_RUN_SECONDS = 12 * 3600                                # Kaggle max time budget (12 hrs or 9 hrs standard)
TIMEOUT_SAFETY_SECONDS = 10 * 60                             # 10-minute buffer to compile final submission
MIN_SECONDS_TO_START_GROUP = 120                             # Minimum time required to start a new TTT group
OMP_NUM_THREADS = 6                                          # OpenMP threads per process

# Dataset and Model References
COMPETITION_DIR = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
TEST_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_test_challenges.json"
EVALUATION_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_challenges.json"
EVALUATION_SOLUTIONS_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_solutions.json"

QWEN_MODEL_PATH = "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1"
CODET5_MODEL_PATH = "/kaggle/input/codet5-large"            # Salesforce/codet5-large referenced on Kaggle

OUTPUT_DIR = "/kaggle/inference_outputs"
SUBMISSION_PATH = "submission.json"

# ==============================================================================
# 1. PER-MODEL HYPERPARAMETERS
# ==============================================================================
# Qwen 4B Causal Model settings
QWEN_MAX_SEQ_LENGTH = 8192
QWEN_N_GUESSES = 2
QWEN_MAX_SCORE = None
QWEN_TRAIN_AUG_PERMUTE_N = 16
QWEN_INFERENCE_AUG_PERMUTE_N = 2
QWEN_INFERENCE_PROMPTS_PER_BASE_BATCH = 4
QWEN_KGMON_RESCORING_MODE = "both"
QWEN_SELECTION_ALGORITHM = "score_kgmon"

# CodeT5 Large Seq2Seq Model settings
CODET5_MAX_SEQ_LENGTH = 2048
CODET5_MAX_TARGET_LENGTH = 550
CODET5_N_GUESSES = 2
CODET5_NUM_BEAMS = 2
CODET5_NUM_RETURN_SEQUENCES = 2
CODET5_LEARNING_RATE = 2e-5
CODET5_NUM_TRAIN_EPOCHS = 1
CODET5_TRAIN_AUG_PERMUTE_N = 16
CODET5_INFERENCE_AUG_PERMUTE_N = 2
CODET5_BATCH_SIZE = 1
CODET5_LORA_ENABLED = True
CODET5_LORA_R = 16
CODET5_LORA_ALPHA = 32
CODET5_LORA_DROPOUT = 0.05

# ==============================================================================
# 2. ENSEMBLING & CONSENSUS SYNTHESIS CONFIGURATION
# ==============================================================================
USE_CONSENSUS_SYNTHESIS = True
CONSENSUS_POLICY = "agreement_gate"                          # "agreement_gate" or "fusion_diverse"
CONSENSUS_TOP_K = 4
CONSENSUS_MIN_GROUP_SIZE = 2
CONSENSUS_WEIGHT_MODE = "rank"                              # "rank", "votes", "flat", or "score"
CONSENSUS_EXCLUDE_SYMBOLIC_REJECTED = False                 # Disabled by default (symbolic filtering off)

# Threshold Gates for Ensembling Attempt 2
QWEN_MIN_AGREEMENT = 0.0                                     # Faithful Qwen behavior: allow all Qwen consensus
CODET5_MIN_AGREEMENT = 0.90                                  # Require high agreement for CodeT5 consensus
CODET5_MARGIN = -0.05                                       # Adjustment score relative to Qwen

# Model Weights used in Candidate Quality Fusion
FUSION_QWEN_WEIGHT = 1.0
FUSION_CODET5_WEIGHT = 1.0
FUSION_BOTH_WEIGHT = 0.0
FUSION_DIVERSE_WINDOW = 16
FUSION_DIVERSITY_PENALTY = 0.6
```

---

## 2. CodeT5 Large Architecture & Data Format Specification

Unlike the causal Qwen model, CodeT5 Large is a **seq2seq (encoder-decoder)** model. It relies on a compact representation that differs substantially from causal prompt formats.

### A. Input / Prompt Format
CodeT5 prompts are prefixed with `"solve: train"`, followed by alternating `input{i}` and `output{i}` tags for training examples, followed by `"test tinput1 ... toutput1 "` for the query.

#### Example Prompt:
```text
solve: train input1 000 000 output1 5 2 3 01 000. test tinput1 000 toutput1 
```

### B. Output / Target Format
The target sequence or model output is a compact serialized string starting with a header that specifies total size, height, width, and unique output digits, followed by the flattened grid rows, terminated by a period `.`.

#### Header Format:
`{total_size} {height} {width} {unique_digits} `
* `total_size`: Area of the grid + height - 1 (representing the total length of characters including spaces).
* `height`: Grid height.
* `width`: Grid width.
* `unique_digits`: Compact list of unique numbers present in the output grid.

#### Grid Representation:
Rows are written as contiguous digits without spaces, separated by single spaces.

#### Full Target Example:
For an output grid of size 2x3 containing digits `0` and `1`:
`[[0, 1, 0], [1, 0, 1]]`
* Unique digits: `01`
* Height: `2`, Width: `3`
* Total size: $2 \times 3 + 2 - 1 = 7$
* Serialized string: `7 2 3 01 010 101.`

### C. Custom Symbol Encoding (Letter Mapping)
CodeT5 sometimes utilizes case-insensitive letter tokens `a-j` mapped to digits `0-9` (i.e. `a=0`, `b=1`, ..., `j=9`). 
* **Encoder/Formatter Rule**: When converting lists/grids to prompts, if `SYMBOL_ENCODING["enabled"]` is set to True, map digits `0-9` to `a-j` (e.g. `[[0, 1]]` becomes `ab`).
* **Decoder/Parser Rule**: When decoding model text back to grids, map letters case-insensitively back to digits using a translation table, then parse the compact layout.

---

## 3. Same-Shape Weighted Pixel Consensus Synthesis

The ensembling technique is done as a postprocessor. It does not simply select the highest-scoring candidate (reranking) or perform a simple majority vote. It can **synthesize a new grid** by performing a per-pixel weighted majority across same-shaped candidate grids from both Qwen and CodeT5.

### A. Candidate Selection & Rank Score Normalization
1. All predictions from Qwen and CodeT5 are collected and validated.
2. Predictions are deduped by exact grid content. For each unique grid candidate, its vote count and best model score are tracked.
3. For each model, candidates are ranked based on their model-specific selection scores (or vote counts and first-seen order as fallbacks).
4. A normalized `rank_score` (between $0.0$ and $1.0$) is calculated for Qwen and CodeT5 separately:
   $$\text{rank\_score} = 1.0 - \frac{i}{\text{denom}}$$
   where $i$ is the sorted index of the candidate (best is $0$) and $\text{denom} = \max(1, N - 1)$.
5. Candidates from both pools are assigned `q_rank_score` and `c_rank_score`.

### B. Same-Shape Pixel Voting Mechanics
1. Candidates are grouped by their predicted output shape `(height, width)`.
2. For each shape group, the top $K$ (e.g., `top_k = 4`) candidates are selected.
3. For each cell $(r, c)$ in the grid, a weighted majority vote determines the color:
   $$\text{Weight}(c) = \begin{cases} 
      1.0 & \text{mode = flat} \\
      \text{votes}(c) & \text{mode = votes} \\
      \max(0.01, \text{rank\_score} + 0.01) & \text{mode = score} \\
      e^{3.0 \times \text{rank\_score}} & \text{mode = rank (default)}
   \end{cases}$$
4. The winning pixel color is chosen, and its cell agreement score is calculated as $\frac{\text{winning\_weight}}{\text{total\_weight}}$.
5. The global **Grid Agreement** is the average cell agreement across all pixels.

### C. Attempt Ordering and Gating
* **`attempt_1`**: The top-ranked Qwen prediction (`slot1 = qwen_ranked[0]`) is preserved to prevent consensus from degrading highly confident Qwen guesses.
* **`attempt_2`**: The top-voted same-shape consensus grid from either Qwen or CodeT5.
  * If Qwen consensus is available and its agreement meets `qwen_min_agreement`, it is eligible.
  * If CodeT5 consensus is available and its agreement meets `codet5_min_agreement`, it is eligible (with `codet5_margin` adjustment).
  * The highest-scoring eligible consensus grid is placed in `attempt_2`.
  * If no consensus meets the threshold, the pipeline falls back to the next best individual model guesses.

---

## 4. Multi-GPU Multiprocessing Execution Layout

Kaggle submissions are strictly sandboxed. The script must execute across 4x L4 GPUs by spawning parallel workers:

```mermaid
graph TD
    A[run_all.py Orchestrator] --> B[mp.spawn Qwen Worker 0..3]
    B --> C[GPU 0..3: Qwen TTT & Inference]
    C --> D[Save Qwen pickles to /qwen/]
    A --> E[mp.spawn CodeT5 Worker 0..3]
    E --> F[GPU 0..3: CodeT5 TTT & Inference]
    F --> G[Save CodeT5 pickles to /codet5/]
    A --> H[finally: make_submission.py]
    D --> H
    G --> H
    H --> I[Consensus synthesis & ensembling]
    I --> J[submission.json]
```

---

## 5. Robust Timeout Safety Protocol

The submission must respect time limits and fail gracefully without wasting completed GPU computation.
1. **Global Time Calculation**:
   $$\text{cutoff\_time} = \text{start\_time} + \text{TOTAL\_RUN\_SECONDS} - \text{TIMEOUT\_SAFETY\_SECONDS}$$
2. **Training Interruption**: A custom `TimeoutCallback` is registered with the trainers. During fine-tuning (TTT), the step start checks the current time. If it exceeds `cutoff_time`, `control.should_training_stop = True` is set, ending TTT immediately and proceeding to inference.
3. **Inference Guard**: The batch-decoding loops check the timeout constraint. If time is exhausted, the loop breaks gracefully.
4. **Ensemble Finalizer**: In the orchestrator, the worker processes are executed inside a `try: ... finally:` block. When worker execution is stopped (by successful completion, OOM, or timeout), the `finally:` block immediately triggers `make_submission()`. This loads all partially completed pickle files in the `/qwen/` and `/codet5/` directories, runs the ensembler on them, and writes a valid `submission.json`.

---

## 6. Jupytext Percent Script Implementation

The next file, [arc_ensemble_codet5_qwen.py](file:///home/jcole75/arc2026/arc_ensemble_codet5_qwen.py), represents the complete drop-in python script implementation satisfying these technical specs. It is formatted with `# %%` cell markers for direct script/notebook dual mode.
