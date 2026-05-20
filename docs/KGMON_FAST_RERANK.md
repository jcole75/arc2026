# KGmon Fast Rerank Notes

This document describes the fast KGmon rerank implementation, the settings that
control it, and the current validation results.

## Problem

The original KGmon-style selection path scored each candidate by constructing
augmented scoring tasks and running additional model forward passes. That gives
useful signal, but it is slow and can require a second model load or a second
expensive scoring phase after generation.

The goal of the fast mode is to integrate reranking more closely with inference
by reusing generation-stage scores.

## Setting

Primary environment variable:

```text
NVARC_NOTEBOOK_RERANK_SCORE_MODE=generation
```

Accepted fast aliases:

```text
generation
generated
reuse_generation
reuse_inference
observed
beam
fast
```

Legacy/full scoring remains:

```text
NVARC_NOTEBOOK_RERANK_SCORE_MODE=full
```

Disable augmented rerank scores:

```text
NVARC_NOTEBOOK_RERANK_SCORE_MODE=none
```

The setting is honored in both the notebook-runner/vLLM path and the internal
inference-worker path.

## Related Settings

```text
NVARC_NOTEBOOK_RERANK_ENABLED=true
NVARC_NOTEBOOK_SELECTION_ALGORITHM=score_kgmon
NVARC_NOTEBOOK_RERANK_CANDIDATES=4
NVARC_USE_NOTEBOOK_AUG_COUNTS=true
```

Internal Unsloth path:

```text
NVARC_USE_NOTEBOOK_RUNNER=false
NVARC_GENERATION_MODE=nvarc_notebook_dfs
NVARC_EVAL_BATCH_SIZE=8
```

Notebook-faithful vLLM path:

```text
NVARC_USE_NOTEBOOK_RUNNER=true
NVARC_GLOBAL_INFERENCE_BACKEND=vllm
NVARC_EVAL_BATCH_SIZE=32
NVARC_NOTEBOOK_RERANK_SCORE_BATCH_SIZE=16
NVARC_VLLM_TENSOR_PARALLEL_SIZE=4
NVARC_VLLM_GPU_MEMORY_UTILIZATION=0.92
```

Kaggle production export now targets the L4x4 runtime. The kernel push should
use the `nvidiaL4` accelerator hint and attach both NVARC wheelhouse datasets:
`jcole75/arc2026-nvarc-wheelhouse` and
`jcole75/arc2026-nvarc-wheelhouse-overlay`.

## Implementation Summary

### Shared behavior

Fast mode normalizes `NVARC_NOTEBOOK_RERANK_SCORE_MODE` and uses generation
negative log-likelihood or beam score as the candidate `score_aug` value for
`score_kgmon`. Full mode still calls the augmented scoring routine.

### Internal Unsloth/HF path

The internal path now has additional safeguards:

- Token probing catches tokenizer encode exceptions. This fixes WordLevel
  tokenizers that raise on unsupported probes such as `" 0"`.
- Candidate parsing filters invalid decoded grids before ranking.
- Grid-prefix state tracking prevents invalid prefixes such as empty first rows,
  over-wide rows, and non-rectangular row transitions.
- Per-task output token caps are estimated from train/test grid shapes.
- Prompt batches are grouped by prompt length and output-token budget.
- Causal Qwen generation uses constrained greedy generation instead of HF beam
  search, because Unsloth's tuple-style KV cache does not implement the beam
  `reorder_cache` API in this runtime.

### Notebook-runner/vLLM path

The notebook runner accepts the same score-mode setting and can skip the extra
HF/Unsloth scoring reload when generation scores are sufficient. This avoids
duplicating work after vLLM generation.

## Grid Search

Internal decode comparison:

```bash
GLOBAL_TTT_ENABLED=false CUDA_VISIBLE_DEVICES=0 \
.venv/bin/python3 scripts/nvarc_qwen_decode_grid_search.py \
  --decode-modes dfs_rerank \
  --rerank-score-modes full,generation \
  --num-tasks 3 \
  --ttt-items 0 \
  --inference-items 48 \
  --train-augs 1 \
  --eval-augs 1 \
  --group-sizes all \
  --max-seq-length 4096
```

Focused generation-score run:

```bash
GLOBAL_TTT_ENABLED=false CUDA_VISIBLE_DEVICES=0 NVARC_EVAL_BATCH_SIZE=8 \
.venv/bin/python3 scripts/nvarc_qwen_decode_grid_search.py \
  --decode-modes dfs_rerank \
  --rerank-score-modes generation \
  --task-ids task_82 \
  --num-tasks 1 \
  --ttt-items 0 \
  --inference-items 16 \
  --train-augs 1 \
  --eval-augs 1 \
  --group-sizes all \
  --max-seq-length 4096
```

Notebook/vLLM comparison:

```bash
GLOBAL_TTT_ENABLED=false CUDA_VISIBLE_DEVICES=0 \
.venv/bin/python3 scripts/nvarc_qwen_notebook_vllm_grid_search.py \
  --modes nvarc_rerank \
  --rerank-score-modes full,generation \
  --num-tasks 3 \
  --ttt-items 0 \
  --inference-items 48 \
  --train-augs 1 \
  --eval-augs 1 \
  --group-sizes all \
  --max-seq-length 4096 \
  --rerank-score-batch-size 8
```

## Measured Results

Focused `task_82` runs:

| Run | Mode | Eval batch | Duration | Inference time | Top-2 pixel |
| --- | ---- | ---------- | -------- | -------------- | ----------- |
| Iter 1 | full | 4 | 162.7s | about 57.7s | 0.8833 |
| Iter 2 | generation | 4 | 79.4s | 35.6s | 0.9000 |
| Iter 3 | generation | 8 | 60.2s | 18.9s | 0.9000 |

The current best measured focused speedup is about 2.7x end-to-end versus full
KGmon scoring.

## Known Limitations

- Generation-score reranking is an approximation to full KGmon. It is much
  faster, but it does not evaluate the candidate under additional transformed
  scoring tasks.
- Very large grids remain expensive because valid output requires hundreds of
  generated tokens.
- HF beam search is not used for the internal Unsloth path due to the KV-cache
  reorder incompatibility. Diversity comes from the existing augmented views.
- vLLM engine initialization should be run from a clean GPU state. If a prior
  run failed, check for stale processes before launching another vLLM sweep.
