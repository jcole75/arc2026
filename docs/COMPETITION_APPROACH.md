# ARC Prize 2026 Competition Approach

This document is a high-level technical summary of the solution approach. It is
intended to be useful for final competition documentation, reproducibility notes,
and post-competition explanation if the solution finishes near the top.

## Executive Summary

The system is an augmentation-heavy test-time adaptation pipeline for ARC tasks.
It combines task-preserving grid transformations, notebook-style prompt formats,
Qwen/Codet5 model families, optional test-time training, and multi-candidate
selection. The current best NVARC path uses a Qwen grid model with notebook-style
augmentations and a KGmon-inspired candidate reranker. Recent work added a fast
rerank mode that reuses inference-stage generation scores instead of doing a
second full scoring pass over every candidate.

The main design principle is to convert each ARC task into many semantically
equivalent views, solve each view independently, invert each prediction back to
the original task coordinates, and select the most reliable final grids by
agreement and model likelihood.

## Pipeline Overview

1. Data loading reads the Kaggle ARC challenge JSON and expands multi-test-item
   tasks into task keys that can be processed independently.
2. Augmentation creates transformed views of each task using rotations,
   transposes, color permutations, and train-example permutations.
3. Test-time training optionally adapts the model on synthetic prompt/answer
   pairs generated from the task's training examples.
4. Inference generates candidate output grids for each augmented view.
5. Decoding inverts each augmentation back to the original task frame.
6. Candidate aggregation groups identical decoded grids across views.
7. Selection ranks candidate grids by votes, generation likelihood, and optional
   KGmon-style augmented scoring.
8. The final submission writer emits up to two guesses per test item.

## Model Families

### Qwen NVARC Grid Model

The primary high-accuracy path is based on `qwen3_4b_grids15_sft139`. It uses a
compact notebook-style grid vocabulary:

- Digits `0` through `9` represent ARC colors.
- Newlines represent rows.
- Chat markers delimit user and assistant turns.
- The end token terminates each grid answer.

This model is used in two runtime pathways:

- Notebook-faithful runner: closer to the original NVARC notebook execution
  path, with optional vLLM global inference.
- Internal pipeline: shared repository inference worker with Unsloth/HF model
  loading, augmentation registry, and integrated reranking.

### CodeT5 Models

CodeT5 configurations remain available as an alternate seq2seq path. They use
the common repository data-generation, augmentation, and selection stack. The
fast KGmon rerank setting was also exposed through CodeT5 model config modules
so notebook-style NVARC rerank experiments can be compared consistently.

## Augmentation Strategy

The solution relies heavily on augmentation rather than single-prompt solving.
The important augmentation families are:

- Spatial transforms: rotations and transposes.
- Color permutations: relabel color IDs while preserving structure.
- Train ordering: reorder demonstrations to reduce prompt-order dependence.
- Notebook-style AIRV: use eight canonical base views per task, then optionally
  repeat with additional stochastic permutations.

Every augmented inference item carries decoder metadata. After generation, the
decoded candidate is inverted back to the base task coordinate system before
voting or scoring.

## Test-Time Training

The TTT stage uses each task's training examples as a tiny task-specific
fine-tuning set. For notebook-style NVARC runs, the dataset size is derived from
the number of valid train examples, the eight base views, and the configured
augmentation count. This is why `TEST_MODE_TTT_ITEMS` may be ignored for
notebook-style NVARC runs: the notebook-compatible count is intentionally
deterministic.

Key controls:

- `GLOBAL_TTT_ENABLED`: master TTT toggle.
- `GLOBAL_TTT_SAMPLES`: full-run TTT sample budget.
- `NVARC_TRAIN_AUGS`: notebook-style train augmentation multiplier.
- `NVARC_TRAIN_BATCH_SIZE`: per-device train batch size.
- `NVARC_GRADIENT_ACCUMULATION_STEPS`: effective batch-size control.
- `NVARC_LORA_R` and `NVARC_LORA_ALPHA`: LoRA adapter capacity.

TTT is expensive and can dominate runtime. For decode and rerank sweeps it is
often disabled so generation and scoring changes can be isolated.

## Inference and Candidate Selection

The solution supports several inference modes:

- Standard generation: regular model generation with beams or sampling.
- Notebook DFS: grid-vocabulary constrained generation for NVARC-style output.
- vLLM notebook runner: high-throughput global inference for Kaggle GPU runs.

After decoding, candidate grids are grouped by exact grid content. The selection
score combines:

- Number of supporting augmented views.
- Generation likelihood or beam score.
- Optional KGmon augmented score over transformed scoring tasks.

The final output keeps the top configured number of guesses, normally two.

## KGmon Reranking

KGmon reranking evaluates a proposed solution grid by inserting it as the test
output in transformed versions of the task and measuring model likelihood. The
legacy/full version is useful but slow because it requires additional model
forward passes after generation.

The new fast mode reuses generation-stage negative log-likelihoods as the
candidate `score_aug` signal. This avoids reloading/scoring the model after
candidate generation and gives a much cheaper approximation to the full KGmon
score.

Primary setting:

```text
NVARC_NOTEBOOK_RERANK_SCORE_MODE=generation
```

Supported aliases include `fast`, `beam`, `observed`, and `reuse_generation`.
The legacy behavior remains available with:

```text
NVARC_NOTEBOOK_RERANK_SCORE_MODE=full
```

## Fast Internal Rerank Changes

The internal Unsloth/HF path had two bottlenecks:

1. Token probing tried to encode space-prefixed digits such as `" 0"`. The
   local WordLevel tokenizer has no `[UNK]`, so that probe raised an exception
   before any valid candidate generation occurred.
2. The recursive Python DFS explored many long valid-looking prefixes for large
   grids, making generation too slow.

The updated internal path now:

- Treats unsupported token probes as missing tokens instead of fatal errors.
- Tracks grid-prefix state so invalid ARC grid prefixes are pruned early.
- Filters invalid candidates before reranking.
- Estimates per-task output token budgets from transformed task shapes.
- Groups prompts by both prompt length and token budget.
- Uses constrained greedy generation for causal Unsloth models, avoiding the
  `reorder_cache` incompatibility hit by HF beam search with Unsloth KV cache.
- Reuses generation scores when `NVARC_NOTEBOOK_RERANK_SCORE_MODE=generation`.

Measured on `task_82` with one notebook eval augmentation:

| Mode | Eval batch | Duration | Top-2 pixel accuracy |
| ---- | ---------- | -------- | -------------------- |
| Full KGmon | 4 | 162.7s | 0.8833 |
| Generation-score KGmon | 4 | 79.4s | 0.9000 |
| Generation-score KGmon | 8 | 60.2s | 0.9000 |

The best measured end-to-end speedup on this sample was about 2.7x.

## Kaggle Deployment Strategy

The Kaggle notebook mounts the private solution-code dataset, copies code into
the working directory, configures environment variables, installs the offline
runtime stack from the wheelhouse dataset, and runs `src.main.main()`.

Important deployment controls:

```text
MODEL_CONFIG_MODULES=nvarc_qwen3_4b
NVARC_MODEL_PATH=<mounted qwen3_4b_grids15_sft139 path>
NVARC_USE_NOTEBOOK_AUG_COUNTS=true
NVARC_NOTEBOOK_RERANK_ENABLED=true
NVARC_NOTEBOOK_RERANK_SCORE_MODE=generation
NVARC_NOTEBOOK_SELECTION_ALGORITHM=score_kgmon
NVARC_NOTEBOOK_RERANK_CANDIDATES=4
```

For the vLLM notebook-faithful path:

```text
NVARC_USE_NOTEBOOK_RUNNER=true
NVARC_GLOBAL_INFERENCE_BACKEND=vllm
NVARC_EVAL_BATCH_SIZE=32
NVARC_NOTEBOOK_RERANK_SCORE_BATCH_SIZE=16
NVARC_VLLM_TENSOR_PARALLEL_SIZE=4
NVARC_VLLM_GPU_MEMORY_UTILIZATION=0.92
```

The current Kaggle notebook is configured for the L4x4 competition runtime via
the `nvidiaL4` accelerator hint and 4-way vLLM tensor parallelism. Its pushed
metadata must include `jcole75/arc2026-nvarc-wheelhouse` and
`jcole75/arc2026-nvarc-wheelhouse-overlay`; otherwise the offline vLLM/Unsloth
install step will fall back or fail under internet-disabled competition runs.

For the internal Unsloth path:

```text
NVARC_USE_NOTEBOOK_RUNNER=false
NVARC_GENERATION_MODE=nvarc_notebook_dfs
NVARC_EVAL_BATCH_SIZE=8
```

The internal path is useful for validating the fast score mode without the
notebook-runner/vLLM dispatch layer. The notebook-faithful path remains the
preferred Kaggle production shape when vLLM is stable on the available GPUs.

## Validation and Monitoring

Local validation uses:

- `python3 -m py_compile` on edited modules and scripts.
- Focused pytest subsets for import and inference utility regressions.
- Test-mode runs with explicit task IDs for reproducible timings.
- GPU process checks before and after sweeps.
- JSON/HTML reports under `test_reports/`.

For long sweeps, runs should be launched in `tmux` or through a queue script
with explicit logs under `logs/`. Use `GLOBAL_TTT_ENABLED=false` for pure
decode/rerank sweeps unless the experiment is specifically testing TTT.

## Known Risks

- Large-grid tasks can still be expensive because constrained generation must
  emit hundreds of output tokens.
- vLLM initialization can fail after prior GPU-heavy runs if resources are not
  fully released. Check for stale Python/vLLM processes and GPU memory before
  launching a new sweep.
- Full KGmon scoring is much slower than generation-score reranking and should
  be reserved for focused comparisons or when the extra score quality justifies
  the cost.
- Notebook-style augmentation counts intentionally override generic
  `TEST_MODE_TTT_ITEMS` and `TEST_MODE_INFERENCE_ITEMS`.

## Reproducibility Notes

The key fast-rerank comparison runs were:

- `test_reports/kgmon_internal_task82_iter1_report_20260424_082425.json`
- `test_reports/kgmon_internal_task82_generation_iter2_report_20260424_083516.json`
- `test_reports/kgmon_internal_task82_generation_iter3_report_20260424_083659.json`

The corresponding logs are:

- `logs/kgmon_internal_task82_iter1_20260424_082425.log`
- `logs/kgmon_internal_task82_generation_iter2_20260424_083516.log`
- `logs/kgmon_internal_task82_generation_iter3_20260424_083659.log`
