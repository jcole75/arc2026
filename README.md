# ARC Prize 2026 Solution

**Author:** Jack Cole

**Presentation:** [Mizzou ARC Prize 2025 Workshop - ARC Prize 2025 Solution Presentation](docs/presentations/DeepLearning_for_ARC_Presentation.pptx)

**Video:** [Mizzou ARC Prize 2025 Workshop - Presentation Video](https://umsystem.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=8a960555-ee05-4e34-9c84-b37e015fda92&start=1473.457645)

**Paper:** [Don't throw the baby out with the bathwater: How and why deep learning for ARC](https://arxiv.org/abs/2506.14276)  

Shared ARC Prize 2026 (ARC-AGI-2) working repository. This repo contains the solution code and research tooling used to iterate on the competition entry.

## Team consolidation (19 October 2026)

Mark's team and Jack's team merged on 19 October. Mark selected this repository as
the shared base on 20 October. This branch prepares the combined source for review:
Jack's scoring pipeline remains at the root, the Arena team's ARC2
code is under [`arc2/`](arc2/), and the private speed/pruning research is under
[`research/bubba/`](research/bubba/). See the [integration record](docs/team/INTEGRATION.md),
[shared research](docs/team/RESEARCH.md), [pruning record](docs/team/PRUNING.md)
and [common queue](docs/team/QUEUE.md). The [ARC2 progress site](https://github.com/82deutschmark/arc-2)
continues in its existing repository. Imported historical scripts retain their
original paths and account defaults; use the current builder below for new entries.

## Current approach (ARC-AGI-2, October 2026) — start here

This section is for teammates joining in the final weeks. Everything below "Legacy TTT framework" describes the
2025-era training codebase and is not what the current Kaggle entry runs.

### What the entry does
One self-contained Kaggle notebook on 4× L4 (12 h limit), two solvers sharing the clock:

1. **NVARC (first ~4–6 h).** The public NVARC recipe: a Qwen3 4B grid model (`sorokin/qwen3_4b_grids15_sft139`)
   is test-time trained on each task's training pairs (geometric × color-permutation augmentations), then decodes
   candidates with DFS sampling under augmented views and rescores them. Current settings: 1800 s per task,
   32 training augmentations, 16 inference + 16 rescoring prompts per item, 1080 s DFS cap.
2. **Qwen3.8-27B (NVFP4) direct prompting (the rest).** vLLM 0.30 serves the 27B with MTP-2 speculative decoding,
   prefix caching and a 32 GB host KV tier. Each task gets one xhigh-reasoning attempt (multi-test tasks are chained
   in one conversation), then a same-conversation follow-up asking for an alternative. Tasks run smallest first.
3. **Slot policy.** Attempt 1 = the 27B's answer; attempt 2 = NVARC's top answer, then the 27B follow-up, then
   NVARC's second answer — the first two distinct valid grids win. (Letting the follow-up displace NVARC cost ~3 points.)

NVARC carries most of the score; the 27B adds solves where NVARC is unsure. The hidden test set has 240 tasks
(2× the public eval set), so the run is coverage-limited: the 27B does not reach every task.

### Leaderboard history (public LB, ~±1.5 run-to-run noise)
| Entry | Public LB |
|---|---|
| n16 streams, long NVARC (1200 s/task, 8/8 aug) | **39.31** (best) |
| n32, long NVARC, older harness | 36.94 / 38.61 |
| n16, fast NVARC (180 s/task) | 37.08 |
| n24 / n32 with the 100k cap (KV-pool thrash) | 34.86 / 31.94 |
| 27B alone | 13.75–24.03 |

Full record with configs: [`docs/SUBMISSION_LEDGER.md`](docs/SUBMISSION_LEDGER.md).

### Current direction
- **Lower 27B token cap → more concurrent streams.** The L4×4 KV pool is ~1.26M tokens. GH200 runs show that cutting
  the cap from 100k to 64k keeps ~84% of the 27B's solves for ~80% of the tokens; the payoff comes from fitting
  24+ streams without preemption thrash. Entry queued 10-19: 64k cap, 24 streams.
- **Adaptive admission.** Over-provision streams and let the client admit new requests only while vLLM reports spare KV
  and no recent preemptions (`scripts/patch_direct_admission.py`, builder flag `--admission-kv-high`). Being tested
  on the GH200 with an L4-sized pool.
- **Flash-Next prune25.** Qwen3.8-Flash-Next with 25% of experts pruned solves ~20% more than the 27B per token on
  the public eval set (64 vs 53 of 172 at a 64k cap). Blocker: L4 throughput (~0.5× the 27B so far; needs ~0.82×).
- **NVARC augmentation scaling** (more inference/rescoring/training augmentations, longer per-task time).
- **Parallel L4 sweep.** Plan for using teammates' quota and GCP L4×4s: [`docs/plans/team_l4_sweep_plan_20261018.md`](docs/plans/team_l4_sweep_plan_20261018.md).

Closed (don't re-open without new evidence): LoRA adapters on the 27B (best +4/86 on FP8, and LoRA serving costs ~25%
L4 throughput), Dory 4B (0/40), unpruned Flash-Next on L4 (memory), low reasoning effort.

### Building and running notebooks
All entries are built by [`scripts/build_notebook.py`](scripts/build_notebook.py) from a frozen base notebook; the
builder patches settings, regenerates every source hash guard and statically checks the result.

```bash
# The current best-config family (n16, long NVARC with 16/16 aug):
python3 scripts/build_notebook.py --streams 16 --tier 32 --nvarc-seconds-per-key 1800 \
  --nvarc-inference-permute 2 --nvarc-rescore-permute 2 --nvarc-dfs-timeout 1080 \
  --output notebooks/my-entry.ipynb --compare notebooks/arc2026-n16-auto-nvarc1800-inf16-res16-dfs1080-nvslot2-v030-20261017.ipynb
```

Useful flags:
- `--direct-max-tokens 65536 --streams 24` — the cap × concurrency entry.
- `--admission-kv-high 0.85 [--admission-floor 16]` — adaptive admission in the 27B client.
- `--visible-skip` — the visible (non-scoring) Kaggle run writes a placeholder submission and skips everything
  (~14 min of session instead of ~50); the hidden rerun is unchanged. No canary, so use it for settings-only changes.
- `--validation-eval120 [--validation-time-scale 0.5]` — **offline scoring on Kaggle/GCP**: runs the hidden code path on
  the 120 public eval tasks with the clock scaled to the hidden set's size and writes `VALIDATION_SCORE.json`.
  Never submit these notebooks (they refuse to run as a competition rerun).
- `--compare <notebook>` prints the settings/cell diff; read it before every push.

Kernel metadata conventions: title = slug (≤ ~55 chars), private, `machine_shape: NvidiaL4`, pinned docker image
(see any `kernels/*/push/kernel-metadata.json`). Datasets the notebook needs: `jcole75/qwen38-27b-nvfp4-hf-snapshot-v2`,
`jcole75/vllm0300-cu130-py312-wheelhouse`, `jcole75/arc2026-qwen38-opencode-runtime` (private; ask Jack for access),
plus the public NVARC model and `sorokin/pip-install-unsloth-flash-patch`.

### Operating rules
- One submission per UTC day (00:00 UTC = 19:00 CT); never resubmit an errored run (Kaggle re-scores it).
- Kaggle GPU quota: 60 h/week per account, L4×4 burns ~4 h of quota per session hour — check the account page before
  any run over an hour and keep enough for the remaining days' canaries.
- The GH200 is shared with the ARC-3 effort via `GH200_SCHEDULE.md` on that machine (claims/releases, lock file).
- Model weights, run outputs and tokens never go in git; bulk storage lives outside the repo.

### Where to read more
- [`docs/HANDOFF_20261018.md`](docs/HANDOFF_20261018.md) — latest state handoff.
- [`docs/HANDOFF_FLASHNEXT_20261019.md`](docs/HANDOFF_FLASHNEXT_20261019.md) — Flash-Next on L4: pruning, best settings, next experiments.
- [`FLASHNEXT-START-HERE.md`](FLASHNEXT-START-HERE.md) — Flash-Next config to serve: keep-340 uneven, DP2×TP2, **INT8 dense** (12/30 on the fnx_acc panel at 448 tok/s; INT4 dense solved 0/30), how to run it, caveats.
- [`JACK-handoff.md`](JACK-handoff.md) — run your own jobs on our 4×L4 Spot boxes (Kaggle's image): setup, first test, what we measured with the 27B.
- [`docs/experiments/flash_next_kaggle_fast_load_20261020.md`](docs/experiments/flash_next_kaggle_fast_load_20261020.md) — Flash-Next keep-384 on vLLM loads on Kaggle L4×4 in 3.2 min, lossless (code: `flashnext_vllm/`).
- [`docs/experiments/flash_next_host_embed_20261020.md`](docs/experiments/flash_next_host_embed_20261020.md) — `ARC2_FNX_EMBED_HOST=1`: input embedding in host RAM, +6.9% KV pool (1.19M -> 1.28M tokens, 16 -> 17 lanes at 64k), lossless; a host KV tier would buy ≤3.4%.
- [`docs/experiments/flash_next_dp2_tp2_20261020.md`](docs/experiments/flash_next_dp2_tp2_20261020.md) — Flash-Next DP2×TP2 + EP4 on vLLM: 1.3-1.4× TP4's decode tok/s at the 64k cap (keep-384 537.6 at 32 lanes vs 373.6 at 17; keep-340 uneven 547.5 at 39 vs 433 at 20), lossless; needs `ARC2_FNX_DPTP_MOE=dp` + `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (code: `flashnext_vllm/`); caveat inside: INT4 KV x FP8 indexer corrupts mixed-length prefill, serve INT4 KV with the BF16 indexer until fixed.
- [`docs/experiments/flash_next_int8_dense_k340_20261021.md`](docs/experiments/flash_next_int8_dense_k340_20261021.md) — INT8 dense instead of INT4 on keep-340 DP2×TP2: 12/30 on the fnx_acc panel (INT4 dense 0/30), 448 tok/s over the run, 532 with 30 lanes, pool 2.25M tokens; per-output table (code: `flashnext_vllm/jobs/fnx_acc_k340/`).
- [`docs/experiments/l4_27b_vs_flashnext_continue_capped_20261022.md`](docs/experiments/l4_27b_vs_flashnext_continue_capped_20261022.md) — on 4×L4 with the same client and panel, the 27B (15/30, 12.2 solves per M tokens) beats Flash-Next keep-340 INT8 (12/30, 7.9) at equal decode speed; the continue-capped pass (resume capped outputs to 100k) adds +1 / +3 (code: `flashnext_vllm/jobs/fnx_acc_k340/continue_capped.py`).
- [`docs/plans/max_utilization_plan_20261010.md`](docs/plans/max_utilization_plan_20261010.md) — running research log (newest at the bottom).
- [`docs/OPERATING_GUIDANCE.md`](docs/OPERATING_GUIDANCE.md) — standing instructions.
- `docs/experiments/` — per-experiment write-ups; `docs/reference/` — tuning synthesis and background.

## Legacy TTT framework (2025 solution codebase)

### About

This repository contains my working setup for the ARC Prize 2026 challenge. The Abstraction and Reasoning Corpus (ARC) is a benchmark designed to measure fluid intelligence by testing systems on their ability to acquire new skills and solve novel problems through few-shot learning. The current workflow emphasizes test-time training (TTT/TTFT), augmented inference (AIRV), ensembling, and iterative data generation.

## Methods

Our solution uses multiple techniques:

- **ARCsmith — Tool-Guided Program Synthesis for ARC**: Our OpenCode-based approach builds executable solvers, verifies them on training examples, and applies them to test inputs. It runs standalone or as **NVARC + ARCsmith**. The editable submission notebooks are [ARCsmith](notebooks/arc2026-opencode-l4-readable-20260922.ipynb) and [NVARC + ARCsmith](notebooks/arc2026-nvarc-opencode-l4-readable-20260922.ipynb).
- **Test-Time Training (TTT)**: Fine tuning the model on augmented versions of the original tasks.
- **Distributed Processing**: Multi-GPU training and inference using PyTorch and Accelerate.
- **Ensemble Methods**: Multiple model runs with confidence-based filtering (supports Ensemble and Self-Ensemble).
- **Augmentation Framework**: Primary augmentations are geometric (rotations and flips) and color permutations. New augmentations for this year include mixup and combine strategies.
- **TPU Support**: Flax/JAX implementation for TPU training and inference.
- **Span-Corruption Refinement (SCR)**: Unified denoising refiner shared between
  training, inference, and after-vote enhancement. Refinement method seem to only help during TTT (no boost with inference).

### Core Files
- `src/main.py` - Main entry point that orchestrates the entire pipeline
- `notebooks/arc-2026-kaggle.ipynb` - Primary Kaggle notebook with configuration overrides
- `requirements.txt` - Python dependencies

### Modules Directory (`src/modules/`)

**Core Infrastructure:**
- `config/` - Configuration package (env, paths, models, grid)
- `data_loader.py` - ARC challenge data loading and preprocessing
- `utils.py` - General utility functions
- `grid_utils.py` - Grid manipulation and validation utilities

**Training & Inference:**
- `distributed_executor.py` - Training and inference coordination
- `training_worker.py` - Distributed training worker
- `inference_worker.py` - Distributed inference worker
- `flax_trainer.py` - Flax/JAX trainer implementation
- `flax_tpu_inference.py` - TPU inference implementation

**Data Processing:**
- `dataset_generator.py` - TTT and inference dataset generation
- `augmentation_framework.py` - Advanced data augmentation system
- `transformations.py` - Grid transformation and augmentation logic

**Output & Analysis:**
- `submission_handler.py` - Final submission file creation
- `confidence_filter.py` - Prediction filtering and voting
- `scoring.py` - Evaluation and scoring utilities
- `visuals.py` - Visualization and analysis tools

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch with CUDA support
- Transformers library
- Required dependencies (see `requirements.txt`)

### Installation
```bash
git clone https://github.com/jcole75/arc2026.git
cd arc2026
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Reactivate the environment with the same command whenever you start a new shell.

### Usage

#### Kaggle Environment
Use the `notebooks/arc-2026-kaggle.ipynb` notebook:
1. Copies code from Kaggle dataset
2. Applies configuration overrides
3. Executes the main solution pipeline

Simply execute the notebook in Kaggle.

#### Kaggle Packaging

The repo now ships with a private-by-default Kaggle workflow for ARC Prize 2026:

- `python scripts/upload_to_kaggle.py` uploads the codebase to the private dataset `jcole75/arc2026-solution-code` unless overridden by `KAGGLE_DATASET_ID`.
- `python scripts/export_kaggle_notebook.py` exports a notebook or script into a Kaggle kernel bundle under `dist/kaggle-kernels/`.
- `python scripts/push_kaggle_kernel.py` exports that bundle and pushes it with `kaggle kernels push`.
- The default kernel metadata points at competition source `arc-prize-2026-arc-agi-2` and the private code dataset.

#### Local Development
For local testing and development:

```bash
# Activate virtual environment (recommended)
source .venv/bin/activate

# Run the main solution (automatic environment detection)
# Preferred:
make run
# Or directly:
python -m src.main

# Test Mode:
# Preferred:
make run-test
# Or directly:
TEST_MODE=True python -m src.main

# Refinement details and configuration notes live in `docs/REFINER.md`.

# Test module imports
python src/tests/test_imports.py

# Run implicit grid search (list-based parameters)
# Preferred:
make implicit-grid
# Or directly:
python -m src.main_implicit_grid_search
```

- Add `REPEAT=N` (or `--repeat N`) to re-run each combination multiple times when you
  need more stable metrics.
- Use `_grid_zip_groups` inside `MODEL_SETTINGS` to zip related list values (e.g.
  LoRA `r` and `alpha`) instead of expanding the full cartesian product.
- Provide `RUN_TITLE="My Sweep {combo_id}"` (or `--run-title`) to customize `config.RUN_TITLE`
  per run; placeholders include `{combo_id}`, `{repeat_index}`, `{repeat_number}`, `{repeat_count}`, and `{run_index}`.

#### Mini LR Grid Search (make run)
Mini LR Grid Search bolts a short, sequential learning-rate sweep onto the normal training flow. Each candidate LR reuses the configured TTFT slice, reports its metrics, and the best-performing checkpoint is automatically promoted for the rest of the pipeline. The plot below shows a sample sweep where the red star marks the LR chosen for inference when maximizing `accuracy_pct`.

![Mini LR Grid Search results](docs/images/mini_lr_grid_accuracy_pct_max_20251103_002426.png "Mini LR Grid Search results")

- Enable the sweep by adding a `training.mini_lr_grid` block to a model config; `codet5_large.py` ships with it activated by default.
- Each candidate LR is fine-tuned sequentially; we maximize `accuracy_pct_max` (with `loss_train_min` and `loss_train_final` as ordered fallbacks) and copy the best checkpoint into `RELOAD_PATH` for downstream inference.
- Candidate ranges can be described with `num_trials`, `min`, `max`, and `spacing` (log spacing in this config) or by providing explicit `values` / `multipliers`; the orchestrator expands these into learning-rate trials automatically.
- Example snippet (from `codet5_large.py`):
  ```python
  "training": {
      "learning_rate": 2e-5,
      "mini_lr_grid": {
          "enabled": True,
          "num_trials": 4,
          "min": 2e-6,
          "max": 5e-4,
          "spacing": "log",
          "metric": ["accuracy_pct_max", "loss_train_min", "loss_train_final"],
          "metric_mode": "max",
          "ttt_items": 800,
          "max_steps": 15,
          "max_steps_test_mode": 15,
          "interpolation": "quadratic",
          "interpolation_verify": True,
          "interpolation_min_rel_distance": 0.05,
          "finalize_full_run": True,
      }
  }

#### Running Tests

Use the bundled Make targets (they automatically activate `.venv` when present):

```
make test         # quick import + dataset sanity checks
make test-simple  # dataset-only checks
make test-full    # run the broader Python test suite
```

You can also invoke pytest directly:

```
pytest tests
# or
python -m pytest
```

#### Execution Modes
- **Production Mode**: Full dataset, multiple models, production filtering thresholds
- **Test Mode**: Limited dataset (3 tasks), faster execution for development

## ARC Data Formatting

ARC tasks ship as JSON where each task_id contains train pairs and test inputs; every grid is a rectangular list of lists with integers 0-9. Dimensions follow the original 1×1–30×30 spec, though the evaluator accepts up to 50×50.

Example task payload:
```json
{
  "task_id": {
    "train": [
      {"input": [[0,0],[1,1]], "output": [[1,1],[1,1]]}
    ],
    "test": [
      {"input": [[0,0,0],[0,1,0],[0,0,0]]}
    ]
  }
}
```

Model prompts (prompt column during training/TTT/inference) are serialized text strings: solve: train input1 <train_input> output1 <prefix><train_output>. … test tinput1 <test_input> toutput1 . Each grid token <train_input> / <train_output> / <test_input> is produced by grid_to_string, so rows are concatenated digits separated by spaces. Multiple train examples increment the index (input2, output2, etc.).

## Pretraining with the HuggingFace ARC Mega Dataset

You can now bootstrap pretraining directly from [mindware/arc-agi-mega](https://huggingface.co/datasets/mindware/arc-agi-mega) without manually exporting CSVs. The `training.hf_pretraining` block wires the HuggingFace loader into the orchestrator; a ready-to-run example lives in `src/modules/config/model_configs/codet5_660m_arcmega.py`.

### Quick Start

1. Install the `datasets` package (already listed in `requirements.txt`) and authenticate with HuggingFace if the dataset requires credentials (`huggingface-cli login` or set `HF_TOKEN`).
2. Enable the config by pointing `MODEL_CONFIG_MODULES` at `model_configs.codet5_660m_arcmega` (or copy the `hf_pretraining` block into another model setting):
   ```bash
   export MODEL_CONFIG_MODULES="codet5_660m_arcmega"
   export PRETRAINING_EXAMPLES=2000000      # how many prompt/answer rows to sample
   python -m src.main --phase pretrain
   ```
3. Adjust `PRETRAINING_EXAMPLES`, `PRETRAINING_STEPS`, or `training.hf_pretraining.record_limit` to control the dataset size. The loader will fail fast if that many rows are not available.

### Configuration Notes

- `arc_source`: choose `"arc_mindsai"` (default) to stream CSV prompts already formatted for Codet5, or `"arc_json"` to reconstruct canonical ARC puzzles and regenerate prompts locally.
- `non_arc_fraction`: float in `[0,1]` (or percentage string like `"25"`). `0.25` means 25 % of samples come from the `non_arc_mindsai` split.
- `arc_json.apply_augs`: when `True`, ARC JSON puzzles go through the full augmentation framework used in this repo (mixup/combine included). Reversibility is irrelevant during pretraining, so feel free to crank `variants_per_task` or set `task_pool_size` to expose even more diversity.
- `streaming`/`shuffle_buffer_size`: control HuggingFace’s streaming iterator. Set `streaming=False` if you want to rely on local caching instead.
- Directory overrides such as `arc_mindsai.data_dir` and `arc_json.data_dir` default to `data/<split>/<partition>`; change them when mirroring the dataset elsewhere.

With these knobs you can mix ARC JSON reconstructions, ARC prompts, and non-ARC instructions directly from a hosted dataset while keeping all augmentations inside the repo. Let the orchestrator know you want pretraining (`PRETRAINING_EXAMPLES`, `training.pretrain_*` flags, or `--phase pretrain`) and it will automatically invoke the HuggingFace loader before standard TTFT/AIRV training.

Prompt example:
```
solve: train input1 000 010 000 output1 11 3 3 10 111 101 111. input2 00 02 output2 5 2 2 20 22 20. test tinput1 0000 0300 0000 0000 toutput1
```

Model targets (correct_answer column and expected decoder output before post-processing) follow output_prefix semantics: {total_chars} {height} {width} {symbols} {row_strings}. Here total_chars = height*width + (height - 1) and symbols is the deduplicated sequence of colors as they are first encountered when scanning the board row-major; that rule applies to every output grid we emit (training outputs inside the prompt and the predicted test toutput). Example target string for a 3×3 donut:
```
 11 3 3 10 111 101 111.
```

#### Configurable Settings

- Model paths and settings (environment-aware)
- Training hyperparameters and mixed precision
- Optional LoRA adapter knobs (`training.lora`) with defaults in each model config
- Optional model-parallel hints (`general.model_parallel`) for single-process sharding across multiple GPUs
- Prompt prefix controls (`general.prompt_settings`) to prepend task vs. refine tokens (e.g., `<S>`/`<X>` for UL2-style T5)
- Inference parameters and beam search
- Filtering thresholds and confidence voting
- Test mode settings and dataset limits
- TPU/GPU preferences and distributed settings
- Span-corruption refinement schedule (training, during inference, after-vote)

#### LoRA Adapters
- Every model config now exposes a `training.lora` block (disabled by default) showing recommended ranks, dropout, and target modules for that architecture.
- Set `training.lora.enabled` to `True` (either in the config file or via notebook overrides) to activate PEFT; the orchestrator threads these flags through pretraining, TTFT, and standard training alike.
- When enabled, the worker wraps the model with `peft.LoraConfig`, keeps specified `modules_to_save` (e.g., `lm_head`), and prints trainable parameter counts for quick sanity checks.
- `peft` is already listed in `requirements.txt` / `requirements.cluster.txt`; install the updated dependencies before running with adapters.
- At save time the worker calls `merge_and_unload()` so the final checkpoint already includes the LoRA deltas—no changes are required in inference or AIRV flows.
- To shard large backbones across multiple GPUs on a single host (e.g. Kaggle’s multi-GPU pods), set `general.model_parallel.enabled: True` and optionally override `device_map`/`max_memory`. By default we skip model-parallel hints when `WORLD_SIZE>1` (multi-process Accelerate runs) unless you also set `allow_multi_process: True`, preventing conflicts with data-parallel launches.

#### Selecting Model Config Modules
Model definitions now live under `src/modules/config/model_configs/`. To choose which ones load, set
`MODEL_CONFIG_MODULES` in your environment (comma-separated or JSON list). For example:

```
MODEL_CONFIG_MODULES=codet5_small,codet5_large
```

Names without dots are resolved relative to `modules.config.model_configs`. You can mix in fully qualified
paths if you maintain custom modules elsewhere. Available per-model configs in this repo include:

- `codet5_small` - CodeT5 Small model
- `codet5_660m` - CodeT5 660M model (loads from Hugging Face `mindware/arc-codet5-660m`)
- `codet5_660m_scr` - CodeT5 660M model with span-corruption refinement (loads from Hugging Face `mindware/arc-codet5-660m-scr`)
- `codet5_660m_arcmega` - CodeT5 660M configuration wired for pretraining on the ARC Mega dataset (`mindware/arc-agi-mega`)
- `codet5_large` - CodeT5 Large base model
- `codet5_large_v2` - Updated CodeT5 Large configuration variant
- `codet5_large_v3` - CodeT5 Large v3 model with updated focal loss parameters
- `codet5_large_v3_b200` - CodeT5 Large v3 variant tuned for batch-200 style runs
- `codet5_large_ar_refine` - ARC CodeT5 Large with auto-regressive refinement
- `nvarc_qwen3_4b` - Qwen3 4B causal-LM configuration using the NVARC chat prompt format

The default configuration in `.env.example` uses `MODEL_CONFIG_MODULES=codet5_660m,codet5_660m_scr` to load the Hugging Face CodeT5 660M models that correspond to the Kaggle competition models.

### Optional: Simple Per‑Model Pretraining (GPU)

You can run a simple pretraining pass for a given model before any other steps (TTT, inference, etc.). The pretraining dataset must contain two columns: `prompt` and `correct_answer` (already formatted for your model). This reuses the existing training worker under Accelerate on GPU.

- Add a `pretrain_file` (or `pretraining_file`) entry for the model in `src/modules/config/models.py` (typically under the model’s `training` section).
- Example:

```
MODEL_SETTINGS = {
  'google/flan-t5-small': {
    'general': {
      'model_type': 'seq2seq',
    },
    'training': {
      'learning_rate': 3e-5,
      'num_train_epochs': 1,
      'train_batch_size': 4,
      # New: path to CSV/JSON with columns [prompt, correct_answer]
      'pretrain_file': './data/my_pretrain.csv'
    }
  }
}
```

Notes:
- Runs only when `pretrain_file` is present and TPU/Flax is disabled.
- Saves the result to `./model_pretrained/<model_name>/` and uses that directory as the base model for subsequent steps.
- Pretraining hyperparameters reuse the model’s existing `training` settings.

### Cluster-Friendly Logging and Pretraining Controls

You can configure log locations and pretraining behavior via environment variables or the per‑model `training` config.

- Log roots
  - `ARC_LOG_DIR`: Root directory for all run/session logs. Defaults to repo root.
  - `ARC_TRAINING_LOG_DIR`: Directory for CSV training logs. Defaults to `$ARC_LOG_DIR/training_logs` or `./training_logs`.

- Pretrained model output
  - `ARC_PRETRAINED_DIR`: Where to save pretrained checkpoints. Defaults to `./model_pretrained`.

- Pretraining dataset inputs
  - Single file (CSV/JSON) via `training.pretrain_file` in `MODEL_SETTINGS`.
  - Directory of files via `training.pretrain_dir` or `PRETRAINING_DATA_DIR` env. Supports `.csv`, `.csv.gz`, `.json`, `.jsonl`, `.ndjson` and randomly samples across files to honour the configured record limit.
  - RE-ARC submodule support via `training.rearc_pretraining`. Enable it (or set `RE_ARC_PRETRAIN=1`) to auto-build prompts from `external/re-arc-2`. Use `RE_ARC_INCLUDE_DATASETS` / `RE_ARC_EXCLUDE_DATASETS` (comma separated) to filter sources and the loader automatically backfills records until `training.pretraining_examples` (or `PRETRAINING_EXAMPLES`) is satisfied.
    - Script: `python scripts/build_rearc_pretraining.py --output data/rearc_pretraining.csv --include "ARC-1 train,ARC-2 train" --exclude ARC-2 eval`
    - Optional env knobs: `RE_ARC_SEED`, `RE_ARC_USE_GENERATORS`, `RE_ARC_AUGMENT`, `RE_ARC_TRAIN_ONLY`, `RE_ARC_MAX_EXAMPLES`, `RE_ARC_MIN_EXAMPLES`, `RE_ARC_REPO_PATH`.
    - Equivalent model config snippet:
      ```python
      'rearc_pretraining': {
          'enabled': True,
          'include': ['ARC-1 train', 'ARC-1 eval', 'ARC-2 train'],
          'use_generators': True,
      }
      ```
      Adjust `augment=True` if you also want RE-ARC augmentations in the mix.
  - Resolution order when sampling data: if `training.rearc_pretraining.enabled` it is used first; otherwise the loader looks for `training.pretrain_dir` (falling back to `PRETRAINING_DATA_DIR`) and lastly `training.pretrain_file` / `PRETRAINING_DATA_FILE`.
  - `training.pretraining_examples` or `PRETRAINING_EXAMPLES` sets the total number of rows to sample (step count is derived automatically from batch/accelerator size). Use `unlimited` (or `-1`) to stream without a record cap. Fix randomness with `training.pretraining_seed` or `PRETRAINING_SEED`.
  - Legacy knobs `training.pretraining_record_limit` / `PRETRAINING_RECORD_LIMIT` continue to work and take effect when `pretraining_examples` is not provided.
  - Reset schedules with `training.lr_reset_examples`, `LR_RESET_EXAMPLES`, or pretraining-only `PRETRAINING_LR_RESET_EXAMPLES`. Values represent processed examples (after gradient accumulation across devices) between resets.
  - `general.enable_token_filtering` is honored during pretraining runs: set it to `false` when you want to bypass max-length filtering entirely.
  - Datasets with extremely long fields (e.g., JSON grids serialized into CSV columns) may require raising Python's CSV field limit. Set `PRETRAINING_CSV_FIELD_LIMIT` (bytes) if you hit `_csv.Error: field larger than field limit`. The pretraining summary lists the sampled files and real record counts so you can spot imbalances quickly.
  - Use `training.pretraining_flat_dir` or `PRETRAINING_FLAT_DIR=1` to write checkpoints directly into `ARC_PRETRAINED_DIR` without adding a model subdirectory.
  - When any source is configured, the orchestrator now runs pretraining before TTT/inference and reuses the checkpoint saved under `${ARC_PRETRAINED_DIR}/<model_basename>` for downstream phases.
  - Inference refine controls now live under `inference.refine`:
    - `inference.refine.during.enabled` toggles the per-generation SCR loop (defaults to `training.refine.enabled` when unset).
    - `inference.refine.after_vote` mirrors the old block and runs the post-vote SCR pass. Existing keys (`top_k`, `iterative_steps`, etc.) remain, and you can set `replace_original: true` to overwrite the winning grids instead of appending refined variants.

- Step limit
- `training.pretraining_steps` or `PRETRAINING_STEPS` env sets HF `max_steps` for pretraining (optional when you rely on `pretraining_examples`). Set it to `unlimited` (or `-1`) to remove the step cap and let the trainer run until you stop it.
  - If `max_steps` exceeds natural steps from data, training continues over multiple passes with shuffling (keeps going).

Outputs written
- Run logs (JSON): `${ARC_LOG_DIR}/run_logs/run_*.json`
- Session logs (log + json + zip): `${ARC_LOG_DIR}/session_logs/*`
- Training logs (CSV): `${ARC_TRAINING_LOG_DIR}`
  - `training_steps_<run_id>_<model>.csv`: timestamp, step, loss, lr, epoch, model_name, learning_rate, context_size, run_id
  - `training_overall.csv`: one row per training run including summary metrics and metadata
- Pretrained model: `${ARC_PRETRAINED_DIR}/<model_basename>`

Example .env

```
ARC_LOG_DIR=/mnt/logs
ARC_TRAINING_LOG_DIR=/mnt/logs/training
ARC_PRETRAINED_DIR=/mnt/models/pretrained
PRETRAINING_DATA_DIR=/mnt/datasets/pretrain
PRETRAINING_EXAMPLES=2000
# Optional: PRETRAINING_EXAMPLES=unlimited  # stream until manual stop
# Optional: PRETRAINING_STEPS=2000
# Optional: PRETRAINING_STEPS=unlimited
# Optional: PRETRAINING_LR_RESET_EXAMPLES=50000  # reset LR after N examples during pretraining
PRETRAINING_SEED=1337
# Use a Kaggle model path example
# MODEL_PATHS=/kaggle/input/codet5-small
```

Notes
- These settings apply to both simple pretraining and TTT training runs (per‑step CSV logging is attached to all training phases).
- TPU/Flax path skips pretraining by design in this pipeline.


## File Structure

```
arc2026/
├── README.md                         # This file
├── requirements.txt                  # Python dependencies
├── update_dataset.sh                # Script to update Kaggle dataset
├── submission.json                  # Generated submission file
├── data/                            # ARC challenge datasets
│   ├── arc-agi-1_training_challenges.json
│   ├── arc-agi-1_training_solutions.json
│   ├── arc-agi-1_evaluation_challenges.json
│   ├── arc-agi-1_evaluation_solutions.json
│   ├── arc-agi-2_training_challenges.json
│   ├── arc-agi-2_training_solutions.json
│   ├── arc-agi-2_evaluation_challenges.json
│   └── arc-agi-2_evaluation_solutions.json
├── archive/                         # Archived/old files
│   └── original_solution.py
├── docs/                             # Documentation files
│   ├── ARC_TECHNICAL_REFERENCE.md
│   ├── AUGMENTATION_GUIDE.md
│   ├── CLAUDE.md                     # AI assistant instructions
│   ├── CONFIGURATION_GUIDE.md
│   ├── GEMINI.md                     # Gemini agent instructions
│   ├── NEAR_MISS_ANALYSIS.md         # Near miss analysis report
│   ├── agents.md                     # AI agent quickstart guide
│   └── [additional documentation files]
├── notebooks/arc-2026-kaggle.ipynb             # Kaggle solution notebook
├── scripts/                        # Utility scripts
│   ├── setup_kaggle.py
│   ├── upload_to_kaggle.py
│   ├── export_kaggle_notebook.py
│   ├── push_kaggle_kernel.py
│   └── score_submission.py
├── model_fine_tuned/              # Fine-tuned model artifacts
├── model_fine_tuned_averaged/     # Averaged model artifacts
├── run_logs/                      # Execution logs
├── scoring_visualizations/        # Scoring analysis and visualizations
└── src/                          # Source code
    ├── __init__.py
    ├── main.py                   # Main entry point
    ├── main_implicit_grid_search.py # Implicit grid search execution
    ├── modules/                 # Core library modules
    │   ├── __init__.py
    │   ├── config/                      # Configuration package
    │   │   ├── __init__.py              # Public API aggregator
    │   │   ├── env.py                   # Environment flags and detection
    │   │   ├── paths.py                 # Paths and data locations
    │   │   ├── models.py                # Loads per-model configs based on MODEL_CONFIG_MODULES
    │   │   ├── model_common.py          # Shared model constants
    │   │   ├── model_configs/           # Individual model config modules
    │   │   │   ├── codet5_small.py      # Example: /kaggle/input/codet5-small
    │   │   │   └── ...                  # Add new modules per model
    │   │   ├── grid_search.py           # Implicit and explicit grid utilities
    │   │   ├── augmentation.py          # Augmentation config defaults
    │   │   └── run_logging.py           # Run logging helpers
    │   ├── data_loader.py              # Data loading and preprocessing
    │   ├── utils.py                    # General utilities
    │   ├── grid_utils.py               # Grid manipulation utilities
    │   ├── distributed_executor.py     # Training/inference coordination
    │   ├── training_worker.py          # Distributed training worker
    │   ├── inference_worker.py         # Distributed inference worker
    │   ├── flax_trainer.py             # Flax/JAX trainer
    │   ├── flax_tpu_inference.py       # TPU inference
    │   ├── dataset_generator.py        # Dataset generation
    │   ├── augmentation_framework.py   # Data augmentation system
    │   ├── transformations.py          # Grid transformations
    │   ├── submission_handler.py       # Submission file creation
    │   ├── confidence_filter.py        # Prediction filtering
    │   ├── scoring.py                  # Evaluation utilities
    │   ├── visuals.py                  # Visualization tools
    │   └── diverse_beam_search.py      # Advanced beam search
    └── tests/                          # Test scripts
        ├── __init__.py
        ├── test_data.json
        ├── test_imports.py
        └── test_model_config_modules.py
        ├── test_augmentation_framework.py
        ├── test_dataset_visualization.py
        ├── test_training_worker.py
        └── [additional test files]
```

### Implicit Grid Experiments
- Add lists to the relevant config values to define the experiment space. Example (`src/modules/config/model_configs/codet5_small.py`):

  ```python
  "power_sampling": {
      "_grid_zip_groups": [["enabled", "power"]],
      "enabled": [False, True, True],
      "power": [1.15, 1.2, 1.3],
      # other scalar keys stay untouched
  }
  ```

- Launch the sweep with meaningful run metadata. For instance, `make implicit-grid REPEAT=2 TITLE="Auto Grid LR vs. manual LR"` will test each combination twice and label the report so you can compare the automated learning-rate grid against the manually tuned baseline.
- Use repeats when you need statistical confidence. The runner stores per-combination metrics (mean, std, best/worst) in the HTML/JSON reports, so you can check if improvements hold across runs before claiming a win in a hypothesis test.
- The generated `reports/implicit_grid_*` outputs let you rank variants, inspect logs, and decide which configuration to promote into `MODEL_CONFIG` defaults or carry forward into a focused training run.

#### Quick Testing
- Set `TEST_MODE = True` in `src/modules/config/env.py` for rapid iteration
- You can also run: make run-test
- Adjust `TEST_MODE_NUM_TASKS` (default: 3) for smaller test runs
- Run for selected tasks: TEST_MODE_TASK_IDS=task_82,task_94
- Set augmented items for TTT: TEST_MODE_TTT_ITEMS=2000
- Set augmented items for AIRV: TEST_MODE_INFERENCE_ITEMS=100

### Debugging

#### Log Analysis
- Check `submission.json` for final output
- Review `run_logs/` directory for execution logs
- Monitor console output for detailed progress logging
- Use confidence filtering logs to understand task processing

#### Visualization Tools
- `scoring_visualizations/` - Analysis of model performance
- HTML reports for augmentation and pipeline analysis
- Visualization tools in `src/modules/visuals.py`

##### Scoring Visualization and HTML Reporting
The scoring visualization system provides comprehensive HTML reports for analyzing model performance, featuring:

- **Run Leaderboard**: Compare performance across different model runs and configurations
- **Current Run Summaries**: Detailed metrics and statistics for the latest execution
- **Visualizations**: Charts and graphs showing accuracy trends, loss curves, and performance breakdowns
- **Classification of Example Items**: Detailed analysis of individual task predictions with success/failure categorization
- **Pixel-Level Error Highlighting**: Incorrect pixels are highlighted in red to quickly identify prediction errors

![Scoring Visualization Dashboard](docs/images/Screenshot%20from%202025-11-04%2016-16-44.png "Run Leaderboard and Current Run Summaries")

![Detailed Task Analysis](docs/images/Screenshot%20from%202025-11-04%2016-17-40.png "Example Item Classification with Pixel Error Highlighting")

## Contributions:
This repository is maintained by Jack Cole.

### Acknowledgements

[Google TPU Research](https://sites.research.google/trc/about/) cloud contributed TPU resources to this project.  It would not
have been possible to develop this groundbreaking approach without their generosity.

[Lambda Labs](https://lambda.ai/) contributed $12500 in compute credits towards our work.  I am very appreciative of their contribution.
