# MindsAI, Tufa Labs - ARC Prize 2025 Solution

**Team Members:** Jack Cole, Dries Smit, Isaiah Pressman, Mohamed Osman, Michael Hodel

**Presentation:** [Mizzou ARC Prize 2025 Workshop - ARC Prize 2025 Solution Presentation](docs/presentations/DeepLearning_for_ARC_Presentation.pptx)

**Video:** [Mizzou ARC Prize 2025 Workshop - Presentation Video](https://umsystem.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=8a960555-ee05-4e34-9c84-b37e015fda92&start=1473.457645)

**Interview:** [June 18, 2024 MLST Interview with Tim Scarf - Jack Cole, Mohamed Osman, Michael Hodel](https://www.youtube.com/watch?v=jSAT_RuJ_Cg)

**Paper:** [Don't throw the baby out with the bathwater: How and why deep learning for ARC](https://arxiv.org/abs/2506.14276)  
**Citation:** `arXiv:2506.14276 [cs.AI]` (Jack Cole, Mohamed Osman)

MindsAI official 2025 solution to ARC Prize 2025 (ARC-AGI-2). This repo contains the solution code and is a research project containing many features to facilitate the scientific study of components.

## About

This repository contains our team's solution for the ARC Prize 2025 challenge. The Abstraction and Reasoning Corpus (ARC) is a benchmark designed to measure fluid intelligence by testing systems on their ability to acquire new skills and solve novel problems through few-shot learning. We originated innovative techniques for ARC including TTT (aka TTFT) and AIRV (aka augmented inference) and refined over 3 1/2 years. Yu Sun et. al. (2020) originated TTT: Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., & Hardt, M. (2020, July 1). Test-time training with self-supervision for generalization under distribution shifts [Preprint]. arXiv. https://doi.org/10.48550/arXiv.1909.13231 Jack Cole first conceived of using TTFT for ARC in 2022 using a retriever-based system ([presentation](https://youtu.be/-3Hb7DOzYxg)). Mohamed Osman contemporaneously worked on the idea without pretraining (ultimately not the method that worked for us, but has gained traction recently with HRM and TRM).

## Architecture

Our solution uses multiple techniques:

- **Test-Time Training (TTT)**: Fine tuning the model on augmented versions of the original tasks.
- **Distributed Processing**: Multi-GPU training and inference using PyTorch and Accelerate.
- **Ensemble Methods**: Multiple model runs with confidence-based filtering (supports Ensemble and Self-Ensemble).
- **Augmentation Framework**: Primary augmentations are geometric (rotations and flips) and color permutations. New augmentations for this year include mixup and combine strategies.
- **TPU Support**: Flax/JAX implementation for TPU training and inference.
- **Span-Corruption Refinement (SCR)**: Unified denoising refiner shared between
  training, inference, and after-vote enhancement. When `debug` is set in the model
  config you’ll see `[Refine SCR] step …` logs as each refinement round completes. The
  loop replaces the top `k` draft(s) in each prompt’s prediction list so downstream
  voting sees the refined version. A separate after-vote pass can optionally replace
  the winning grids (`replace_original=true`) or append the refined result. With
  `preview_show_terminal_grid=true` the preview shows baseline vs refined grids and
  the pixel delta for quick inspection.  Refinement method seem to only help during TTT (no boost with inference).

### Core Files
- `src/main.py` - Main entry point that orchestrates the entire pipeline
- `mindsai-tufa-2025.ipynb` - Primary notebook with configuration overrides (current path: `tufa-2025-v4.ipynb`)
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
git clone https://github.com/jcole75/arc2025solution.git
cd arc2025solution
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Reactivate the environment with the same command whenever you start a new shell.

### Usage

#### Kaggle Environment
Use the `mindsai-tufa-2025-kaggle.ipynb` notebook:
1. Copies code from Kaggle dataset
2. Applies configuration overrides
3. Executes the main solution pipeline

Simply execute the notebook in Kaggle.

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
```
- Optional knobs in this setup:
  - `ttt_items` + `max_steps`/`max_steps_test_mode` throttle per-trial compute.
  - `interpolation` with verification probes a refined LR near the quadratic-fit optimum.
  - `finalize_full_run` replays TTFT on the full dataset at the selected learning rate.
- You can also supply `multipliers` alongside or instead of numeric ranges; each trial runs in its own reload directory before the winner is promoted.


#### Code Quality

- `make lint`: runs `ruff check --preview` and validates function/module length limits via `tools/lint_length_limits.py`.
- `make format`: applies `ruff format` and fixes import ordering (`ruff check --select I --fix`).
- Adjust thresholds under `[tool.arc.lint-lengths]` in `pyproject.toml`; the same file also controls the Ruff rule set.
- You can call `python tools/lint_length_limits.py` directly to see detailed length violations without running the full lint suite.

> Note: the current codebase predates this configuration, so expect a large backlog of Ruff warnings. Fix them gradually or focus on touched files when opening PRs.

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

To exercise the refinement loop on a small slice, run `make run-test`—with SCR
enabled you’ll see `[Refine SCR] step …` progress for each iteration.

#### Execution Modes
- **Production Mode**: Full dataset, multiple models, production filtering thresholds
- **Test Mode**: Limited dataset (3 tasks), faster execution for development

#### Key Configuration Files
- `src/modules/config/` - Configuration package and environment detection
- `tufa-2025-v4.ipynb` - Notebook-specific configuration overrides

## Data Formatting

- ARC tasks ship as JSON where each `task_id` contains `train` pairs and `test` inputs; every grid is a rectangular list of lists with integers `0-9`. Dimensions follow the original 1×1–30×30 spec, though the evaluator accepts up to 50×50.
- Example task payload:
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
- Submissions must return exactly two attempts per test case:
  ```json
  {
    "challenge_id": [
      {
        "attempt_1": [[int,...],[...]],
        "attempt_2": [[int,...],[...]]
      }
    ]
  }
  ```
- Invalid grids (non-rectangular shapes or values outside `0-9`) are rejected by the pipeline; the final safeguard falls back to `[[0]]` to keep the submission valid.
- See `docs/ARC_TECHNICAL_REFERENCE.md` for the exhaustive schema, validator expectations, and refinement-specific formatting notes.
- Model prompts (`prompt` column during training/TTT/inference) are serialized text strings: `solve: train input1 <train_input> output1 <prefix><train_output>. … test tinput1 <test_input> toutput1 `. Each grid token `<train_input>` / `<train_output>` / `<test_input>` is produced by `grid_to_string`, so rows are concatenated digits separated by spaces. Multiple train examples increment the index (`input2`, `output2`, etc.).
- Prompt example:
  ```text
  solve: train input1 000 010 000 output1 11 3 3 10 111 101 111. input2 00 02 output2 5 2 2 20 22 20. test tinput1 0000 0300 0000 0000 toutput1 
  ```
- Model targets (`correct_answer` column and expected decoder output before post-processing) follow `output_prefix` semantics: ` {total_chars} {height} {width} {symbols} {row_strings}.` Here `total_chars = height*width + (height - 1)` and `symbols` is the deduplicated sequence of colors as they are first encountered when scanning the board row-major; that rule applies to every output grid we emit (training outputs inside the prompt and the predicted test toutput). Example target string for a 3×3 donut:
  ```text
   11 3 3 10 111 101 111.
  ```
- During inference we strip the period, parse the same metadata, and map it back into a grid via `output_to_grid`; downstream voting and submission writers expect this exact layout.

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
paths if you maintain custom modules elsewhere. New per-model configs split from
`modelslib_b200.py` include:

- `t5gemma_2b`
- `arc_lt5_xl_mod`
- `arc_codet5_large_ar_refine`
- `meta_llama31_8b_instruct`
- `meta_llama32_3b_instruct`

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
arc2025solution/
├── README.md                         # This file
├── requirements.txt                  # Python dependencies
├── tufa-2025-v4.ipynb               # Primary notebook (Kaggle/local)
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
├── scripts/                        # Utility scripts
│   ├── setup_kaggle.py
│   ├── upload_to_kaggle.py
│   └── score_submission.py
├── tests/
│   └── integration/
│       ├── test_actual_model_pipeline.py
│       └── test_actual_model_pipeline_with_html.py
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

## Development

### Adding New Features
1. Create new modules in the `src/modules/` directory
2. Import them in `src/main.py` or relevant entry points
3. Update configuration in `src/modules/config/` as needed
4. Test imports with `src/tests/test_imports.py`
5. Update notebook configuration to match if needed

### Testing
The solution includes comprehensive testing infrastructure:

- **Import Testing**: `src/tests/test_imports.py` - Verify module imports
- **Augmentation Testing**: `src/tests/test_augmentation_framework.py` - Test data augmentation
- **Training Testing**: `src/tests/test_training_worker.py` - Test training workflows
- **Implicit Grid Search**: Run `make implicit-grid` or `python -m src.main_implicit_grid_search` and review reports
- **Integration Testing**: Various test files for end-to-end validation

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

Contributions:
Jack Cole contributed nearly all of the code for this solution (some data pipeline and augmentation remnants of Michael Hodel are present).  The pretraining dataset compilation known as RE-ARC-2 was contributed by Dries Smit. Michael Hodel's past work on RE-ARC Train and Eval were an invaluable contribution to the training data.  The quality of this training data and hours of work by Michael in previous years can't be overstated.  Michael also refactored our entire solution in 2024 into a much more efficient and concise version.  Parts of this code contributed to our SoTA score of 58 on ARC-AGI-1 (official was 56, but a run finished after the close). Dries Smit and Isaiah Pressman worked on ideas in the refinement domain. Both produced some promising models, but lab priorities shifted limiting their development.  Some Dries' ideas were incorporated into the pretraining formula for strengthening the base model and percentage of a refinement style task is used during TTT with one of the model checkpoints. Mohamed contributed in the idea space in previous years and in communicating the ideas this year.

I would also like to thank Matteo Battelic for his contribution of previous ideas (2022/2023). Although it didn't work as originally conceived and used in the field, his suggestion of Test-Time Augmentation contributed to the development of AIRV.  This was the form of TTA that I developed that did work powerfully.  Mohamed Osman and I developed TTFT contemporaneously starting in 2022.  His single-item idea did not prove useful, but my pretraining and group-wise TTFT ended up being the right formula.  Long-term, his single item idea still has merit for exploring the limits of what can be learned without pretraining. Our discussions and sharing of ideas was very fruitful. His willingness to contribute thoughts and ideas as well as his ability to communicate about our work has been invaluable.  Phung Cheng Fei contributed to the project in 2022/2023. He brought a lot of enthusiasm, curiosity, and brought a lot of pertinent thoughts and literature to the team.  He also contributed to the original TPU training code.
