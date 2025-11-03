# Configuration Guide

This guide explains how configuration is loaded for the ARC 2025 solution and how to override settings in Kaggle notebooks and local development environments.

## Configuration Sources and Precedence

The runtime composes configuration from the following sources (highest priority last):

1. Built-in defaults defined in `src/modules/config`.
2. Values loaded from a project root `.env` file (parsed by `src/modules/config/env.py`).
3. Operating-system environment variables (including values set in Kaggle notebook cells).
4. Optional runtime overrides applied through `config.apply_notebook_config(...)`.

Use environment variables whenever practical; editing the Python modules should be reserved for changing the defaults checked into source control.

## Quick Start Scenarios

### Kaggle notebook

```python
import os

# Example overrides; adjust as needed for the run.
os.environ["TEST_MODE"] = "true"
os.environ["TEST_MODE_NUM_TASKS"] = "3"
os.environ["TEST_MODE_TTT_ITEMS"] = "200"
os.environ["TEST_MODE_INFERENCE_ITEMS"] = "200"
os.environ["GLOBAL_TTT_ENABLED"] = "true"

if os.path.exists("/kaggle/input/arc-1-5-json/challenges.json"):
    os.environ["ARC_DATA_PATH"] = "/kaggle/input/arc-1-5-json/challenges.json"

from src import main
main.main()
```

This pattern mirrors the `notebooks/arc2025_simple.ipynb` workflow: set environment variables in one cell, then run `main`.

### Local development

Create a `.env` file at the project root and start the pipeline with `python -m src.main` (or `make run`). Example `.env`:

```
TEST_MODE=true
TEST_MODE_NUM_TASKS=5
TEST_MODE_TTT_ITEMS=200
TEST_MODE_INFERENCE_ITEMS=200
GLOBAL_TTT_ENABLED=true
ARC_DATA_PATH=/absolute/path/to/challenges.json
MODEL_PATHS=["/models/codet5-large","/models/qwen3-0_6b"]
```

Values in `.env` are loaded automatically; anything exported in the shell overrides the file for that run.

## Environment Detection and Paths

`config.ENVIRONMENT` resolves to `"kaggle"`, `"local"`, or `"skypilot"` based on environment heuristics. You can force a value by setting `ENVIRONMENT`. Related helpers:

| Variable | Default | Notes |
|----------|---------|-------|
| `DATA_PATH` | Resolved via `config.get_data_path()` | Prefers `ARC_DATA_PATH`/`DATA_PATH`, falls back to Kaggle dataset if present, then `src/tests/test_data.json`. |
| `RELOAD_PATH` | `./model_fine_tuned` | Destination for fine-tuned checkpoints. On Kaggle this maps to `/kaggle/working/model_fine_tuned`. |
| `SUBMISSION_PATH` | `submission.json` | Written in the current working directory (e.g., `/kaggle/working/submission.json`). |
| `TRAIN_DATA_DISK_PATH` | `train_dataset_prepared` | TTFT dataset cache. |

## Core Environment Flags

| Setting | Default | Description |
|---------|---------|-------------|
| `TEST_MODE` | `False` | Enables reduced dataset processing for quick checks. |
| `TEST_MODE_NUM_TASKS` | `10` | Number of evaluation tasks to load when `TEST_MODE` is true. |
| `TEST_MODE_TASK_IDS` | _empty_ | Optional comma-separated list (or JSON list) of specific task IDs to run. |
| `TEST_MODE_TTT_ITEMS` | `200` | Maximum TTFT samples per model in test mode. |
| `TEST_MODE_INFERENCE_ITEMS` | `200` | Maximum inference samples per model in test mode. |
| `GLOBAL_TTT_ENABLED` | `True` | Master toggle for test-time training. |
| `GLOBAL_TTT_SAMPLES` | `42000` | TTFT sample budget when not in test mode. |
| `GLOBAL_INF_SAMPLES` | `20000` | Inference sample budget when not in test mode. |
| `EXPAND_FACTOR` | `0` | Optional augmentation expansion multiplier; leave at zero unless experimenting. |
| `PRUNE_FACTOR` | `0` | Optional augmentation pruning multiplier; leave at zero unless experimenting. |
| `SCALING_ENABLED` | `False` | Turns on the multi-phase scaling harness. |
| `SCALING_PHASES` | _empty_ | Comma-separated list of scaling phases to run when scaling is enabled. |
| `PRESERVE_FINETUNED_MODEL` | `False` | If true, skips cleanup of fine-tuned checkpoints. |
| `SAVE_STEPS` | `None` | Overrides the trainer `save_steps` interval when provided. |
| `SE` | `1` | Self-ensemble count forwarded to model configs. |
| `GROUP_SIZE` | `None` | TTFT grouping override; when unset the config determines the grouping. |
| `USE_TPU` | `False` | Forces TPU/Flax execution. |
| `USE_FLAX_GPU` | `False` | Enables Flax on GPU; implies `USE_FLAX`. |
| `USE_FLAX` | Derived | Auto-enabled when TPU or Flax GPU modes are active. |
| `TOTAL_TIME` | `999*60*60` seconds | Maximum wall-clock budget; override via `TOTAL_TIME_HOURS` or `TOTAL_TIME_MINUTES`. |
| `BUFFER_TIME` | `15*60` seconds | Cool-down period reserved at the end of a run. |
| `DEBUG_MODE` / `VERBOSE_LOGGING` | `False` | Enable additional stdout logging. |

All values accept JSON literals (e.g., `true`, `false`, lists) or plain strings; boolean helpers recognise common aliases such as `1`, `yes`, and `on`.

## Model Selection and Overrides

Model metadata lives in `src/modules/config/model_configs/`. By default the following modules are loaded:

```
codet5_small.py
qwen3_06b.py
codet5_large.py
codet5_large_v2.py
codet5_large_v3.py
coda_instruct_b200.py
coda_instruct_kaggle.py
dream_coder_7b.py
```

Each module exposes one or more model entries, and entries marked with `DEFAULT_ACTIVE = True` become part of `config.MODEL_PATHS`. Key override options:

- Set `MODEL_CONFIG_MODULES` to a comma-separated list (or JSON list) of modules to load. Leading dots treat names as relative to `model_configs`. Example: `MODEL_CONFIG_MODULES="codet5_large,qwen3_06b"`.
- Set `MODEL_PATHS` to an explicit list to bypass module defaults. Provide a JSON list (`["/path/a","/path/b"]`) or comma-separated string.
- Edit the individual module files to change default hyperparameters or add new models. Each entry populates `config.MODEL_SETTINGS[model_path]`.

When running in a notebook, you can still call `config.apply_notebook_config(model_settings=...)` for ad-hoc overrides, but environment variables and module edits are the recommended mechanisms.

## Augmentation Configuration

Augmentation defaults are defined in `src/modules/config/augmentation.py`. The dictionary `config.AUGMENTATION_CONFIG` can be patched by editing that module or by passing overrides to `config.apply_notebook_config(augmentation_config=...)`. Grid-search helpers in `config.grid_search` detect list-valued augmentation parameters for combinatorial sweeps.

## Advanced Settings

### Pretraining inputs

The training block in each model config honours several convenience environment variables:

- `PRETRAINING_DATA_DIR` / `training.pretrain_dir` – directory containing prompt/answer files (`.csv`, `.csv.gz`, `.json`, `.jsonl`, `.ndjson`).
- `PRETRAINING_DATA_FILE` / `training.pretrain_file` – single file source.
- `PRETRAINING_EXAMPLES` – target number of pretraining rows; accepts `-1` or tokens such as `unlimited` for open-ended sampling.
- `PRETRAINING_STEPS` – hard cap on trainer steps; accepts `-1` to disable.
- `PRETRAINING_CSV_FIELD_LIMIT` – increases Python's CSV field size limit when working with wide records.
- `PRETRAINING_SEED`, `PRETRAINING_LR_RESET_EXAMPLES`, and related keys map directly onto helper utilities in `env.py` and are forwarded to the orchestrator.
- `RE_ARC_PRETRAIN=1` enables RE-ARC synthesis via the `training.rearc_pretraining` block; include/exclude lists are respected.

### LoRA adapters

Model configs include a `training.lora` block matching `peft.LoraConfig`. Enable adapters by setting `training.lora.enabled` to `True` inside the model file or by overriding the key when applying notebook-config overrides. Dependencies are listed in `requirements.txt` and `requirements.cluster.txt`.

### Prompt prefixes

Seq2seq models that require prompt sentinels can declare `general.prompt_settings` with `general_prefix` and `refine_prefix`. Tokenizers auto-register additional special tokens, and the runtime applies prefixes consistently during TTFT, inference, and after-vote refinement.

### Model parallelism

Large models can enable the `general.model_parallel` block to pass arguments such as `device_map="auto"`, `max_memory`, or `offload_folder` to `from_pretrained`. The loader skips these hints when `WORLD_SIZE > 1` unless `allow_multi_process` is explicitly set.

## Development Workflow Reminders

1. Edit configuration defaults under `src/modules/config/` when changing shared behaviour.
2. Use environment variables or `.env` for experiment-specific tweaks.
3. Run locally with `python -m src.main` (or `make run`). Use `make run-test` or `TEST_MODE=true python -m src.main` for quick checks.
4. For Kaggle uploads, sync changes with `./update_dataset.sh "message"`; notebooks copy the code from the dataset before executing.

This guide focuses on configuration. See `docs/GRID_SEARCH_GUIDE.md` for sweep tooling, `docs/REFINER.md` for span-corruption refinement settings, and `docs/AUGMENTATION_GUIDE.md` for augmentation details.
