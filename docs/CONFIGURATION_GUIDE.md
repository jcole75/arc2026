# Configuration Guide - ARC 2025 Solution

## 🎯 Overview

Your ARC 2025 solution now supports **dual configuration modes** to give you maximum flexibility:

1. **Notebook Configuration** - Configure directly in Kaggle notebook (no re-uploads needed)
2. **Local Configuration** - Use the `src/modules/config/` package for local development

## 🚀 Kaggle Notebook Configuration (Recommended)

### Quick Setup
Simply edit the `NOTEBOOK_CONFIG` section at the top of your Kaggle notebook:

```python
NOTEBOOK_CONFIG = {
    # Test Mode Settings
    'TEST_MODE': False,  # Change to True for testing
    'TEST_MODE_NUM_TASKS': 5,
    'TEST_MODE_TTT_ITEMS': 1000,
    'TEST_MODE_INFERENCE_ITEMS': 1000,
    
    # Model Configuration - UPDATE THESE PATHS
    'MODEL_PATHS': [
        '/kaggle/input/your-model-dataset/model1',
        '/kaggle/input/your-other-model/model2',
    ],
    
    # Global Settings
    'GLOBAL_TTT_ENABLED': True,
    'EXPAND_FACTOR': 0,
    'PRUNE_FACTOR': 0,
    
    # Filtering Thresholds
    'Z_SCORE_THRESHOLD': 1.5,
    'MIN_VOTES_SINGLE_PRED': 7,   # Production: 7, Test: 2
    'MIN_VOTES_AMBIGUOUS': 10,    # Production: 10, Test: 2
}
```

### Benefits
- ✅ **No Re-uploads Needed** - Change settings instantly
- ✅ **Quick Testing** - Switch test/production mode easily
- ✅ **Visible Configuration** - Settings are clear in notebook
- ✅ **Model Path Updates** - Change model inputs without dataset changes

### Configuration Options

#### Test vs Production Mode
```python
# For quick testing with small dataset
'TEST_MODE': True,
'TEST_MODE_NUM_TASKS': 5,

# For full competition run
'TEST_MODE': False,
```

#### Model Configuration
```python
'MODEL_PATHS': [
    '/kaggle/input/lt5-arc',              # Your LT5 model
    '/kaggle/input/codet5-large',         # Your CodeT5 model
    '/kaggle/input/your-custom-model',    # Any other models
],
```

#### TTT (Test-Time Training) Settings
```python
'GLOBAL_TTT_ENABLED': True,    # Enable/disable TTT globally
'TEST_MODE_TTT_ITEMS': 1000,   # TTT examples in test mode
```

#### Filtering Settings
```python
# Confidence filtering thresholds
'Z_SCORE_THRESHOLD': 1.5,
'MIN_VOTES_SINGLE_PRED': 7,    # Min votes to filter single prediction
'MIN_VOTES_AMBIGUOUS': 10,     # Min votes for ambiguous predictions
```

## 🏠 Local Development Configuration

### For Local Testing
Edit `src/modules/config/env.py` (environment flags) and `src/modules/config/models.py` (model paths/settings):

```python
# Test mode for local development
TEST_MODE = True
TEST_MODE_NUM_TASKS = 3

# In src/modules/config/models.py set local model paths, e.g.
MODEL_PATHS = ['/path/to/your/local/models/model1']

# Local data path (create test data)
DATA_PATH = '/path/to/test_data.json'
```

### Running Locally
```bash
# Test imports and basic functionality
python3 test_local_run.py

# Run full solution locally (with proper environment)
python3 main.py
```

## 🔄 Development Workflow

### Typical Kaggle Workflow
1. **Initial Setup**: Upload dataset once with `./update_dataset.sh`
2. **Configuration**: Edit `NOTEBOOK_CONFIG` in Kaggle notebook
3. **Testing**: Set `TEST_MODE: True`, run notebook
4. **Production**: Set `TEST_MODE: False`, update model paths, run
5. **Code Changes**: Only re-upload dataset when changing Python code

### Typical Local Workflow  
1. **Edit Code**: Modify modules in `modules/`
2. **Configure**: Edit `src/modules/config/` for local settings
3. **Test**: Run `python3 test_local_run.py` or `python3 main.py`
4. **Upload**: Use `./update_dataset.sh "description"` when ready

## 📋 Configuration Reference

### All Available Settings

| Setting | Description | Default | Notes |
|---------|-------------|---------|-------|
| `TEST_MODE` | Enable test mode | `False` | Reduces dataset size |
| `TEST_MODE_NUM_TASKS` | Tasks in test mode | `5` | Small number for testing |
| `TEST_MODE_TTT_ITEMS` | TTT items in test | `1000` | Reduced for speed |
| `TEST_MODE_INFERENCE_ITEMS` | Inference items in test | `1000` | Reduced for speed |
| `MODEL_PATHS` | List of model paths | `['/kaggle/input/lt5-arc']` | **UPDATE THIS** |
| `GLOBAL_TTT_ENABLED` | Enable TTT globally | `True` | Test-time training |
| `EXPAND_FACTOR` | Augmentation expansion | `0` | Advanced setting |
| `PRUNE_FACTOR` | Augmentation pruning | `0` | Advanced setting |
| `Z_SCORE_THRESHOLD` | Confidence filtering | `1.5` | Statistical threshold |
| `MIN_VOTES_SINGLE_PRED` | Single pred filter | `7` (prod), `2` (test) | Consensus threshold |
| `MIN_VOTES_AMBIGUOUS` | Ambiguous filter | `10` (prod), `2` (test) | Ambiguity threshold |

### Pretraining Inputs (opt-in)
- Enable RE-ARC synthesis with `training.rearc_pretraining.enabled` or `RE_ARC_PRETRAIN=1`; the helper honours include/exclude lists and limits from the model config or environment.
- Provide a directory of prompt/answer files via `training.pretrain_dir` (defaults to the `PRETRAINING_DATA_DIR` environment variable when unset). Random sampling spans `.csv`, `.csv.gz`, `.json`, `.jsonl`, and `.ndjson` files.
- Provide a single CSV/JSON file via `training.pretrain_file` (visualization tooling also checks `PRETRAINING_DATA_FILE`).
- Set `training.pretraining_examples` (or `PRETRAINING_EXAMPLES`) to target an exact number of rows; the orchestrator derives the step budget automatically based on the effective global batch size. Use `unlimited` (or `-1`) to keep sampling without a hard cap.
- When `training.rearc_pretraining.enabled` is set, the loader keeps sampling (and, if needed, repeats records) until the requested example count is met—no more juggling RE-ARC `limit`/`record_limit`/`epochs` knobs.
- Legacy knobs `training.pretraining_record_limit` / `PRETRAINING_RECORD_LIMIT` continue to work and take effect when `pretraining_examples` is not provided.
- Optionally set `training.pretraining_steps` / `PRETRAINING_STEPS` when you need to hard-cap the Hugging Face trainer even if more data is available. Set it to `unlimited` (or `-1`) to remove the cap so training runs until you manually stop it.
- Reset learning-rate schedules with `training.lr_reset_examples` (global), `LR_RESET_EXAMPLES`, or `PRETRAINING_LR_RESET_EXAMPLES` when you want warm restarts based on processed examples.
- Toggle `general.enable_token_filtering` to allow/disallow max-length screening for both pretraining and TTT/inference datasets.
- If you ingest CSV files with large serialized grids, raise Python's CSV field limit via `PRETRAINING_CSV_FIELD_LIMIT` to avoid `_csv.Error: field larger than field limit`. The loader reports the actual per-file record counts (first few entries) during the pretraining phase to aid troubleshooting.
- Fix the random order via `training.pretraining_seed` or `PRETRAINING_SEED`.
- Add `training.pretraining_flat_dir: True` (or `PRETRAINING_FLAT_DIR=1`) to write checkpoints directly into `ARC_PRETRAINED_DIR` instead of creating a model-named subdirectory.
- When any source is configured, the pipeline automatically runs pretraining ahead of TTT/inference and loads the resulting checkpoint (default location `${ARC_PRETRAINED_DIR}/<model_basename>`, or `ARC_PRETRAINED_DIR` itself when the flat flag is set).

### LoRA Adapters (optional)
- Every standalone model config under `src/modules/config/model_configs/` now ships with a `training.lora` section describing the suggested rank, scaling, dropout, and target modules for that architecture. The block is disabled by default.
- Toggle adapters by setting `training.lora.enabled: True` (directly in the config, through `MODEL_CONFIG_OVERRIDES`, or from the Kaggle notebook overrides). The orchestrator automatically threads the flags through pretraining, TTFT, and main training runs—no additional wiring is required.
- Extra keys map to `peft.LoraConfig` (`r`, `alpha`, `dropout`, `bias`, `task_type`, `target_modules`, `modules_to_save`, `rank_pattern`, `layers_to_transform`, `use_dora`, etc.). Unsupported values raise a `ValueError` before launch so mistakes surface early.
- The training worker wraps the model with PEFT, reports the fraction of trainable parameters, and, before saving, calls `merge_and_unload()` so the generated checkpoint is a plain Hugging Face model. Inference, AIRV, and ensemble code paths therefore continue to load the merged weights without needing PEFT at runtime.
- Dependencies: `peft` is now part of both `requirements.txt` and `requirements.cluster.txt`; install the refreshed environment before enabling LoRA.
- Each LoRA run logs a breakdown of adapter vs preserved-module trainable parameters so tweaking `r` or `modules_to_save` has an immediate, visible effect in the console.

### Prompt Prefixes (optional)
- Seq2seq models that expect UL2-style sentinels (e.g., T5 Gemma) can declare `general.prompt_settings` under their config. Set `general_prefix` for standard prompts and `refine_prefix` for refinement prompts. Both training and inference automatically prepend the right marker (`<S>`, `<X>`, etc.).
- Prompts generated for pretraining, TTFT, inference, and after-vote refinement all receive the configured prefix. Refinement conversions (`training.refine`) swap the general prefix for the refine prefix so draft prompts start with the correct token.
- Tokenizers automatically register any new bracketed tokens (e.g., `<S>`) and resize the model embeddings when needed, so no manual vocabulary edits are required.

### Model Parallelism (optional)
- Large backbones (Gemma, LLaMA, etc.) now expose a `general.model_parallel` block. Set `enabled: True` and provide any Hugging Face `from_pretrained` kwargs you need (e.g. `device_map: "auto"`, `max_memory`, `offload_folder`, …).
- The loader automatically skips those hints when `WORLD_SIZE > 1` (multi-process Accelerate launches) to avoid clashes with data-parallel sharding. To force model-parallel loading even in a multi-process job, add `allow_multi_process: True`.
- Leave `enabled` at `False` for standard data-parallel runs—the pipeline will continue to replicate models per process the way it always has.

### Automatic Settings
These are set automatically based on environment:

| Setting | Kaggle | Local |
|---------|--------|-------|
| `DATA_PATH` | ARC competition data | `test_data.json` |
| `RELOAD_PATH` | `/kaggle/working/model_fine_tuned` | Local path |
| `SUBMISSION_PATH` | `/kaggle/working/submission.json` | Local path |

## 🔍 How It Works

### Configuration Priority
1. **Kaggle**: Notebook config → overwrites → dataset config
2. **Local**: Uses `src/modules/config/` directly

### Automatic Detection
The system automatically detects:
- **Kaggle Environment**: `/kaggle` directory exists
- **Local Environment**: No `/kaggle` directory

### Configuration Override Process
1. **Copy**: Dataset files copied to `/kaggle/working/`
2. **Override**: Notebook config applied via `apply_notebook_config()` into the config package
3. **Import**: Modules imported with updated config
4. **Execute**: Solution runs with effective configuration

## 💡 Tips & Best Practices

### For Kaggle Competitions
- ✅ Set model paths to your actual Kaggle input datasets
- ✅ Use test mode first to verify everything works
- ✅ Check effective configuration output in notebook
- ✅ Monitor GPU/memory usage in logs

### For Local Development
- ✅ Use smaller test datasets for faster iteration
- ✅ Test with `test_local_run.py` before full runs
- ✅ Keep `src/modules/config/` in version control
- ✅ Use virtual environments for dependencies

### General
- ✅ Always verify model paths are correct
- ✅ Use descriptive update messages when uploading
- ✅ Test both modes before important submissions
- ✅ Keep configuration settings well-documented

## 🆘 Troubleshooting

### Common Issues

#### "Config not applied"
- ✓ Check notebook config syntax
- ✓ Verify `apply_notebook_config()` runs successfully
- ✓ Look for configuration override messages

#### "Model not found"
- ✓ Verify model paths in `MODEL_PATHS`
- ✓ Check models are added as Kaggle inputs
- ✓ Ensure model datasets are public/accessible

#### "Import errors locally"
- ✓ Install dependencies: `pip install -r requirements.txt`
- ✓ Check Python path includes `modules/`
- ✓ Use virtual environment

You now have a flexible, powerful configuration system that adapts to both Kaggle and local development! 🚀
