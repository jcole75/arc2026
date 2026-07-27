# ARC Prize 2025 – Code Entry Points (Kaggle B8)

This document lists the commands required to run, train, and score this solution, following Kaggle’s B8 “entry_points” guideline. The same code path is used locally and on Kaggle; configuration is controlled via `.env` and environment variables.

## 0. Environment Setup

- Create and activate a virtualenv, then install dependencies:
  - `python3 -m venv .venv && source .venv/bin/activate`
  - `pip install -r requirements.txt`
- Copy the example configuration and adjust as needed:
  - `cp .env.example .env`
  - For **local testing**, the default `.env` in this repo points to a small evaluation JSON and reasonable test-mode limits.
  - For **Kaggle**, the notebook `notebooks/mindsai-tufa-2025-kaggle.ipynb` sets the environment variables so that `make run` uses the official ARC inputs and competition paths (e.g., `ARC_DATA_PATH`, `MODEL_CONFIG_MODULES`, `MODEL_PATHS`, log directories).
  - The `.env.example` file contains the same base settings used with the Kaggle submission notebook, so copying it to `.env` is a good starting point for both local runs and Kaggle.

## 1. Prediction / Submission Generation (Primary Kaggle Entry Point)

This is the main entry point used for Kaggle submissions. It loads the ARC tasks, runs the full TTT + inference pipeline, and writes `submission.json` in the project root.

- **Command (local or Kaggle):**
  - `make run`
- **Behavior:**
  - Reads configuration from `.env` and environment variables.
  - Uses `src/main.py` as the orchestrator.
  - When running on Kaggle with the notebook’s settings, `ARC_DATA_PATH` points to the competition JSON (`/kaggle/input/arc-prize-2025/...`), and `SUBMISSION_PATH` defaults to `submission.json` in the working directory (Kaggle will pick this up automatically).
- **Fast sanity check (optional):**
  - `make run-test`
  - Runs the same pipeline in TEST_MODE with a reduced number of tasks for quick validation.

## 2. Training / Pretraining with `mindware/arc-agi-mega`

Training is handled through the main orchestrator with per-model configs. For pretraining on the Hugging Face dataset `mindware/arc-agi-mega` (the “mindsai/arc-agi-mega” dataset referenced in the paper), use the dedicated model config `codet5_660m_arcmega.py`.

### 2.1 Config File Used for ARC Mega

- Config module: `src/modules/config/model_configs/codet5_660m_arcmega.py`
  - Enables the `training.hf_pretraining` block pointing to `dataset_name="mindware/arc-agi-mega"`.
  - Configures ARC + non-ARC splits via `arc_mindsai` / `non_arc_mindsai` partitions.
  - Uses Hugging Face `datasets` with streaming by default.

### 2.2 Pretraining Entry Point (CodeT5 660M on ARC Mega)

This serves as the **training entry point** analogous to `train.py` in the Kaggle docs. It launches the pretraining phase for the CodeT5 660M model using the ARC Mega dataset configuration above.

- **Environment:**
  - Ensure `datasets` and `transformers` are installed (already in `requirements.txt`).
  - Authenticate with Hugging Face if required:
    - `huggingface-cli login` or set `HF_TOKEN`.
- **Key environment variables:**
  - `MODEL_CONFIG_MODULES=codet5_660m_arcmega`
    - Selects the ARC Mega configuration.
  - `PRETRAINING_EXAMPLES=2000000` (example)
    - Number of pretraining records to sample; adjust for your budget (`unlimited` or `-1` to stream indefinitely).
  - Optionally set:
    - `ARC_PRETRAINED_DIR` – where checkpoints are saved (defaults to `./model_pretrained`).
    - `ARC_LOG_DIR` / `ARC_TRAINING_LOG_DIR` – for run and CSV training logs.
- **Command (training / pretraining entry point):**
  - `MODEL_CONFIG_MODULES=codet5_660m_arcmega PRETRAINING_EXAMPLES=2000000 python -m src.main`
- **Behavior:**
  - Uses the `codet5_660m_arcmega` model config to stream pretraining data from `mindware/arc-agi-mega`.
  - Runs the pretraining phase before downstream TTT/inference phases, saving checkpoints under `${ARC_PRETRAINED_DIR}`.
  - The same command works on Kaggle (with GPU) once `HF_TOKEN` and any dataset access are configured.

If you prefer a dedicated script-style entry point, you can wrap the command above in a notebook cell or shell script named `train.py`, but the canonical entry point for this repo is `python -m src.main` with `MODEL_CONFIG_MODULES=codet5_660m_arcmega`.

## 3. Additional Utility Entry Points

These commands are not required for Kaggle submissions but are useful for validation and analysis.

- **Basic tests (imports + simple dataset checks):**
  - `make test`
- **Full test suite:**
  - `make test-full`
- **Manual scoring of a submission file:**
  - `make score SUBMISSION=path/to/submission.json`
  - Uses `scripts/score_submission.py` and, if available, solution files to compute the ARC score.
- **Scoring visualization web server:**
  - `make serve` (optionally `PORT=8000`)
  - Serves HTML reports from `scoring_visualizations/`.

## 4. Summary

- **Prediction / Kaggle submission:** `make run`
- **Fast sanity check:** `make run-test`
- **ARC Mega pretraining (training entry point):** `MODEL_CONFIG_MODULES=codet5_660m_arcmega PRETRAINING_EXAMPLES=... python -m src.main`
- **Scoring utilities:** `make score ...`, `make serve`

## 5. DRM VICReg Kaggle entry point

DRM uses its own native full-weight TTT and AIRV evaluator. The dedicated
Kaggle script is `notebooks/arc-2026-drm-kaggle.py`; it invokes
`drm/DenoisingRecursionModels/kaggle_drm_runner.py`, schedules independent
task cohorts over L4x4, and writes `/kaggle/working/submission.json` after
every completed cohort. Use `DRM_TASK_GROUP_SIZE=all` for the paper's joint
task grouping, `auto` for a dynamic queue with two cohort waves per available
L4, or `1` for per-task TTT. The default TTT auxiliary is support-state VICReg.
The default `DRM_TTT_BUDGET_MODE=per-task` normalizes the update budget across
those group sizes; use `per-cohort` only when each chunk should receive the
full step cap.
`DRM_TTT_SNAPSHOT_EVERY=0` uses the final EMA checkpoint only; a positive
optimizer-step interval enables cumulative snapshot AIRV voting.

- **Push command:** `make push-drm-kaggle-kernel`
- **Checkpoint asset:** `make upload-drm-checkpoint ARGS="--source /path/to/step_N"`
- **Offline dependencies:** `make build-drm-wheelhouse && make upload-drm-wheelhouse`
- **Required assets:** `arc2026-solution-code` plus a mounted DRM checkpoint
  dataset; attach `arc2026-drm-wheelhouse` if the base Kaggle image is missing
  the small Hydra/DRM dependencies.

These entry points are sufficient for reproducing the Kaggle solution and for extending it with additional training on the `mindware/arc-agi-mega` dataset.
