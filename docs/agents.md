# AI Agent Guide - ARC Prize 2025 Solution

This guide is intended for AI agents working with this codebase. It provides essential information to help you understand the project, navigate its structure, and perform common development tasks.

## 1. Project Overview

This project is a solution for the ARC Prize 2025 competition, which focuses on abstract reasoning challenges. The primary goal is to achieve high accuracy on the ARC-AGI-2 dataset.

Key technologies and strategies employed:
- **Test-Time Training (TTT)**: Fine-tuning models on synthetically generated examples relevant to the current task during inference.
- **Distributed Processing**: Leveraging multiple GPUs for both training and inference, primarily using PyTorch and Accelerate.
- **Ensemble Methods**: Combining predictions from multiple models or multiple runs of the same model.
- **Geometric and Color Augmentations**: Systematically transforming input grids to create diverse training and inference data.

For a comprehensive understanding, refer to `docs/PROJECT_DOCUMENTATION.md`.

## 2. Project Structure

The codebase is organized as follows:

```
arc2025solution/
├── src/                          # Main source package
│   ├── main.py                   # Entry point for the solution pipeline
│   ├── modules/                  # Core functional modules
│   │   ├── config/               # Configuration module directory
│   │   │   ├── __init__.py       # Main config exports and initialization
│   │   │   ├── env.py            # Environment detection and setup
│   │   │   ├── models.py         # Loads modular configs based on MODEL_CONFIG_MODULES
│   │   │   ├── model_common.py   # Shared scoring/grid constants
│   │   │   ├── model_configs/    # Individual model config files
│   │   │   ├── paths.py          # File and directory paths
│   │   │   ├── augmentation.py   # Augmentation configuration
│   │   │   ├── grid_search.py    # Grid search parameters
│   │   │   └── run_logging.py    # Logging configuration
│   │   ├── data_loader.py        # Loads ARC challenge data
│   │   ├── dataset_generator.py  # Generates TTT/inference datasets
│   │   ├── distributed_executor.py # Manages distributed training/inference
│   │   ├── confidence_filter.py  # Filters predictions based on confidence
│   │   ├── submission_handler.py # Creates the final submission file
│   │   ├── transformations.py    # Grid augmentation logic
│   │   └── ...                   # Other specialized modules
│   └── tests/                    # Test scripts and validation data
├── docs/                         # Documentation files (like this one)
│   ├── agents.md                 # This guide
│   ├── CLAUDE.md                 # Specific instructions for Claude-like agents
│   ├── PROJECT_DOCUMENTATION.md  # Detailed project overview
│   └── ...                       # Other guides and references
├── tufa-2025-v4.ipynb           # Primary notebook (Kaggle/local)
├── requirements.txt             # Python dependencies
├── update_dataset.sh            # Script to update Kaggle dataset code
└── README.md                    # General project information
```

- **`src/main.py`**: The main script that orchestrates the entire solution pipeline.
- **`src/modules/`**: Contains all core logic. Each module is specialized for a specific part of the pipeline.
- **`tufa-2025-v4.ipynb`**: The Jupyter notebook used for Kaggle submissions. It handles setup and calls `src/main.py`.
- **`docs/`**: Contains all documentation. `CLAUDE.md` may have more specific instructions tailored to certain agent capabilities.

## 3. Configuration

The solution uses a dual configuration system:

1.  **Notebook Configuration (Kaggle)**: Settings can be modified directly within the `tufa-2025-v4.ipynb` notebook using the `NOTEBOOK_CONFIG` dictionary. This is the primary way to configure runs on Kaggle as it doesn't require re-uploading the codebase.
2.  **Local Configuration (`src/modules/config/`)**: For local development, settings are organized across multiple files in the config module directory:
    - `env.py`: Environment detection and test mode settings
    - `models.py`: Model config loader; imports modules from `model_configs/`
      based on `MODEL_CONFIG_MODULES` env. Defaults to the list defined in
      `.env.example` (codet5_small,codet5_large) but accepts comma-separated
      or JSON lists when overriding. Split configs from `modelslib_b200.py`
      are available as `t5gemma_2b`, `arc_lt5_xl_mod`,
      `arc_codet5_large_ar_refine`, `meta_llama31_8b_instruct`, and
      `meta_llama32_3b_instruct`.
    - `paths.py`: File and directory path configurations
    - `augmentation.py`: Data augmentation parameters
    - `grid_search.py`: Grid search configuration
    - `run_logging.py`: Logging setup

Key configuration options to be aware of:
-   `TEST_MODE` (boolean): If `True`, runs the solution on a small subset of tasks for faster testing.
-   `MODEL_PATHS` (list of str): Specifies the paths to the pre-trained models. These paths differ between local and Kaggle environments.
-   `GLOBAL_TTT_ENABLED` (boolean): Toggles Test-Time Training globally.
-   Filtering thresholds (e.g., `Z_SCORE_THRESHOLD`, `MIN_VOTES_SINGLE_PRED`): Control how predictions are filtered based on confidence.

Always check `docs/CONFIGURATION_GUIDE.md` for a detailed explanation of all settings.

## 4. Running the Solution

### Local Development
1.  Ensure all dependencies from `requirements.txt` are installed.
2.  Modify configuration files in `src/modules/config/` for your local setup (e.g., model paths in `models.py`, `TEST_MODE` in `env.py`).
3.  Run the solution using: `python -m src.main`

### Kaggle Environment
1.  The `tufa-2025-v4.ipynb` notebook is the entry point.
2.  Code from the associated Kaggle dataset (which you might update using `./update_dataset.sh`) is copied into the working directory.
3.  Configuration is applied via the `NOTEBOOK_CONFIG` dictionary in the notebook.
4.  The notebook then executes the solution pipeline.

## 5. Common Tasks

Refer to `CLAUDE.md` for more detailed, potentially model-specific instructions.

### Adding New Models
1.  Update `MODEL_PATHS` in the configuration (either notebook or `src/modules/config/models.py`).
2.  If the model requires specific settings, update `MODEL_SETTINGS` in `src/modules/config/models.py`.
3.  Ensure the model is compatible with the T5/sequence-to-sequence format expected by the pipeline.

### Debugging
-   Set `TEST_MODE = True` in `src/modules/config/env.py` for faster iterations.
-   Check logs produced by the script, paying attention to distributed worker status.
-   Verify GPU availability and memory usage.
-   Examine the intermediate files or outputs if the pipeline fails.

### Testing Changes
-   Utilize test scripts in `src/tests/` (e.g., `test_run_simple.py`) for local validation before deploying to Kaggle.
-   Always test configuration overrides in the Kaggle notebook environment.

### Clipboard Bundles
- Run `python scripts/copy_files_to_clipboard.py <file...>` to collect file contents with file banners and copy them to the clipboard.
- Use `--preview` to print the payload or `--no-copy` when you only want the report.


## 6. Key Files to Understand

To effectively work on this codebase, familiarize yourself with:
-   **`src/main.py`**: Understand the main execution flow and how different modules are orchestrated.
-   **`src/modules/config/__init__.py`**: Main configuration exports and how the config system is organized.
-   **`src/modules/config/env.py`**: Environment detection and test mode settings.
-   **`src/modules/config/models.py`**: Model configurations, paths, and training/inference settings.
-   **`src/modules/dataset_generator.py`**: Crucial for understanding how training/inference data is prepared, especially for TTT.
-   **`src/modules/distributed_executor.py`**: Explains how training and inference tasks are distributed across hardware.
-   **`tufa-2025-v4.ipynb`**: See how the solution is packaged and run in the Kaggle environment, including configuration overrides.
-   **`docs/ARC_TECHNICAL_REFERENCE.md`**: For details on data formats and evaluation.

## 7. Interaction Workflow

A general workflow for making changes:

1.  **Understand the Goal**: Clearly define what needs to be changed or implemented.
2.  **Plan**: Outline the steps and identify which files/modules will be affected.
3.  **Implement**: Make the necessary code changes in your local environment.
4.  **Test Locally**:
    - Use scripts from `src/tests/` to validate your changes.
    - Run the full pipeline locally with `TEST_MODE = True`.
5.  **Update Kaggle Dataset**: If code changes were made, use `./update_dataset.sh "Your descriptive commit message"` to push changes to the Kaggle dataset.
6.  **Test on Kaggle**: Run the `tufa-2025-v4.ipynb` notebook on Kaggle, first with `TEST_MODE = True` and your changes.
7.  **Validate**: Ensure the changes work as expected in the Kaggle environment and produce the correct output format.
8.  **Iterate**: If issues arise, debug and repeat the process.

## 8. Documentation and Tools

-   **`docs/` directory**: Contains extensive documentation. Start with `DOCUMENTATION_INDEX.md` to find relevant guides.
    -   `PROJECT_DOCUMENTATION.md`: Overall project architecture and strategy.
    -   `CONFIGURATION_GUIDE.md`: Detailed information on all configuration settings.
    -   `INTERACTION_GUIDE.md`: Guide for human developers interacting with the project.
    -   `CLAUDE.md`: Specific instructions that might be more tailored to certain AI assistant capabilities.
-   **`./update_dataset.sh`**: A shell script used to update the code on Kaggle Datasets. This is essential if you modify any Python files in `src/`.
-   **Test Scripts (`src/tests/`)**: Use these to verify parts of the system or the simple pipeline.

## 9. Tips for AI Agents

-   **Understand Data Flow**: The general data flow is: Load ARC tasks -> Augment (geometric/color) -> Generate TTT/Inference datasets -> (Optional TTT Fine-tuning) -> Inference -> Aggregate/Filter predictions -> Format for submission.
-   **Configuration is Key**: Distinguish between local config files (in `src/modules/config/`) and Kaggle (`NOTEBOOK_CONFIG`) configurations. Changes might be needed in one or both.
-   **Leverage `TEST_MODE`**: For most changes, `TEST_MODE = True` will allow for much faster iteration and debugging.
-   **Consult Existing Docs**: Before asking for clarification, review the `docs/` directory. The answer might already be there. `CLAUDE.md` might also contain useful, specific instructions.
-   **Consider Both Environments**: When making changes, think about how they will affect both local execution and Kaggle notebook execution. Paths, available packages, and hardware can differ.
-   **Be Specific About File Paths**: When referring to files, use their full path from the project root (e.g., `src/modules/config/models.py`).
-   **State Assumptions**: If you make any assumptions about the codebase or environment, please state them.
-   **Small, Incremental Changes**: Prefer making small, incremental changes and testing them rather than large, complex modifications.

## 10. Scaling Meta-Tool

- Primary entry point: `python -m tools.scaling_manager` (CLI alias `arc-scale`).
- Key commands: `launch` (SkyPilot submit), `status` (queue overview), `history` (local cache), `menu` (interactive dashboard), `tag` (associate job/task ids), `harvest` (sync logs), `report` (summarise scaling metrics).
- Run templates currently cover `test` (`skypilot/arc_t5gemma_pretrain_test.yaml`) and `full` (`skypilot/arc_t5gemma_pretrain.yaml`); pass a custom YAML path to override.
- `harvest` automatically runs `sky jobs logs <job> --sync-down --no-follow` and copies the staged `~/sky_logs/<task>/scaling/` folder (plus `run_logs/`, `session_logs/`, `training_logs/` when present) into `artifacts/scaling_runs/`.
- Labels double as SkyPilot job names (spaces get replaced with dashes) so queue listings match cached runs.
- State cache stored at `~/.config/arc-scaling/runs.json`.
- `report --update-plan` appends a bullet to `docs/SCALING_RUN_PLAN.md`; include `--note` for contextual remarks.
- `menu` option 6 forwards prompts to Codex via `codex --dangerously-bypass-approvals-and-sandbox` for quick reasoning/execution.
- Command dry runs: `arc-scale launch test --dry-run` (SkyPilot preview), `arc-scale report sample --path <dir>` for local fixture checks.
- Tests: `pytest tools/scaling_manager/tests/test_cli_report.py` exercises report generation and plan updates with the sample fixture.

