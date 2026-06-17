# ARC Prize 2026 - Qwen4B + CodeT5 Policy Grid
#
# Kaggle keeps the target slug as a script kernel, so this script mirrors the
# submission notebook by bootstrapping the code dataset and executing the
# notebook's runtime/config/main cells.

from pathlib import Path
import json
import os
import shutil
import zipfile


# USER CONFIG - edit this block before saving/running on Kaggle.
# Values are environment defaults: an already-set Kaggle environment variable wins.
USER_CONFIG = {
    # Runtime path: external_parallel is the current 4-GPU HF worker pool.
    "NVARC_FAST_RERANK_PATHWAY": "external_parallel",  # external_parallel, vllm, or internal
    "DEFAULT_QWEN_MODEL_NAME": "qwen3_4b_grids15_sft139",
    "NVARC_MODEL_PATH": "",  # leave blank for auto-detect from attached Kaggle model
    "MODEL_CONFIG_MODULES": "nvarc_qwen3_4b,codet5_large",

    # Scope and time. Kaggle rerun defaults TEST_MODE to false if left unset.
    "TEST_MODE": "",  # blank = auto; set true for smoke, false for full rerun
    "TEST_MODE_NUM_TASKS": "10",
    "TEST_MODE_TASK_IDS": "",  # blank = sample TEST_MODE_NUM_TASKS challenges (no fixed ids)
    "TEST_MODE_TTT_ITEMS": "40",
    "TEST_MODE_INFERENCE_ITEMS": "40",
    "GLOBAL_TTT_SAMPLES": "10000",
    "GLOBAL_INF_SAMPLES": "5000",
    "TOTAL_TIME_HOURS": "",  # blank = 12 on rerun, 1.0 local/editor
    "BUFFER_TIME_MINUTES": "",  # blank = 15 on rerun, 2 local/editor

    # NVARC Qwen TTT / inference (private-rerun defaults).
    "NVARC_MAX_SEQ_LENGTH": "5120",
    "NVARC_TRAIN_AUGS": "4",
    "NVARC_EVAL_AUGS": "2",
    "NVARC_TRAIN_NUM_PROCESSES": "4",
    "NVARC_TRAIN_BATCH_SIZE": "1",
    "NVARC_GRADIENT_ACCUMULATION_STEPS": "1",
    "NVARC_EVAL_BATCH_SIZE": "8",
    "NVARC_NOTEBOOK_DFS_BATCH_SIZE": "8",
    "NVARC_LORA_R": "64",
    "NVARC_LORA_ALPHA": "128",
    "NVARC_LEARNING_RATE": "1e-4",
    "NVARC_LOAD_IN_4BIT": "0",
    "NVARC_LEFT_TRUNCATION": "true",
    # Leave support-pair caps unset to use all task train examples.
    "NVARC_MAX_SUPPORT_PAIRS": "",
    "NVARC_MAX_TTT_PROMPT_TOKENS": "",
    "NVARC_MAX_INFERENCE_PROMPT_TOKENS": "",

    # Consensus / policy grid.
    "NVARC_CONSENSUS_SYNTHESIS_ENABLED": "true",
    "NVARC_CONSENSUS_POLICY": "qcons4v_fusion2div",
    "NVARC_CONSENSUS_QWEN_TOP_K": "4",
    "NVARC_CONSENSUS_QWEN_WEIGHT_MODE": "votes",
    "NVARC_CONSENSUS_QWEN_MIN_AGREEMENT": "0.94",
    "NVARC_CONSENSUS_MIN_GROUP_SIZE": "2",
    "NVARC_CONSENSUS_FUSION_QWEN_WEIGHT": "1.0",
    "NVARC_CONSENSUS_FUSION_CODET5_WEIGHT": "1.0",
    "NVARC_CONSENSUS_FUSION_BOTH_WEIGHT": "0.0",
    "NVARC_CONSENSUS_FUSION_DIVERSITY_PENALTY": "0.6",
    "NVARC_CONSENSUS_FUSION_DIVERSE_WINDOW": "16",

    # CodeT5 large side (private-rerun defaults).
    "CODET5_PROMPT_FORMAT": "legacy",
    "CODET5_GENERATION_MODE": "standard",
    "CODET5_NVARC_NOTEBOOK_RERANK_ENABLED": "false",
    "CODET5_USE_NOTEBOOK_RUNNER": "false",
    "CODET5_NVARC_NOTEBOOK_NUM_GUESSES": "2",
    "CODET5_USE_BF16_TRAINING": "true",
    "CODET5_USE_MIXED_PRECISION_INFERENCE": "true",
    "CODET5_EVAL_BATCH_SIZE": "8",
    "CODET5_LEARNING_RATE": "2e-5",
    "CODET5_LEFT_TRUNCATION": "true",
    "CODET5_MAX_SUPPORT_PAIRS": "",
    # Private-rerun CodeT5 budgets; blank falls back to GLOBAL_* (TEST_MODE uses TEST_MODE_*).
    "CODET5_TTT_ITEMS": "",
    "CODET5_INFERENCE_ITEMS": "",

    # Offline runtime install behavior.
    "NVARC_WHEELHOUSE_DATASET": "arc2026-nvarc-wheelhouse",
    "NVARC_WHEELHOUSE_OVERLAY_DATASET": "arc2026-nvarc-wheelhouse-overlay",
    "NVARC_ALLOW_INTERNET_INSTALL": "0",
    "NVARC_ALLOW_RUNTIME_UNINSTALLS": "0",
    "NVARC_STRICT_WHEEL_COMPAT": "0",
    "WANDB_DISABLED": "true",
    "WANDB_MODE": "disabled",

    # Optional data override.
    "ARC_DATA_PATH_OVERRIDE": "",
}


def apply_user_config() -> None:
    for key, value in USER_CONFIG.items():
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            os.environ.pop(key, None)
            continue
        os.environ.setdefault(key, text)
    print("Editable USER_CONFIG applied. Fast pathway:", os.environ.get("NVARC_FAST_RERANK_PATHWAY", "external_parallel"))
    print(
        "TEST_MODE task scope:",
        f"ids={os.environ.get('TEST_MODE_TASK_IDS', '<sample>')}, "
        f"num_tasks={os.environ.get('TEST_MODE_NUM_TASKS', '<default>')}",
    )


def copy_code_dataset() -> None:
    owner = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
    dataset_candidates = [
        Path("/kaggle/input/arc2026-solution-code"),
        Path("/kaggle/input/datasets") / owner / "arc2026-solution-code",
    ]
    dataset_root = next((candidate for candidate in dataset_candidates if candidate.exists()), dataset_candidates[0])
    working_root = Path(".")

    if not dataset_root.exists():
        raise FileNotFoundError(f"Code dataset not mounted. Checked: {dataset_candidates}")

    for name in ["src", "scripts", "notebooks", "data", "docs", "external", "tools"]:
        zip_path = dataset_root / f"{name}.zip"
        dir_path = dataset_root / name
        dst_path = working_root / name
        if dst_path.exists():
            shutil.rmtree(dst_path)
        if zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(working_root)
            print(f"Extracted {zip_path}")
        elif dir_path.exists():
            shutil.copytree(dir_path, dst_path)
            print(f"Copied {dir_path}/")

    for name in ["requirements.txt", "README.md", ".gitignore", "Makefile", "pyproject.toml", "entry_points.md"]:
        src = dataset_root / name
        if src.exists():
            shutil.copy2(src, working_root / name)
            print(f"Copied {src}")

    if not (working_root / "src").exists():
        raise FileNotFoundError(f"src was not found in the mounted code dataset: {dataset_root}")


def execute_notebook_cells() -> None:
    notebook_path = Path("notebooks/arc2026-qwen4b-codet5-policy-grid-kaggle.ipynb")
    notebook = json.loads(notebook_path.read_text())
    globals_dict = globals()
    # Cell 1 is copy_code_dataset, already handled above. Execute every later
    # code cell so adding an editable config cell does not break script runs.
    for cell_index, cell in enumerate(notebook["cells"]):
        if cell_index == 1:
            continue
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source") or [])
        print(f"\n===== Executing {notebook_path} cell {cell_index} =====")
        exec(compile(source, f"{notebook_path}#cell{cell_index}", "exec"), globals_dict)


apply_user_config()
copy_code_dataset()
execute_notebook_cells()
