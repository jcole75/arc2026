#!/usr/bin/env python3
"""Generate the T5Gemma2 1B longmix support-pack Kaggle submission notebook."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "t5gemma2-1b-longmix-supportpack-kaggle.ipynb"


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


COPY_CODE_CELL = r'''from pathlib import Path
import os
import shutil
import sys
import zipfile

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

root_text = str(working_root.resolve())
if root_text not in sys.path:
    sys.path.insert(0, root_text)
'''


USER_CONFIG_CELL = r'''# USER CONFIG - edit this cell before saving/running on Kaggle.
# Blank TEST_MODE means auto: public visible Kaggle runs use the evaluation split,
# while hidden KAGGLE_IS_COMPETITION_RERUN=true runs use the competition test split.
import os

USER_CONFIG = {
    # Base dataset is the existing private 10k upload; model dataset is the new
    # adapter-only upload for the latest completed longmix checkpoint.
    "T5GEMMA2_BASE_DATASET": "t5gemma2-1b-numericchars-repretrain10k",
    "T5GEMMA2_MODEL_DATASET": "t5gemma2-1b-longmix-chunk0050-adapter",
    "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH": "",  # auto-resolved to a writable adapter copy below
    "MODEL_PATHS": "",  # auto-resolved to the same writable adapter copy below
    "MODEL_CONFIG_MODULES": "t5gemma2_1b_numericchars_giotto",

    # Scope and time. Public visible run: 4 tasks from the 30-task ARC-AGI-2 eval holdout.
    # Hidden private rerun ignores this subset and processes the active test split.
    "TEST_MODE": "",
    "TEST_MODE_NUM_TASKS": "4",
    "TEST_MODE_SAMPLE_SEED": "42",
    "TEST_MODE_TASK_IDS": "16b78196,16de56c4,221dfab4,247ef758",
    "ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS": "true",
    "TOTAL_TIME_HOURS": "12",
    "BUFFER_TIME_MINUTES": "15",

    # Giotto Mode specific settings
    "T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS": "6",
    "T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE": "4",
    "T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K": "16",
    "T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT": "16",
    # 2026-06-30 local 3-parent diagnostic: identity scoring plus TTT cap 192
    # preserved the Top-2 solved set in two repeats and cut model time by 22%+.
    "T5GEMMA2_1B_GIOTTO_SCORING_USE_D4": "false",
    "T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT": "false",
    "T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS": "6",
    "T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS": "4",
    "T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS": "192",
    "T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4": "true",
    "T5GEMMA2_1B_GIOTTO_USE_DYNAMIC_BATCHING": "false",
    "T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE": "20",

    # TTT and grouping scope
    "GLOBAL_TTT_ENABLED": "true",
    "SE": "1",
    "T5GEMMA2_1B_TASK_GROUP_SIZE": "1",
    "T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS": "true",

    # Giotto Task-Parallel Multi-GPU configuration (4 parallel workers, 1 GPU per worker)
    "T5GEMMA2_1B_GIOTTO_FORCE_SINGLE_WORKER": "false",
    "T5GEMMA2_1B_GIOTTO_DISABLE_TASK_SHARDING": "false",
    "T5GEMMA2_1B_GIOTTO_NUM_PROCS": "4",
    "T5GEMMA2_1B_GIOTTO_TRAIN_NUM_PROCESSES": "1",
    "T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE": "8",
    "T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS": "1",
    "T5GEMMA2_1B_GIOTTO_LEARNING_RATE": "",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_ENABLED": "false",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_METRIC": "",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_MODE": "min",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_PATIENCE": "5",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_WARMUP_STEPS": "16",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_MIN_DELTA": "0.002",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_TRAIN_UNTIL_STOP": "false",
    "T5GEMMA2_1B_GIOTTO_EARLY_STOP_MAX_STEPS": "0",
    "T5GEMMA2_1B_TRAIN_NUM_PROCESSES": "1",

    # Per-device training parameters
    "T5GEMMA2_1B_TRAIN_BATCH_SIZE": "1",
    "T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS": "2",
    "T5GEMMA2_1B_EVAL_BATCH_SIZE": "50",
    "T5GEMMA2_1B_USE_DYNAMIC_BATCHING": "false",
    "T5GEMMA2_1B_MAX_TOKENS_PER_BATCH": "120000",
    "T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE": "128",
    "T5GEMMA2_1B_MAX_INPUT_LENGTH": "2048",
    # Blank Giotto length values mirror the generic T5Gemma2 values below.
    # Set these explicitly for a Giotto-only context test.
    "T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH": "",
    "T5GEMMA2_1B_MAX_TARGET_LENGTH": "1024",
    "T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH": "",
    "T5GEMMA2_1B_MAX_GENERATION_LENGTH": "1024",
    "T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH": "",
    "T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING": "true",
    "T5GEMMA2_1B_LEFT_TRUNCATION": "true",
    "T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS": "-1",
    "T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS": "-1",
    "T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE": "original",
    "T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE": "original",
    "T5GEMMA2_1B_TTT_SUPPORT_PACK_POLICY": "anchor_then_left_trunc",
    "T5GEMMA2_1B_INFERENCE_SUPPORT_PACK_POLICY": "anchor_then_left_trunc",
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS": "true",
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK": "none",
    "T5GEMMA2_1B_SAFE_UNIFORM_CROP": "1",
    "T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP": "1",
    # Grouped TTT batching is a single-process paired-batch experiment. Leave it
    # off here because DDP needs the default distributed sampler.
    "T5GEMMA2_1B_GROUP_TTT_BATCHES": "false",
    "T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT": "false",
    "T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS": "false",
    "T5GEMMA2_1B_FAST_BACKEND": "transformers",

    # Runtime hygiene.
    "ARC_DISABLE_UNSLOTH_IMPORT": "1",
    "ARC_FORCE_T5GEMMA2_DROPVISION_PATCH": "1",
    "ARC_T5GEMMA2_REWRITE_ENCODER_LORA_NAMESPACE": "0",
    "ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING": "0",
    "ACCELERATE_USE_FSDP": "false",
    "ACCELERATE_USE_DEEPSPEED": "false",
    "ACCELERATE_USE_MEGATRON_LM": "false",
    "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
    "PRESERVE_FINETUNED_MODEL": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_DATASETS_DISABLE_MEMORY_MAPPING": "1",
    "WANDB_DISABLED": "true",
    "WANDB_MODE": "disabled",
}


for key, value in USER_CONFIG.items():
    if value is None:
        continue
    text = str(value).strip()
    if not text:
        os.environ.pop(key, None)
    else:
        os.environ[key] = text

for giotto_key, base_key in [
    ("T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH", "T5GEMMA2_1B_MAX_INPUT_LENGTH"),
    ("T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH", "T5GEMMA2_1B_MAX_TARGET_LENGTH"),
    ("T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH", "T5GEMMA2_1B_MAX_GENERATION_LENGTH"),
    ("T5GEMMA2_1B_GIOTTO_TTT_MAX_SUPPORT_PAIRS", "T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS"),
    ("T5GEMMA2_1B_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS", "T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS"),
]:
    if not os.environ.get(giotto_key) and os.environ.get(base_key):
        os.environ[giotto_key] = os.environ[base_key]

rerun_value = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
is_rerun = rerun_value in {"1", "true", "t", "yes", "y", "on"}
os.environ.setdefault("TEST_MODE", "false" if is_rerun else "true")

print("Editable USER_CONFIG applied.")
print("KAGGLE_IS_COMPETITION_RERUN:", os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "<unset>"))
print("MODEL_CONFIG_MODULES:", os.environ.get("MODEL_CONFIG_MODULES"))
print("T5GEMMA2_BASE_DATASET:", os.environ.get("T5GEMMA2_BASE_DATASET"))
print("T5GEMMA2_MODEL_DATASET:", os.environ.get("T5GEMMA2_MODEL_DATASET"))
print("TEST_MODE:", os.environ.get("TEST_MODE", "<unset>"))
print("T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH:", os.environ.get("T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH"))
print("T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH:", os.environ.get("T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH"))
print("T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH:", os.environ.get("T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH"))
print("T5GEMMA2_1B_GIOTTO_TTT_MAX_SUPPORT_PAIRS:", os.environ.get("T5GEMMA2_1B_GIOTTO_TTT_MAX_SUPPORT_PAIRS"))
print("T5GEMMA2_1B_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS:", os.environ.get("T5GEMMA2_1B_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS"))
print("T5GEMMA2_1B_SAFE_UNIFORM_CROP:", os.environ.get("T5GEMMA2_1B_SAFE_UNIFORM_CROP"))
print("T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP:", os.environ.get("T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP"))
print("T5Gemma public TTT/AIRV:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP"), os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5Gemma private TTT/AIRV:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP"), os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
'''


MODEL_RESOLVE_CELL = r'''import json
import os
from pathlib import Path
import shutil
from collections import Counter
from src.modules.t5gemma_dropvision import sanitize_t5gemma2_dropvision_config_dict

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

owner = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()

def resolve_dataset_root(dataset_name: str) -> Path:
    dataset_slug = dataset_name.split("/")[-1]
    candidates = [
        Path("/kaggle/input") / dataset_slug,
        Path("/kaggle/input/datasets") / owner / dataset_slug,
    ]
    root = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    if not root.exists():
        raise FileNotFoundError(f"Dataset not mounted for {dataset_name!r}. Checked: {candidates}")
    return root

base_dataset = os.environ.get("T5GEMMA2_BASE_DATASET", "t5gemma2-1b-numericchars-repretrain10k").strip()
model_dataset = os.environ.get("T5GEMMA2_MODEL_DATASET", "t5gemma2-1b-longmix-chunk0050-adapter").strip()
base_dataset_root = resolve_dataset_root(base_dataset)
adapter_dataset_root = resolve_dataset_root(model_dataset)

base_path = base_dataset_root / "base"
adapter_path = adapter_dataset_root / "adapter"
if not adapter_path.exists() and (adapter_dataset_root / "adapter_config.json").is_file():
    adapter_path = adapter_dataset_root
if not (base_path / "config.json").is_file():
    raise FileNotFoundError(f"Base model config not found under {base_path}")
if not (adapter_path / "adapter_config.json").is_file():
    raise FileNotFoundError(f"Adapter config not found under {adapter_path}")

runtime_base = Path("/kaggle/working/t5gemma2_1b_numericchars_base_textonly_runtime")
if runtime_base.exists() or runtime_base.is_symlink():
    if runtime_base.is_symlink() or runtime_base.is_file():
        runtime_base.unlink()
    else:
        shutil.rmtree(runtime_base)
runtime_base.mkdir(parents=True, exist_ok=True)

def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.symlink(src, dst, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)

for child in base_path.iterdir():
    if child.name in {"config.json", "nvarc_export_metadata.json"}:
        continue
    link_or_copy(child, runtime_base / child.name)

base_config = json.loads((base_path / "config.json").read_text())
sanitized = sanitize_t5gemma2_dropvision_config_dict(base_config)
(runtime_base / "config.json").write_text(json.dumps(base_config, indent=2) + "\n")
(runtime_base / "nvarc_export_metadata.json").write_text(
    json.dumps({"vision_tower_dropped": True, "sanitized_for_kaggle_runtime": True}, indent=2) + "\n"
)
if not sanitized:
    print("Warning: T5Gemma2 base config did not require dropvision sanitization.")

runtime_adapter = Path("/kaggle/working/t5gemma2_1b_longmix_supportpack_adapter_runtime")
if runtime_adapter.exists():
    shutil.rmtree(runtime_adapter)
shutil.copytree(adapter_path, runtime_adapter)

def rewrite_t5gemma2_encoder_lora_namespace(adapter_dir: Path) -> None:
    """Legacy emergency rewrite for incompatible T5Gemma2 encoder LoRA namespaces.

    The current text-only dropvision patch exposes encoder LoRA modules under
    ``encoder.text_model.layers``. The longmix adapter was trained with that
    namespace, so rewriting it to ``encoder.layers`` strips encoder LoRA at PEFT
    load time. Keep this off unless a future Transformers build exposes encoder
    layers directly.
    """
    model_path = adapter_dir / "adapter_model.safetensors"
    if not model_path.exists():
        return
    try:
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
    except Exception as exc:
        print(f"Warning: safetensors unavailable; cannot inspect adapter namespace: {exc}")
        return
    with safe_open(str(model_path), framework="pt", device="cpu") as opened:
        metadata = opened.metadata()
    tensors = load_file(str(model_path), device="cpu")
    old_fragment = ".encoder.text_model.layers."
    new_fragment = ".encoder.layers."
    old_count = sum(1 for key in tensors if old_fragment in key)
    new_count = sum(1 for key in tensors if new_fragment in key)
    counts = Counter(
        "encoder.text_model" if old_fragment in key else "encoder.layers" if new_fragment in key else "other"
        for key in tensors
    )
    if os.environ.get("ARC_T5GEMMA2_REWRITE_ENCODER_LORA_NAMESPACE", "0").strip().lower() in {"0", "false", "no", "off"}:
        print(f"T5Gemma2 adapter namespace rewrite disabled; preserving keys: {dict(counts)}")
        return
    if old_count and not new_count:
        rewritten = {}
        collisions = []
        for key, value in tensors.items():
            new_key = key.replace(old_fragment, new_fragment)
            if new_key in rewritten:
                collisions.append(new_key)
            rewritten[new_key] = value
        if collisions:
            raise RuntimeError(f"Adapter namespace rewrite produced duplicate keys: {collisions[:3]}")
        backup_path = adapter_dir / "adapter_model.original_text_model_namespace.safetensors"
        if not backup_path.exists():
            shutil.copy2(model_path, backup_path)
        save_file(rewritten, str(model_path), metadata=metadata)
        print(
            "Rewrote T5Gemma2 encoder LoRA namespace for Kaggle runtime: "
            f"{old_count} key(s) {old_fragment} -> {new_fragment}"
        )
        return
    print(f"T5Gemma2 adapter namespace rewrite not needed: {dict(counts)}")

rewrite_t5gemma2_encoder_lora_namespace(runtime_adapter)

adapter_config_path = runtime_adapter / "adapter_config.json"
adapter_config = json.loads(adapter_config_path.read_text())
adapter_config["base_model_name_or_path"] = str(runtime_base)
adapter_config_path.write_text(json.dumps(adapter_config, indent=2) + "\n")

os.environ["T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH"] = str(runtime_adapter)
os.environ["MODEL_PATHS"] = str(runtime_adapter)

print("Resolved T5Gemma base:", base_path)
print("Runtime text-only T5Gemma base:", runtime_base)
runtime_config_check = json.loads((runtime_base / "config.json").read_text())
print("Runtime base arc_dropvision_text_only:", runtime_config_check.get("arc_dropvision_text_only"))
print("Runtime base keeps nested encoder.vision_config for HF attn setter:", isinstance(runtime_config_check.get("encoder", {}).get("vision_config"), dict))
print("Resolved T5Gemma adapter:", runtime_adapter)
print("Adapter base_model_name_or_path:", json.loads(adapter_config_path.read_text())["base_model_name_or_path"])
print("Adapter modules_to_save:", json.loads(adapter_config_path.read_text()).get("modules_to_save"))
'''


PREFLIGHT_CELL = r'''import os
import torch
import transformers

print("torch:", torch.__version__, "cuda:", getattr(torch.version, "cuda", None))
print("transformers:", transformers.__version__)
try:
    import peft
    print("peft:", peft.__version__)
except Exception as exc:
    raise RuntimeError("PEFT is required to load the T5Gemma2 LoRA adapter in this notebook.") from exc

try:
    from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2ForConditionalGeneration
    print("T5Gemma2 class import: ok")
except Exception as exc:
    raise RuntimeError("This Kaggle image does not have transformers with T5Gemma2 support.") from exc

print("CUDA visible devices:", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))
if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    for idx in range(torch.cuda.device_count()):
        print(f"GPU {idx}:", torch.cuda.get_device_name(idx))
'''


SUMMARY_CELL = r'''import os
from src.modules import config

print("Environment:", config.ENVIRONMENT)
print("Kaggle competition rerun env:", os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "<unset>"))
print("TEST_MODE:", config.TEST_MODE)
print("TEST_MODE_TASK_IDS:", os.environ.get("TEST_MODE_TASK_IDS", "<sample>"))
print("TEST_MODE_NUM_TASKS:", os.environ.get("TEST_MODE_NUM_TASKS", "<unset>"))
print("DATA_PATH:", config.DATA_PATH)
print("MODEL_CONFIG_MODULES:", os.environ.get("MODEL_CONFIG_MODULES"))
print("MODEL_PATHS:", config.MODEL_PATHS)
print("TOTAL_TIME_SECONDS:", config.TOTAL_TIME)
print("BUFFER_TIME_SECONDS:", config.BUFFER_TIME)
print("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP"))
print("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP"))
print("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5GEMMA2_1B_TASK_GROUP_SIZE:", os.environ.get("T5GEMMA2_1B_TASK_GROUP_SIZE"))
print("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS:", os.environ.get("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS"))
print("T5GEMMA2_1B_MAX_INPUT_LENGTH:", os.environ.get("T5GEMMA2_1B_MAX_INPUT_LENGTH"))
print("T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH:", os.environ.get("T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH"))
print("T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH:", os.environ.get("T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH"))
print("T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH:", os.environ.get("T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH"))
print("T5GEMMA2_1B_GIOTTO_TTT_MAX_SUPPORT_PAIRS:", os.environ.get("T5GEMMA2_1B_GIOTTO_TTT_MAX_SUPPORT_PAIRS"))
print("T5GEMMA2_1B_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS:", os.environ.get("T5GEMMA2_1B_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS"))
print("T5GEMMA2_1B_LORA_MODULES_TO_SAVE:", os.environ.get("T5GEMMA2_1B_LORA_MODULES_TO_SAVE", "<default>"))
print("ARC_T5GEMMA2_REWRITE_ENCODER_LORA_NAMESPACE:", os.environ.get("ARC_T5GEMMA2_REWRITE_ENCODER_LORA_NAMESPACE"))
print("T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE:", os.environ.get("T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE"))
print("T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE:", os.environ.get("T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE"))
print("T5GEMMA2_1B_TTT_SUPPORT_PACK_POLICY:", os.environ.get("T5GEMMA2_1B_TTT_SUPPORT_PACK_POLICY"))
print("T5GEMMA2_1B_INFERENCE_SUPPORT_PACK_POLICY:", os.environ.get("T5GEMMA2_1B_INFERENCE_SUPPORT_PACK_POLICY"))
'''


RUN_CELL = r'''from src import main
main.main()
'''


def build_notebook() -> dict:
    return {
        "cells": [
            markdown_cell(
                "# ARC Prize 2026 - T5Gemma2 1B Longmix Support-Pack\n\n"
                "Submission notebook for the T5Gemma2 1B longmix chunk0050 checkpoint using support-pack prompts, "
                "2048-token context, Giotto task-level TTT, 6 generation views, and candidate reranking.\n"
            ),
            code_cell(COPY_CODE_CELL),
            code_cell(USER_CONFIG_CELL),
            code_cell(MODEL_RESOLVE_CELL),
            code_cell(PREFLIGHT_CELL),
            code_cell(SUMMARY_CELL),
            code_cell(RUN_CELL),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.0",
            },
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), indent=2) + "\n")
    print(f"Wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
