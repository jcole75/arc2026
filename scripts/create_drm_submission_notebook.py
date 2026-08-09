#!/usr/bin/env python3
"""Generate the clean, readable single-cell DRM Kaggle submission notebook."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "arc-2026-drm-kaggle.ipynb"
SCRIPT_PATH = PROJECT_ROOT / "notebooks" / "arc-2026-drm-kaggle.py"

SINGLE_CELL_CODE = r'''"""ARC Prize 2026 - DRM (Denoising Recursion Model) TTT + AIRV Submission Loop

Kaggle L4x4 entry point for DRM Test-Time Training (TTT) and All-Inputs-Reversible-Views (AIRV).
This single cell contains the complete main execution pipeline and user config.
Underlying model definitions and dataset helpers are imported from the attached code dataset.
"""

from __future__ import annotations

import importlib.util
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

# ------------------------------------------------------------------------------
# 1. Dataset & Path Resolution
# ------------------------------------------------------------------------------
OWNER = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
WORKING_ROOT = Path("/kaggle/working")
RUNTIME_ROOT = WORKING_ROOT / "drm-runtime"
CODE_DATASET_SLUG = os.getenv("DRM_CODE_DATASET_SLUG", "arc2026-solution-code")
MODEL_DATASET_SLUG = os.getenv("DRM_MODEL_DATASET_SLUG", "arc2026-drm-model")
WHEELHOUSE_DATASET_SLUG = os.getenv("DRM_WHEELHOUSE_DATASET_SLUG", "arc2026-drm-wheelhouse")


def dataset_candidates(slug: str) -> list[Path]:
    return [
        Path("/kaggle/input") / slug,
        Path("/kaggle/input/datasets") / OWNER / slug,
    ]


def resolve_dataset(slug: str, *, required: bool) -> Path | None:
    for candidate in dataset_candidates(slug):
        if candidate.exists():
            return candidate
    if required:
        raise FileNotFoundError(f"Dataset {slug!r} not mounted; checked {dataset_candidates(slug)}")
    return None


def copy_code_dataset() -> Path:
    dataset_root = resolve_dataset(CODE_DATASET_SLUG, required=True)
    assert dataset_root is not None
    target = RUNTIME_ROOT
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    drm_zip = dataset_root / "drm.zip"
    drm_dir = dataset_root / "drm"
    if drm_zip.is_file():
        with zipfile.ZipFile(drm_zip) as archive:
            archive.extractall(target)
    elif drm_dir.is_dir():
        shutil.copytree(drm_dir, target, dirs_exist_ok=True)
    else:
        raise FileNotFoundError(f"Neither {drm_zip} nor {drm_dir} exists")

    drm_root = target / "DenoisingRecursionModels"
    if not drm_root.is_dir():
        raise FileNotFoundError(f"DRM root not found under {target}")

    if str(drm_root) not in sys.path:
        sys.path.insert(0, str(drm_root))
    return drm_root


# ------------------------------------------------------------------------------
# 2. User Configuration Setup
# ------------------------------------------------------------------------------
# Width-2048 Combined-EMA configuration:
# Observed-only edit prior, elastic train-time depth, attack-only AAR, and
# recurrent weight noise 0.001 using Adam-atan2 for task-time adaptation.
USER_CONFIG = {
    "DRM_CONFIG_NAME": "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_attack_weight001_adamatan2_kaggle_eval",
    "DRM_HYDRA_OVERRIDES": "augment_train=true augment_dihedral=true augment_color=true augment_translate=true",
    "DRM_SUPPORT_AUX": "none",
    "DRM_TASK_GROUP_SIZE": "auto",  # all, 1, or N
    "DRM_AUTO_COHORTS_PER_GPU": "1",
    "DRM_NUM_GPUS": "auto",
    "DRM_BALANCE_COHORT_COSTS": "true",
    # 0 = run all visible tasks (or competition test set on rerun)
    "DRM_PUBLIC_MAX_TASKS": "0",
    "DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500",
    "DRM_TTT_MAX_STEPS": "3500",
    "DRM_TTT_BATCH_SIZE": "12",
    "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "600",
    "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "32",
    "DRM_EVAL_BATCH_SIZE": "32",
    "DRM_TTT_SNAPSHOT_EVERY": "0",
    "DRM_SEED": "42",
    "DRM_EVAL_SEED": "4242",
    "DRM_TTT_EMA_RATE": "0.9994",
    "DRM_LR_WARMUP_FRACTION": "0.08",
    "DRM_ADVERSARIAL_WARMUP_FRACTION": "0.05",
    "DRM_WEIGHT_NOISE_WARMUP_FRACTION": "0.02",
    "DRM_WEIGHT_NOISE_ANNEAL_START_FRACTION": "0.60",
    "DRM_WEIGHT_NOISE_ANNEAL_END_FRACTION": "0.80",
    "DRM_VICREG_WARMUP_FRACTION": "0.10",
    "DRM_DEADLINE_SECONDS": "43200",
    "DRM_DEADLINE_BUFFER_SECONDS": "600",
    "DRM_PROGRESS_INTERVAL_SECONDS": "120",
    "DRM_COMPILE": "false",
    "DRM_RESUME": "true",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "DRM_OUTPUT_DIR": str(WORKING_ROOT / "drm-output"),
    "DRM_SUBMISSION_PATH": str(WORKING_ROOT / "submission.json"),
}

for key, value in USER_CONFIG.items():
    if value is not None:
        os.environ.setdefault(key, str(value))


# ------------------------------------------------------------------------------
# 3. Offline Dependency Verification
# ------------------------------------------------------------------------------
def ensure_dependencies() -> None:
    try:
        from packaging.requirements import Requirement
    except ImportError:
        wheelhouse_root = resolve_dataset(WHEELHOUSE_DATASET_SLUG, required=False)
        if wheelhouse_root is None:
            raise RuntimeError(
                "The DRM dependency checker needs packaging>=24, but neither it nor "
                f"wheelhouse dataset {WHEELHOUSE_DATASET_SLUG!r} is available"
            ) from None
        wheelhouse = wheelhouse_root / "wheelhouse"
        if not wheelhouse.is_dir():
            wheelhouse = wheelhouse_root
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(wheelhouse),
                "packaging>=24",
            ]
        )
        from packaging.requirements import Requirement

    module_requirements = {
        "einops": "einops>=0.8",
        "coolname": "coolname>=2.2",
        "pydantic": "pydantic>=2.10,<3",
        "argdantic": "argdantic>=1.3",
        "wandb": "wandb>=0.22",
        "omegaconf": "omegaconf>=2.3",
        "hydra": "hydra-core>=1.3",
        "numba": "numba>=0.61",
        "scipy": "scipy>=1.15",
        "yaml": "PyYAML>=6.0",
        "tqdm": "tqdm>=4.66",
    }
    unsatisfied: list[str] = []
    diagnostics: list[str] = []
    for module, requirement_text in module_requirements.items():
        requirement = Requirement(requirement_text)
        if importlib.util.find_spec(module) is None:
            unsatisfied.append(requirement_text)
            diagnostics.append(f"{module}=missing")
            continue
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            unsatisfied.append(requirement_text)
            diagnostics.append(f"{requirement.name}=unknown")
            continue
        if installed not in requirement.specifier:
            unsatisfied.append(requirement_text)
            diagnostics.append(f"{requirement.name}={installed}")
    if not unsatisfied:
        return
    wheelhouse_root = resolve_dataset(WHEELHOUSE_DATASET_SLUG, required=False)
    if wheelhouse_root is None:
        raise RuntimeError(
            f"Unsatisfied DRM runtime requirements {diagnostics} and wheelhouse dataset "
            f"{WHEELHOUSE_DATASET_SLUG!r} is not mounted"
        )
    wheelhouse = wheelhouse_root / "wheelhouse"
    if not wheelhouse.is_dir():
        wheelhouse = wheelhouse_root
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wheelhouse),
            *unsatisfied,
        ]
    )


# ------------------------------------------------------------------------------
# 4. Checkpoint Resolution
# ------------------------------------------------------------------------------
def resolve_checkpoint() -> Path:
    explicit = os.getenv("DRM_CHECKPOINT_PATH", "").strip()
    if explicit:
        checkpoint = Path(explicit)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        return checkpoint.resolve()
    model_root = resolve_dataset(MODEL_DATASET_SLUG, required=True)
    assert model_root is not None
    manifest_path = model_root / "checkpoint_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint_name = manifest.get("checkpoint")
        if not isinstance(checkpoint_name, str) or not checkpoint_name.startswith("step_"):
            raise RuntimeError(f"Invalid checkpoint manifest: {manifest_path}")
        checkpoint = model_root / checkpoint_name
        if not checkpoint.is_file() or checkpoint.stat().st_size <= 1024 * 1024:
            raise FileNotFoundError(
                f"Manifest checkpoint {checkpoint_name!r} is missing or truncated under {model_root}"
            )
        declared_config = manifest.get("kaggle_config_name")
        requested_config = os.environ["DRM_CONFIG_NAME"]
        if declared_config and declared_config != requested_config:
            raise RuntimeError(
                f"Checkpoint dataset declares config {declared_config!r}, but the kernel requested "
                f"{requested_config!r}. Update DRM_CONFIG_NAME or upload the matching checkpoint."
            )
        resolved_cp = checkpoint.resolve()
    else:
        candidates = [
            path
            for path in model_root.rglob("step_*")
            if path.is_file() and path.stat().st_size > 1024 * 1024
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected exactly one DRM step_* checkpoint under {model_root}, found {len(candidates)}. "
                "Set DRM_CHECKPOINT_PATH explicitly when a dataset contains multiple milestones."
            )
        resolved_cp = candidates[0].resolve()

    # Stage checkpoint to fast local /tmp storage to bypass read-only FUSE mount stream issues
    try:
        tmp_dir = Path("/tmp/drm-checkpoint-local")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        staged_cp = tmp_dir / resolved_cp.name
        if not staged_cp.is_file() or staged_cp.stat().st_size != resolved_cp.stat().st_size:
            print(f"Staging DRM checkpoint to local disk: {resolved_cp.name} ({resolved_cp.stat().st_size / (1024 * 1024):.1f} MB)...", flush=True)
            shutil.copy2(resolved_cp, staged_cp)
        return staged_cp.resolve()
    except Exception as exc:
        print(f"Local checkpoint staging fallback: {exc}", flush=True)
        return resolved_cp


# ------------------------------------------------------------------------------
# 5. Execution Pipeline
# ------------------------------------------------------------------------------
def main() -> int:
    drm_root = copy_code_dataset()
    ensure_dependencies()
    checkpoint = resolve_checkpoint()
    os.environ["DRM_CHECKPOINT_PATH"] = str(checkpoint)

    runner = drm_root / "kaggle_drm_runner.py"
    if not runner.is_file():
        raise FileNotFoundError(f"DRM runner was not found at {runner}")

    print("=" * 60)
    print(" DRM Solution Execution")
    print(" Checkpoint:", checkpoint)
    print(" DRM Config:", os.environ["DRM_CONFIG_NAME"])
    print(" DRM Task Group Size:", os.environ["DRM_TASK_GROUP_SIZE"])
    print(" DRM Public Max Tasks:", os.environ["DRM_PUBLIC_MAX_TASKS"])
    print(
        " DRM TTT Epochs / Augmentations:",
        os.environ["DRM_TTT_TASK_EPOCHS_PER_PARENT"],
        "/",
        os.environ["DRM_TTT_AUGMENTATION_POOL_PER_PARENT"],
    )
    print(" DRM AIRV Augmentations per item:", os.environ["DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM"])
    print(" DRM Optimizer / EMA:", "adam_atan2", os.environ["DRM_TTT_EMA_RATE"])
    print(" KAGGLE_IS_COMPETITION_RERUN:", os.getenv("KAGGLE_IS_COMPETITION_RERUN", "<unset>"))
    print("=" * 60)

    subprocess.check_call(
        [sys.executable, "-u", str(runner)],
        cwd=drm_root,
        env=os.environ.copy(),
    )
    submission = Path(os.environ["DRM_SUBMISSION_PATH"])
    if not submission.is_file():
        raise FileNotFoundError(f"DRM runner did not write submission to {submission}")
    print("Submission ready:", submission)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def generate_notebook() -> None:
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "drm-single-cell-submission",
                "metadata": {},
                "outputs": [],
                "source": SINGLE_CELL_CODE.splitlines(keepends=True),
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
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

    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote readable single-cell notebook to {NOTEBOOK_PATH}")

    script_content = "# ---\n# jupyter:\n#   jupytext:\n#     text_representation:\n#       extension: .py\n#       format_name: percent\n#       format_version: '1.3'\n#   kernelspec:\n#     display_name: Python 3\n#     language: python\n#     name: python3\n# ---\n\n" + SINGLE_CELL_CODE
    SCRIPT_PATH.write_text(script_content, encoding="utf-8")
    print(f"Wrote readable script to {SCRIPT_PATH}")


if __name__ == "__main__":
    generate_notebook()
