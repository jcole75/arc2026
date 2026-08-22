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
import hashlib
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
CHECKPOINT_STAGING_ROOT = Path(
    os.getenv("DRM_CHECKPOINT_STAGING_ROOT", "/tmp/drm-checkpoint-local")
)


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


def _find_drm_root(root: Path) -> Path | None:
    """Return the directory that contains kaggle_drm_runner.py."""
    if not root.exists():
        return None
    direct = root / "DenoisingRecursionModels"
    if (direct / "kaggle_drm_runner.py").is_file():
        return direct
    if (root / "kaggle_drm_runner.py").is_file():
        return root
    for runner in sorted(root.rglob("kaggle_drm_runner.py")):
        if runner.is_file():
            return runner.parent
    return None


def copy_code_dataset() -> Path:
    dataset_root = resolve_dataset(CODE_DATASET_SLUG, required=True)
    assert dataset_root is not None
    target = RUNTIME_ROOT
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    drm_root = None
    drm_zip = dataset_root / "drm.zip"
    if drm_zip.is_file():
        with zipfile.ZipFile(drm_zip) as archive:
            archive.extractall(target)
        drm_root = _find_drm_root(target)
    if drm_root is None and (dataset_root / "drm").is_dir():
        shutil.copytree(dataset_root / "drm", target, dirs_exist_ok=True)
        drm_root = _find_drm_root(target)
    if drm_root is None:
        # Kaggle --dir-mode zip often extracts drm.zip so DenoisingRecursionModels
        # sits at the dataset root with neither drm.zip nor drm/ remaining.
        found = _find_drm_root(dataset_root)
        if found is not None:
            dest = target / "DenoisingRecursionModels"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(found, dest)
            drm_root = dest
    if drm_root is None:
        try:
            entries = sorted(path.name for path in dataset_root.iterdir())
        except OSError:
            entries = []
        raise FileNotFoundError(
            f"DRM code not found under {dataset_root}; entries={entries[:40]}"
        )

    if str(drm_root) not in sys.path:
        sys.path.insert(0, str(drm_root))
    return drm_root


# ------------------------------------------------------------------------------
# 2. User Configuration Setup
# ------------------------------------------------------------------------------
# Validated width-2048 step-1.525M recipe.  The width-1280 Combined-EMA arm
# won at 1,000 short-adaptation steps but deteriorated by 4,000 steps; its
# unvalidated width-2048/3,500-step transfer likewise collapsed locally.  Use
# the measured width-2048 elastic+edit Adam-atan2 control instead.
USER_CONFIG = {
    "DRM_CONFIG_NAME": "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval",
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
    "DRM_TTT_SAMPLING_MODE": "materialized_epochs",
    "DRM_TTT_BATCH_SIZE": "12",
    "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "300",
    "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "64",
    "DRM_EVAL_BATCH_SIZE": "32",
    "DRM_TTT_SNAPSHOT_EVERY": "0",
    "DRM_SEED": "42",
    "DRM_EVAL_SEED": "20260803",
    "DRM_TTT_EMA_RATE": "0.999",
    # Reproduce the validated 500-step warmup over the 3,500-step horizon.
    "DRM_LR_WARMUP_FRACTION": "0.14285714285714285",
    "DRM_DEADLINE_SECONDS": "43200",
    "DRM_DEADLINE_BUFFER_SECONDS": "600",
    "DRM_PROGRESS_INTERVAL_SECONDS": "120",
    "DRM_COMPILE": "false",
    "DRM_RESUME": "true",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "DRM_OUTPUT_DIR": str(WORKING_ROOT / "drm-output"),
    "DRM_SUBMISSION_PATH": str(WORKING_ROOT / "submission.json"),
    "DRM_SCORE_REPORT_PATH": str(WORKING_ROOT / "score_report.json"),
}

for key, value in USER_CONFIG.items():
    if value is not None:
        os.environ.setdefault(key, str(value))


# ------------------------------------------------------------------------------
# 3. Offline Dependency Verification
# ------------------------------------------------------------------------------
def resolve_wheelhouse_dirs() -> list[Path]:
    slugs = [WHEELHOUSE_DATASET_SLUG]
    extra = os.getenv("DRM_WHEELHOUSE_EXTRA_SLUGS", "").strip()
    if extra:
        slugs.extend(part.strip() for part in extra.split(",") if part.strip())
    found: list[Path] = []
    for slug in slugs:
        root = resolve_dataset(slug, required=False)
        if root is None:
            continue
        nested = root / "wheelhouse"
        found.append(nested if nested.is_dir() else root)
    return found


def ensure_dependencies() -> None:
    """Install only missing DRM wheels, one requirement at a time.

    Never upgrade an already-importable package. Never install or touch
    wandb: the notebook is offline, and replacing the image wandb broke
    protobuf imports on a previous ensemble run.
    """
    wheelhouses = resolve_wheelhouse_dirs()

    def pip_install(*requirements: str) -> None:
        if not wheelhouses:
            raise RuntimeError(
                f"Need {list(requirements)} but no DRM wheelhouse is mounted"
            )
        command = [sys.executable, "-m", "pip", "install", "--no-index"]
        for wheelhouse in wheelhouses:
            command.extend(["--find-links", str(wheelhouse)])
        command.extend(requirements)
        subprocess.check_call(command)

    try:
        from packaging.requirements import Requirement
    except ImportError:
        pip_install("packaging>=24")
        from packaging.requirements import Requirement

    module_requirements = {
        "einops": "einops>=0.8",
        "coolname": "coolname>=2.2",
        "pydantic": "pydantic>=2.10,<3",
        "argdantic": "argdantic>=1.3",
        "omegaconf": "omegaconf>=2.3",
        "hydra": "hydra-core>=1.3",
        "numba": "numba>=0.61",
        "scipy": "scipy>=1.15",
        "yaml": "PyYAML>=6.0",
        "tqdm": "tqdm>=4.66",
    }
    unsatisfied: list[tuple[str, str, str]] = []
    for module, requirement_text in module_requirements.items():
        if importlib.util.find_spec(module) is not None:
            print(f"Keeping preinstalled {module}; not upgrading", flush=True)
            continue
        unsatisfied.append((module, requirement_text, "missing"))
    if not unsatisfied:
        return

    failed: list[str] = []
    for module, requirement_text, reason in unsatisfied:
        print(f"Installing missing DRM dependency {requirement_text} ({reason})", flush=True)
        try:
            pip_install(requirement_text)
        except subprocess.CalledProcessError:
            if importlib.util.find_spec(module) is not None:
                print(
                    f"Keeping preinstalled {module}; wheelhouse has no compatible wheel",
                    flush=True,
                )
                continue
            failed.append(f"{requirement_text} ({reason})")
    if failed:
        raise RuntimeError(
            "Unsatisfied DRM runtime requirements with no compatible wheel: "
            + ", ".join(failed)
        )


# ------------------------------------------------------------------------------
# 4. Checkpoint Resolution
# ------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    source_sha256: str | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint_name = manifest.get("checkpoint")
        if (
            not isinstance(checkpoint_name, str)
            or not checkpoint_name.startswith("step_")
            or Path(checkpoint_name).name != checkpoint_name
        ):
            raise RuntimeError(f"Invalid checkpoint manifest: {manifest_path}")
        checkpoint = model_root / checkpoint_name
        if not checkpoint.is_file() or checkpoint.stat().st_size <= 1024 * 1024:
            raise FileNotFoundError(
                f"Manifest checkpoint {checkpoint_name!r} is missing or truncated under {model_root}"
            )
        declared_bytes = manifest.get("bytes")
        if declared_bytes is not None and (
            not isinstance(declared_bytes, int)
            or isinstance(declared_bytes, bool)
            or declared_bytes != checkpoint.stat().st_size
        ):
            raise RuntimeError(
                f"Checkpoint size does not match {manifest_path}: "
                f"declared={declared_bytes!r} actual={checkpoint.stat().st_size}"
            )
        declared_sha256 = manifest.get("sha256")
        if declared_sha256 is not None:
            if (
                not isinstance(declared_sha256, str)
                or len(declared_sha256) != 64
                or any(character not in "0123456789abcdefABCDEF" for character in declared_sha256)
            ):
                raise RuntimeError(f"Invalid checkpoint sha256 in {manifest_path}")
            source_sha256 = sha256_file(checkpoint)
            if source_sha256 != declared_sha256.lower():
                raise RuntimeError(
                    f"Checkpoint sha256 does not match {manifest_path}: "
                    f"declared={declared_sha256.lower()} actual={source_sha256}"
                )
        declared_config = manifest.get("kaggle_config_name")
        requested_config = os.environ["DRM_CONFIG_NAME"]
        compatible_config_family = {
            "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval",
            "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_attack_weight001_adamatan2_kaggle_eval",
        }
        known_compatible = {
            declared_config,
            requested_config,
        }.issubset(compatible_config_family)
        if declared_config and declared_config != requested_config and not known_compatible:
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

    # Stage checkpoint to fast local /tmp storage to bypass read-only FUSE mount
    # stream issues. A size-only check can reuse stale weights when two model
    # datasets contain same-named, equally sized checkpoints, so verify content.
    try:
        if source_sha256 is None:
            source_sha256 = sha256_file(resolved_cp)
        tmp_dir = CHECKPOINT_STAGING_ROOT
        tmp_dir.mkdir(parents=True, exist_ok=True)
        staged_cp = tmp_dir / resolved_cp.name
        staged_matches = (
            staged_cp.is_file()
            and staged_cp.stat().st_size == resolved_cp.stat().st_size
            and sha256_file(staged_cp) == source_sha256
        )
        if not staged_matches:
            print(f"Staging DRM checkpoint to local disk: {resolved_cp.name} ({resolved_cp.stat().st_size / (1024 * 1024):.1f} MB)...", flush=True)
            temporary_cp = tmp_dir / f".{resolved_cp.name}.{os.getpid()}.tmp"
            try:
                shutil.copy2(resolved_cp, temporary_cp)
                staged_sha256 = sha256_file(temporary_cp)
                if staged_sha256 != source_sha256:
                    raise RuntimeError(
                        "Local checkpoint copy failed sha256 validation: "
                        f"expected={source_sha256} actual={staged_sha256}"
                    )
                os.replace(temporary_cp, staged_cp)
            finally:
                temporary_cp.unlink(missing_ok=True)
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
        " DRM TTT Sampling / Epochs / Augmentations:",
        os.environ["DRM_TTT_SAMPLING_MODE"],
        "/",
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
    score_report_path = Path(os.environ["DRM_SCORE_REPORT_PATH"])
    if score_report_path.is_file():
        score_report = json.loads(score_report_path.read_text(encoding="utf-8"))
        if score_report.get("status") == "scored":
            print(
                "Visible exact-match score:",
                f"attempt1 queries {score_report['attempt_1_query_hits']}/{score_report['query_count']}",
                f"top2 queries {score_report['top_2_query_hits']}/{score_report['query_count']}",
                f"attempt1 tasks {score_report['attempt_1_task_hits']}/{score_report['task_count']}",
                f"top2 tasks {score_report['top_2_task_hits']}/{score_report['task_count']}",
            )
        else:
            print("Score report status:", score_report.get("status"))
        print("Score report ready:", score_report_path)
    return 0


if __name__ == "__main__":
    # Raising SystemExit(0) marks a Kaggle notebook cell as failed even though
    # the runner succeeded, so invoke the pipeline directly in notebook form.
    main()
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
