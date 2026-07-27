# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

"""Kaggle L4x4 entry point for DRM TTT + AIRV.

Attach these private datasets when exporting the kernel:

* ``jcole75/arc2026-solution-code`` (this repository's slim DRM runtime)
* a DRM checkpoint dataset (default slug ``arc2026-drm-model``)
* optionally ``arc2026-drm-wheelhouse`` when the Kaggle image lacks Hydra or
  the other small runtime dependencies
"""

from __future__ import annotations

import importlib.util
from importlib import metadata
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import zipfile


OWNER = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
WORKING_ROOT = Path("/kaggle/working")
RUNTIME_ROOT = WORKING_ROOT / "drm-runtime"
CODE_DATASET_SLUG = os.getenv("DRM_CODE_DATASET_SLUG", "arc2026-solution-code")
MODEL_DATASET_SLUG = os.getenv("DRM_MODEL_DATASET_SLUG", "arc2026-drm-model")
WHEELHOUSE_DATASET_SLUG = os.getenv("DRM_WHEELHOUSE_DATASET_SLUG", "arc2026-drm-wheelhouse")

# Editable submission defaults. Environment variables override every value.
os.environ.setdefault("DRM_CONFIG_NAME", "cfg_full_ttt_airv_support_w1280_c4_vicreg_eval")
os.environ.setdefault("DRM_SUPPORT_AUX", "vicreg")
os.environ.setdefault("DRM_TASK_GROUP_SIZE", "auto")  # all, 1, or N are also supported
os.environ.setdefault("DRM_AUTO_COHORTS_PER_GPU", "2")
os.environ.setdefault("DRM_NUM_GPUS", "4")
os.environ.setdefault("DRM_BALANCE_COHORT_COSTS", "true")
# Submission-safe visible/interactive DRM-compute limit. Zero runs DRM on the
# complete visible suite. With N>0, all other public rows remain in the output
# as copy-input fallbacks. The limit is ignored when KAGGLE_IS_COMPETITION_RERUN
# is true, so this can be left at (for example) 4 when submitting the notebook.
os.environ.setdefault("DRM_PUBLIC_MAX_TASKS", "0")
# TTT is budgeted in parent-task epochs: one epoch draws one transformed view
# of every parent task in the cohort.  This keeps exposure per ARC task stable
# when Kaggle swaps the visible 120-task suite for the 240-task scored rerun.
os.environ.setdefault("DRM_TTT_TASK_EPOCHS_PER_PARENT", "250")
os.environ.setdefault("DRM_TTT_AUGMENTATION_POOL_PER_PARENT", "500")
# Optional emergency optimizer-step ceiling for each cohort.  Zero leaves the
# task-epoch budget authoritative, including after an OOM batch-size backoff.
os.environ.setdefault("DRM_TTT_MAX_STEPS", "0")
os.environ.setdefault("DRM_TTT_SNAPSHOT_EVERY", "0")
os.environ.setdefault("DRM_TTT_BATCH_SIZE", "24")
# Each test item receives the original query plus this many AIRV transforms.
os.environ.setdefault("DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM", "500")
os.environ.setdefault("DRM_EVAL_BATCH_SIZE", "256")
os.environ.setdefault("DRM_LR_WARMUP_FRACTION", "0.10")
os.environ.setdefault("DRM_VICREG_WARMUP_FRACTION", "0.10")
os.environ.setdefault("DRM_DEADLINE_SECONDS", "43200")
os.environ.setdefault("DRM_DEADLINE_BUFFER_SECONDS", "600")
# The coordinator parses durable worker logs at this interval and prints
# completed TTT steps/AIRV views, measured throughput, and stage ETA.
os.environ.setdefault("DRM_PROGRESS_INTERVAL_SECONDS", "120")
os.environ.setdefault("DRM_COMPILE", "false")
os.environ.setdefault("DRM_RESUME", "true")
os.environ.setdefault("DRM_OUTPUT_DIR", str(WORKING_ROOT / "drm-output"))
os.environ.setdefault("DRM_SUBMISSION_PATH", str(WORKING_ROOT / "submission.json"))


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


def extract_code_dataset() -> None:
    dataset_root = resolve_dataset(CODE_DATASET_SLUG, required=True)
    assert dataset_root is not None
    drm_zip = dataset_root / "drm.zip"
    drm_dir = dataset_root / "drm"
    # Runtime extraction and mutable cohort/recovery artifacts must never
    # overlap: a notebook restart may otherwise erase the state that --resume
    # is intended to recover.
    target = RUNTIME_ROOT
    if target.exists():
        shutil.rmtree(target)
    if drm_zip.is_file():
        target.mkdir(parents=True)
        with zipfile.ZipFile(drm_zip) as archive:
            # Kaggle's ``--dir-mode zip`` archives the contents of ``drm/``
            # without an enclosing directory. Extract into the target itself
            # so the runner consistently lands at drm/DenoisingRecursionModels.
            archive.extractall(target)
    elif drm_dir.is_dir():
        shutil.copytree(drm_dir, target)
    else:
        raise FileNotFoundError(f"Neither {drm_zip} nor {drm_dir} exists")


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
        return checkpoint.resolve()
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
    return candidates[0].resolve()


def main() -> int:
    extract_code_dataset()
    ensure_dependencies()
    checkpoint = resolve_checkpoint()
    os.environ["DRM_CHECKPOINT_PATH"] = str(checkpoint)
    drm_root = RUNTIME_ROOT / "DenoisingRecursionModels"
    runner = drm_root / "kaggle_drm_runner.py"
    if not runner.is_file():
        raise FileNotFoundError(f"DRM runner was not extracted to {runner}")
    print("DRM checkpoint:", checkpoint)
    print("DRM config:", os.environ["DRM_CONFIG_NAME"])
    print("DRM task group size:", os.environ["DRM_TASK_GROUP_SIZE"])
    print(
        "DRM public max tasks (visible/interactive only; 0=all):",
        os.environ["DRM_PUBLIC_MAX_TASKS"],
    )
    print(
        "DRM TTT task epochs / augmentation pool:",
        os.environ["DRM_TTT_TASK_EPOCHS_PER_PARENT"],
        os.environ["DRM_TTT_AUGMENTATION_POOL_PER_PARENT"],
    )
    print(
        "DRM AIRV augmentations per test item:",
        os.environ["DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM"],
    )
    print(
        "DRM live progress interval (seconds):",
        os.environ["DRM_PROGRESS_INTERVAL_SECONDS"],
    )
    print(
        "KAGGLE_IS_COMPETITION_RERUN:",
        os.getenv("KAGGLE_IS_COMPETITION_RERUN", "<unset>"),
    )

    subprocess.check_call(
        [sys.executable, "-u", str(runner)],
        cwd=drm_root,
        env=os.environ.copy(),
    )
    submission = Path(os.environ["DRM_SUBMISSION_PATH"])
    if not submission.is_file():
        raise FileNotFoundError(f"DRM runner did not write {submission}")
    print("Submission ready:", submission)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
