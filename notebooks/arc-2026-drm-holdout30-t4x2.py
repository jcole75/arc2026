"""Four-L4 best-setting DRM validation on the labeled ARC2 holdout30 set.

This is a private, non-submission Kaggle kernel.  It deliberately exercises the
same kaggle_drm_runner.py process boundary, four-cohort merge, TTT, and AIRV paths
as the competition notebook, then scores the merged submission after inference.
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


OWNER = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
WORKING_ROOT = Path("/kaggle/working")
RUNTIME_ROOT = WORKING_ROOT / "drm-runtime"
OUTPUT_ROOT = WORKING_ROOT / "drm-holdout30-output"
SUBMISSION_PATH = WORKING_ROOT / "submission.json"
SCORE_REPORT_PATH = WORKING_ROOT / "score_report.json"
SUMMARY_PATH = WORKING_ROOT / "diagnostic_summary.json"
ARCHIVE_PATH = WORKING_ROOT / "drm-holdout30-diagnostics.zip"


def dataset_root(slug: str) -> Path:
    candidates = [
        Path("/kaggle/input") / slug,
        Path("/kaggle/input/datasets") / OWNER / slug,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Dataset {slug!r} not mounted; checked {candidates}")


def copy_runtime() -> Path:
    source = dataset_root("arc2026-solution-code")
    if RUNTIME_ROOT.exists():
        shutil.rmtree(RUNTIME_ROOT)
    RUNTIME_ROOT.mkdir(parents=True)
    archive = source / "drm.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(RUNTIME_ROOT)
    else:
        shutil.copytree(source / "drm", RUNTIME_ROOT, dirs_exist_ok=True)
    drm_root = RUNTIME_ROOT / "DenoisingRecursionModels"
    if not drm_root.is_dir():
        raise FileNotFoundError(drm_root)
    # PyTorch's SDPA backend may return a non-contiguous B,S,H,D tensor.
    # Reshape is equivalent to view for contiguous tensors and safely copies
    # only when the backend layout requires it. Keep this diagnostic-local so
    # Version 1 remains an exact record of the submitted runtime failure.
    layers_path = drm_root / "models" / "layers.py"
    layers_text = layers_path.read_text(encoding="utf-8")
    old = "attn_output = attn_output.view(batch_size, seq_len, self.output_size)"
    new = "attn_output = attn_output.reshape(batch_size, seq_len, self.output_size)"
    if layers_text.count(old) != 1:
        raise RuntimeError("Expected exactly one attention output view to patch")
    layers_path.write_text(layers_text.replace(old, new), encoding="utf-8")
    print(f"Applied non-contiguous SDPA compatibility patch: {layers_path}", flush=True)

    # The promoted control configuration predates the runner's explicit
    # support-auxiliary schema. Add the two no-op fields used by the original
    # local run so the runner can fail-explicitly request `none` under Hydra
    # struct mode without changing the model or loss.
    config_path = drm_root / "configs" / "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval.yaml"
    config_text = config_path.read_text(encoding="utf-8")
    if "support_aux_loss:" not in config_text:
        config_path.write_text(
            config_text + "\nsupport_aux_loss: none\nsupport_aux_weight: 0.0\n",
            encoding="utf-8",
        )
    print(f"Applied no-op support-aux schema compatibility patch: {config_path}", flush=True)
    return drm_root


def ensure_dependencies(drm_root: Path) -> None:
    requirements = {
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
    try:
        from packaging.requirements import Requirement
    except ImportError:
        wheelhouse = dataset_root("arc2026-drm-wheelhouse")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wheelhouse / "wheelhouse"), "packaging>=24"]
        )
        from packaging.requirements import Requirement

    missing: list[str] = []
    for module, requirement_text in requirements.items():
        requirement = Requirement(requirement_text)
        if importlib.util.find_spec(module) is None:
            missing.append(requirement_text)
            continue
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            missing.append(requirement_text)
            continue
        if installed not in requirement.specifier:
            missing.append(requirement_text)
    if missing:
        wheelhouse = dataset_root("arc2026-drm-wheelhouse")
        links = wheelhouse / "wheelhouse"
        if not links.is_dir():
            links = wheelhouse
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(links), *missing]
        )


def stage_checkpoint() -> Path:
    model_root = dataset_root("arc2026-drm-model")
    manifest = json.loads((model_root / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    source = model_root / manifest["checkpoint"]
    if not source.is_file():
        raise FileNotFoundError(source)
    target_root = Path("/tmp/drm-checkpoint-local")
    target_root.mkdir(parents=True, exist_ok=True)
    target = target_root / source.name
    if not target.is_file() or target.stat().st_size != source.stat().st_size:
        shutil.copy2(source, target)
    return target


def score_submission(submission_path: Path, solutions_path: Path) -> dict:
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    if set(submission) != set(solutions):
        raise ValueError("Submission and solution task IDs differ")
    task_hits: dict[str, list[bool]] = {}
    attempt1_hits = 0
    top2_hits = 0
    query_count = 0
    for task_id, expected_rows in solutions.items():
        predicted_rows = submission[task_id]
        if len(predicted_rows) != len(expected_rows):
            raise ValueError(f"Query count mismatch for {task_id}")
        hits: list[bool] = []
        for predicted, expected in zip(predicted_rows, expected_rows, strict=True):
            attempt1 = predicted["attempt_1"] == expected
            top2 = attempt1 or predicted["attempt_2"] == expected
            attempt1_hits += int(attempt1)
            top2_hits += int(top2)
            query_count += 1
            hits.append(top2)
        task_hits[task_id] = hits
    solved_tasks = {task_id: all(hits) for task_id, hits in task_hits.items()}
    return {
        "task_count": len(task_hits),
        "query_count": query_count,
        "attempt_1_query_accuracy": attempt1_hits / query_count,
        "top2_query_accuracy": top2_hits / query_count,
        "top2_task_accuracy": sum(solved_tasks.values()) / len(solved_tasks),
        "attempt_1_query_hits": attempt1_hits,
        "top2_query_hits": top2_hits,
        "top2_solved_tasks": sum(solved_tasks.values()),
        "task_hits": task_hits,
    }


def archive_diagnostics() -> None:
    with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (SUBMISSION_PATH, SCORE_REPORT_PATH, SUMMARY_PATH, OUTPUT_ROOT / "run_report.json"):
            if path.is_file():
                archive.write(path, path.relative_to(WORKING_ROOT))
        if OUTPUT_ROOT.is_dir():
            for path in OUTPUT_ROOT.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() in {".json", ".log", ".txt", ".csv", ".yaml"}:
                    archive.write(path, path.relative_to(WORKING_ROOT))


def main() -> int:
    drm_root = copy_runtime()
    ensure_dependencies(drm_root)
    checkpoint = stage_checkpoint()
    holdout_root = dataset_root("arc2-holdout30-drm-diagnostic")
    challenges = holdout_root / "arc-agi-2_evaluation_holdout30_challenges.json"
    solutions = holdout_root / "arc-agi-2_evaluation_holdout30_solutions.json"

    settings = {
        "DRM_CHECKPOINT_PATH": str(checkpoint),
        "DRM_CHALLENGES_PATH": str(challenges),
        "DRM_OUTPUT_DIR": str(OUTPUT_ROOT),
        "DRM_SUBMISSION_PATH": str(SUBMISSION_PATH),
        "DRM_CONFIG_NAME": "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval",
        "DRM_HYDRA_OVERRIDES": "augment_train=true augment_dihedral=true augment_color=true augment_translate=true",
        "DRM_SUPPORT_AUX": "none",
        "DRM_TASK_GROUP_SIZE": "auto",
        "DRM_AUTO_COHORTS_PER_GPU": "1",
        "DRM_NUM_GPUS": "4",
        "DRM_BALANCE_COHORT_COSTS": "true",
        "DRM_PUBLIC_MAX_TASKS": "0",
        # The local winner used 3,500 steps x batch 12 = 42,000 task views
        # across 30 parents. The prepared dataset can yield more than that,
        # so cap a reference eight-task cohort at 933 steps and scale
        # seven-task cohorts proportionally to 817. Across 8/8/7/7 tasks this
        # produces exactly 3,500 aggregate optimizer steps.
        "DRM_TTT_TASK_EPOCHS_PER_PARENT": "1400",
        "DRM_TTT_MAX_STEPS": "933",
        "DRM_TTT_BUDGET_MODE": "per-task",
        "DRM_TTT_BATCH_SIZE": "12",
        "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "300",
        "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "64",
        "DRM_EVAL_BATCH_SIZE": "32",
        "DRM_TTT_SNAPSHOT_EVERY": "0",
        "DRM_SEED": "42",
        "DRM_EVAL_SEED": "20260803",
        "DRM_TTT_EMA_RATE": "0.999",
        "DRM_LR_WARMUP_FRACTION": "0.14285714285714285",
        "DRM_DEADLINE_SECONDS": "43200",
        "DRM_DEADLINE_BUFFER_SECONDS": "600",
        "DRM_PROGRESS_INTERVAL_SECONDS": "60",
        "DRM_OOM_RETRIES": "3",
        "DRM_COMPILE": "false",
        "DRM_RESUME": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    os.environ.update(settings)
    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)

    gpu_lines = subprocess.check_output(["nvidia-smi", "-L"], text=True).strip().splitlines()
    if len(gpu_lines) != 4 or not all("L4" in line for line in gpu_lines):
        raise RuntimeError(f"Expected exactly four L4 GPUs, got: {gpu_lines}")

    print(json.dumps({"gpus": gpu_lines, "settings": settings}, indent=2), flush=True)
    runner = drm_root / "kaggle_drm_runner.py"
    return_code = subprocess.call([sys.executable, "-u", str(runner)], cwd=drm_root, env=os.environ.copy())
    run_report_path = OUTPUT_ROOT / "run_report.json"
    run_report = json.loads(run_report_path.read_text(encoding="utf-8")) if run_report_path.is_file() else {}
    score_report = score_submission(SUBMISSION_PATH, solutions)
    SCORE_REPORT_PATH.write_text(json.dumps(score_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "runner_return_code": return_code,
        "gpu_lines": gpu_lines,
        "settings": settings,
        "run_status": run_report.get("status"),
        "completed_cohorts": run_report.get("completed_cohorts"),
        "incomplete_cohorts": run_report.get("incomplete_cohorts"),
        "completed_task_count": run_report.get("completed_task_count"),
        "fallback_task_count": run_report.get("fallback_task_count"),
        "score": {key: value for key, value in score_report.items() if key != "task_hits"},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    archive_diagnostics()
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if return_code != 0:
        raise RuntimeError(f"DRM runner exited with {return_code}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
