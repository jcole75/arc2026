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

"""ARC Prize 2026 - DRM (Denoising Recursion Model) TTT + AIRV Submission Loop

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
CODE_DATASET_SLUG = os.getenv('DRM_CODE_DATASET_SLUG', 'arc2026-drm-verified-code-20260907')
MODEL_DATASET_SLUG = os.getenv("DRM_MODEL_DATASET_SLUG", "arc2026-drm-w1280-step1600k")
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
# Provisional g3 candidate; not a proven explanation of the score gap.
USER_CONFIG = {'DRM_CONFIG_NAME': 'cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval', 'DRM_HYDRA_OVERRIDES': 'augment_train=true augment_dihedral=true augment_color=true augment_translate=true', 'DRM_SUPPORT_AUX': 'none', 'DRM_TASK_GROUP_SIZE': '3', 'DRM_AUTO_COHORTS_PER_GPU': '1', 'DRM_NUM_GPUS': 'auto', 'DRM_BALANCE_COHORT_COSTS': 'false', 'DRM_PUBLIC_MAX_TASKS': '0', 'DRM_TTT_TASK_EPOCHS_PER_PARENT': '3500', 'DRM_TTT_MAX_STEPS': '1750', 'DRM_TTT_SAMPLING_MODE': 'materialized_epochs', 'DRM_TTT_BUDGET_MODE': 'per-cohort', 'DRM_TTT_BATCH_SIZE': '12', 'DRM_TTT_AUGMENTATION_POOL_PER_PARENT': '0', 'DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM': '128', 'DRM_EVAL_BATCH_SIZE': '32', 'DRM_TTT_SNAPSHOT_EVERY': '0', 'DRM_SEED': '20260817', 'DRM_EVAL_SEED': '20260817', 'DRM_TTT_EMA_RATE': '0.999', 'DRM_LR_WARMUP_FRACTION': '0.14285714285714285', 'DRM_DEADLINE_SECONDS': '43200', 'DRM_DEADLINE_BUFFER_SECONDS': '600', 'DRM_PROGRESS_INTERVAL_SECONDS': '120', 'DRM_COMPILE': 'true', 'DRM_RESUME': 'false', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'DRM_OUTPUT_DIR': str(WORKING_ROOT / 'drm-output'), 'DRM_SUBMISSION_PATH': str(WORKING_ROOT / 'submission.json'), 'DRM_SCORE_REPORT_PATH': str(WORKING_ROOT / 'score_report.json')}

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
def run_drm_pipeline() -> int:
    drm_root = copy_code_dataset()
    verify_runtime(drm_root)
    ensure_dependencies()
    checkpoint = resolve_checkpoint()
    assert sha256_file(checkpoint) == EXPECTED_CHECKPOINT_SHA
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



EXPECTED_RUNTIME_HASHES = {'configs/arch/drm_support_w1280_c4.yaml': 'e4d79a500ed46e2be979caf2f4041457d93a0fa2d5d9125b9ad2141c158c58fa', 'configs/arch/drm_width_1024.yaml': 'd23db70dd2c72ea0098ffa5a1393e7b8e1d70e5dbe3fb156d169151d427f686c', 'configs/arch/drm_width_1024_support.yaml': '0cd0751bbe8ab0905a910ae4aa1a871b571069106f574f34088a51f5d1da1771', 'configs/cfg_full_ttt_airv_eval.yaml': '62ed816bfd82dd185c4a23b86b5a5177fe81af55de8317b52928b9c7a51593ea', 'configs/cfg_full_ttt_airv_support_w1280_c4_eval.yaml': '5172fdde3326ef6cce16ce09f7b9df683b3c1a76fc5477d773503f88e8161848', 'configs/cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval.yaml': '6e506ef554b4e6d645b9217eeabe623c9847bf3376f283b2c9494efe95fd24c4', 'configs/cfg_full_ttt_airv_support_w1280_c4_halt_detached_eval.yaml': '857623085d51cbc2f15e9b4ef9417353e09bfb3b3dd5f078c8f1f382153b1276', 'configs/cfg_full_ttt_airv_support_w1280_c4_lr6e5_eval.yaml': '320e68bf1ff083fb9afd2ea73df4093e63cd0bf85fe31860de2ece0d4c8fe840', 'dataset/build_arc1_easy_eval_suite.py': 'a8b4f78c3c0840b2b67c07e9b00446007eda879fe5e260994da934791f756370', 'dataset/build_arc_dataset.py': '705488e0501ba3e0e60671f1930370d2118eeb641a83ff9179b76e569f55124e', 'dataset/build_arc_eval_suite.py': '605ba63423c7f8ede34292140a5c23ee220d223b1e1e5079f5197ace86404f19', 'dataset/build_arc_submission_dataset.py': '547206d031575c610033a78a62fbde23ba426c842214239d58fb9020104570b6', 'dataset/build_arc_support_leave_one_out_suite.py': '677692c8fa6e181c1b2c955d21d588b6f485997b2f04e7fc9009ab2b382d7c86', 'dataset/build_arc_support_probe_suite.py': 'eebaff9ccb27b726ad2ee8a7d880630e6384ed744cdf024b13e03979590f5af3', 'dataset/build_hf_arc_mixture.py': 'ccf1c1bfea2216cb3a68a603d89d109c7d33a3b67872fe849401750d61192d43', 'dataset/build_maze_dataset.py': '839f29bf5f9fa98f3620572691bc7b869d818b4d38907c4a7b3bdaec6931965b', 'dataset/build_sudoku_dataset.py': '9cd1c28c4b186d990b9d671f82e4697eac19ae63ac58c3c29a54c662f2da1ea4', 'dataset/common.py': '5040fec39714b191d20e5493ba5913da897c22c805d48af7b295e894c7128581', 'diffusion/correlated_noise.py': '9e10d686f566020d747aca708b51e17f2c2ba3d2d49d53add3d740bc79efb5cb', 'diffusion/schedulers.py': '83ec0b515fdd40b6d9f558fde894aa717b1494ac5fd4cf6be5f546f99f80b0aa', 'drm_optimizers.py': 'e78ebaf34179dd34b4052166bf2d7abc15b0ae3e45f6e400c1e519ce45f82c3d', 'drm_runtime_retention.py': '7e85cffb4fc2ac1295fe225a756b033fb86fb9b77fde03c5a31779cef8222634', 'evaluate_checkpoint.py': 'efd2723950589e4e033f2a7495471ed5551982342d0b7923bb3d9864e2b61146', 'evaluate_checkpoint_ensemble.py': 'd8038afb556ae01e4bf4604bb821a1afed72de8558b2692747239b626556f350', 'evaluators/arc.py': '63daecf815b00b5ca1a947c54b75756d2ab175442c704f804783a36546a2f18d', 'evaluators/candidate_reranker.py': '5f891f45973ad059771b7e134f2c17eb224811af12fd8b9f63206783529ac45c', 'finetune_checkpoint.py': '5688cfed0647d22d5c224cf6c668e1dc9511298f2327027487add76a37938b36', 'kaggle_drm_runner.py': '03bd9988b4045e2afa4a9dc56388a9812e9d97c8ce805f7a692f4ce689834ad3', 'models/adam_atan2_fallback.py': 'd6518f235385ca8d3d57a4ac6c901aa8c0a9d95f65d8c968e75c52103dd6edef', 'models/adversarial_assistant.py': '70a3872841c8601a8a7f8966a8b19daae1a68b2f8f6f3754b618af899e767e9c', 'models/attention_diagnostics.py': '528aa4fa2c2454879c2d2716a6503de3025b1642dde736f167729b8e2fd68617', 'models/common.py': 'fa749ad9b68ac0852f9cda157baa3a9c2ff8abaee973751b32b7cd010a4cf859', 'models/dense_priors.py': 'ff930c6959fbae5a6d2294c0f57a87934ba7af62351e639c47bcde461afa8706', 'models/drm_rl.py': '33aa4417d0e9ff237eca9e630cd8e0562aa702811c8d00f59e6a207253ca2e8b', 'models/ema.py': '10f4dcbcda44dc044e51aeefa1344cc06e89b42c9d782d012dc018310e98c609', 'models/grid_features/__init__.py': '082f86c9fee9645957a668046ad12829e9807aace1bb4cac0923d1e8b5674973', 'models/grid_features/arc_features.py': '633c7c6cc5d48598faac3efdacfeaf94ef612e775650934db4c61ec22ed78a87', 'models/grid_features/basic_structure_auxiliary.py': '5934f02f4e7addc7e6d65bf3af6519db2a231446ee4e69d18cb16524f670b30e', 'models/grid_features/change_map_auxiliary.py': 'fb19495b4607e1860e886908810044f595126999c2f7faa9c49fa17011388f6e', 'models/grid_features/feature_heads.py': 'fd9505b4b931e28146390d814e204fa055bb5965ba3736bf3667192f9e8e3543', 'models/grid_features/feature_losses.py': '6c491081856fdf944f1f0cefb451fbbe7611707ed2a4808d6b11fd7ed273c4e1', 'models/inference_perturbations.py': 'aff0506dd2715b1c56bb1f02b38d2643357a682c6049d7e55540b095c1fc0f70', 'models/inference_weight_noise_schedule.py': 'e988e0a47b683bd92ce1477f18a0be30dfe60a52a799a209f550d8eb78761bcb', 'models/input_denoising_adapter.py': '8023039ad96a54133b9dc7db7ea31838be98e544e9c971d304a67515b604d576', 'models/layers.py': '4b79fbe5a027359442da789ce5315b218459956cdad640cbde42ddf224761fdc', 'models/loop_residual_memory.py': 'dcf176e3d7f8e49be2a339f6582060bb5b44357d3e15884a7262f91ffdfff5ed', 'models/losses.py': 'e393ab14de7614e09de9ff792aa85a846ffb3f647cd7f5a4a6303e0c3a9ec09a', 'models/mosc_curriculum.py': '09aaa7dfd1b0f36efaa3fa2fad3f401595a5af79227cc4285a2e39fe15bc3962', 'models/observed_innovation_assistant.py': '92eddddd5ef40f4bebc00126ea64d1ead9bbd6db3cabaef6d8be3c98e7ecbaee', 'models/puma_curriculum.py': '49cb31273531ed58c34d6df1f0cb918caf37901759624d6e608ca118c0dc435a', 'models/recursive_reasoning/legacy/hrm.py': 'eb9e27416b95de989a52bf766230c090506b60cca2517e452fdc7db5d95af459', 'models/recursive_reasoning/legacy/transformers_baseline.py': 'b720059b622ffd55ddb68b7120ae8dc3738a2129819c149e989ee14b441c45f9', 'models/recursive_reasoning/legacy/trm.py': '3454818b64a1abb45c062782d380aa4bb560e2cb35db9cc309cf367ca3ac262c', 'models/recursive_reasoning/legacy/trm_drm.py': 'b8f51873483dc19ec6a09db3e68b99139e245011a2194eb346434baf4eaebe91', 'models/recursive_reasoning/legacy/trm_no_inner.py': '0f27895db096e9c7a257596be8ceb9602160c847545c0fb46cadec25f253f217', 'models/recursive_reasoning/legacy/trm_singlez.py': 'c11824a4d5791dfbe6d6eb60100342fcf0fd03802450aa17b832bfdbc88a470e', 'models/recursive_reasoning/legacy/trm_sprm.py': '9980c883959dddba5a1016185f44ab7557cabc5a8d6c5def69e0227d6f8d65e8', 'models/recursive_reasoning/rm.py': '902d9917f9dbd0bd5edfc1aa53fd0016787c1313f5dc358b2f0bc64b331f9d76', 'models/route_loop.py': '55d17a47a73f7bdf4c16031728a3bb50c5781d751caf386e5ef47c84175198fd', 'models/routed_loop_controller.py': 'f8bf3b08eafe21c5db5b828ae275ad7ed4c8ad2881a4cc0e910017fcc8d42dfe', 'models/sparse_embedding.py': '9429742ce022918751331acf92c1a9b8d0f2f364e9acef5d71fb81b886c7a2d0', 'models/support_auxiliary.py': 'aa88f746bd2e69933020fc63f03303fc3401937510c94ceb588959c91275512d', 'pretrain.py': '15cbb402de6bd089bf203bdd4c5e0941c3202649610d4b7d9e6fa226be18bcdb', 'puzzle_dataset.py': '676debb1923288d64af0f85b210bbd9e0eac28e9f311c190938426a5a0d1092e', 'utils/functions.py': 'a7c54723be9ade0317afd1fe42d42da5e7a33e1b5cffbf9bdfc66f3791a3caef'}
EXPECTED_CHECKPOINT_SHA = "d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00"
"""Label-free terminal coverage checks for DRM notebook packaging."""


def summarize_coverage(challenges, submission, report):
    if set(submission) != set(challenges):
        raise ValueError('Submission task coverage differs from active challenges')
    counts = dict(tasks=len(challenges), queries=0, both_empty=0, missing_second=0)
    for task, challenge in challenges.items():
        rows = submission[task]
        if len(rows) != len(challenge['test']):
            raise ValueError(f'Query count mismatch: {task}')
        for row in rows:
            if set(row) != {'attempt_1', 'attempt_2'}:
                raise ValueError(f'Attempt keys mismatch: {task}')
            for grid in row.values():
                if grid == []:
                    continue
                if (not isinstance(grid, list) or not 1 <= len(grid) <= 30
                        or not all(isinstance(r, list) for r in grid)
                        or not 1 <= len(grid[0]) <= 30
                        or any(len(r) != len(grid[0]) for r in grid)
                        or any(type(v) is not int or not 0 <= v <= 9 for r in grid for v in r)):
                    raise ValueError(f'Invalid grid: {task}')
            counts['queries'] += 1
            counts['both_empty'] += not row['attempt_1'] and not row['attempt_2']
            counts['missing_second'] += bool(row['attempt_1']) and not row['attempt_2']
    cohorts = report['cohorts']
    ids = [t for c in cohorts.values() for t in c['task_ids']]
    if len(ids) != len(set(ids)) or set(ids) != set(challenges):
        raise ValueError('Cohort task partition mismatch')
    incomplete = {k: c['status'] for k, c in cohorts.items()
                  if c['status'] not in {'complete', 'reused_submission'}}
    counts['incomplete_cohorts'] = incomplete
    counts['full_drm_coverage'] = not incomplete and report['status'] == 'complete'
    # Valid-shaped fallback predictions are not evidence that DRM ran.
    return counts


def verify_runtime(root):
    for relative, digest in EXPECTED_RUNTIME_HASHES.items():
        if sha256_file(root / relative) != digest:
            raise RuntimeError(f"Published runtime mismatch: {relative}")

# ----------------------------------------------------------------------
# Eval12 diagnostic / production wrapper
# ----------------------------------------------------------------------
import math
import platform
import re
import threading
import time

EVAL12_VARIANT = 'fixed'
EXPECTED_TTT_OPTIMIZER_STEPS = 1750
EVAL12_COUNT = 12
PRODUCTION_DEADLINE_SECONDS = 12 * 60 * 60
VISIBLE_DEADLINE_SECONDS = 2 * 60 * 60
PRODUCTION_DEADLINE_BUFFER_SECONDS = 600
VISIBLE_DEADLINE_BUFFER_SECONDS = 300
CLEANUP_ENABLED_DEFAULT = 'true'
NONFINITE_RE = re.compile(r"(?<![A-Za-z])(?:nan|inf(?:inity)?)(?![A-Za-z])", re.I)
STRUCTURE_SCORE_SENTINEL_RE = re.compile(
    r"(?:^|[/\\])candidate_diagnostics\.json\.queries\[\d+\]"
    r"\.ranked_candidates\[\d+\]\.structure_score$"
)


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _truthy(value):
    return str(value or "").strip().lower() in ['1', 'on', 't', 'true', 'y', 'yes']


def _input_json_paths(filename):
    root = Path("/kaggle/input")
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob(filename) if path.is_file())


def _evaluation_challenges_path():
    explicit = os.getenv("DRM_EVALUATION_CHALLENGES_PATH", "").strip()
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.name != "arc-agi_evaluation_challenges.json" or not path.is_file():
            raise ValueError("DRM_EVALUATION_CHALLENGES_PATH must name evaluation challenges")
        return path
    paths = _input_json_paths("arc-agi_evaluation_challenges.json")
    if not paths:
        raise FileNotFoundError("arc-agi_evaluation_challenges.json was not mounted")
    return paths[0]


def _freeze_eval12():
    source_path = _evaluation_challenges_path()
    challenges = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("evaluation challenges must be a non-empty JSON object")
    task_ids = sorted(challenges)[:EVAL12_COUNT]
    if len(task_ids) != EVAL12_COUNT:
        raise ValueError(f"expected at least {EVAL12_COUNT} evaluation tasks")
    selected = {task_id: challenges[task_id] for task_id in task_ids}
    target_dir = WORKING_ROOT / "eval12"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "arc-agi_test_challenges.json"
    _write_json(target, selected)
    _write_json(
        target_dir / "selection.json",
        {
            "format_version": 1,
            "source_path": str(source_path),
            "source_sha256": sha256_file(source_path),
            "task_ids": task_ids,
            "task_count": len(selected),
            "query_count": sum(len(value.get("test", [])) for value in selected.values()),
            "label_free": True,
        },
    )
    return target, selected, source_path


def _install_authoritative_config(*, visible):
    # The notebook environment can contain stale DRM_* settings from a
    # prior cell or attached dataset.  Install one recipe atomically.
    for key in list(os.environ):
        if key.startswith("DRM_"):
            del os.environ[key]
    os.environ.update({key: str(value) for key, value in USER_CONFIG.items()})
    os.environ["DRM_PUBLIC_MAX_TASKS"] = "0"
    os.environ["DRM_DEADLINE_SECONDS"] = str(
        VISIBLE_DEADLINE_SECONDS if visible else PRODUCTION_DEADLINE_SECONDS
    )
    os.environ["DRM_DEADLINE_BUFFER_SECONDS"] = str(
        VISIBLE_DEADLINE_BUFFER_SECONDS if visible else PRODUCTION_DEADLINE_BUFFER_SECONDS
    )
    os.environ["DRM_FAIL_ON_PARTIAL"] = "true"
    os.environ["DRM_TTT_DETERMINISTIC"] = "true" if EVAL12_VARIANT == "fixed" else "false"
    if EVAL12_VARIANT == "fixed":
        os.environ["DRM_TTT_DETERMINISTIC_SDPA_BACKEND"] = "flash"
    else:
        os.environ.pop("DRM_TTT_DETERMINISTIC_SDPA_BACKEND", None)
    os.environ["DRM_BALANCE_COHORT_COSTS"] = "false" if EVAL12_VARIANT == "fixed" else "true"
    # The patched runtime uses this opt-in switch.  Keeping the key in
    # the wrapper makes the baseline/fixed distinction explicit while
    # older runtimes simply ignore it.
    os.environ["DRM_CLEANUP_COMPLETED_COHORTS"] = os.getenv(
        "DRM_CLEANUP_COMPLETED_COHORTS", 'true'
    )


def _environment_report():
    report = {
        "format_version": 1,
        "python": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "variant": EVAL12_VARIANT,
        "torch": {"available": False},
        "numpy": {"available": False},
        "gpu": {"available": False, "devices": []},
    }
    try:
        import numpy as np
        report["numpy"] = {"available": True, "version": np.__version__}
    except Exception as exc:
        report["numpy"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        import torch
        torch_report = {
            "available": True,
            "version": torch.__version__,
            "cuda_version": getattr(torch.version, "cuda", None),
        }
        report["torch"] = torch_report
        if torch.cuda.is_available():
            devices = []
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append({
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                })
            report["gpu"] = {
                "available": True,
                "count": len(devices),
                "devices": devices,
            }
    except Exception as exc:
        report["torch"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        report["gpu"]["nvidia_smi"] = {
            "returncode": result.returncode,
            "stdout": result.stdout[-20000:],
            "stderr": result.stderr[-20000:],
        }
    except Exception as exc:
        report["gpu"]["nvidia_smi"] = {"error": f"{type(exc).__name__}: {exc}"}
    return report


class _DiskTelemetry:
    def __init__(self, root, interval=15):
        self.root = Path(root)
        self.interval = max(1, int(interval))
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self, label):
        try:
            usage = shutil.disk_usage(self.root)
            row = {
                "label": label,
                "unix": time.time(),
                "total_bytes": int(usage.total),
                "used_bytes": int(usage.used),
                "free_bytes": int(usage.free),
            }
        except OSError as exc:
            row = {"label": label, "unix": time.time(), "error": f"{type(exc).__name__}: {exc}"}
        self.samples.append(row)

    def start(self):
        self.sample("startup")
        def worker():
            while not self.stop_event.wait(self.interval):
                self.sample("interval")
        self.thread = threading.Thread(target=worker, name="drm-disk-telemetry", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=max(2, self.interval + 1))
        self.sample("completion")
        used = [row["used_bytes"] for row in self.samples if "used_bytes" in row]
        startup = next((row.get("used_bytes") for row in self.samples if row.get("label") == "startup"), None)
        completion = next(
            (row.get("used_bytes") for row in reversed(self.samples)
             if row.get("label") == "completion"),
            None,
        )
        maximum = max(used) if used else None
        payload = {
            "format_version": 1,
            "samples": self.samples,
            "startup_used_bytes": startup,
            "completion_used_bytes": completion,
            "maximum_used_bytes": maximum,
            "maximum_used_delta_bytes": (
                maximum - startup
                if maximum is not None and startup is not None
                else None
            ),
            "cleanup_reclaimed_bytes": 0,
        }
        _write_json(WORKING_ROOT / "disk_telemetry.json", payload)


def _find_run_report():
    output_dir = Path(os.environ["DRM_OUTPUT_DIR"])
    path = output_dir / "run_report.json"
    if not path.is_file():
        raise FileNotFoundError(f"DRM run report missing: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("DRM run report must be a JSON object")
    return output_dir, report


def _candidate_paths_for_report(output_dir, details):
    paths = []
    for key in ("finetune_report", "finetune_report_path", "adapted_checkpoint", "adapted_checkpoint_path"):
        value = details.get(key)
        if isinstance(value, str):
            path = Path(value)
            if key.startswith("finetune"):
                paths.append(path)
            else:
                paths.append(path.parent / "finetune_report.json")
    fingerprint = details.get("run_fingerprint")
    label = details.get("label")
    if isinstance(fingerprint, str):
        paths.append(
            output_dir
            / "cohorts"
            / str(label)
            / "runs"
            / fingerprint
            / "adapt"
            / "finetune_report.json"
        )
    for path in list(paths):
        paths.append(path.parent / "cleanup_receipt.json")
    return paths


def _find_finetune_report(output_dir, label, details):
    local = dict(details)
    local["label"] = label
    candidates = _candidate_paths_for_report(output_dir, local)
    for candidate in candidates:
        if candidate.name == "finetune_report.json" and candidate.is_file():
            return candidate
    # Reports survive the fixed-runtime checkpoint cleanup, so this
    # bounded search remains valid when the checkpoint itself is gone.
    cohort_root = output_dir / "cohorts" / label
    if cohort_root.is_dir():
        found = sorted(cohort_root.rglob("finetune_report.json"))
        if found:
            return found[-1]
    raise FileNotFoundError(f"finetune_report.json missing for {label}")


def _find_cleanup_receipt(output_dir, label, details, finetune_path):
    candidates = []
    for key in ("cleanup_receipt", "cleanup_receipt_path"):
        value = details.get(key)
        if isinstance(value, str):
            candidates.append(Path(value))
    candidates.extend((
        finetune_path.parent / "cleanup_receipt.json",
        finetune_path.parent / "cleanup_report.json",
        output_dir / "cohorts" / label / "cleanup_receipt.json",
    ))
    return next((path for path in candidates if path.is_file()), None)


def _checkpoint_step(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"step_(\d+)(?:\.json)?", Path(value).name)
    return int(match.group(1)) if match else None


def _audit_cohorts(output_dir, report, expected_task_ids):
    failures = []
    cohort_reports = report.get("cohorts")
    if not isinstance(cohort_reports, dict) or not cohort_reports:
        return {"passed": False, "failures": ["run report has no cohorts"], "cohorts": {}}
    seen = []
    audited_cohorts = {}
    cleanup_reclaimed = 0
    for label, details in cohort_reports.items():
        if not isinstance(details, dict):
            failures.append(f"{label}: cohort details are not an object")
            continue
        task_ids = details.get("task_ids")
        if not isinstance(task_ids, list):
            failures.append(f"{label}: missing task_ids")
            task_ids = []
        seen.extend(str(task_id) for task_id in task_ids)
        if details.get("status") != "complete":
            failures.append(f"{label}: status={details.get('status')}")
        try:
            finetune_path = _find_finetune_report(output_dir, label, details)
            finetune = json.loads(finetune_path.read_text(encoding="utf-8"))
            adaptation = finetune.get("adaptation", {})
            actual_steps = int(adaptation.get("optimizer_steps", -1))
            if actual_steps != EXPECTED_TTT_OPTIMIZER_STEPS:
                failures.append(f"{label}: optimizer_steps={actual_steps}")
            checkpoint_values = [
                details.get("adapted_checkpoint"),
                adaptation.get("checkpoint"),
            ]
            snapshots = adaptation.get("snapshots", [])
            if isinstance(snapshots, list):
                checkpoint_values.extend(
                    item.get("checkpoint") for item in snapshots if isinstance(item, dict)
                )
            steps = [_checkpoint_step(value) for value in checkpoint_values]
            steps = [step for step in steps if step is not None]
            final_snapshot_step = None
            if isinstance(snapshots, list) and snapshots:
                final_snapshot_step = _checkpoint_step(
                    snapshots[-1].get("checkpoint")
                    if isinstance(snapshots[-1], dict)
                    else None
                )
            adaptation_step = _checkpoint_step(adaptation.get("checkpoint"))
            if (
                not steps
                or adaptation_step != EXPECTED_TTT_OPTIMIZER_STEPS
                or final_snapshot_step != EXPECTED_TTT_OPTIMIZER_STEPS
            ):
                failures.append(f"{label}: checkpoint basename steps={steps}")
            if EVAL12_VARIANT == "fixed":
                deterministic = finetune.get("deterministic_cuda")
                deterministic_enabled = (
                    deterministic.get("enabled")
                    if isinstance(deterministic, dict)
                    else deterministic
                )
                deterministic_backend = None
                if isinstance(deterministic, dict):
                    deterministic_backend = deterministic.get(
                        "sdpa_backend", deterministic.get("backend")
                    )
                deterministic_backend = deterministic_backend or finetune.get(
                    "deterministic_sdpa_backend"
                )
                if deterministic_enabled is not True or deterministic_backend != "flash":
                    failures.append(
                        f"{label}: deterministic CUDA policy={deterministic!r} "
                        f"backend={deterministic_backend!r}"
                    )
                latest_metadata_path = Path(adaptation.get("checkpoint", "")).parent / "latest_checkpoint.json"
                if not latest_metadata_path.is_file():
                    failures.append(f"{label}: latest checkpoint metadata missing")
                else:
                    latest_metadata = json.loads(
                        latest_metadata_path.read_text(encoding="utf-8")
                    )
                    if (
                        not isinstance(latest_metadata, dict)
                        or latest_metadata.get("is_final") is not True
                        or latest_metadata.get("ema") is not True
                        or int(latest_metadata.get("step", -1))
                        != EXPECTED_TTT_OPTIMIZER_STEPS
                        or int(latest_metadata.get("total_steps", -1))
                        != EXPECTED_TTT_OPTIMIZER_STEPS
                    ):
                        failures.append(f"{label}: latest checkpoint metadata is inconsistent")
            repair = details.get("submission_repair")
            if not isinstance(repair, dict):
                failures.append(f"{label}: submission_repair missing")
            elif int(repair.get("fallback_attempt_count", -1)) != 0:
                failures.append(
                    f"{label}: fallback_attempt_count={repair.get('fallback_attempt_count')}"
                )
            run_fingerprint = details.get("run_fingerprint")
            cohort_submission = None
            if isinstance(run_fingerprint, str):
                cohort_root = output_dir / "cohorts" / label / "runs" / run_fingerprint
                cohort_submission_path = cohort_root / "submission.json"
                if cohort_submission_path.is_file():
                    cohort_submission = json.loads(
                        cohort_submission_path.read_text(encoding="utf-8")
                    )
                    expected_rows = {task_id: cohort_submission.get(task_id) for task_id in task_ids}
                    if any(task_id not in cohort_submission for task_id in task_ids):
                        failures.append(f"{label}: cohort submission task coverage missing")
                    else:
                        # The merged rows must be the exact rows that
                        # the completed cohort committed to its run root.
                        merged_path = Path(os.environ["DRM_SUBMISSION_PATH"])
                        if merged_path.is_file():
                            merged = json.loads(merged_path.read_text(encoding="utf-8"))
                            if any(merged.get(task_id) != expected_rows[task_id] for task_id in task_ids):
                                failures.append(f"{label}: merged submission differs from cohort commit")
                else:
                    failures.append(f"{label}: cohort submission.json missing")
            else:
                failures.append(f"{label}: run_fingerprint missing")
            raw_submission = details.get("nested_submission")
            if not isinstance(raw_submission, str):
                raw_submission = None
                if isinstance(run_fingerprint, str):
                    run_root = output_dir / "cohorts" / label / "runs" / run_fingerprint
                    raw_candidates = sorted(
                        path for path in run_root.rglob("submission.json")
                        if "evaluators" in path.parts
                    )
                    if raw_candidates:
                        raw_submission = str(raw_candidates[-1])
            if raw_submission is None or not Path(raw_submission).is_file():
                failures.append(f"{label}: AIRV raw submission missing")
            cleanup_path = _find_cleanup_receipt(output_dir, label, details, finetune_path)
            receipt = None
            storage_cleanup = details.get("storage_cleanup")
            if isinstance(storage_cleanup, dict):
                removed = storage_cleanup.get("removed_bytes", 0)
                retained = storage_cleanup.get("retained_bytes", 0)
                if not isinstance(removed, (int, float)) or removed < 0:
                    failures.append(f"{label}: invalid storage_cleanup.removed_bytes")
                else:
                    cleanup_reclaimed += int(removed)
                if not isinstance(retained, (int, float)) or retained < 0:
                    failures.append(f"{label}: invalid storage_cleanup.retained_bytes")
                if storage_cleanup.get("status") in {"failed", "error"}:
                    failures.append(f"{label}: storage cleanup failed")
                if EVAL12_VARIANT == "fixed":
                    if storage_cleanup.get("status") != "cleaned":
                        failures.append(
                            f"{label}: storage cleanup status={storage_cleanup.get('status')}"
                        )
                    if not isinstance(removed, (int, float)) or removed <= 0:
                        failures.append(f"{label}: storage cleanup reclaimed no bytes")
                    if storage_cleanup.get("errors"):
                        failures.append(f"{label}: storage cleanup has errors")
            elif EVAL12_VARIANT == "fixed":
                failures.append(f"{label}: storage cleanup receipt missing")
            if _truthy(os.getenv("DRM_CLEANUP_COMPLETED_COHORTS", CLEANUP_ENABLED_DEFAULT)):
                if cleanup_path is None:
                    if not isinstance(storage_cleanup, dict):
                        failures.append(f"{label}: cleanup receipt missing")
                else:
                    receipt = json.loads(cleanup_path.read_text(encoding="utf-8"))
                    if isinstance(receipt, dict):
                        if receipt.get("success") is False or receipt.get("status") in {"failed", "error"}:
                            failures.append(f"{label}: cleanup failed")
                        for key in ("predictions_persisted", "report_persisted"):
                            if key in receipt and receipt[key] is not True:
                                failures.append(f"{label}: {key}={receipt[key]!r}")
                        reclaimed = receipt.get("reclaimed_bytes", receipt.get("bytes_reclaimed", 0))
                        if isinstance(reclaimed, (int, float)) and reclaimed >= 0:
                            cleanup_reclaimed += int(reclaimed)
            audited_cohorts[label] = {
                "status": details.get("status"),
                "task_ids": task_ids,
                "finetune_report": str(finetune_path),
                "optimizer_steps": actual_steps,
                "checkpoint_steps": steps,
                "final_snapshot_step": final_snapshot_step,
                "checkpoint_exists_after_run": any(
                    isinstance(value, str) and Path(value).is_file() for value in checkpoint_values
                ),
                "airv_raw_submission": raw_submission,
                "cleanup_receipt": str(cleanup_path) if cleanup_path else None,
                "storage_cleanup": storage_cleanup,
                "cleanup": receipt,
            }
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
    if seen != list(expected_task_ids) and set(seen) != set(expected_task_ids):
        failures.append("cohort task partition differs from active challenges")
    if len(seen) != len(set(seen)):
        failures.append("cohort task partition contains duplicate task ids")
    if report.get("status") != "complete":
        failures.append(f"run report status={report.get('status')}")
    if EVAL12_VARIANT == "fixed":
        if report.get("ttt_deterministic_cuda") is not True:
            failures.append("run report deterministic CUDA flag is not true")
        if report.get("ttt_deterministic_sdpa_backend") != "flash":
            failures.append("run report deterministic SDPA backend is not flash")
        if report.get("cohort_balance") != "input_order":
            failures.append("run report cohort balance is not input_order")
    return {
        "passed": not failures,
        "failures": failures,
        "cohorts": audited_cohorts,
        "cleanup_reclaimed_bytes": cleanup_reclaimed,
    }


def _is_expected_structure_score_sentinel(value, path):
    """Recognize only ARC's deliberate missing-critic-score sentinel."""
    return (
        isinstance(value, float)
        and math.isinf(value)
        and value < 0
        and STRUCTURE_SCORE_SENTINEL_RE.search(path) is not None
    )


def _collect_nonfinite(value, path, result, allowed, allow_structure_score_sentinel):
    if isinstance(value, float) and not math.isfinite(value):
        if (
            allow_structure_score_sentinel
            and _is_expected_structure_score_sentinel(value, path)
        ):
            allowed.append(path)
        else:
            result.append(path)
    elif isinstance(value, dict):
        for key, child in value.items():
            _collect_nonfinite(
                child,
                f"{path}.{key}",
                result,
                allowed,
                allow_structure_score_sentinel,
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _collect_nonfinite(
                child,
                f"{path}[{index}]",
                result,
                allowed,
                allow_structure_score_sentinel,
            )


def _audit_nonfinite(output_dir, run_report=None):
    json_values = []
    json_allowed_values = []
    log_values = []
    if run_report is None:
        report_path = Path(output_dir) / "run_report.json"
        try:
            run_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            run_report = None
    report_support_aux = (
        run_report.get("support_aux")
        if isinstance(run_report, dict)
        else None
    )
    for path in sorted(output_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        locations = []
        allowed_locations = []
        allow_structure_score_sentinel = (
            path.name == "candidate_diagnostics.json"
            and payload.get("candidate_ranking") == "votes"
            and report_support_aux == "none"
        )
        _collect_nonfinite(
            payload,
            str(path),
            locations,
            allowed_locations,
            allow_structure_score_sentinel,
        )
        json_values.extend(locations)
        json_allowed_values.extend(allowed_locations)
    for path in sorted(output_dir.rglob("*.log")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if NONFINITE_RE.search(line):
                log_values.append({"path": str(path), "line": line_number})
    payload = {
        "format_version": 1,
        "json_nonfinite_values": json_values,
        "json_allowed_structure_score_sentinels": json_allowed_values,
        "json_nonfinite_value_count": len(json_values) + len(json_allowed_values),
        "log_nonfinite_lines": log_values,
        "passed": not json_values and not log_values,
    }
    _write_json(WORKING_ROOT / "nonfinite_audit.json", payload)
    return payload


def _solution_path(evaluation_path):
    sibling = evaluation_path.with_name("arc-agi_evaluation_solutions.json")
    if sibling.is_file():
        return sibling
    paths = _input_json_paths("arc-agi_evaluation_solutions.json")
    if not paths:
        raise FileNotFoundError("arc-agi_evaluation_solutions.json was not mounted")
    return paths[0]


def _score_eval12(submission, solutions, challenges):
    if set(submission) != set(challenges):
        raise ValueError("eval12 submission task coverage mismatch")
    query_hits = 0
    top2_hits = 0
    whole_task_hits = 0
    top2_whole_task_hits = 0
    query_count = 0
    task_macro_points = 0.0
    top2_task_macro_points = 0.0
    per_task = {}
    for task_id, challenge in challenges.items():
        expected_rows = solutions.get(task_id)
        predicted_rows = submission[task_id]
        if (
            not isinstance(expected_rows, list)
            or not isinstance(predicted_rows, list)
            or len(expected_rows) != len(predicted_rows)
        ):
            raise ValueError(f"solution row count mismatch for {task_id}")
        attempt_hits = []
        top2 = []
        for predicted, expected in zip(predicted_rows, expected_rows, strict=True):
            if not isinstance(predicted, dict):
                raise ValueError(f"submission row is not an object for {task_id}")
            first = predicted.get("attempt_1") == expected
            second = predicted.get("attempt_2") == expected
            attempt_hits.append(first)
            top2.append(first or second)
            query_hits += int(first)
            top2_hits += int(first or second)
            query_count += 1
        task_query_count = len(expected_rows)
        if task_query_count <= 0:
            raise ValueError(f"task has no query rows: {task_id}")
        task_first_hits = sum(attempt_hits)
        task_top2_hits = sum(top2)
        # Official ARC task-macro is the unweighted mean of each
        # task's query accuracy.  Keep exact whole-task hits as a
        # separate diagnostic because the two differ when tasks have
        # unequal query counts.
        task_macro_points += task_first_hits / task_query_count
        top2_task_macro_points += task_top2_hits / task_query_count
        whole_task_hits += int(all(attempt_hits))
        top2_whole_task_hits += int(all(top2))
        per_task[task_id] = {
            "query_count": task_query_count,
            "attempt_1_query_hits": task_first_hits,
            "top_2_query_hits": task_top2_hits,
            "attempt_1_query_accuracy": task_first_hits / task_query_count,
            "top_2_query_accuracy": task_top2_hits / task_query_count,
            "attempt_1_task_solved": all(attempt_hits),
            "top_2_task_solved": all(top2),
        }
    if not query_count:
        raise ValueError("eval12 has no query rows")
    return {
        "status": "scored",
        "task_count": len(challenges),
        "query_count": query_count,
        "attempt_1_query_hits": query_hits,
        "top_2_query_hits": top2_hits,
        "attempt_1_query_accuracy": query_hits / query_count,
        "top_2_query_accuracy": top2_hits / query_count,
        "attempt_1_task_macro_points": task_macro_points,
        "top_2_task_macro_points": top2_task_macro_points,
        "attempt_1_task_macro": task_macro_points / len(challenges),
        "top_2_task_macro": top2_task_macro_points / len(challenges),
        "attempt_1_task_macro_percent": 100 * task_macro_points / len(challenges),
        "top_2_task_macro_percent": 100 * top2_task_macro_points / len(challenges),
        # These names are retained for compatibility with the
        # runner's exact-whole-task score report.
        "attempt_1_task_hits": whole_task_hits,
        "top_2_task_hits": top2_whole_task_hits,
        "attempt_1_whole_task_hits": whole_task_hits,
        "top_2_whole_task_hits": top2_whole_task_hits,
        "attempt_1_whole_task_macro": whole_task_hits / len(challenges),
        "top_2_whole_task_macro": top2_whole_task_hits / len(challenges),
        "task_results": per_task,
    }


def _run_eval12():
    original_rerun = _truthy(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
    visible = not original_rerun
    evaluation_override = os.getenv("DRM_EVALUATION_CHALLENGES_PATH", "").strip()
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    _install_authoritative_config(visible=visible)
    if evaluation_override:
        # This is a label-free challenge source override, so retain
        # it across the authoritative DRM_* reset.
        os.environ["DRM_EVALUATION_CHALLENGES_PATH"] = evaluation_override
    source_path = None
    selected = None
    if visible:
        challenge_path, selected, source_path = _freeze_eval12()
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "true"
        os.environ["DRM_CHALLENGES_PATH"] = str(challenge_path)
    else:
        # A stale visible override must never narrow the scored hidden run.
        os.environ.pop("DRM_CHALLENGES_PATH", None)
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "true"

    _write_json(WORKING_ROOT / "environment.json", _environment_report())
    telemetry = _DiskTelemetry(
        WORKING_ROOT,
        int(os.getenv("DRM_DISK_TELEMETRY_INTERVAL_SECONDS", "15")),
    )
    telemetry.start()
    generation_error = None
    generation_returncode = 0
    try:
        generation_returncode = int(run_drm_pipeline() or 0)
    except BaseException as exc:
        generation_error = f"{type(exc).__name__}: {exc}"
        generation_returncode = 1
        print("DRM generation failed; preserving all available outputs:", generation_error, flush=True)
    finally:
        telemetry.stop()

    verification = {
        "format_version": 1,
        "variant": EVAL12_VARIANT,
        "visible_diagnostic": visible,
        "generation_terminal": True,
        "generation_returncode": generation_returncode,
        "generation_error": generation_error,
        "challenge_source_path": str(source_path) if source_path else None,
        "active_challenge_path": None,
        "active_task_ids": sorted(selected) if selected else None,
        "label_free_generation": True,
        "score": {"status": "not_scored_before_generation_terminal"},
        "passed": False,
        "failures": [],
    }
    output_dir = Path(os.environ["DRM_OUTPUT_DIR"])
    try:
        output_dir, report = _find_run_report()
        active_path = Path(report["challenge_path"])
        active = json.loads(active_path.read_text(encoding="utf-8"))
        verification["active_challenge_path"] = str(active_path)
        verification["active_task_ids"] = sorted(active)
        verification["run_report_status"] = report.get("status")
        audit = _audit_cohorts(output_dir, report, sorted(active))
        verification["cohort_audit"] = audit
        verification["nonfinite_audit"] = _audit_nonfinite(output_dir, report)
        submission_path = Path(os.environ["DRM_SUBMISSION_PATH"])
        submission = json.loads(submission_path.read_text(encoding="utf-8"))
        # Ground truth is intentionally resolved only here, after the
        # runner subprocess and its durable report have terminated.
        audits_passed = (
            audit.get("passed")
            and verification["nonfinite_audit"].get("passed")
        )
        if visible and generation_returncode == 0 and audits_passed:
            solutions_path = _solution_path(Path(verification["challenge_source_path"]))
            solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
            verification["score"] = _score_eval12(submission, solutions, active)
            verification["score"]["solutions_path"] = str(solutions_path)
        elif visible:
            verification["score"] = {
                "status": "not_scored_incomplete_generation",
                "solutions_path": None,
                "reason": "generation coverage/audits must pass before reading labels",
            }
        else:
            verification["score"] = {
                "status": "skipped_hidden_rerun",
                "solutions_path": None,
                "reason": "hidden competition generation never reads labels",
            }
        telemetry_payload = json.loads((WORKING_ROOT / "disk_telemetry.json").read_text())
        telemetry_payload["cleanup_reclaimed_bytes"] = audit.get("cleanup_reclaimed_bytes", 0)
        _write_json(WORKING_ROOT / "disk_telemetry.json", telemetry_payload)
        verification["disk_telemetry"] = telemetry_payload
        score_ok = (
            not visible or verification["score"].get("status") == "scored"
        )
        verification["passed"] = bool(
            generation_returncode == 0
            and audit.get("passed")
            and verification["nonfinite_audit"].get("passed")
            and score_ok
        )
        if not verification["passed"]:
            verification["failures"].extend(audit.get("failures", []))
            if not verification["nonfinite_audit"].get("passed"):
                verification["failures"].append("nonfinite values were logged")
            if generation_returncode:
                verification["failures"].append("generation subprocess failed")
            if visible and not score_ok:
                verification["failures"].append("eval12 score was unavailable")
    except BaseException as exc:
        verification["failures"].append(f"{type(exc).__name__}: {exc}")
    _write_json(WORKING_ROOT / "verification.json", verification)
    print("DRM_EVAL12_VERIFICATION", json.dumps({
        "variant": EVAL12_VARIANT,
        "passed": verification["passed"],
        "generation_returncode": generation_returncode,
        "score": verification["score"].get("status"),
    }, sort_keys=True), flush=True)
    result = 0 if verification["passed"] else 1
    if result and visible:
        raise RuntimeError(
            "DRM eval12 verification failed; see "
            f"{WORKING_ROOT / 'verification.json'}"
        )
    return result


if __name__ == "__main__":
    _run_eval12()
