#!/usr/bin/env python3
"""Bootstrap the Kaggle runtime for ARC Prize 2026 notebooks."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

DEFAULT_COMPETITION_SLUG = "arc-prize-2026-arc-agi-2"
DEFAULT_MODEL_CONFIG_MODULES = "codet5_large,codet5_large_v3"
DEFAULT_WHEELHOUSE_DATASET_ID = "jcole75/arc2026-p100-wheelhouse"
DEFAULT_WHEELHOUSE_SLUG = "arc2026-p100-wheelhouse"
DEFAULT_REQUIRED_ARCH = "sm_60"

TORCH_PACKAGES = (
    "torch==2.5.1+cu118",
    "torchvision==0.20.1+cu118",
    "torchaudio==2.5.1+cu118",
)
NUMERIC_STACK_PACKAGES = (
    "numpy==2.2.2",
    "scipy==1.15.3",
    "scikit-learn==1.7.2",
)
DEFAULT_VENDOR_ROOT = Path("/tmp/arc2026_runtime_vendor")

TORCH_WHEEL_PATTERNS = (
    "torch-2.5.1*cu118-*.whl",
    "torchvision-0.20.1*cu118-*.whl",
    "torchaudio-2.5.1*cu118-*.whl",
)
TRUEISH = {"1", "true", "t", "yes", "y", "on"}
FALSEISH = {"0", "false", "f", "no", "n", "off"}


def _normalized_env_flag(name: str) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    text = str(raw).strip().lower()
    return text or None


def resolve_test_mode_enabled() -> bool:
    """Return True for editor/smoke runs, False for full competition submissions."""
    repo_root = Path(__file__).resolve().parents[1]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from src.modules.config.paths import is_kaggle_test_mode_enabled

    return is_kaggle_test_mode_enabled()


def is_competition_rerun() -> bool:
    """True when the run should use the competition test-challenge split."""
    repo_root = Path(__file__).resolve().parents[1]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from src.modules.config.paths import is_kaggle_competition_rerun

    return is_kaggle_competition_rerun()


def resolve_owner() -> str:
    return (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()


def resolve_competition_data_path(
    slug: str = DEFAULT_COMPETITION_SLUG,
    *,
    rerun: bool | None = None,
) -> str:
    effective_rerun = is_competition_rerun() if rerun is None else bool(rerun)
    split = "arc-agi_test_challenges.json" if effective_rerun else "arc-agi_evaluation_challenges.json"
    candidates = [
        Path("/kaggle/input") / slug / split,
        Path("/kaggle/input/competitions") / slug / split,
    ]
    resolved = next((candidate for candidate in candidates if candidate.exists()), candidates[-1])
    return str(resolved)


def _resolve_arc_challenges_path(path: str) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from src.modules.config.paths import resolve_arc_challenges_path

    return resolve_arc_challenges_path(path)


def _public_data_path_override() -> str:
    for key in ("ARC_PUBLIC_DATA_PATH", "ARC_PUBLIC_TEST_DATA_PATH", "ARC_DATA_PATH_OVERRIDE"):
        value = os.getenv(key, "").strip()
        if value:
            return value
    return ""


def configure_environment() -> dict[str, Any]:
    test_mode = resolve_test_mode_enabled()
    rerun = is_competition_rerun()
    owner = resolve_owner()

    os.environ["TEST_MODE"] = "true" if test_mode else "false"
    os.environ["DETECT_TEST_MODE_ID"] = os.getenv("DETECT_TEST_MODE_ID", "false")
    if "TOTAL_TIME_HOURS" not in os.environ and "TOTAL_TIME_MINUTES" not in os.environ:
        os.environ["TOTAL_TIME_HOURS"] = "12" if rerun else "1.0"
    if not os.getenv("BUFFER_TIME_MINUTES", "").strip():
        os.environ["BUFFER_TIME_MINUTES"] = "15" if rerun else "2"
    os.environ["MODEL_TIME_LIMIT_PROPORTIONAL"] = os.getenv("MODEL_TIME_LIMIT_PROPORTIONAL", "false")

    os.environ["TEST_MODE_NUM_TASKS"] = os.getenv("TEST_MODE_NUM_TASKS", "2")
    os.environ["TEST_MODE_SAMPLE_SEED"] = os.getenv("TEST_MODE_SAMPLE_SEED", "42")
    os.environ["TEST_MODE_TTT_ITEMS"] = os.getenv("TEST_MODE_TTT_ITEMS", "40")
    os.environ["TEST_MODE_INFERENCE_ITEMS"] = os.getenv("TEST_MODE_INFERENCE_ITEMS", "40")
    if not rerun:
        public_task_ids = os.getenv("ARC_PUBLIC_TEST_MODE_TASK_IDS")
        if public_task_ids is not None:
            os.environ["TEST_MODE_TASK_IDS"] = public_task_ids
        public_num_tasks = os.getenv("ARC_PUBLIC_TEST_MODE_NUM_TASKS", "").strip()
        if public_num_tasks:
            os.environ["TEST_MODE_NUM_TASKS"] = public_num_tasks

    os.environ["GLOBAL_TTT_ENABLED"] = os.getenv("GLOBAL_TTT_ENABLED", "true")
    os.environ["USE_TPU"] = os.getenv("USE_TPU", "false")
    os.environ["ARC_TORCH_OPTIMIZER"] = os.getenv("ARC_TORCH_OPTIMIZER", "adamw")

    os.environ["SAVE_STEPS"] = os.getenv("SAVE_STEPS", "2000")
    os.environ["GLOBAL_TTT_SAMPLES"] = os.getenv("GLOBAL_TTT_SAMPLES", "45000")
    os.environ["GLOBAL_INF_SAMPLES"] = os.getenv("GLOBAL_INF_SAMPLES", "10000")
    os.environ["SE"] = os.getenv("SE", "1")
    os.environ["PRESERVE_FINETUNED_MODEL"] = os.getenv("PRESERVE_FINETUNED_MODEL", "false")
    os.environ["SYMBOL_ENCODING_ENABLED"] = os.getenv("SYMBOL_ENCODING_ENABLED", "false")
    os.environ["SYMBOL_ENCODING_SCHEME"] = os.getenv("SYMBOL_ENCODING_SCHEME", "letters")
    os.environ["MODEL_CONFIG_MODULES"] = os.getenv("MODEL_CONFIG_MODULES", DEFAULT_MODEL_CONFIG_MODULES)
    if rerun:
        # Hidden competition reruns must never inherit visible/editor data
        # overrides. Fixed public IDs or public datasets are not meaningful on
        # the hidden split.
        os.environ["ARC_DATA_PATH"] = resolve_competition_data_path(rerun=True)
    elif _public_data_path_override():
        os.environ["ARC_DATA_PATH"] = _resolve_arc_challenges_path(_public_data_path_override())
    elif os.getenv("ARC_DATA_PATH", "").strip():
        os.environ["ARC_DATA_PATH"] = _resolve_arc_challenges_path(os.getenv("ARC_DATA_PATH", "").strip())
    else:
        os.environ.setdefault("ARC_DATA_PATH", resolve_competition_data_path(rerun=rerun))

    return {
        "owner": owner,
        "is_competition_rerun": rerun,
        "data_path": os.environ["ARC_DATA_PATH"],
        "model_config_modules": os.environ["MODEL_CONFIG_MODULES"],
        "test_mode": os.environ["TEST_MODE"],
        "test_mode_enabled": test_mode,
    }


def _run_command(cmd: list[str]) -> None:
    printable = " ".join(cmd)
    print(f"[runtime-bootstrap] {printable}", flush=True)
    subprocess.check_call(cmd)


def resolve_wheelhouse_root(owner: str | None = None) -> Path | None:
    effective_owner = (owner or resolve_owner()).strip() or "jcole75"
    dataset_id = os.getenv("ARC_KAGGLE_WHEELHOUSE_DATASET", DEFAULT_WHEELHOUSE_DATASET_ID)
    if "/" in dataset_id:
        dataset_owner, slug = dataset_id.split("/", 1)
    else:
        dataset_owner = effective_owner
        slug = dataset_id or DEFAULT_WHEELHOUSE_SLUG
    candidates = [
        Path("/kaggle/input") / slug,
        Path("/kaggle/input/datasets") / effective_owner / slug,
        Path("/kaggle/input/datasets") / dataset_owner / slug,
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        wheelhouse_dir = candidate / "wheelhouse"
        if wheelhouse_dir.exists():
            return wheelhouse_dir
        if any(item.suffix == ".whl" for item in candidate.iterdir() if item.is_file()):
            return candidate
    return None


def resolve_wheelhouse_torch_wheels(wheelhouse_root: Path) -> list[Path] | None:
    wheels: list[Path] = []
    for pattern in TORCH_WHEEL_PATTERNS:
        matches = sorted(wheelhouse_root.glob(pattern))
        if not matches:
            return None
        wheels.append(matches[-1])
    return wheels


def _restore_wheel_filename(wheel_name: str) -> str:
    return re.sub(r"-(\d+(?:\.\d+)+)(cu118)-", r"-\1+\2-", wheel_name, count=1)


def materialize_installable_wheels(wheels: list[Path], destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    materialized: list[Path] = []
    for wheel in wheels:
        restored_name = _restore_wheel_filename(wheel.name)
        target = destination / restored_name
        if wheel.resolve() != target.resolve():
            shutil.copy2(wheel, target)
        materialized.append(target)
    return materialized


def _pythonpath_with_vendor(vendor_root: Path | None) -> str:
    path_parts: list[str] = []
    if vendor_root is not None:
        path_parts.append(str(vendor_root))
    existing = os.environ.get("PYTHONPATH", "").strip()
    if existing:
        path_parts.append(existing)
    return os.pathsep.join(path_parts)


def _torch_runtime_summary(vendor_root: Path | None = None) -> dict[str, Any]:
    probe = """
import json

import torch

arch_list = list(getattr(torch.cuda, "get_arch_list", lambda: [])() or [])
device = "no cuda"
capability = None
if torch.cuda.is_available():
    device = torch.cuda.get_device_name(0)
    capability = list(torch.cuda.get_device_capability(0))

print(json.dumps({
    "torch": torch.__version__,
    "cuda": getattr(torch.version, "cuda", None),
    "arch_list": arch_list,
    "device": device,
    "capability": capability,
}))
"""
    env = os.environ.copy()
    pythonpath = _pythonpath_with_vendor(vendor_root)
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    stdout = result.stdout.strip().splitlines()
    if not stdout:
        raise RuntimeError("Torch runtime probe produced no output.")
    summary = json.loads(stdout[-1])
    capability = summary.get("capability")
    if isinstance(capability, list):
        summary["capability"] = tuple(capability)
    return summary


def torch_has_required_arch(required_arch: str = DEFAULT_REQUIRED_ARCH, vendor_root: Path | None = None) -> bool:
    try:
        summary = _torch_runtime_summary(vendor_root)
    except Exception:
        return False
    return required_arch in set(summary["arch_list"])


def _activate_vendor_runtime(vendor_root: Path) -> None:
    vendor_str = str(vendor_root)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)
    os.environ["PYTHONPATH"] = _pythonpath_with_vendor(vendor_root)
    importlib.invalidate_caches()


def ensure_pascal_runtime(
    *,
    owner: str | None = None,
    required_arch: str = DEFAULT_REQUIRED_ARCH,
    allow_internet: bool | None = None,
) -> dict[str, Any]:
    vendor_root = Path(os.getenv("ARC_KAGGLE_VENDOR_ROOT", str(DEFAULT_VENDOR_ROOT)))

    if vendor_root.exists() and torch_has_required_arch(required_arch, vendor_root):
        _activate_vendor_runtime(vendor_root)
        summary = _torch_runtime_summary(vendor_root)
        print(
            f"Runtime already supports {required_arch}: torch={summary['torch']} "
            f"cuda={summary['cuda']} archs={summary['arch_list']}",
            flush=True,
        )
        return {"changed": False, "install_source": str(vendor_root), **summary}

    effective_owner = owner or resolve_owner()
    wheelhouse_root = resolve_wheelhouse_root(effective_owner)
    internet_allowed = (not is_competition_rerun()) if allow_internet is None else bool(allow_internet)

    if wheelhouse_root is None and not internet_allowed:
        raise FileNotFoundError(
            "P100 wheelhouse dataset not mounted and internet installs are unavailable for this run."
        )

    if vendor_root.exists():
        print(f"Removing stale vendor runtime: {vendor_root}", flush=True)
        shutil.rmtree(vendor_root)
    vendor_root.mkdir(parents=True, exist_ok=True)

    if wheelhouse_root is not None:
        print(f"Installing Kaggle runtime stack from wheelhouse: {wheelhouse_root}", flush=True)
        torch_wheels = resolve_wheelhouse_torch_wheels(wheelhouse_root)
        torch_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--ignore-installed",
            "--target",
            str(vendor_root),
            "--no-index",
            "--find-links",
            str(wheelhouse_root),
        ]
        if torch_wheels is None:
            print(
                "Wheelhouse torch wheels were not resolved by filename; falling back to package specs.",
                flush=True,
            )
            torch_cmd.extend(TORCH_PACKAGES)
        else:
            staged_wheels = materialize_installable_wheels(
                torch_wheels,
                vendor_root.parent / "arc2026_runtime_wheels",
            )
            print(
                "Resolved wheelhouse torch wheels: "
                + ", ".join(wheel.name for wheel in torch_wheels),
                flush=True,
            )
            print(
                "Staged installable torch wheels: "
                + ", ".join(wheel.name for wheel in staged_wheels),
                flush=True,
            )
            torch_cmd.extend(str(wheel) for wheel in staged_wheels)
        numeric_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--ignore-installed",
            "--target",
            str(vendor_root),
            "--no-index",
            "--find-links",
            str(wheelhouse_root),
            *NUMERIC_STACK_PACKAGES,
        ]
        install_source = str(wheelhouse_root)
    else:
        print("Installing Kaggle runtime stack from PyTorch/PyPI indexes.", flush=True)
        torch_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--ignore-installed",
            "--target",
            str(vendor_root),
            *TORCH_PACKAGES,
            "--index-url",
            "https://download.pytorch.org/whl/cu118",
        ]
        numeric_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--ignore-installed",
            "--target",
            str(vendor_root),
            *NUMERIC_STACK_PACKAGES,
        ]
        install_source = "internet"

    _run_command(torch_cmd)
    _run_command(numeric_cmd)
    _activate_vendor_runtime(vendor_root)

    summary = _torch_runtime_summary(vendor_root)
    if required_arch not in set(summary["arch_list"]):
        raise RuntimeError(
            f"Installed runtime still lacks {required_arch}. "
            f"torch={summary['torch']} cuda={summary['cuda']} archs={summary['arch_list']}"
        )

    print(
        f"Installed compatible runtime: torch={summary['torch']} cuda={summary['cuda']} "
        f"device={summary['device']} capability={summary['capability']}",
        flush=True,
    )
    return {"changed": True, "install_source": install_source, **summary}


def ensure_notebook_runtime(
    *,
    owner: str | None = None,
    allow_internet: bool | None = None,
) -> dict[str, Any]:
    requested_backend = os.getenv("NVARC_GLOBAL_INFERENCE_BACKEND", "").strip().lower()
    force_pascal = os.getenv("ARC_KAGGLE_FORCE_PASCAL_RUNTIME", "").strip().lower() in TRUEISH
    prefer_system = os.getenv("ARC_KAGGLE_PREFER_SYSTEM_RUNTIME", "").strip().lower()
    if not prefer_system:
        prefer_system_runtime = requested_backend == "vllm"
    else:
        prefer_system_runtime = prefer_system in TRUEISH

    if not force_pascal and prefer_system_runtime:
        try:
            summary = _torch_runtime_summary(None)
            capability = summary.get("capability")
            if isinstance(capability, tuple) and capability and int(capability[0]) >= 7:
                print(
                    "Using system Kaggle runtime for modern GPU notebook: "
                    f"torch={summary['torch']} cuda={summary['cuda']} archs={summary['arch_list']}",
                    flush=True,
                )
                return {"changed": False, "install_source": "system", **summary}
            if prefer_system in TRUEISH:
                print(
                    "ARC_KAGGLE_PREFER_SYSTEM_RUNTIME is set; keeping system runtime despite "
                    f"capability={capability}. Later CUDA checks will report any real GPU/runtime issue.",
                    flush=True,
                )
                return {"changed": False, "install_source": "system", **summary}
            print(
                "System runtime does not look like a modern GPU stack; "
                f"falling back to Pascal bootstrap. capability={capability}",
                flush=True,
            )
        except Exception as exc:
            if prefer_system in TRUEISH:
                print(
                    "ARC_KAGGLE_PREFER_SYSTEM_RUNTIME is set; continuing with system runtime after probe failure. "
                    f"Err: {exc}",
                    flush=True,
                )
                return {"changed": False, "install_source": "system", "probe_error": str(exc)}
            print(
                "System runtime probe failed; falling back to Pascal bootstrap. "
                f"Err: {exc}",
                flush=True,
            )

    return ensure_pascal_runtime(owner=owner, allow_internet=allow_internet)
