"""In-Notebook Environment Setup Helper for Kaggle Competitions.

Usage in the very first notebook cell:
    from tools.kaggle.setup_kaggle_env import setup_environment
    env = setup_environment(seed=42)
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any


def is_kaggle() -> bool:
    """Return True if executing inside a Kaggle notebook kernel."""
    return Path("/kaggle/working").exists()


def set_seed(seed: int = 42) -> None:
    """Set seeds across standard library, numpy, and torch for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_code_dataset(
    dataset_name_hint: str = "code",
    target_dir: str = "/kaggle/working",
) -> Path:
    """Locate uploaded code dataset under /kaggle/input and link/copy to working directory."""
    working_path = Path(target_dir)
    if not is_kaggle():
        # Local development fallback
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        return repo_root

    input_path = Path("/kaggle/input")
    candidates = []
    if input_path.exists():
        for item in input_path.iterdir():
            if item.is_dir() and (dataset_name_hint.lower() in item.name.lower() or (item / "src").exists()):
                candidates.append(item)

    if not candidates:
        print(f"[setup_kaggle_env] Warning: No dataset matching '{dataset_name_hint}' found in /kaggle/input.")
        if str(working_path) not in sys.path:
            sys.path.insert(0, str(working_path))
        return working_path

    # Pick the most specific match
    source_dataset = sorted(candidates, key=lambda p: (p / "src").exists(), reverse=True)[0]
    print(f"[setup_kaggle_env] Discovered code dataset: {source_dataset}")

    # Copy src, tools, or relevant packages into /kaggle/working if not already there
    for name in ("src", "tools"):
        src_dir = source_dataset / name
        dst_dir = working_path / name
        if src_dir.exists() and not dst_dir.exists():
            shutil.copytree(src_dir, dst_dir)
            print(f"[setup_kaggle_env] Copied {name} -> {dst_dir}")

    # Ensure working_path is at the front of sys.path
    if str(working_path) not in sys.path:
        sys.path.insert(0, str(working_path))

    return source_dataset


def report_hardware() -> dict[str, Any]:
    """Check and print GPU and CPU hardware details."""
    info: dict[str, Any] = {"is_kaggle": is_kaggle(), "cuda_available": False, "devices": []}
    try:
        import torch
        if torch.cuda.is_available():
            info["cuda_available"] = True
            n = torch.cuda.device_count()
            info["device_count"] = n
            for i in range(n):
                props = torch.cuda.get_device_properties(i)
                info["devices"].append({
                    "index": i,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "capability": f"{props.major}.{props.minor}",
                })
            print(f"[setup_kaggle_env] CUDA available: {n} device(s)")
            for d in info["devices"]:
                print(f"  GPU {d['index']}: {d['name']} ({d['total_memory_gb']} GB VRAM, sm_{d['capability'].replace('.', '')})")
        else:
            print("[setup_kaggle_env] CUDA is not available. Running on CPU.")
    except ImportError:
        print("[setup_kaggle_env] PyTorch not installed. Hardware check skipped.")
    return info


def setup_environment(seed: int = 42, dataset_name_hint: str = "code") -> dict[str, Any]:
    """Run full setup: seed, code dataset discovery, and hardware check."""
    set_seed(seed)
    code_path = setup_code_dataset(dataset_name_hint=dataset_name_hint)
    hw_info = report_hardware()
    return {"code_path": str(code_path), "hardware": hw_info, "seed": seed}
