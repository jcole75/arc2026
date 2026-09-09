#!/usr/bin/env python3
"""Report Kaggle L4x4 CUDA/Python/vLLM compatibility without loading a model.

This is deliberately a diagnostic kernel: it does not install packages, scan
the input tree, download a model, start vLLM, or generate a token.  Every
potentially slow external probe has a short timeout so a pushed diagnostic
should finish well below the five-minute review cap.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


START = time.monotonic()
MAX_SECONDS = 240
OUTPUT = Path(os.environ.get(
    "ARC_DIAGNOSTIC_OUTPUT",
    "/kaggle/working/arc_l4_vllm_compat_diagnostic.json",
))


def _remaining() -> float:
    return max(1.0, MAX_SECONDS - (time.monotonic() - START))


def _run(argv: list[str], timeout: float = 12.0) -> dict[str, object]:
    """Run a bounded read-only command and keep the result JSON-safe."""
    bounded = min(timeout, max(1.0, _remaining() - 2.0))
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=bounded,
            check=False,
        )
        return {
            "argv": argv,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-6000:],
            "stderr": completed.stderr[-6000:],
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "argv": argv,
            "returncode": None,
            "stdout": (exc.stdout or "")[-6000:] if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "")[-6000:] if isinstance(exc.stderr, str) else "",
            "timed_out": True,
        }
    except OSError as exc:
        return {
            "argv": argv,
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "timed_out": False,
        }


def _package_probe() -> dict[str, object]:
    """Import torch/vLLM in one bounded child; never construct a model."""
    probe = r'''
import importlib.util, json, os, platform, sys
result = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "packages": {},
}
for name in ("torch", "vllm", "transformers", "compressed_tensors", "flashinfer", "triton", "xformers"):
    spec = importlib.util.find_spec(name)
    result["packages"][name] = {"available": spec is not None, "origin": spec.origin if spec else None}
try:
    import torch
    result["torch"] = {
        "version": torch.__version__,
        "built_with_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()),
    }
    if torch.cuda.is_available():
        result["torch"]["devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": list(torch.cuda.get_device_capability(i)),
            }
            for i in range(torch.cuda.device_count())
        ]
except Exception as exc:
    result["torch_error"] = f"{type(exc).__name__}: {exc}"
try:
    import vllm
    result["vllm"] = {"version": getattr(vllm, "__version__", None), "file": vllm.__file__}
except Exception as exc:
    result["vllm_error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(result, sort_keys=True))
'''
    result = _run([sys.executable, "-c", probe], timeout=55.0)
    stdout = str(result.get("stdout") or "").strip().splitlines()
    if stdout:
        try:
            result["probe"] = json.loads(stdout[-1])
        except json.JSONDecodeError:
            result["probe_parse_error"] = stdout[-1][-2000:]
    result.pop("stdout", None)
    result.pop("stderr", None)
    return result


def main() -> int:
    commands = {
        "nvidia_smi_version": _run(["nvidia-smi", "--version"]),
        "nvidia_smi_header": _run(["nvidia-smi"], timeout=10.0),
        "nvidia_smi_query": _run([
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ]),
        "nvcc_version": _run(["nvcc", "--version"], timeout=8.0),
        "vllm_cli_version": _run(["vllm", "--version"], timeout=15.0),
    }
    path_checks = {}
    for candidate in (
        "/kaggle/working/qwen38-runtime/opencode",
        "/kaggle/working/qwen38-runtime/proot",
        "/kaggle/working/qwen38-runtime/bwrap",
        "/kaggle/input/datasets/jcole75/arc2026-qwen38-opencode-runtime/opencode",
        "/workspace/arc-runtime/opencode",
    ):
        path = Path(candidate)
        path_checks[candidate] = {
            "exists": path.exists(),
            "executable": os.access(path, os.X_OK),
        }
    result: dict[str, object] = {
        "schema": "arc-l4-vllm-compat-diagnostic-v1",
        "started_unix": time.time(),
        "python": {"version": sys.version, "executable": sys.executable},
        "platform": platform.platform(),
        "env": {
            key: os.environ.get(key)
            for key in (
                "KAGGLE_KERNEL_RUN_TYPE",
                "KAGGLE_IS_COMPETITION_RERUN",
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES",
            )
            if key in os.environ
        },
        "commands": commands,
        "package_probe": _package_probe(),
        "runtime_path_checks": path_checks,
        "model_loaded": False,
        "generation_attempted": False,
        "network_used": False,
        "elapsed_seconds": time.monotonic() - START,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("ARC_L4_VLLM_COMPAT_DIAGNOSTIC_COMPLETE=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
