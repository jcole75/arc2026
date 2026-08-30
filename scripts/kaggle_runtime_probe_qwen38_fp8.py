#!/usr/bin/env python3
"""Record the exact offline Kaggle image support for a Qwen3.8 FP8 backend."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


PACKAGES = (
    "vllm",
    "torch",
    "transformers",
    "triton",
    "flash_attn",
    "ray",
    "xformers",
)


def package_record(name: str) -> dict[str, object]:
    record: dict[str, object] = {
        "importable": importlib.util.find_spec(name) is not None,
        "version": None,
        "import_error": None,
    }
    try:
        record["version"] = importlib.metadata.version(name.replace("_", "-"))
    except importlib.metadata.PackageNotFoundError:
        pass
    if record["importable"]:
        try:
            module = importlib.import_module(name)
            record["module_file"] = str(getattr(module, "__file__", None))
        except Exception as exc:  # Probe must report broken binary imports too.
            record["import_error"] = f"{type(exc).__name__}: {exc}"
    return record


def command_output(command: list[str]) -> dict[str, object]:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "returncode": result.returncode,
        "stdout": result.stdout[-20_000:],
        "stderr": result.stderr[-20_000:],
    }


payload: dict[str, object] = {
    "format_version": 1,
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "environment": {
        key: os.environ.get(key)
        for key in (
            "CUDA_VISIBLE_DEVICES",
            "KAGGLE_KERNEL_RUN_TYPE",
            "KAGGLE_KERNEL_INTEGRATIONS",
            "LD_LIBRARY_PATH",
        )
    },
    "packages": {name: package_record(name) for name in PACKAGES},
    "installed_distributions": {
        (distribution.metadata.get("Name") or "").lower(): distribution.version
        for distribution in importlib.metadata.distributions()
        if distribution.metadata.get("Name")
    },
    "commands": {
        "vllm_help": command_output([sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "--help"]),
        "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
    },
}

try:
    import torch

    payload["torch_build"] = {
        "version": torch.__version__,
        "cuda": torch.version.cuda,
        "git_version": torch.version.git_version,
        "cxx11_abi": getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", None),
        "nccl_available": torch.distributed.is_nccl_available(),
    }
except Exception as exc:
    payload["torch_build_error"] = f"{type(exc).__name__}: {exc}"

for candidate in (
    Path("/usr/local/cuda/version.json"),
    Path("/usr/local/cuda/version.txt"),
):
    if candidate.is_file():
        payload.setdefault("cuda_files", {})[str(candidate)] = candidate.read_text()[:20_000]

try:
    import transformers

    payload["qwen35_config_available"] = hasattr(transformers, "Qwen3_5Config")
    payload["qwen35_conditional_generation_available"] = hasattr(
        transformers, "Qwen3_5ForConditionalGeneration"
    )
except Exception as exc:
    payload["transformers_probe_error"] = f"{type(exc).__name__}: {exc}"

output = Path("/kaggle/working/runtime_probe.json")
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(output.read_text(), flush=True)
