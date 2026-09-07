#!/usr/bin/env python3
"""Fail-closed identity and CUDA check for the reconstructed NVARC Kaggle runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_name(value: str) -> str:
    return value.lower().replace("_", "-").replace(".", "-")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--expected-patch-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    expected: dict[str, str] = {}
    for line in args.requirements.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==", 1)
        expected[normalized_name(name)] = version

    installed = {
        normalized_name(dist.metadata["Name"]): dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    mismatches = {
        name: {"expected": version, "installed": installed.get(name)}
        for name, version in sorted(expected.items())
        if installed.get(name) != version
    }
    if mismatches:
        raise SystemExit(f"locked package mismatch: {json.dumps(mismatches, sort_keys=True)}")

    patch_sha = sha256(args.patch)
    if patch_sha != args.expected_patch_sha256:
        raise SystemExit(f"patch SHA mismatch: {patch_sha}")

    import unsloth  # noqa: I001 - Unsloth must patch before Transformers/TRL/PEFT.
    import bitsandbytes
    import flash_attn
    import peft
    import torch
    import transformers
    import trl

    if not torch.cuda.is_available():
        raise SystemExit("torch CUDA unavailable")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"expected one visible CUDA device, got {torch.cuda.device_count()}")

    qwen3_path = Path(unsloth.__file__).parent / "models" / "qwen3.py"
    identity = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: installed[name] for name in sorted(expected)},
        "patch": {"path": str(args.patch), "sha256": patch_sha},
        "qwen3_source": {"path": str(qwen3_path), "sha256": sha256(qwen3_path)},
        "cuda": {
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "imports": {
            "bitsandbytes": bitsandbytes.__version__,
            "flash_attn": flash_attn.__version__,
            "peft": peft.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "unsloth": importlib.metadata.version("unsloth"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    print(json.dumps(identity["cuda"], sort_keys=True))


if __name__ == "__main__":
    main()
