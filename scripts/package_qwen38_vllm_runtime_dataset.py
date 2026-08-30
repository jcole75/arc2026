#!/usr/bin/env python3
"""Build a reproducible offline Kaggle wheelhouse for Qwen3.8 FP8/vLLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


BASE_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)
DATASET_ID = "jcole75/qwen38-vllm026-cu13-runtime-py312"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def run_json(python: Path) -> dict[str, Any]:
    code = """
import json, torch, transformers, vllm
from vllm.model_executor.models import ModelRegistry
print(json.dumps({
    "torch": torch.__version__,
    "torch_cuda_build": torch.version.cuda,
    "transformers": transformers.__version__,
    "vllm": vllm.__version__,
    "transformers_qwen35_config": hasattr(transformers, "Qwen3_5Config"),
    "transformers_qwen35_model": hasattr(transformers, "Qwen3_5ForConditionalGeneration"),
    "qwen35_registry_keys": sorted(k for k in ModelRegistry.models if "Qwen3_5" in k),
}, sort_keys=True))
"""
    result = subprocess.run(
        [str(python), "-c", code],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise RuntimeError(f"runtime audit produced no JSON: {result.stdout[-2000:]}")
    return json.loads(lines[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--validated-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    wheels = sorted(args.wheel_dir.glob("*.whl"))
    if not wheels:
        raise SystemExit(f"no wheels found under {args.wheel_dir}")
    if not args.validated_python.is_file():
        raise SystemExit(f"validated Python missing: {args.validated_python}")

    pip_check = subprocess.run(
        [str(args.validated_python), "-m", "pip", "check"],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if pip_check.returncode != 0:
        raise SystemExit(f"pip check failed: {pip_check.stdout}\n{pip_check.stderr}")
    freeze = subprocess.run(
        [str(args.validated_python), "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    ).stdout
    locked = [line for line in freeze.splitlines() if line.strip()]
    if len(locked) != len(wheels):
        raise SystemExit(
            f"lock/wheel mismatch: {len(locked)} locked distributions, "
            f"{len(wheels)} wheels"
        )
    runtime = run_json(args.validated_python)
    required_registry = {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MTP",
        "Qwen3_5MoeMTP",
    }
    if not required_registry.issubset(runtime["qwen35_registry_keys"]):
        raise SystemExit(f"Qwen3.5 registry incomplete: {runtime}")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Kaggle's dataset CLI skips subdirectories by default. Keep wheels flat so
    # every artifact is independently inventoried and mounted without an
    # extraction step in the 12-hour kernel.
    output_wheels = output
    expected_names = {path.name for path in wheels}
    for stale in output_wheels.glob("*.whl"):
        if stale.name not in expected_names:
            stale.unlink()
    inventory = []
    for source in wheels:
        destination = output_wheels / source.name
        if destination.exists():
            same_inode = source.stat().st_ino == destination.stat().st_ino
            if not same_inode and sha256(source) != sha256(destination):
                raise SystemExit(f"different existing wheel: {destination}")
        else:
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        inventory.append(
            {
                "path": source.name,
                "bytes": source.stat().st_size,
                "sha256": sha256(source),
            }
        )

    manifest = {
        "format_version": 1,
        "purpose": "offline Qwen3.8-27B FP8 serving runtime for Kaggle L4x4",
        "dataset_id": DATASET_ID,
        "base_image": BASE_IMAGE,
        "python_abi": "cp312-manylinux-x86_64",
        "runtime": runtime,
        "validation": {
            "pip_check": "No broken requirements found.",
            "offline_clean_venv_import": True,
            "local_gpu_load": False,
            "local_gpu_load_reason": "host driver cannot load CUDA 13 runtime",
            "kaggle_l4_load_probe_required": True,
        },
        "wheel_count": len(inventory),
        "wheel_bytes": sum(row["bytes"] for row in inventory),
        "files": inventory,
        "install": (
            "python -m pip install --no-index --find-links . "
            "-r requirements-lock.txt"
        ),
    }
    atomic_text(output / "requirements-lock.txt", "\n".join(locked) + "\n")
    atomic_text(
        output / "runtime-manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    atomic_text(
        output / "SHA256SUMS",
        "\n".join(f"{row['sha256']}  {row['path']}" for row in inventory) + "\n",
    )
    atomic_text(
        output / "dataset-metadata.json",
        json.dumps(
            {
                "id": DATASET_ID,
                "title": "Qwen3.8 vLLM 0.26 CUDA 13 Runtime Python 3.12",
                "licenses": [{"name": "apache-2.0"}],
                "isPrivate": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    print(json.dumps({k: manifest[k] for k in ("wheel_count", "wheel_bytes", "runtime")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
