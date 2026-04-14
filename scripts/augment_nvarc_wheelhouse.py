#!/usr/bin/env python3
"""Augment the Kaggle NVARC wheelhouse with a vLLM-compatible runtime set."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_ID = "jcole75/arc2026-nvarc-wheelhouse"
DEFAULT_TARGET = Path("/tmp/nvarc-wheelhouse")
EXTRA_PACKAGES = (
    "unsloth==2026.4.2",
    "unsloth-zoo==2026.4.2",
)
MODERN_TORCH_PACKAGES = (
    "torch==2.8.0+cu128",
    "torchvision==0.23.0+cu128",
    "torchaudio==2.8.0+cu128",
)
VLLM_DEP_PACKAGES = (
    "cachetools==7.0.5",
    "blake3==1.0.8",
    "diskcache==5.6.3",
    "cloudpickle==3.1.2",
    "depyf==0.19.0",
    "astor==0.8.1",
    "einops==0.8.2",
    "fastapi==0.135.3",
    "frozendict==2.4.6",
    "gguf==0.18.0",
    "lark==1.2.2",
    "llguidance==0.7.30",
    "lm-format-enforcer==0.11.3",
    "mistral-common==1.11.0",
    "nvidia-ml-py==13.595.45",
    "openai==2.30.0",
    "openai-harmony==0.0.8",
    "opencv-python-headless==4.13.0.92",
    "outlines-core==0.2.11",
    "partial-json-parser==0.2.1.1.post7",
    "prometheus-client==0.24.1",
    "prometheus-fastapi-instrumentator==7.1.0",
    "py-cpuinfo==9.0.0",
    "pyzmq==27.1.0",
    "ray==2.54.1",
    "scipy==1.16.2",
    "tiktoken==0.12.0",
    "uvicorn==0.43.0",
    "watchfiles==1.1.1",
    "python-json-logger==4.1.0",
    "ninja==1.13.0",
    "pybase64==1.4.3",
    "cbor2==5.9.0",
    "setproctitle==1.3.7",
    "numba==0.61.2",
    "xgrammar==0.1.23",
    "triton==3.4.0",
)
VLLM_NODEPS_PACKAGES = (
    "compressed-tensors==0.11.0",
    "vllm==0.10.2",
    "xformers==0.0.32.post1",
)
PRE_DOWNLOAD_DELETE_PATTERNS = (
    "unsloth-2026.3.17-*.whl",
    "unsloth_zoo-2026.3.6-*.whl",
    "torch-2.5.1*.whl",
    "torch-2.8.0-cp*.whl",
    "torch-2.9*.whl",
    "torch-2.10*.whl",
    "torch-2.11*.whl",
    "torchvision-0.20.1*.whl",
    "torchvision-0.23.0-cp*.whl",
    "torchaudio-2.5.1*.whl",
    "torchaudio-2.8.0-cp*.whl",
    "cuda_bindings-*.whl",
    "cuda_pathfinder-*.whl",
    "nvidia_cublas_*.whl",
    "nvidia_cuda_*.whl",
    "nvidia_cudnn_*.whl",
    "nvidia_cufft_*.whl",
    "nvidia_cufile_*.whl",
    "nvidia_curand_*.whl",
    "nvidia_cusolver_*.whl",
    "nvidia_cusparse_*.whl",
    "nvidia_cusparselt_*.whl",
    "nvidia_nccl_*.whl",
    "nvidia_nvjitlink_*.whl",
    "nvidia_nvshmem_*.whl",
    "nvidia_nvtx_*.whl",
    "triton-*.whl",
    "xformers-0.0.35-*.whl",
    "vllm-0.6.6.post1-*.whl",
    "compressed_tensors-0.8.1-*.whl",
    "xgrammar-0.1.33-*.whl",
    "lm_format_enforcer-0.10.12-*.whl",
    "gguf-0.10.0-*.whl",
    "depyf-0.18.0-*.whl",
    "outlines-0.1.11-*.whl",
)

POST_DOWNLOAD_DELETE_PATTERNS = (
    "torch-2.8.0-cp*.whl",
    "torchvision-0.23.0-cp*.whl",
    "torchaudio-2.8.0-cp*.whl",
    "cuda_toolkit-*.whl",
    "cuda_bindings-*.whl",
    "cuda_pathfinder-*.whl",
    "nvidia_cublas-[0-9]*.whl",
    "nvidia_cufft-[0-9]*.whl",
    "nvidia_cufile-[0-9]*.whl",
    "nvidia_curand-[0-9]*.whl",
    "nvidia_cusolver-[0-9]*.whl",
    "nvidia_cusparse-[0-9]*.whl",
    "nvidia_nvjitlink-[0-9]*.whl",
    "nvidia_nvtx-[0-9]*.whl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment the NVARC wheelhouse with vLLM wheels.")
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID, help="Existing Kaggle wheelhouse dataset id.")
    parser.add_argument("--target", default=str(DEFAULT_TARGET), help="Target directory for the augmented wheelhouse.")
    parser.add_argument("--skip-download", action="store_true", help="Do not download the existing Kaggle dataset first.")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("+", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, check=True)


def populate_from_kaggle(dataset_id: str, target: Path) -> None:
    staging = Path(tempfile.mkdtemp(prefix="nvarc-wheelhouse-download-"))
    try:
        run(["kaggle", "datasets", "download", "-d", dataset_id, "-p", str(staging), "--unzip"])
        for item in staging.iterdir():
            if item.is_file():
                shutil.copy2(item, target / item.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def prune_conflicting_wheels(target: Path, patterns: tuple[str, ...]) -> None:
    for pattern in patterns:
        for path in target.glob(pattern):
            print(f"- removing conflicting wheel {path.name}", flush=True)
            path.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    target = Path(args.target).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        populate_from_kaggle(args.dataset_id, target)
    prune_conflicting_wheels(target, PRE_DOWNLOAD_DELETE_PATTERNS)

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "-d",
            str(target),
            *EXTRA_PACKAGES,
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--only-binary=:all:",
            "-d",
            str(target),
            *MODERN_TORCH_PACKAGES,
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--only-binary=:all:",
            "-d",
            str(target),
            "--find-links",
            str(target),
            *VLLM_DEP_PACKAGES,
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "-d",
            str(target),
            *VLLM_NODEPS_PACKAGES,
        ]
    )
    prune_conflicting_wheels(target, POST_DOWNLOAD_DELETE_PATTERNS)

    wheels = sorted(target.glob("*.whl"))
    print(f"✓ Wheelhouse ready at {target} with {len(wheels)} wheels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
