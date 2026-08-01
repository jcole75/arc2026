#!/usr/bin/env python3
"""Deterministic runtime provenance for controlled DRM experiments."""

from __future__ import annotations

from contextlib import suppress
import ctypes
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import torch


SCHEMA_VERSION = 1
_ENVIRONMENT_FILE_PATTERNS = (
    "requirements*.txt",
    "constraints*.txt",
    "pyproject.toml",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
    "environment*.yml",
    "environment*.yaml",
)


class RuntimeFingerprintError(RuntimeError):
    """Raised when required runtime provenance cannot be resolved."""


def file_sha256(path: Path) -> str:
    """Hash one regular file without loading it all into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _environment_file_hashes(repo_root: Path) -> dict[str, str]:
    files: set[Path] = set()
    for pattern in _ENVIRONMENT_FILE_PATTERNS:
        files.update(path for path in repo_root.glob(pattern) if path.is_file())
    return {
        path.relative_to(repo_root).as_posix(): file_sha256(path)
        for path in sorted(files)
    }


def _cuda_version_text(encoded: int) -> str:
    major = encoded // 1000
    minor = (encoded % 1000) // 10
    patch = encoded % 10
    return f"{major}.{minor}" if patch == 0 else f"{major}.{minor}.{patch}"


def _loaded_cuda_runtime_paths() -> list[Path]:
    """Locate the CUDA runtime already loaded by this PyTorch process."""

    with suppress(Exception):
        torch.cuda.cudart()
    maps_path = Path("/proc/self/maps")
    paths: set[Path] = set()
    if maps_path.is_file():
        for line in maps_path.read_text(encoding="utf-8").splitlines():
            raw_path = line.rsplit(maxsplit=1)[-1]
            if raw_path.startswith("/") and "libcudart.so" in raw_path:
                path = Path(raw_path).resolve()
                if path.is_file():
                    paths.add(path)
    try:
        cuda_runtime_package = importlib.import_module("nvidia.cuda_runtime")
        for package_root in cuda_runtime_package.__path__:
            paths.update(
                path.resolve()
                for path in (Path(package_root) / "lib").glob("libcudart.so*")
                if path.is_file()
            )
    except Exception:
        pass
    return sorted(paths)


def _cuda_runtime_version() -> dict[str, Any] | None:
    """Query the loaded CUDA runtime API, independently of PyTorch's build."""

    candidates: list[str] = [
        str(path) for path in _loaded_cuda_runtime_paths()
    ]
    candidates.extend(("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"))
    for library_name in candidates:
        try:
            library = ctypes.CDLL(library_name)
            query = library.cudaRuntimeGetVersion
            query.argtypes = [ctypes.POINTER(ctypes.c_int)]
            query.restype = ctypes.c_int
            encoded = ctypes.c_int()
            status = int(query(ctypes.byref(encoded)))
        except (AttributeError, OSError):
            continue
        if status == 0 and encoded.value > 0:
            result: dict[str, Any] = {
                "encoded": encoded.value,
                "text": _cuda_version_text(encoded.value),
            }
            library_path = Path(library_name)
            if library_path.is_file():
                library_path = library_path.resolve()
                result.update(
                    library_path=str(library_path),
                    library_sha256=file_sha256(library_path),
                )
            return result
    return None


def _nvidia_driver_versions() -> list[str] | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    versions = sorted(
        {
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip()
        }
    )
    return versions or None


def _distribution_version(module_name: str) -> str | None:
    candidates = ("muon-optimizer", "muon_optimizer", module_name)
    for distribution_name in candidates:
        try:
            return metadata.version(distribution_name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _muon_fingerprint(*, required: bool) -> dict[str, Any] | None:
    try:
        module = importlib.import_module("muon")
    except Exception as error:
        if required:
            raise RuntimeFingerprintError(
                "Muon runtime provenance is required, but import muon failed"
            ) from error
        return None
    module_file = getattr(module, "__file__", None)
    if module_file is None:
        if required:
            raise RuntimeFingerprintError(
                "imported muon module has no filesystem source"
            )
        return None
    path = Path(module_file).resolve()
    if not path.is_file():
        if required:
            raise RuntimeFingerprintError(
                f"imported muon module path is not a file: {path}"
            )
        return None
    return {
        "module_path": str(path),
        "module_sha256": file_sha256(path),
        "distribution_version": _distribution_version("muon"),
    }


def build_runtime_fingerprint(
    repo_root: Path,
    *,
    require_muon: bool,
) -> dict[str, Any]:
    """Capture runtime identity that must remain fixed across matched stages."""

    repo_root = repo_root.resolve()
    cuda_available = bool(torch.cuda.is_available())
    devices: list[dict[str, Any]] = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "logical_index": index,
                    "name": properties.name,
                    "total_memory_bytes": int(properties.total_memory),
                    "compute_capability": list(
                        torch.cuda.get_device_capability(index)
                    ),
                }
            )
    compiled_cuda_version = None
    compiled_version_query = getattr(
        torch._C,
        "_cuda_getCompiledVersion",
        None,
    )
    if compiled_version_query is not None:
        compiled_cuda_version = int(compiled_version_query())
    return {
        "schema_version": SCHEMA_VERSION,
        "python": {
            "version": platform.python_version(),
            "version_detail": sys.version,
            "implementation": platform.python_implementation(),
            "executable": str(Path(sys.executable).resolve()),
        },
        "platform": platform.platform(),
        "torch": {
            "version": torch.__version__,
            "git_version": getattr(torch.version, "git_version", None),
        },
        "cuda": {
            "available": cuda_available,
            "torch_build": torch.version.cuda,
            "torch_compiled_version": compiled_cuda_version,
            "runtime": _cuda_runtime_version(),
        },
        "cudnn": {
            "version": torch.backends.cudnn.version(),
            "enabled": bool(torch.backends.cudnn.enabled),
        },
        "nvidia_driver_versions": _nvidia_driver_versions(),
        "gpu_devices": devices,
        "muon": _muon_fingerprint(required=require_muon),
        "environment_file_sha256": _environment_file_hashes(repo_root),
    }


def differing_fields(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> list[str]:
    """Return stable top-level mismatch names for concise protocol errors."""

    return sorted(
        key
        for key in set(expected) | set(actual)
        if expected.get(key) != actual.get(key)
    )


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--require-muon", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            build_runtime_fingerprint(
                args.repo_root,
                require_muon=args.require_muon,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
