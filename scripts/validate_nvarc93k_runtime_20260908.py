#!/usr/bin/env python3
"""Validate the reconstructed NVARC runtime and optionally run a tiny GPU canary.

The default CPU mode is post-install/read-only: it inspects package metadata,
provenance, the patched Qwen source, the Flash-Attention wheel hash, and
pip check without importing Torch or loading a model. GPU mode is also inert
unless --execute-gpu-canary is supplied. That explicit mode runs a small
Flash-Attention kernel on random tensors only; it never opens the NVARC
checkpoint or starts a notebook.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import os
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any


REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME = REPO / "work/runtime/nvarc93k-kaggle2025-py311"
DEFAULT_MANIFEST = DEFAULT_RUNTIME / "provenance/diagnostic-runtime-manifest.json"
DEFAULT_PATCH = (
    REPO
    / "eval_out/uno_nvarc_qwen3_4b_step93000_20260908"
    / "recovered_kaggle_utility_20260908/qwen3.patch"
)
DEFAULT_WHEEL = (
    REPO
    / "work/runtime/nvarc93k-wheelhouse-20260908"
    / "flash_attn-2.8.2+cu128torch2.8-cp311-cp311-linux_x86_64.whl"
)
EXPECTED_PATCH_SHA256 = (
    "33ac957107cd7e4477163072ea6dff5cb2744f00067e8a7b3aea3c89c91d3ad6"
)
EXPECTED_PATCHED_QWEN3_SHA256 = (
    "0c360b0a7c7ed47c05e113c300791a502c878f3087ab24dfd949855429fe0e30"
)
EXPECTED_WHEEL_SHA256 = (
    "af8f8a920320108e670603f340b916c85975a9f704fcfc46574d97987ef81dcb"
)
EXPECTED_PACKAGES = {
    "torch": "2.8.0+cu128",
    "transformers": "4.55.4",
    "trl": "0.22.2",
    "peft": "0.17.1",
    "unsloth": "2025.9.7",
    "unsloth-zoo": "2025.9.9",
    "flash-attn": "2.8.2",
    "einops": "0.8.1",
    "torchao": "0.13.0",
    "triton": "3.4.0",
    "numpy": "2.2.6",
    "matplotlib": "3.10.6",
    "scikit-learn": "1.7.2",
}


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gate(name: str, passed: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def metadata_probe(python: Path) -> dict[str, Any]:
    code = r"""
import importlib.metadata as metadata
import importlib.util
import json
import platform
import sys
import sysconfig

names = {
    "torch": "torch",
    "transformers": "transformers",
    "trl": "trl",
    "peft": "peft",
    "unsloth": "unsloth",
    "unsloth-zoo": "unsloth-zoo",
    "flash-attn": "flash-attn",
    "einops": "einops",
    "torchao": "torchao",
    "triton": "triton",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "scikit-learn": "scikit-learn",
}
module_names = {
    "torch": "torch",
    "transformers": "transformers",
    "trl": "trl",
    "peft": "peft",
    "unsloth": "unsloth",
    "unsloth-zoo": "unsloth_zoo",
    "flash-attn": "flash_attn",
    "einops": "einops",
    "torchao": "torchao",
    "triton": "triton",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "scikit-learn": "sklearn",
}
packages = {}
for logical, distribution in names.items():
    try:
        packages[logical] = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        packages[logical] = None
modules = {
    name: importlib.util.find_spec(module_names[name]) is not None
    for name in names
}
print(json.dumps({
    "executable": sys.executable,
    "python": platform.python_version(),
    "python_full": sys.version,
    "purelib": sysconfig.get_paths()["purelib"],
    "packages": packages,
    "modules": modules,
}, sort_keys=True))
"""
    try:
        completed = subprocess.run(
            [str(python), "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
    lines = completed.stdout.strip().splitlines()
    if completed.returncode != 0 or not lines:
        return {
            "ok": False,
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
        }
    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": f"metadata probe was not JSON: {exc}",
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
        }
    result["ok"] = True
    result["returncode"] = completed.returncode
    return result


def run_pip_check(python: Path) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [str(python), "-m", "pip", "check"],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout[-12000:],
        "stderr": completed.stderr[-12000:],
    }


def validate_cpu(
    runtime_root: Path,
    manifest_path: Path,
    patch_path: Path,
    wheel_path: Path,
    *,
    run_pip_check_enabled: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runtime_root = runtime_root.resolve()
    manifest_path = manifest_path.resolve()
    patch_path = patch_path.resolve()
    wheel_path = wheel_path.resolve()
    python = runtime_root / "venv/bin/python"
    gates: list[dict[str, Any]] = []
    gates.append(gate("runtime_root", runtime_root.is_dir(), str(runtime_root)))
    gates.append(
        gate(
            "venv_python",
            python.is_file() and os.access(python, os.X_OK),
            str(python),
        )
    )
    manifest: dict[str, Any] = {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_ok = isinstance(manifest, dict)
    except (OSError, json.JSONDecodeError) as exc:
        manifest_ok = False
        gates.append(gate("manifest_json", False, str(exc)))
    else:
        gates.append(
            gate(
                "manifest_json",
                manifest_ok and manifest.get("schema") == "nvarc-new-diagnostic-runtime-v1",
                {
                    "path": str(manifest_path),
                    "schema": manifest.get("schema"),
                    "historical_match": manifest.get("historical_match"),
                },
            )
        )
    if manifest:
        gates.append(
            gate(
                "manifest_historical_flag",
                manifest.get("historical_match") is False,
                manifest.get("historical_match"),
            )
        )

    probe = metadata_probe(python) if python.is_file() else {"ok": False, "error": "python missing"}
    gates.append(gate("metadata_probe", probe.get("ok", False), probe))
    packages = probe.get("packages", {}) if probe.get("ok") else {}
    package_mismatches: dict[str, dict[str, Any]] = {}
    for name, expected in EXPECTED_PACKAGES.items():
        observed = packages.get(name)
        if name == "flash-attn" and observed is not None:
            matches = observed.split("+", 1)[0] == expected
        else:
            matches = observed == expected
        if not matches:
            package_mismatches[name] = {"expected": expected, "observed": observed}
    gates.append(gate("package_versions", not package_mismatches, package_mismatches))
    modules = probe.get("modules", {}) if probe.get("ok") else {}
    gates.append(
        gate(
            "required_modules",
            all(modules.get(name, False) for name in EXPECTED_PACKAGES),
            modules,
        )
    )
    gates.append(
        gate(
            "python_version",
            probe.get("python") == "3.11.13",
            probe.get("python"),
        )
    )

    constraints_path = runtime_root / "provenance/diagnostic-constraints.txt"
    constraints_sha = sha256_file(constraints_path)
    gates.append(
        gate(
            "constraints",
            constraints_sha is not None
            and constraints_sha == manifest.get("constraints_sha256"),
            {"path": str(constraints_path), "sha256": constraints_sha},
        )
    )
    actual_patch_sha = sha256_file(patch_path)
    gates.append(
        gate(
            "historical_patch",
            actual_patch_sha == EXPECTED_PATCH_SHA256,
            {"path": str(patch_path), "sha256": actual_patch_sha},
        )
    )
    qwen3_path = (
        Path(str(probe.get("purelib"))) / "unsloth/models/qwen3.py"
        if probe.get("purelib")
        else Path()
    )
    qwen3_sha = sha256_file(qwen3_path)
    qwen3_expected = manifest.get("qwen3_source_sha256")
    gates.append(
        gate(
            "patched_qwen3",
            qwen3_sha == EXPECTED_PATCHED_QWEN3_SHA256
            and qwen3_sha == qwen3_expected,
            {
                "path": str(qwen3_path),
                "sha256": qwen3_sha,
                "manifest_sha256": qwen3_expected,
            },
        )
    )
    actual_wheel_sha = sha256_file(wheel_path)
    manifest_wheel_sha = manifest.get("flash_attn_wheel_sha256")
    gates.append(
        gate(
            "flash_attn_wheel",
            actual_wheel_sha == EXPECTED_WHEEL_SHA256
            and actual_wheel_sha == manifest_wheel_sha,
            {
                "path": str(wheel_path),
                "sha256": actual_wheel_sha,
                "manifest_sha256": manifest_wheel_sha,
            },
        )
    )
    ptxas = runtime_root / "venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas"
    gates.append(gate("ptxas", ptxas.is_file() and os.access(ptxas, os.X_OK), str(ptxas)))

    pip_check = (
        run_pip_check(python)
        if run_pip_check_enabled and python.is_file()
        else {"skipped": not run_pip_check_enabled}
    )
    if run_pip_check_enabled:
        gates.append(gate("pip_check", pip_check.get("ok", False), pip_check))
    required_failed = [item["name"] for item in gates if not item["passed"]]
    details = {
        "runtime_root": str(runtime_root),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "python": str(python),
        "probe": probe,
        "pip_check": pip_check,
        "gates": gates,
        "required_failed": required_failed,
        "gpu_launched": False,
        "model_loaded": False,
    }
    return details, gates


def run_gpu_canary(
    python: Path,
    *,
    cuda_visible_devices: str,
) -> dict[str, Any]:
    code = r"""
import importlib.metadata as metadata
import json
import time

# Import the patched model stack before Torch/CUDA.  This catches a broken
# Unsloth/Qwen patch or dependency ordering problem before the kernel probe.
import unsloth
import transformers
import trl
import peft
import torch
import flash_attn

started = time.time()
torch.manual_seed(93000)
if not torch.cuda.is_available():
    raise RuntimeError("torch.cuda.is_available() is false")
if torch.cuda.device_count() < 1:
    raise RuntimeError("no visible CUDA device")
device = torch.device("cuda:0")
torch.cuda.reset_peak_memory_stats(device)
with torch.inference_mode():
    q = torch.randn((1, 32, 8, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, 32, 8, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, 32, 8, 128), device=device, dtype=torch.bfloat16)
    output = flash_attn.flash_attn_func(q, k, v, causal=True)
    reference = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2)
    torch.cuda.synchronize(device)
if tuple(output.shape) != (1, 32, 8, 128):
    raise RuntimeError(f"unexpected Flash-Attention output shape: {tuple(output.shape)}")
if not bool(torch.isfinite(output).all().item()):
    raise RuntimeError("Flash-Attention output contains non-finite values")
max_abs_error = (output.float() - reference).abs().max().item()
if max_abs_error > 0.08:
    raise RuntimeError(f"Flash-Attention differs from FP32 SDPA by {max_abs_error}")
props = torch.cuda.get_device_properties(device)
print(json.dumps({
    "torch_version": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "imported_stack": [
        "unsloth",
        "transformers",
        "trl",
        "peft",
        "torch",
        "flash_attn",
    ],
    "flash_attn_version": metadata.version("flash-attn"),
    "device_count": torch.cuda.device_count(),
    "device_name": props.name,
    "capability": list(torch.cuda.get_device_capability(device)),
    "total_memory_bytes": props.total_memory,
    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    "shape": [1, 32, 8, 128],
    "dtype": "bfloat16",
    "reference": "torch.nn.functional.scaled_dot_product_attention FP32",
    "max_abs_error": max_abs_error,
    "max_abs_error_tolerance": 0.08,
    "elapsed_seconds": time.time() - started,
    "model_loaded": False,
    "checkpoint_opened": False,
}, sort_keys=True))
"""
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": cuda_visible_devices,
    }
    started = time.time()
    try:
        completed = subprocess.run(
            [str(python), "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc), "elapsed_seconds": time.time() - started}
    lines = completed.stdout.strip().splitlines()
    parsed: dict[str, Any] = {}
    if lines:
        try:
            parsed = json.loads(lines[-1])
        except json.JSONDecodeError:
            parsed = {}
    return {
        "ok": completed.returncode == 0 and bool(parsed),
        "returncode": completed.returncode,
        "elapsed_seconds": time.time() - started,
        "result": parsed,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-8000:],
        "gpu_attempted": True,
        "gpu_launched": completed.returncode == 0,
        "model_loaded": False,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--patch", type=Path, default=DEFAULT_PATCH)
    parser.add_argument("--wheel", type=Path, default=DEFAULT_WHEEL)
    parser.add_argument("--mode", choices=("cpu", "gpu-canary"), default="cpu")
    parser.add_argument(
        "--execute-gpu-canary",
        action="store_true",
        help="required to execute the random-tensor Flash-Attention canary",
    )
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--skip-pip-check", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()

    if args.mode == "gpu-canary" and not args.execute_gpu_canary:
        payload = {
            "schema": "nvarc-runtime-validation-v1",
            "status": "not_executed",
            "mode": args.mode,
            "reason": "pass --execute-gpu-canary to run the model-free CUDA check",
            "gpu_attempted": False,
            "gpu_launched": False,
            "model_loaded": False,
            "started_unix": started,
            "finished_unix": time.time(),
        }
        write_json(args.output, payload)
        print(json.dumps(payload, sort_keys=True))
        return 2

    cpu_details, _ = validate_cpu(
        args.runtime_root,
        args.manifest,
        args.patch,
        args.wheel,
        run_pip_check_enabled=not args.skip_pip_check,
    )
    payload: dict[str, Any] = {
        "schema": "nvarc-runtime-validation-v1",
        "mode": args.mode,
        "status": "ready" if not cpu_details["required_failed"] else "blocked",
        "started_unix": started,
        "cpu": cpu_details,
        "gpu_attempted": False,
        "gpu_launched": False,
        "model_loaded": False,
    }
    if args.mode == "gpu-canary" and not cpu_details["required_failed"]:
        gpu = run_gpu_canary(
            args.runtime_root.resolve() / "venv/bin/python",
            cuda_visible_devices=args.cuda_visible_devices,
        )
        payload["gpu"] = gpu
        payload["gpu_attempted"] = bool(gpu.get("gpu_attempted"))
        payload["gpu_launched"] = bool(gpu.get("gpu_launched"))
        payload["status"] = "ready" if gpu.get("ok") else "blocked"
    payload["finished_unix"] = time.time()
    write_json(args.output, payload)
    print(json.dumps({"status": payload["status"], "output": str(args.output)}, sort_keys=True))
    return 0 if payload["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
