#!/usr/bin/env python3
"""Read-only preflight for the historical NVARC Python 3.11 profile.

This helper never installs packages, imports the model, initializes CUDA, or
changes the runtime tree.  It records why a profile is not executable as well
as the evidence needed to make it executable later from an approved cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any


EXPECTED_PACKAGES = {
    "torch": "2.8.0+cu128",
    "transformers": "4.55.4",
    "trl": "0.22.2",
    "peft": "0.17.1",
    "unsloth": "2025.9.7",
    "unsloth_zoo": "2025.9.9",
    "flash_attn": "2.8.2",
    "triton": "3.4.0",
}
PACKAGE_DISTRIBUTION_NAMES = {
    "torch": "torch",
    "transformers": "transformers",
    "trl": "trl",
    "peft": "peft",
    "unsloth": "unsloth",
    "unsloth_zoo": "unsloth_zoo",
    "flash_attn": "flash-attn",
    "triton": "triton",
}
EXPECTED_PROVENANCE = {
    "provenance/installed-requirements.txt":
        "7cd739fccfd755840eff777f88bbb845312f87a385e1521bb236c98aafc4d420",
    "provenance/qwen3.patch":
        "33ac957107cd7e4477163072ea6dff5cb2744f00067e8a7b3aea3c89c91d3ad6",
    "provenance/verified-runtime-identity.json":
        "25e85d697ff81d5edc717ed69ba68a894e214818c2e66f3d3f04f4c34692ea3b",
}
EXPECTED_QWEN3_SOURCE_SHA256 = (
    "0c360b0a7c7ed47c05e113c300791a502c878f3087ab24dfd949855429fe0e30"
)
EXPECTED_HISTORICAL_NOTEBOOK_SHA256 = (
    "adf0ba845614ef5c830e7a8cdf0c7f4d6e28caa1aecc33cb2bc77ec8d5893b2f"
)
EXPECTED_HISTORICAL_RUNNER_SHA256 = (
    "3039925112136068d9f505d792f8321f6acb585e41ab10f3ed90e9c3d6cc6e57"
)
CURRENT_PY311_CANDIDATE = Path("/home/jcole75/.local/bin/python3.11")


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gate(name: str, passed: bool, detail: str, *, required: bool = True) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "required": bool(required),
        "detail": detail,
    }


def run_python_probe(python: Path, *, timeout_seconds: float = 20.0) -> dict[str, Any]:
    """Read interpreter/package metadata without importing torch or a model."""

    code = r'''
import importlib.metadata as metadata
import importlib.util
import json
import platform
import sys

distribution_names = {
    "torch": "torch",
    "transformers": "transformers",
    "trl": "trl",
    "peft": "peft",
    "unsloth": "unsloth",
    "unsloth_zoo": "unsloth_zoo",
    "flash_attn": "flash-attn",
    "triton": "triton",
}
module_names = list(distribution_names)
packages = {}
for logical, distribution in distribution_names.items():
    try:
        packages[logical] = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        packages[logical] = None
modules = {name: importlib.util.find_spec(name) is not None for name in module_names}
print(json.dumps({
    "executable": sys.executable,
    "python": platform.python_version(),
    "python_full": sys.version,
    "implementation": platform.python_implementation(),
    "packages": packages,
    "modules": modules,
}, sort_keys=True))
'''
    try:
        completed = subprocess.run(
            [str(python), "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"probe failed: {exc}"}
    stdout = completed.stdout.strip().splitlines()
    if completed.returncode != 0 or not stdout:
        return {
            "ok": False,
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
        }
    try:
        result = json.loads(stdout[-1])
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": f"probe emitted non-JSON metadata: {exc}",
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
        }
    result["ok"] = True
    result["returncode"] = completed.returncode
    return result


def check_derived_manifest(notebook: Path, manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    if not manifest_path.is_file():
        return {"path": str(manifest_path), "present": False}, [
            gate("derived_timing_manifest", False, f"missing {manifest_path}")
        ]
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {"path": str(manifest_path), "present": True, "error": str(exc)}, [
            gate("derived_timing_manifest", False, f"unreadable: {exc}")
        ]
    derived_actual = sha256_file(notebook)
    input_path = Path(str(manifest.get("input_notebook", "")))
    input_actual = sha256_file(input_path)
    checks.append(gate(
        "derived_timing_manifest",
        bool(manifest.get("schema") == "nvarc-stage-timing-v1"),
        f"schema={manifest.get('schema')!r}",
    ))
    checks.append(gate(
        "derived_notebook_identity",
        Path(str(manifest.get("derived_notebook", ""))).resolve() == notebook.resolve()
        and derived_actual == manifest.get("derived_sha256"),
        f"actual={derived_actual} manifest={manifest.get('derived_sha256')}",
    ))
    checks.append(gate(
        "timing_input_identity",
        input_actual is not None and input_actual == manifest.get("input_sha256"),
        f"input={input_path} actual={input_actual} manifest={manifest.get('input_sha256')}",
    ))
    return {
        "path": str(manifest_path),
        "present": True,
        "schema": manifest.get("schema"),
        "derived_notebook": str(notebook),
        "derived_sha256": derived_actual,
        "input_notebook": str(input_path),
        "input_sha256": input_actual,
        "execution": manifest.get("execution"),
        "label_safety": manifest.get("label_safety"),
    }, checks


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=repo / "work/runtime/nvarc93k-kaggle2025-py311",
    )
    parser.add_argument("--python", type=Path, default=None)
    parser.add_argument(
        "--ptxas",
        type=Path,
        default=None,
        help="override the historical Triton ptxas path",
    )
    parser.add_argument(
        "--notebook",
        type=Path,
        default=(
            repo
            / "eval_out/uno_nvarc_qwen3_4b_step93000_20260908/derived_nvarc_timing/"
            "qwen-4b-step93000-timing.ipynb"
        ),
    )
    parser.add_argument(
        "--timing-manifest",
        type=Path,
        default=repo / "eval_out/uno_nvarc_qwen3_4b_step93000_20260908/derived_nvarc_timing/TIMING_MANIFEST.json",
    )
    parser.add_argument(
        "--source-notebook",
        type=Path,
        default=repo / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb",
    )
    parser.add_argument(
        "--runner",
        type=Path,
        default=repo / "scripts/run_nvarc_notebook_local.py",
    )
    parser.add_argument(
        "--profile",
        choices=("historical", "diagnostic"),
        default="historical",
        help="historical requires old provenance hashes; diagnostic accepts the new builder manifest",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="write a JSON receipt outside the runtime tree",
    )
    args = parser.parse_args()
    started = time.time()
    runtime_root = args.runtime_root.resolve()
    python = (args.python or runtime_root / "venv/bin/python").resolve()
    ptxas = (
        args.ptxas
        or runtime_root / "venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas"
    ).resolve()
    gates: list[dict[str, Any]] = []

    gates.append(gate("runtime_root", runtime_root.is_dir(), f"{runtime_root}"))
    gates.append(gate("runtime_python", python.is_file() and os.access(python, os.X_OK), f"{python}"))
    gates.append(gate("ptxas", ptxas.is_file() and os.access(ptxas, os.X_OK), f"{ptxas}"))

    candidate = CURRENT_PY311_CANDIDATE.resolve() if CURRENT_PY311_CANDIDATE.exists() else None
    candidate_probe = (
        run_python_probe(candidate)
        if candidate
        else {"ok": False, "error": "no local Python 3.11 candidate"}
    )
    runtime_probe = (
        run_python_probe(python)
        if python.is_file() and os.access(python, os.X_OK)
        else {"ok": False, "error": "historical runtime interpreter missing"}
    )
    runtime_python = runtime_probe.get("python")
    gates.append(gate("runtime_python_version", runtime_python == "3.11.13", f"observed={runtime_python!r}"))

    observed_packages = runtime_probe.get("packages", {}) if runtime_probe.get("ok") else {}
    package_mismatches = {}
    for name, expected in EXPECTED_PACKAGES.items():
        observed = observed_packages.get(name)
        if name == "flash_attn" and observed is not None:
            # Explicit prebuilt wheels may expose a local build suffix such
            # as 2.8.2+cu128torch2.8. Preserve that full metadata value in
            # the receipt while validating the public release version.
            matches = observed.split("+", 1)[0] == expected
        else:
            matches = observed == expected
        if not matches:
            package_mismatches[name] = {"expected": expected, "observed": observed}
    gates.append(gate("package_versions", not package_mismatches, json.dumps(package_mismatches, sort_keys=True)))
    module_presence = runtime_probe.get("modules", {}) if runtime_probe.get("ok") else {}
    missing_modules = [name for name in EXPECTED_PACKAGES if not module_presence.get(name, False)]
    gates.append(gate("required_module_specs", not missing_modules, f"missing={missing_modules}"))

    provenance: dict[str, Any] = {}
    provenance_ok = True
    if args.profile == "historical":
        for relative, expected_sha in EXPECTED_PROVENANCE.items():
            path = runtime_root / relative
            actual = sha256_file(path)
            provenance[relative] = {
                "path": str(path),
                "sha256": actual,
                "expected_sha256": expected_sha,
            }
            provenance_ok = provenance_ok and actual == expected_sha
        gates.append(
            gate("historical_provenance", provenance_ok, json.dumps(provenance, sort_keys=True))
        )
    else:
        diagnostic_manifest = runtime_root / "provenance/diagnostic-runtime-manifest.json"
        diagnostic_requirements = runtime_root / "provenance/diagnostic-requirements.txt"
        diagnostic_manifest_data: dict[str, Any] = {}
        try:
            diagnostic_manifest_data = json.loads(diagnostic_manifest.read_text())
        except (OSError, json.JSONDecodeError):
            provenance_ok = False
        provenance = {
            "diagnostic_manifest": {
                "path": str(diagnostic_manifest),
                "present": diagnostic_manifest.is_file(),
                "schema": diagnostic_manifest_data.get("schema"),
                "historical_match": diagnostic_manifest_data.get("historical_match"),
            },
            "diagnostic_requirements": {
                "path": str(diagnostic_requirements),
                "present": diagnostic_requirements.is_file(),
                "sha256": sha256_file(diagnostic_requirements),
            },
        }
        provenance_ok = provenance_ok and diagnostic_manifest_data.get(
            "schema"
        ) == "nvarc-new-diagnostic-runtime-v1"
        provenance_ok = provenance_ok and diagnostic_manifest_data.get("historical_match") is False
        provenance_ok = provenance_ok and diagnostic_requirements.is_file()
        gates.append(
            gate("diagnostic_provenance", provenance_ok, json.dumps(provenance, sort_keys=True))
        )

    source_notebook_sha = sha256_file(args.source_notebook.resolve())
    runner_sha = sha256_file(args.runner.resolve())
    gates.append(gate("source_notebook_present", source_notebook_sha is not None, f"sha256={source_notebook_sha}"))
    gates.append(gate("runner_present", runner_sha is not None, f"sha256={runner_sha}"))
    gates.append(gate(
        "historical_source_identity",
        source_notebook_sha == EXPECTED_HISTORICAL_NOTEBOOK_SHA256 and runner_sha == EXPECTED_HISTORICAL_RUNNER_SHA256,
        f"notebook={source_notebook_sha}; runner={runner_sha}",
        required=False,
    ))

    manifest_info, manifest_gates = check_derived_manifest(args.notebook.resolve(), args.timing_manifest.resolve())
    gates.extend(manifest_gates)

    config = args.model_root.resolve() / "config.json"
    config_sha = sha256_file(config)
    expected_config_sha = "932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0"
    gates.append(gate("model_config_identity", config_sha == expected_config_sha, f"actual={config_sha}"))
    shard_status = {}
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        path = args.model_root.resolve() / name
        shard_status[name] = {"present": path.is_file(), "size": path.stat().st_size if path.is_file() else None}
    gates.append(
        gate(
            "model_shards_present",
            all(v["present"] for v in shard_status.values()),
            json.dumps(shard_status, sort_keys=True),
        )
    )

    required_failed = [g["name"] for g in gates if g["required"] and not g["passed"]]
    status = "ready" if not required_failed else "blocked"
    receipt = {
        "schema": "nvarc-runtime-preflight-v1",
        "profile": args.profile,
        "status": status,
        "read_only": True,
        "gpu_launched": False,
        "model_loaded": False,
        "installs_or_downloads": False,
        "started_unix": started,
        "finished_unix": time.time(),
        "runtime_root": str(runtime_root),
        "python": str(python),
        "ptxas": str(ptxas),
        "runtime_probe": runtime_probe,
        "local_python311_candidate": {"path": str(candidate) if candidate else None, "probe": candidate_probe},
        "provenance": provenance,
        "source": {
            "source_notebook": str(args.source_notebook.resolve()),
            "source_notebook_sha256": source_notebook_sha,
            "runner": str(args.runner.resolve()),
            "runner_sha256": runner_sha,
            "historical_notebook_sha256": EXPECTED_HISTORICAL_NOTEBOOK_SHA256,
            "historical_runner_sha256": EXPECTED_HISTORICAL_RUNNER_SHA256,
            "derived_timing_notebook": str(args.notebook.resolve()),
            "derived_timing_manifest": manifest_info,
        },
        "model": {
            "root": str(args.model_root.resolve()),
            "config": str(config),
            "config_sha256": config_sha,
            "shards": shard_status,
        },
        "gates": gates,
        "required_failed_gates": required_failed,
        "limitations": [
            "Package metadata is read without importing torch/Unsloth and without initializing CUDA.",
            "A local Python 3.11.13 executable is not an exact environment; it is reported only as a candidate.",
            (
                "Model shard contents are not rehashed by this preflight; "
                "historical shard hashes remain in the source receipt."
            ),
            (
                "A current derived notebook is a timing diagnostic and does "
                "not recreate the older historical notebook hash."
            ),
        ],
    }
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, args.output)
    print(
        json.dumps(
            {
                "status": status,
                "required_failed_gates": required_failed,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0 if status == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
